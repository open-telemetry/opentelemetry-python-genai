# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from collections.abc import ValuesView
from typing import Any, cast
from unittest.mock import patch
from uuid import UUID

import pytest
from llama_index.core.agent.workflow import (
    AgentWorkflow,
    FunctionAgent,
    ReActAgent,
)
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import (
    AudioBlock,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseGen,
    DocumentBlock,
    ImageBlock,
    LLMMetadata,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from llama_index.core.instrumentation.span_handlers import SimpleSpanHandler
from llama_index.core.llms import ChatMessage, MockFunctionCallingLLM
from llama_index.core.llms.callbacks import llm_chat_callback
from llama_index.core.llms.custom import CustomLLM
from llama_index.core.llms.llm import LLM
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.tools import (
    AsyncBaseTool,
    BaseTool,
    FunctionTool,
    ToolMetadata,
    ToolOutput,
)
from llama_index.core.workflow.errors import WorkflowRuntimeError
from openai import RateLimitError

from opentelemetry import trace
from opentelemetry.instrumentation.genai.llama_index._handler import (
    LlamaIndexSpanHandler,
    _agent_input,
    _input_message,
    _LlamaIndexInvocation,
    _method_name,
    _output_message,
    _set_agent_output,
    _tool_definition,
)
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import (
    BlobPart,
    GenericToolDefinition,
    ReasoningPart,
    TextPart,
    ToolCallRequestPart,
    UriPart,
)


def _spans_named(span_exporter, name: str):
    return [s for s in span_exporter.get_finished_spans() if s.name == name]


def _assert_error_type(span: ReadableSpan, expected: str) -> None:
    error_type = span.attributes[ErrorAttributes.ERROR_TYPE]
    assert isinstance(error_type, str)
    assert error_type.rsplit(".", 1)[-1] == expected


@pytest.mark.parametrize(
    ("span_id", "expected"),
    [
        (
            "FunctionAgent.run-550e8400-e29b-41d4-a716-446655440000",
            "run",
        ),
        (
            "BaseWorkflowAgent.call_tool-550e8400-e29b-41d4-a716-446655440000",
            "call_tool",
        ),
        (
            "FunctionTool.acall-550e8400-e29b-41d4-a716-446655440000",
            "acall",
        ),
    ],
)
def test_method_name_extracts_dispatcher_method(
    span_id: str, expected: str
) -> None:
    assert _method_name(span_id) == expected


def test_input_message_preserves_tool_call_blocks() -> None:
    message = ChatMessage(
        role="assistant",
        blocks=[
            TextBlock(text="I will check the weather."),
            ToolCallBlock(
                tool_call_id="weather-call",
                tool_name="weather",
                tool_kwargs={"city": "Paris"},
            ),
        ],
    )

    converted = _input_message(message)

    assert converted.parts == [
        TextPart(content="I will check the weather."),
        ToolCallRequestPart(
            id="weather-call",
            name="weather",
            arguments={"city": "Paris"},
        ),
    ]


def test_output_message_preserves_tool_call_blocks() -> None:
    message = ChatMessage(
        role="assistant",
        blocks=[
            ToolCallBlock(
                tool_call_id="weather-call",
                tool_name="weather",
                tool_kwargs={"city": "Paris"},
            )
        ],
    )

    converted = _output_message(message)

    assert converted.parts == [
        ToolCallRequestPart(
            id="weather-call",
            name="weather",
            arguments={"city": "Paris"},
        )
    ]
    assert converted.finish_reason == "tool_calls"


def test_input_message_preserves_multimodal_blocks() -> None:
    image = b"\x89PNG\r\n\x1a\n"
    message = ChatMessage(
        role="user",
        blocks=[
            ImageBlock(image=image, image_mimetype="image/png"),
            AudioBlock(url="https://example.com/audio.mp3", format="mp3"),
            DocumentBlock(
                url="https://example.com/document.pdf",
                document_mimetype="application/pdf",
            ),
            ThinkingBlock(content="Consider the available evidence."),
        ],
    )

    converted = _input_message(message)

    assert converted.parts == [
        BlobPart(content=image, mime_type="image/png", modality="image"),
        UriPart(
            uri="https://example.com/audio.mp3",
            mime_type="audio/mpeg",
            modality="audio",
        ),
        UriPart(
            uri="https://example.com/document.pdf",
            mime_type="application/pdf",
            modality="document",
        ),
        ReasoningPart(content="Consider the available evidence."),
    ]


def test_tool_definition_skips_invalid_parameter_schema() -> None:
    tool = FunctionTool.from_defaults(lambda value: value, name="echo")

    with patch.object(
        ToolMetadata,
        "get_parameters_dict",
        side_effect=ValueError("invalid schema"),
    ):
        assert _tool_definition(tool) is None


def test_generic_tool_definition_is_preserved() -> None:
    class SearchTool(BaseTool):
        @property
        def metadata(self) -> ToolMetadata:
            return ToolMetadata(name="search", description="Search documents.")

        def __call__(self, input: Any) -> ToolOutput:
            return ToolOutput(
                tool_name="search",
                content=str(input),
                raw_input={"input": input},
                raw_output=input,
            )

    assert _tool_definition(SearchTool()) == GenericToolDefinition(
        name="search", type="SearchTool"
    )


@pytest.mark.asyncio
async def test_agent_tool_span_uses_generic_tool_metadata(
    span_exporter, instrument_llama_index
) -> None:
    class StoreTool(AsyncBaseTool):
        @property
        def metadata(self) -> ToolMetadata:
            return ToolMetadata(name="store", description="Store a value.")

        def call(self, value: str) -> ToolOutput:
            return ToolOutput(
                tool_name="store",
                content=value,
                raw_input={"value": value},
                raw_output=value,
            )

        async def acall(self, value: str) -> ToolOutput:
            return self.call(value)

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="stored")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="store-call",
                    tool_name="store",
                    tool_kwargs={"value": "hello"},
                )
            ],
        )

    agent = FunctionAgent(
        name="storage-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[StoreTool()],
        streaming=False,
    )

    result = await agent.run(user_msg="Store hello")
    assert result.response.content == "stored"

    tool_span = _spans_named(span_exporter, "execute_tool store")[0]
    assert (
        tool_span.attributes[GenAIAttributes.GEN_AI_TOOL_TYPE] == "StoreTool"
    )
    assert (
        tool_span.attributes[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION]
        == "Store a value."
    )


@pytest.mark.asyncio
async def test_agent_run_span(
    span_exporter, instrument_llama_index_with_content
) -> None:
    agent = FunctionAgent(
        name="math-agent",
        description="Answers math questions.",
        system_prompt="Be concise.",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=False,
    )

    result = await agent.run(user_msg="What is two plus two?")
    assert result.response.content

    spans = _spans_named(span_exporter, "invoke_agent math-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.kind == SpanKind.INTERNAL
    assert span.status.status_code != StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "invoke_agent"
    assert attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "math-agent"
    assert attrs[GenAIAttributes.GEN_AI_AGENT_DESCRIPTION] == (
        "Answers math questions."
    )
    assert isinstance(attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL], str)
    input_messages = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert input_messages == (
        {
            "parts": ({"content": "What is two plus two?", "type": "text"},),
            "role": "user",
        },
    )
    output_messages = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_messages[0]["role"] == "assistant"
    assert attrs[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS] == (
        {"content": "Be concise.", "type": "text"},
    )
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in attrs


@pytest.mark.asyncio
async def test_agent_content_extraction_is_opt_in(
    span_exporter, instrument_llama_index
) -> None:
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    agent = FunctionAgent(
        name="no-content-agent",
        system_prompt="Do not capture this.",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        tools=[FunctionTool.from_defaults(echo)],
        streaming=False,
    )

    with (
        patch(
            "opentelemetry.instrumentation.genai.llama_index._handler._agent_input",
            wraps=_agent_input,
        ) as input_spy,
        patch(
            "opentelemetry.instrumentation.genai.llama_index._handler._set_agent_output",
            wraps=_set_agent_output,
        ) as output_spy,
    ):
        await agent.run(user_msg="Do not capture this either.")

    input_spy.assert_not_called()
    output_spy.assert_not_called()
    span = _spans_named(span_exporter, "invoke_agent no-content-agent")[0]
    attrs = dict(span.attributes or {})
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in attrs
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in attrs
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
    assert GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in attrs


@pytest.mark.asyncio
async def test_agent_run_captures_chat_message_input(
    span_exporter, instrument_llama_index_with_content
) -> None:
    agent = FunctionAgent(
        name="chat-message-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=False,
    )

    await agent.run(
        user_msg=ChatMessage(
            role="user", blocks=[TextBlock(text="Hello from a ChatMessage")]
        )
    )

    span = _spans_named(span_exporter, "invoke_agent chat-message-agent")[0]
    assert span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES] == (
        {
            "parts": (
                {"content": "Hello from a ChatMessage", "type": "text"},
            ),
            "role": "user",
        },
    )


@pytest.mark.asyncio
async def test_agent_span_skips_unnamed_tool_definition(
    span_exporter, instrument_llama_index_with_content
) -> None:
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    unnamed_tool = FunctionTool(
        fn=lambda: None,
        metadata=ToolMetadata(
            description="A tool without a name.",
            name=None,
            fn_schema=None,
        ),
    )
    agent = FunctionAgent(
        name="agent-with-unnamed-tool",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        tools=[FunctionTool.from_defaults(echo), unnamed_tool],
        streaming=False,
    )

    result = await agent.run(user_msg="Hello!")
    assert result.response.content

    span = _spans_named(span_exporter, "invoke_agent agent-with-unnamed-tool")[
        0
    ]
    definitions = span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS]
    assert len(definitions) == 1
    assert definitions[0]["name"] == "echo"


@pytest.mark.asyncio
async def test_agent_metadata_error_does_not_leak_span_context(
    span_exporter, instrument_llama_index
) -> None:
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="done")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="echo-call",
                    tool_name="echo",
                    tool_kwargs={"value": "hello"},
                )
            ],
        )

    agent = FunctionAgent(
        name="metadata-error-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[FunctionTool.from_defaults(echo)],
        streaming=False,
    )

    with patch(
        "opentelemetry.instrumentation.genai.llama_index._handler._tool_definitions",
        side_effect=ValueError("metadata extraction failed"),
    ):
        result = await agent.run(user_msg="Call echo")
    assert result.response.content == "done"

    assert not _spans_named(span_exporter, "invoke_agent metadata-error-agent")
    tool_span = _spans_named(span_exporter, "execute_tool echo")[0]
    assert tool_span.parent is None


@pytest.mark.asyncio
async def test_delegated_inference_is_not_reemitted(
    span_exporter, instrument_llama_index, openai_llm, vcr
) -> None:
    agent = FunctionAgent(
        name="provider-agent",
        llm=openai_llm,
        streaming=False,
    )

    with vcr.use_cassette("inference.yaml"):
        result = await agent.run(user_msg="Hello!")
    assert result.response.content == "Hello! How can I assist you today?"

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["invoke_agent provider-agent"]
    assert all(
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] != "chat"
        for span in spans
    )


@pytest.mark.asyncio
async def test_agent_error_re_raises(
    span_exporter, instrument_llama_index
) -> None:
    agent = FunctionAgent(
        name="broken-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=False,
    )

    async def fail(*args, **kwargs):
        raise ValueError("agent failed")

    with patch.object(FunctionAgent, "take_step", side_effect=fail):
        with pytest.raises(ValueError, match="agent failed"):
            await agent.run(user_msg="fail")

    spans = _spans_named(span_exporter, "invoke_agent broken-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio
async def test_react_agent_run_span(
    span_exporter, instrument_llama_index_with_content
) -> None:
    def response_generator(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            content="Thought: I know the answer.\nAnswer: Four.",
        )

    agent = ReActAgent(
        name="react-math-agent",
        description="Answers math questions with ReAct reasoning.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        streaming=False,
    )

    result = await agent.run(user_msg="What is two plus two?")
    assert result.response.content == "Four."

    spans = _spans_named(span_exporter, "invoke_agent react-math-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.kind == SpanKind.INTERNAL
    assert span.status.status_code != StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "invoke_agent"
    assert attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "react-math-agent"
    assert attrs[GenAIAttributes.GEN_AI_AGENT_DESCRIPTION] == (
        "Answers math questions with ReAct reasoning."
    )
    assert isinstance(attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL], str)
    assert attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES] == (
        {
            "parts": ({"content": "What is two plus two?", "type": "text"},),
            "role": "user",
        },
    )
    output_messages = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == (
        {"content": "Four.", "type": "text"},
    )


@pytest.mark.asyncio
async def test_react_agent_error_re_raises(
    span_exporter, instrument_llama_index
) -> None:
    agent = ReActAgent(
        name="broken-react-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=False,
    )

    with patch.object(
        ReActAgent,
        "take_step",
        side_effect=ValueError("react agent failed"),
    ):
        with pytest.raises(ValueError, match="react agent failed"):
            await agent.run(user_msg="fail")

    spans = _spans_named(span_exporter, "invoke_agent broken-react-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio
async def test_agent_missing_input_re_raises(
    span_exporter, instrument_llama_index
) -> None:
    agent = FunctionAgent(
        name="no-input-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=False,
    )

    with pytest.raises(
        ValueError, match="Must provide either user_msg or chat_history"
    ):
        await agent.run()

    spans = _spans_named(span_exporter, "invoke_agent no-input-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio
async def test_agent_max_iterations_re_raises(
    span_exporter, instrument_llama_index
) -> None:
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    def response_generator(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="echo-call",
                    tool_name="echo",
                    tool_kwargs={"value": "again"},
                )
            ],
        )

    agent = FunctionAgent(
        name="looping-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[FunctionTool.from_defaults(echo)],
        streaming=False,
    )

    with pytest.raises(WorkflowRuntimeError, match="Max iterations of 2"):
        await agent.run(user_msg="loop forever", max_iterations=2)

    spans = _spans_named(span_exporter, "invoke_agent looping-agent")
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    _assert_error_type(span, "WorkflowRuntimeError")

    tool_span = _spans_named(span_exporter, "execute_tool echo")[0]
    assert tool_span.status.status_code != StatusCode.ERROR
    assert tool_span.context.trace_id == span.context.trace_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == span.context.span_id


@pytest.mark.asyncio
async def test_react_agent_malformed_response_reaches_max_iterations(
    span_exporter, instrument_llama_index, openai_llm_without_retries, vcr
) -> None:
    agent = ReActAgent(
        name="malformed-react-agent",
        llm=openai_llm_without_retries,
        streaming=False,
    )

    with vcr.use_cassette("react_malformed.yaml"):
        with pytest.raises(WorkflowRuntimeError, match="Max iterations of 1"):
            await agent.run(
                user_msg="Reply with only the single word 'hello' and nothing else (do not include Thought: or Answer:).",
                max_iterations=1,
            )

    span = _spans_named(span_exporter, "invoke_agent malformed-react-agent")[0]
    assert span.status.status_code == StatusCode.ERROR
    _assert_error_type(span, "WorkflowRuntimeError")


@pytest.mark.asyncio
async def test_provider_error_re_raises(
    span_exporter, instrument_llama_index, openai_llm_without_retries, vcr
) -> None:
    agent = FunctionAgent(
        name="rate-limited-agent",
        llm=openai_llm_without_retries,
        streaming=False,
    )

    with vcr.use_cassette("rate_limit.yaml"):
        with pytest.raises(RateLimitError):
            await agent.run(user_msg="Hello!")

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["invoke_agent rate-limited-agent"]
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    _assert_error_type(span, "RateLimitError")


@pytest.mark.asyncio
async def test_streaming_provider_error_re_raises(
    span_exporter, instrument_llama_index, openai_llm_without_retries, vcr
) -> None:
    agent = FunctionAgent(
        name="streaming-rate-limited-agent",
        llm=openai_llm_without_retries,
        streaming=True,
    )

    with vcr.use_cassette("rate_limit_streaming.yaml"):
        with pytest.raises(RateLimitError):
            await agent.run(user_msg="Hello!")

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "invoke_agent streaming-rate-limited-agent"
    ]
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    _assert_error_type(span, "RateLimitError")


@pytest.mark.asyncio
async def test_stream_iteration_error_re_raises(
    span_exporter, instrument_llama_index
) -> None:
    error = ConnectionError("stream disconnected")

    async def response_stream():
        yield ChatResponse(
            message=ChatMessage(role="assistant", content="partial")
        )
        raise error

    async def failing_stream(*args, **kwargs):
        return response_stream()

    agent = FunctionAgent(
        name="stream-error-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=True,
    )

    with patch.object(
        MockFunctionCallingLLM,
        "astream_chat_with_tools",
        side_effect=failing_stream,
    ):
        with pytest.raises(ConnectionError) as exc_info:
            await agent.run(user_msg="Hello!")

    assert exc_info.value is error
    span = _spans_named(span_exporter, "invoke_agent stream-error-agent")[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
async def test_agent_recovers_from_tool_error(
    span_exporter,
    instrument_llama_index,
    openai_llm_without_retries,
    framework_span_handler: SimpleSpanHandler,
    vcr,
) -> None:
    def broken_tool() -> None:
        """Raise a tool failure."""
        raise RuntimeError("tool failed")

    agent = FunctionAgent(
        name="recovering-provider-agent",
        llm=openai_llm_without_retries,
        tools=[FunctionTool.from_defaults(broken_tool)],
        streaming=False,
    )

    with vcr.use_cassette("tool_error_recovery.yaml"):
        result = await agent.run(user_msg="Run the tool")
    assert result.response.content

    agent_span = _spans_named(
        span_exporter, "invoke_agent recovering-provider-agent"
    )[0]
    assert agent_span.status.status_code != StatusCode.ERROR
    tool_span = _spans_named(span_exporter, "execute_tool broken_tool")[0]
    assert tool_span.status.status_code == StatusCode.ERROR
    assert tool_span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert tool_span.context.trace_id == agent_span.context.trace_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id

    expected_framework_spans = {
        "FunctionAgent.run": "run",
        "BaseWorkflowAgent.call_tool": "call_tool",
        "FunctionTool.acall": "acall",
    }
    completed_span_ids = [
        span.id_
        for span in (
            framework_span_handler.completed_spans
            + framework_span_handler.dropped_spans
        )
    ]
    qualified_names = {
        span_id.partition("-")[0] for span_id in completed_span_ids
    }
    assert expected_framework_spans.keys() <= qualified_names, qualified_names
    for qualified_name, method_name in expected_framework_spans.items():
        span_id = next(
            span_id
            for span_id in completed_span_ids
            if span_id.startswith(f"{qualified_name}-")
        )
        generated_name, separator, generated_id = span_id.partition("-")
        assert generated_name == qualified_name
        assert separator == "-"
        assert UUID(generated_id).version == 4
        assert _method_name(span_id) == method_name


@pytest.mark.asyncio
async def test_agent_workflow_emits_span_hierarchy(
    span_exporter, instrument_llama_index
) -> None:
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="done")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="workflow-tool-call",
                    tool_name="echo",
                    tool_kwargs={"value": "hello"},
                )
            ],
        )

    agent = FunctionAgent(
        name="workflow-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[FunctionTool.from_defaults(echo)],
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[agent])

    result = await workflow.run(user_msg="Call echo")
    assert result.response.content == "done"

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    workflow_attrs = dict(workflow_span.attributes or {})
    assert workflow_span.kind == SpanKind.INTERNAL
    assert workflow_span.parent is None
    assert (
        workflow_attrs[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "invoke_workflow"
    )
    assert GenAIAttributes.GEN_AI_AGENT_NAME not in workflow_attrs

    agent_spans = _spans_named(span_exporter, "invoke_agent workflow-agent")
    assert len(agent_spans) == 1
    assert all(
        span.parent is not None
        and span.parent.span_id == workflow_span.context.span_id
        and span.context.trace_id == workflow_span.context.trace_id
        for span in agent_spans
    )

    tool_spans = _spans_named(span_exporter, "execute_tool echo")
    assert len(tool_spans) == 1
    assert tool_spans[0].parent is not None
    assert tool_spans[0].parent.span_id == agent_spans[0].context.span_id
    assert tool_spans[0].context.trace_id == workflow_span.context.trace_id

    FunctionTool.from_defaults(echo)(value="after workflow")
    tool_spans = _spans_named(span_exporter, "execute_tool echo")
    assert len(tool_spans) == 2
    assert tool_spans[1].parent is None


@pytest.mark.asyncio
async def test_agent_workflow_streaming_member_span_hierarchy(
    span_exporter, instrument_llama_index
) -> None:
    agent = FunctionAgent(
        name="streaming-workflow-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda messages, **kwargs: ChatMessage(
                role="assistant", content="streamed answer"
            ),
        ),
        streaming=True,
    )
    workflow = AgentWorkflow(agents=[agent])

    result = await workflow.run(user_msg="Answer by streaming")
    assert result.response.content == "streamed answer"

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    agent_span = _spans_named(
        span_exporter, "invoke_agent streaming-workflow-agent"
    )[0]
    assert agent_span.parent is not None
    assert agent_span.parent.span_id == workflow_span.context.span_id
    assert agent_span.context.trace_id == workflow_span.context.trace_id
    assert workflow_span.status.status_code == StatusCode.UNSET
    assert agent_span.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_agent_workflow_streaming_member_error_finalization(
    span_exporter, instrument_llama_index
) -> None:
    error = ConnectionError("workflow stream disconnected")

    async def response_stream():
        yield ChatResponse(
            message=ChatMessage(role="assistant", content="partial response")
        )
        raise error

    async def failing_stream(*args, **kwargs):
        return response_stream()

    agent = ReActAgent(
        name="streaming-react-workflow-agent",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        streaming=True,
    )
    workflow = AgentWorkflow(agents=[agent])

    with patch.object(
        MockFunctionCallingLLM, "astream_chat", side_effect=failing_stream
    ):
        with pytest.raises(ConnectionError) as exc_info:
            await workflow.run(user_msg="Answer by streaming")

    assert exc_info.value is error
    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    agent_span = _spans_named(
        span_exporter, "invoke_agent streaming-react-workflow-agent"
    )[0]
    assert workflow_span.status.status_code == StatusCode.ERROR
    assert agent_span.status.status_code == StatusCode.ERROR
    _assert_error_type(workflow_span, "ConnectionError")
    _assert_error_type(agent_span, "ConnectionError")


@pytest.mark.asyncio
async def test_agent_workflow_captures_early_stopping_response(
    span_exporter, instrument_llama_index_with_content
) -> None:
    responses = iter(
        [
            ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_call_id="echo-call",
                        tool_name="echo",
                        tool_kwargs={"value": "partial"},
                    )
                ],
            ),
            ChatMessage(role="assistant", content="generated answer"),
        ]
    )

    agent = FunctionAgent(
        name="early-stopping-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda messages, **kwargs: next(responses),
        ),
        tools=[FunctionTool.from_defaults(lambda value: value, name="echo")],
        streaming=False,
        early_stopping_method="generate",
    )
    workflow = AgentWorkflow(agents=[agent])

    result = await workflow.run(
        user_msg="Answer this",
        max_iterations=1,
        early_stopping_method="generate",
    )
    assert result.response.content == "generated answer"

    agent_span = _spans_named(
        span_exporter, "invoke_agent early-stopping-agent"
    )[0]
    agent_output = agent_span.attributes[
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ]
    assert agent_output[0]["parts"] == (
        {"type": "text", "content": "generated answer"},
    )


@pytest.mark.asyncio
async def test_agent_workflow_captures_first_arriving_return_direct_result(
    span_exporter, instrument_llama_index_with_content
) -> None:
    async def first() -> str:
        await asyncio.sleep(0.02)
        return "FIRST"

    async def second() -> str:
        return "SECOND"

    def response_generator(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="first-call",
                    tool_name="first",
                    tool_kwargs={},
                ),
                ToolCallBlock(
                    tool_call_id="second-call",
                    tool_name="second",
                    tool_kwargs={},
                ),
            ],
        )

    agent = FunctionAgent(
        name="arrival-order-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[
            FunctionTool.from_defaults(async_fn=first, return_direct=True),
            FunctionTool.from_defaults(async_fn=second, return_direct=True),
        ],
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[agent])

    result = await workflow.run(user_msg="Call both tools")

    agent_span = _spans_named(
        span_exporter, "invoke_agent arrival-order-agent"
    )[0]
    agent_output = agent_span.attributes[
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ]
    # Which return_direct result LlamaIndex picks depends on task scheduling.
    assert agent_output[0]["parts"] == (
        {"type": "text", "content": result.response.content},
    )


@pytest.mark.asyncio
async def test_agent_workflow_uses_configured_workflow_name(
    span_exporter, instrument_llama_index
) -> None:
    def response_generator(messages, **kwargs):
        return ChatMessage(role="assistant", content="workflow complete")

    agent = FunctionAgent(
        name="named-workflow-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(
        agents=[agent],
        workflow_name="customer-support-workflow",
    )

    await workflow.run(user_msg="Run the workflow")

    workflow_span = _spans_named(
        span_exporter, "invoke_workflow customer-support-workflow"
    )[0]
    assert workflow_span.attributes[GenAIAttributes.GEN_AI_AGENT_NAME] == (
        "customer-support-workflow"
    )


@pytest.mark.asyncio
async def test_agent_workflow_uses_executing_agent_tool_metadata(
    span_exporter, instrument_llama_index
) -> None:
    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="workflow complete")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="duplicate-tool-call",
                    tool_name="lookup",
                    tool_kwargs={"value": "hello"},
                )
            ],
        )

    def first_lookup(value: str) -> str:
        return f"first: {value}"

    class GenericLookupTool(AsyncBaseTool):
        @property
        def metadata(self) -> ToolMetadata:
            return ToolMetadata(
                name="lookup", description="Second lookup description."
            )

        def call(self, value: str) -> ToolOutput:
            return ToolOutput(
                tool_name="lookup",
                content=f"second: {value}",
                raw_input={"value": value},
                raw_output=value,
            )

        async def acall(self, value: str) -> ToolOutput:
            return self.call(value)

    first_agent = FunctionAgent(
        name="first-agent",
        description="First agent.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda messages, **kwargs: ChatMessage(
                role="assistant", content="first complete"
            ),
        ),
        tools=[
            FunctionTool.from_defaults(
                first_lookup,
                name="lookup",
                description="First lookup description.",
            )
        ],
        streaming=False,
    )
    second_agent = FunctionAgent(
        name="second-agent",
        description="Second agent.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[GenericLookupTool()],
        streaming=False,
    )
    workflow = AgentWorkflow(
        agents=[first_agent, second_agent],
        root_agent="second-agent",
    )

    await workflow.run(user_msg="Use lookup")

    tool_span = _spans_named(span_exporter, "execute_tool lookup")[0]
    assert tool_span.attributes[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION] == (
        "Second lookup description."
    )
    assert tool_span.attributes[GenAIAttributes.GEN_AI_TOOL_TYPE] == (
        "GenericLookupTool"
    )


@pytest.mark.asyncio
async def test_agent_workflow_captures_content(
    span_exporter, instrument_llama_index_with_content
) -> None:
    def response_generator(messages, **kwargs):
        return ChatMessage(role="assistant", content="workflow complete")

    agent = FunctionAgent(
        name="content-agent",
        system_prompt="Answer briefly.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[agent])

    await workflow.run(user_msg="Run the workflow")

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    agent_span = _spans_named(span_exporter, "invoke_agent content-agent")[0]
    workflow_attrs = dict(workflow_span.attributes or {})
    agent_attrs = dict(agent_span.attributes or {})
    assert workflow_attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": ({"type": "text", "content": "Run the workflow"},),
        },
    )
    assert workflow_attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES][0][
        "parts"
    ] == ({"type": "text", "content": "workflow complete"},)
    assert agent_attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": ({"type": "text", "content": "Run the workflow"},),
        },
    )
    assert agent_attrs[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS] == (
        {"type": "text", "content": "Answer briefly."},
    )
    assert agent_attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "workflow complete"},
    )


@pytest.mark.asyncio
async def test_agent_workflow_error_marks_workflow_and_agent_spans(
    span_exporter, instrument_llama_index
) -> None:
    error = RuntimeError("workflow agent failed")

    def response_generator(messages, **kwargs):
        raise error

    agent = FunctionAgent(
        name="failing-workflow-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[agent])

    with pytest.raises(RuntimeError) as caught:
        await workflow.run(user_msg="Fail")
    assert caught.value is error

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    agent_span = _spans_named(
        span_exporter, "invoke_agent failing-workflow-agent"
    )[0]
    for span in (workflow_span, agent_span):
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


def test_nested_tool_spans_keep_parent_and_do_not_leak(
    span_exporter, tracer_provider, instrument_llama_index
) -> None:
    inner = FunctionTool.from_defaults(lambda value: value, name="inner")
    outer = FunctionTool.from_defaults(
        lambda value: inner(value=value).raw_output, name="outer"
    )

    with tracer_provider.get_tracer("test").start_as_current_span(
        "caller"
    ) as caller:
        assert outer(value=1).raw_output == 1
        assert trace.get_current_span() is caller

    caller_span = _spans_named(span_exporter, "caller")[0]
    outer_span = _spans_named(span_exporter, "execute_tool outer")[0]
    inner_span = _spans_named(span_exporter, "execute_tool inner")[0]
    assert outer_span.parent is not None
    assert outer_span.parent.span_id == caller_span.context.span_id
    assert inner_span.parent is not None
    assert inner_span.parent.span_id == outer_span.context.span_id


@pytest.mark.asyncio
async def test_agent_workflow_spans_are_current_only_inside_their_work(
    span_exporter, instrument_llama_index
) -> None:
    current: dict[str, list[int]] = {"llm": [], "tool": []}

    # Older llama-index versions run sync tools in an executor that drops
    # contextvars.
    async def echo(value: str) -> str:
        current["tool"].append(
            trace.get_current_span().get_span_context().span_id
        )
        return value

    generate = _tool_then_answer("echo", "hello")

    def response_generator(messages, **kwargs):
        current["llm"].append(
            trace.get_current_span().get_span_context().span_id
        )
        return generate(messages, **kwargs)

    worker = FunctionAgent(
        name="worker",
        description="Answers using a tool.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True, response_generator=response_generator
        ),
        tools=[FunctionTool.from_defaults(async_fn=echo, name="echo")],
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[worker], root_agent="worker")

    handler = workflow.run(user_msg="Start")
    assert not trace.get_current_span().get_span_context().is_valid
    await handler
    assert not trace.get_current_span().get_span_context().is_valid

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    agent_span = _spans_named(span_exporter, "invoke_agent worker")[0]
    tool_span = _spans_named(span_exporter, "execute_tool echo")[0]
    assert agent_span.parent is not None
    assert agent_span.parent.span_id == workflow_span.context.span_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id
    assert current["llm"] == [agent_span.context.span_id] * 2
    assert current["tool"] == [tool_span.context.span_id]


@pytest.mark.asyncio
async def test_agent_workflow_instruments_function_and_react_members(
    span_exporter, instrument_llama_index
) -> None:
    def function_response(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="handoff-call",
                    tool_name="handoff",
                    tool_kwargs={
                        "to_agent": "react-member",
                        "reason": "The ReAct agent should answer.",
                    },
                )
            ],
        )

    def react_response(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            content="Thought: I can answer.\nAnswer: complete",
        )

    function_agent = FunctionAgent(
        name="function-member",
        description="Routes the request.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=function_response,
        ),
        streaming=False,
    )
    react_agent = ReActAgent(
        name="react-member",
        description="Answers the request.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=react_response,
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(
        agents=[function_agent, react_agent],
        root_agent="function-member",
    )

    result = await workflow.run(user_msg="Complete the request")
    assert result.response.content == "complete"

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    function_span = _spans_named(
        span_exporter, "invoke_agent function-member"
    )[0]
    react_span = _spans_named(span_exporter, "invoke_agent react-member")[0]
    handoff_span = _spans_named(span_exporter, "execute_tool handoff")[0]
    assert (
        handoff_span.attributes[GenAIAttributes.GEN_AI_TOOL_TYPE] == "function"
    )
    for span in (function_span, react_span):
        assert span.parent is not None
        assert span.parent.span_id == workflow_span.context.span_id
        assert span.context.trace_id == workflow_span.context.trace_id
    assert handoff_span.parent is not None
    assert handoff_span.parent.span_id == function_span.context.span_id
    assert handoff_span.context.trace_id == workflow_span.context.trace_id
    # The handing-off agent stays open until its handoff tool call ends, so
    # the tool span falls inside its parent rather than after it.
    assert handoff_span.start_time >= function_span.start_time
    assert handoff_span.end_time <= function_span.end_time


def test_sync_tool_span(
    span_exporter, instrument_llama_index_with_content
) -> None:
    def multiply(value: int) -> int:
        """Multiply a number by two."""
        return value * 2

    tool = FunctionTool.from_defaults(multiply)
    result = tool(4)
    assert result.raw_output == 8

    spans = _spans_named(span_exporter, "execute_tool multiply")
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "execute_tool"
    assert attrs[GenAIAttributes.GEN_AI_TOOL_NAME] == "multiply"
    assert attrs[GenAIAttributes.GEN_AI_TOOL_TYPE] == "function"
    assert isinstance(attrs[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION], str)
    assert attrs[GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS] == {"value": 4}
    assert attrs[GenAIAttributes.GEN_AI_TOOL_CALL_RESULT] == 8


@pytest.mark.asyncio
async def test_async_tool_span_nested_under_agent(
    span_exporter, instrument_llama_index_with_content
) -> None:
    async def weather(city: str) -> str:
        """Get the weather for a city."""
        return f"Sunny in {city}"

    tool = FunctionTool.from_defaults(async_fn=weather)

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="It is sunny.")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="weather-call",
                    tool_name="weather",
                    tool_kwargs={"city": "Paris"},
                )
            ],
        )

    agent = FunctionAgent(
        name="weather-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[tool],
        streaming=False,
    )
    await agent.run(user_msg="What is the weather?")

    agent_span = _spans_named(span_exporter, "invoke_agent weather-agent")[0]
    tool_spans = _spans_named(span_exporter, "execute_tool weather")
    assert len(tool_spans) == 1
    tool_span = tool_spans[0]
    assert tool_span.context.trace_id == agent_span.context.trace_id
    assert tool_span.parent is not None
    tool_attrs = dict(tool_span.attributes or {})
    assert tool_attrs[GenAIAttributes.GEN_AI_TOOL_CALL_ID] == "weather-call"
    assert isinstance(tool_attrs[GenAIAttributes.GEN_AI_TOOL_CALL_ID], str)
    assert tool_attrs[GenAIAttributes.GEN_AI_TOOL_TYPE] == "function"


def test_tool_content_is_opt_in(span_exporter, instrument_llama_index) -> None:
    tool = FunctionTool.from_defaults(lambda value: value * 2, name="double")
    tool(value=3)

    span = _spans_named(span_exporter, "execute_tool double")[0]
    attrs = dict(span.attributes or {})
    assert GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs
    assert GenAIAttributes.GEN_AI_TOOL_CALL_RESULT not in attrs


def test_tool_error_re_raises(span_exporter, instrument_llama_index) -> None:
    def broken() -> None:
        raise RuntimeError("tool failed")

    tool = FunctionTool.from_defaults(broken)
    with pytest.raises(RuntimeError, match="tool failed"):
        tool()

    spans = _spans_named(span_exporter, "execute_tool broken")
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_agent_workflow_releases_member_invocation_on_failure(
    span_exporter, instrument_llama_index
) -> None:
    """A dropped agent step must not leave its ended invocation reusable."""

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            raise RuntimeError("llm failed")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="call-1",
                    tool_name="echo",
                    tool_kwargs={"value": "hello"},
                )
            ],
        )

    agent = FunctionAgent(
        name="failing-agent",
        description="Fails after a tool call.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[
            FunctionTool.from_defaults(
                lambda value: value, name="echo", description="Echoes."
            )
        ],
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[agent])

    registries: list[_LlamaIndexInvocation] = []
    register = _LlamaIndexInvocation.register_workflow_invocation

    def capture(self, run_id, agent_name, invocation):
        registries.append(self)
        return register(self, run_id, agent_name, invocation)

    with patch.object(
        _LlamaIndexInvocation, "register_workflow_invocation", capture
    ):
        with pytest.raises(RuntimeError, match="llm failed"):
            await workflow.run(user_msg="Use echo")

    assert registries, "no member invocation was ever registered"
    for parent in registries:
        assert parent._workflow_invocations_by_key == {}
        assert parent._workflow_invocations_by_run_id == {}

    agent_span = _spans_named(span_exporter, "invoke_agent failing-agent")[0]
    assert agent_span.status.status_code == StatusCode.ERROR


@pytest.mark.asyncio
async def test_agent_workflow_handoff_turn_contains_its_sibling_tools(
    span_exporter, instrument_llama_index
) -> None:
    """A turn may request a handoff alongside other tools; all nest in the agent."""

    def handoff_and_echo(to_agent: str):
        def _generate(messages, **kwargs):
            return ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_call_id=f"handoff-{to_agent}",
                        tool_name="handoff",
                        tool_kwargs={"to_agent": to_agent, "reason": "next"},
                    ),
                    ToolCallBlock(
                        tool_call_id="echo-1",
                        tool_name="echo",
                        tool_kwargs={"value": "hi"},
                    ),
                ],
            )

        return _generate

    def only_handoff(to_agent: str):
        def _generate(messages, **kwargs):
            return ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_call_id=f"handoff-{to_agent}",
                        tool_name="handoff",
                        tool_kwargs={"to_agent": to_agent, "reason": "next"},
                    )
                ],
            )

        return _generate

    first = FunctionAgent(
        name="first",
        description="Hands off and echoes.",
        can_handoff_to=["second"],
        llm=MockFunctionCallingLLM(
            is_chat_model=True, response_generator=handoff_and_echo("second")
        ),
        tools=[
            FunctionTool.from_defaults(
                lambda value: value, name="echo", description="Echoes."
            )
        ],
        streaming=False,
    )
    second = FunctionAgent(
        name="second",
        description="Hands off again.",
        can_handoff_to=["third"],
        llm=MockFunctionCallingLLM(
            is_chat_model=True, response_generator=only_handoff("third")
        ),
        streaming=False,
    )
    third = FunctionAgent(
        name="third",
        description="Answers.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda messages, **kwargs: ChatMessage(
                role="assistant", content="done"
            ),
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[first, second, third], root_agent="first")

    await workflow.run(user_msg="Start")

    first_span = _spans_named(span_exporter, "invoke_agent first")[0]
    second_span = _spans_named(span_exporter, "invoke_agent second")[0]
    third_span = _spans_named(span_exporter, "invoke_agent third")[0]
    echo_span = _spans_named(span_exporter, "execute_tool echo")[0]

    # The sibling tool belongs to the agent that requested it, not the workflow.
    assert echo_span.parent is not None
    assert echo_span.parent.span_id == first_span.context.span_id
    assert echo_span.start_time >= first_span.start_time
    assert echo_span.end_time <= first_span.end_time

    # Each member closes before the next one starts.
    assert first_span.end_time <= second_span.start_time
    assert second_span.end_time <= third_span.start_time


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_exception",
    [None, RuntimeError("boom")],
    ids=["non_exception_error", "preserved_exception"],
)
async def test_agent_workflow_handoff_sibling_tool_result_error(
    tool_exception: BaseException | None,
    span_exporter,
    log_exporter,
    instrument_llama_index,
) -> None:
    """Only real exceptions on a sibling ToolOutput(is_error=True) fail a handing-off agent."""

    def handoff_and_fetch(messages, **kwargs):
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="handoff-second",
                    tool_name="handoff",
                    tool_kwargs={"to_agent": "second", "reason": "next"},
                ),
                ToolCallBlock(
                    tool_call_id="fetch-1",
                    tool_name="fetch",
                    tool_kwargs={"city": "Paris"},
                ),
            ],
        )

    async def amake_error_output(raw: Any) -> ToolOutput:
        return ToolOutput(
            content="service unavailable",
            tool_name="fetch",
            raw_input={"city": "Paris"},
            raw_output=raw,
            is_error=True,
            exception=tool_exception,
        )

    fetch_tool = FunctionTool.from_defaults(
        lambda city: {"error": f"unavailable:{city}"},
        name="fetch",
        description="Fetches data.",
        async_callback=amake_error_output,
    )
    first = FunctionAgent(
        name="first",
        description="Hands off alongside a failing tool.",
        can_handoff_to=["second"],
        llm=MockFunctionCallingLLM(
            is_chat_model=True, response_generator=handoff_and_fetch
        ),
        tools=[fetch_tool],
        streaming=False,
    )
    second = FunctionAgent(
        name="second",
        description="Answers.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda messages, **kwargs: ChatMessage(
                role="assistant", content="done"
            ),
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[first, second], root_agent="first")

    result = await workflow.run(user_msg="Start")
    assert result.response.content == "done"

    workflow_span = _spans_named(span_exporter, "invoke_workflow")[0]
    first_span = _spans_named(span_exporter, "invoke_agent first")[0]
    second_span = _spans_named(span_exporter, "invoke_agent second")[0]
    fetch_span = _spans_named(span_exporter, "execute_tool fetch")[0]

    assert fetch_span.parent is not None
    assert fetch_span.parent.span_id == first_span.context.span_id
    assert fetch_span.status.status_code == StatusCode.ERROR
    tool_exception_logs = [
        log
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.execute_tool.exception"
    ]
    if tool_exception is None:
        assert fetch_span.status.description is None
        assert (
            fetch_span.attributes[ErrorAttributes.ERROR_TYPE]
            == ErrorAttributes.ErrorTypeValues.OTHER.value
        )
        assert first_span.status.status_code == StatusCode.UNSET
        assert ErrorAttributes.ERROR_TYPE not in (first_span.attributes or {})
        assert tool_exception_logs == []
    else:
        assert (
            fetch_span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
        )
        assert first_span.status.status_code == StatusCode.ERROR
        assert (
            first_span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
        )
        assert len(tool_exception_logs) == 1
    assert second_span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in (second_span.attributes or {})
    assert workflow_span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in (workflow_span.attributes or {})


@pytest.mark.asyncio
async def test_agent_workflow_does_not_log_context_detach_failures(
    span_exporter, instrument_llama_index
) -> None:
    """Member-agent spans outlive the task that opened them.

    Finishing one from a later step's task must not try to detach a context
    attached in another task, which ``opentelemetry.context.detach`` logs with a
    traceback.
    """

    class _DetachFailures(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            if "Failed to detach context" in record.getMessage():
                self.records.append(record)

    def handoff_then_answer(to_agent: str):
        def _generate(messages, **kwargs):
            if any(message.role.value == "tool" for message in messages):
                return ChatMessage(role="assistant", content="done")
            return ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_call_id="handoff-1",
                        tool_name="handoff",
                        tool_kwargs={"to_agent": to_agent, "reason": "next"},
                    )
                ],
            )

        return _generate

    router = FunctionAgent(
        name="router",
        description="Routes.",
        can_handoff_to=["worker"],
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=handoff_then_answer("worker"),
        ),
        streaming=False,
    )
    worker = FunctionAgent(
        name="worker",
        description="Answers using a tool.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=_tool_then_answer("echo", "hello"),
        ),
        tools=[
            FunctionTool.from_defaults(
                lambda value: value, name="echo", description="Echoes."
            )
        ],
        streaming=False,
    )
    workflow = AgentWorkflow(agents=[router, worker], root_agent="router")

    failures = _DetachFailures()
    context_logger = logging.getLogger("opentelemetry.context")
    context_logger.addHandler(failures)
    try:
        await workflow.run(user_msg="Start")
    finally:
        context_logger.removeHandler(failures)

    assert [record.getMessage() for record in failures.records] == []
    # The spans the cross-task finishes produce are still correct.
    assert len(_spans_named(span_exporter, "invoke_agent router")) == 1
    assert len(_spans_named(span_exporter, "invoke_agent worker")) == 1


def _tool_then_answer(tool_name: str, value: str):
    def _generate(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="done")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="tool-1",
                    tool_name=tool_name,
                    tool_kwargs={"value": value},
                )
            ],
        )

    return _generate


def test_open_span_lookup_holds_the_handler_lock() -> None:
    """``open_spans`` is mutated under the lock from LlamaIndex worker threads.

    Iterating it unguarded raises ``RuntimeError: dictionary changed size during
    iteration``, which the dispatcher swallows -- losing the tool span silently.
    """
    handler = LlamaIndexSpanHandler(
        handler=TelemetryHandler(tracer_provider=TracerProvider())
    )

    class _RecordingSpans(dict[str, _LlamaIndexInvocation]):
        locked_during_iteration: bool | None = None

        def values(self) -> ValuesView[_LlamaIndexInvocation]:
            self.locked_during_iteration = handler.lock.locked()
            return super().values()

    handler.open_spans = _RecordingSpans()

    assert handler._is_open_tool(cast(Any, object())) is False
    assert handler.open_spans.locked_during_iteration is True
    assert handler.lock.locked() is False


def _agent_call_counts(
    metric_reader,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    data = metric_reader.get_metrics_data()
    inferences: dict[str, list[float]] = {}
    tools: dict[str, list[float]] = {}
    targets = {
        "gen_ai.invoke_agent.inference_calls": inferences,
        "gen_ai.invoke_agent.tool_calls": tools,
    }
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                bucket = targets.get(metric.name)
                if bucket is None:
                    continue
                for point in metric.data.data_points:
                    assert (
                        point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
                        == "invoke_agent"
                    )
                    agent_name = str(
                        point.attributes[GenAIAttributes.GEN_AI_AGENT_NAME]
                    )
                    bucket.setdefault(agent_name, []).append(point.sum)
    return inferences, tools


def _mock_llm(response_generator) -> MockFunctionCallingLLM:
    return MockFunctionCallingLLM(
        is_chat_model=True,
        response_generator=response_generator,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_agent_records_inference_and_tool_call_counts(
    instrument_llama_index,
    metric_reader,
    streaming: bool,
) -> None:
    async def weather(value: str) -> str:
        return f"Sunny in {value}"

    agent = FunctionAgent(
        name="weather-agent",
        llm=_mock_llm(_tool_then_answer("weather", "Paris")),
        tools=[weather],
        streaming=streaming,
    )
    direct = ReActAgent(
        name="direct-agent",
        llm=_mock_llm(
            lambda _m, **_k: ChatMessage(
                role="assistant", content="Thought: ok.\nAnswer: 4"
            )
        ),
        streaming=False,
    )
    await agent.run(user_msg="Weather?")
    await direct.run(user_msg="2 + 2")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"weather-agent": [2], "direct-agent": [1]}
    assert tools == {"weather-agent": [1], "direct-agent": [0]}
    assert instrument_llama_index._span_handler.open_spans == {}


@pytest.mark.asyncio
async def test_deferred_async_stream_delegation_counts_inference_once(
    instrument_llama_index,
    metric_reader,
) -> None:
    class _StreamingCustomLLM(CustomLLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="custom-stream")

        def complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            return CompletionResponse(text="Thought: ok.\nAnswer: 4")

        def stream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponseGen:
            yield CompletionResponse(
                text="Thought: ok.\nAnswer: 4", delta="Thought: ok.\nAnswer: 4"
            )

    class _ForwardingCustomLLM(_StreamingCustomLLM):
        @llm_chat_callback()
        async def astream_chat(
            self, messages, **kwargs: Any
        ) -> ChatResponseAsyncGen:
            return await super().astream_chat(messages, **kwargs)

    class _DelegatingBaseLLM(LLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="delegating-llm", is_chat_model=True)

        @llm_chat_callback()
        def chat(self, messages, **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: 4"
                )
            )

        @llm_chat_callback()
        def stream_chat(self, messages, **kwargs: Any) -> ChatResponseGen:
            yield ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: 4"
                ),
                delta="Thought: ok.\nAnswer: 4",
            )

        @llm_chat_callback()
        async def achat(self, messages, **kwargs: Any) -> ChatResponse:
            return self.chat(messages, **kwargs)

        @llm_chat_callback()
        async def astream_chat(
            self, messages, **kwargs: Any
        ) -> ChatResponseAsyncGen:
            async def _gen() -> ChatResponseAsyncGen:
                for chunk in self.stream_chat(messages, **kwargs):
                    yield chunk

            return _gen()

        def complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        def stream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponseGen:
            raise NotImplementedError

        async def acomplete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        async def astream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ):
            raise NotImplementedError

    for name, llm in (
        ("custom-stream-agent", _StreamingCustomLLM()),
        ("forwarding-custom-agent", _ForwardingCustomLLM()),
        ("delegating-llm-agent", _DelegatingBaseLLM()),
    ):
        await ReActAgent(name=name, llm=llm, streaming=True).run(
            user_msg="2 + 2"
        )

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "custom-stream-agent": [1],
        "forwarding-custom-agent": [1],
        "delegating-llm-agent": [1],
    }
    assert tools == {
        "custom-stream-agent": [0],
        "forwarding-custom-agent": [0],
        "delegating-llm-agent": [0],
    }


@pytest.mark.asyncio
async def test_agent_counts_failed_inference_and_tool_calls(
    instrument_llama_index,
    metric_reader,
) -> None:
    async def failing_tool(value: str) -> str:
        raise RuntimeError(f"boom: {value}")

    async def amake_error_output(_raw: Any) -> ToolOutput:
        return ToolOutput(
            content="Service unavailable",
            tool_name="err_tool",
            raw_input={"value": "x"},
            raw_output=None,
            is_error=True,
        )

    def raise_llm(_messages, **_kwargs):
        raise RuntimeError("llm failure")

    with pytest.raises(RuntimeError, match="llm failure"):
        await FunctionAgent(
            name="failing-llm",
            llm=_mock_llm(raise_llm),
            streaming=False,
        ).run(user_msg="Hi")

    await FunctionAgent(
        name="failing-tool",
        llm=_mock_llm(_tool_then_answer("failing_tool", "x")),
        tools=[failing_tool],
        streaming=False,
    ).run(user_msg="Run")

    err_tool = FunctionTool.from_defaults(
        lambda value: value,
        name="err_tool",
        description="Returns an error ToolOutput.",
        async_callback=amake_error_output,
    )
    await FunctionAgent(
        name="tool-result-error",
        llm=_mock_llm(_tool_then_answer("err_tool", "x")),
        tools=[err_tool],
        streaming=False,
    ).run(user_msg="Run")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "failing-llm": [1],
        "failing-tool": [2],
        "tool-result-error": [2],
    }
    assert tools == {
        "failing-llm": [0],
        "failing-tool": [1],
        "tool-result-error": [1],
    }


@pytest.mark.asyncio
async def test_workflow_handoff_and_nested_agent_scope_call_counts(
    instrument_llama_index,
    metric_reader,
) -> None:
    router = FunctionAgent(
        name="router-agent",
        description="Routes requests.",
        llm=_mock_llm(
            lambda _m, **_k: ChatMessage(
                role="assistant",
                blocks=[
                    ToolCallBlock(
                        tool_call_id="handoff-1",
                        tool_name="handoff",
                        tool_kwargs={
                            "to_agent": "worker-agent",
                            "reason": "delegate",
                        },
                    )
                ],
            )
        ),
        streaming=False,
    )
    worker = ReActAgent(
        name="worker-agent",
        description="Answers requests.",
        llm=_mock_llm(
            lambda _m, **_k: ChatMessage(
                role="assistant", content="Thought: done.\nAnswer: ok"
            )
        ),
        streaming=False,
    )
    await AgentWorkflow(
        agents=[router, worker], root_agent="router-agent"
    ).run(user_msg="Handle this")

    sub_agent = ReActAgent(
        name="sub-agent",
        llm=_mock_llm(
            lambda _m, **_k: ChatMessage(
                role="assistant", content="Thought: sub.\nAnswer: sub-done"
            )
        ),
        streaming=False,
    )
    tool_llm = _mock_llm(
        lambda _m, **_k: ChatMessage(role="assistant", content="helper-output")
    )

    async def delegate_tool(value: str) -> str:
        await tool_llm.achat([ChatMessage(role="user", content=value)])
        return str(await sub_agent.run(user_msg=value))

    outer = FunctionAgent(
        name="outer-agent",
        llm=_mock_llm(_tool_then_answer("delegate_tool", "hello")),
        tools=[delegate_tool],
        streaming=False,
    )
    await outer.run(user_msg="Delegate")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "router-agent": [1],
        "worker-agent": [1],
        "outer-agent": [2],
        "sub-agent": [1],
    }
    assert tools == {
        "router-agent": [1],
        "worker-agent": [0],
        "outer-agent": [1],
        "sub-agent": [0],
    }


@pytest.mark.asyncio
async def test_early_stopping_generate_counts_final_inference_call(
    instrument_llama_index,
    metric_reader,
) -> None:
    async def noop(value: str) -> str:
        return value

    def loop_resp(_m: object, **_k: object) -> ChatMessage:
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="call-1",
                    tool_name="noop",
                    tool_kwargs={"value": "x"},
                )
            ],
        )

    standalone = FunctionAgent(
        name="early-stop-agent",
        llm=_mock_llm(loop_resp),
        tools=[noop],
        streaming=False,
    )
    await standalone.run(
        user_msg="Loop", max_iterations=1, early_stopping_method="generate"
    )

    member = FunctionAgent(
        name="wf-early-stop",
        description="Loops on a tool.",
        llm=_mock_llm(loop_resp),
        tools=[noop],
        streaming=False,
    )
    await AgentWorkflow(agents=[member], root_agent="wf-early-stop").run(
        user_msg="Loop", max_iterations=1, early_stopping_method="generate"
    )

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"early-stop-agent": [2], "wf-early-stop": [2]}
    assert tools == {"early-stop-agent": [0], "wf-early-stop": [0]}


@pytest.mark.asyncio
async def test_retriever_internal_llm_calls_excluded_outside_tools(
    instrument_llama_index,
    metric_reader,
) -> None:
    inner_llm = _mock_llm(
        lambda _m, **_k: ChatMessage(role="assistant", content="reranked")
    )

    class _LLMRetriever(BaseRetriever):
        def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
            inner_llm.chat(
                [ChatMessage(role="user", content=query_bundle.query_str)]
            )
            return [NodeWithScore(node=TextNode(text="doc"), score=1.0)]

        async def _aretrieve(
            self, query_bundle: QueryBundle
        ) -> list[NodeWithScore]:
            await inner_llm.achat(
                [ChatMessage(role="user", content=query_bundle.query_str)]
            )
            return [NodeWithScore(node=TextNode(text="doc"), score=1.0)]

    retriever = _LLMRetriever()

    class _RetrievingAgent(FunctionAgent):
        async def take_step(self, ctx, llm_input, tools, memory):
            retriever.retrieve("sync query")
            await retriever.aretrieve("async query")
            return await super().take_step(ctx, llm_input, tools, memory)

    agent = _RetrievingAgent(
        name="retrieving-agent",
        llm=_mock_llm(
            lambda _m, **_k: ChatMessage(role="assistant", content="answered")
        ),
        streaming=False,
    )
    await agent.run(user_msg="Find docs")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"retrieving-agent": [1]}
    assert tools == {"retrieving-agent": [0]}


@pytest.mark.asyncio
async def test_overlapping_sibling_llm_call_counted_while_stream_awaits(
    instrument_llama_index,
    metric_reader,
) -> None:
    stream_awaiting = asyncio.Event()
    release_stream = asyncio.Event()

    class _AwaitingStreamLLM(LLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(
                model_name="awaiting-stream", is_chat_model=True
            )

        @llm_chat_callback()
        def chat(self, messages, **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                message=ChatMessage(role="assistant", content="sibling")
            )

        @llm_chat_callback()
        def stream_chat(self, messages, **kwargs: Any) -> ChatResponseGen:
            yield ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: streamed"
                ),
                delta="Thought: ok.\nAnswer: streamed",
            )

        @llm_chat_callback()
        async def achat(self, messages, **kwargs: Any) -> ChatResponse:
            return self.chat(messages, **kwargs)

        @llm_chat_callback()
        async def astream_chat(
            self, messages, **kwargs: Any
        ) -> ChatResponseAsyncGen:
            async def _gen() -> ChatResponseAsyncGen:
                stream_awaiting.set()
                await release_stream.wait()
                for chunk in self.stream_chat(messages, **kwargs):
                    yield chunk

            return _gen()

        def complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        def stream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponseGen:
            raise NotImplementedError

        async def acomplete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        async def astream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ):
            raise NotImplementedError

    llm = _AwaitingStreamLLM()

    class _ConcurrentStepAgent(ReActAgent):
        async def take_step(self, ctx, llm_input, tools, memory):
            async def _sibling() -> None:
                await stream_awaiting.wait()
                await llm.achat([ChatMessage(role="user", content="side")])
                release_stream.set()

            step_result, _ = await asyncio.gather(
                super().take_step(ctx, llm_input, tools, memory),
                _sibling(),
            )
            return step_result

    await _ConcurrentStepAgent(
        name="overlapping-agent",
        llm=llm,
        streaming=True,
    ).run(user_msg="Hello")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"overlapping-agent": [2]}
    assert tools == {"overlapping-agent": [0]}


@pytest.mark.asyncio
async def test_deferred_stream_task_delegation_counts_inference_once(
    instrument_llama_index,
    metric_reader,
) -> None:
    class _TaskDelegatingStreamLLM(LLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="task-stream", is_chat_model=True)

        @llm_chat_callback()
        def chat(self, messages, **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: delegated"
                ),
                delta="Thought: ok.\nAnswer: delegated",
            )

        @llm_chat_callback()
        def stream_chat(self, messages, **kwargs: Any) -> ChatResponseGen:
            raise NotImplementedError

        @llm_chat_callback()
        async def achat(self, messages, **kwargs: Any) -> ChatResponse:
            await asyncio.sleep(0)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: delegated"
                ),
                delta="Thought: ok.\nAnswer: delegated",
            )

        @llm_chat_callback()
        async def astream_chat(
            self, messages, **kwargs: Any
        ) -> ChatResponseAsyncGen:
            async def _gen() -> ChatResponseAsyncGen:
                response = await asyncio.create_task(
                    self.achat(messages, **kwargs)
                )
                yield response

            return _gen()

        def complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        def stream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponseGen:
            raise NotImplementedError

        async def acomplete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        async def astream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ):
            raise NotImplementedError

    await ReActAgent(
        name="task-delegating-agent",
        llm=_TaskDelegatingStreamLLM(),
        streaming=True,
    ).run(user_msg="Hello")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"task-delegating-agent": [1]}
    assert tools == {"task-delegating-agent": [0]}


@pytest.mark.asyncio
async def test_streaming_failures_and_cancellation_count_inference_once(
    instrument_llama_index,
    metric_reader,
) -> None:
    mode = "ok"
    cancel_gate = asyncio.Event()
    stream_started = asyncio.Event()

    class _FlakyStreamLLM(LLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="flaky-stream", is_chat_model=True)

        @llm_chat_callback()
        def chat(self, messages, **kwargs: Any) -> ChatResponse:
            raise NotImplementedError

        @llm_chat_callback()
        def stream_chat(self, messages, **kwargs: Any) -> ChatResponseGen:
            yield ChatResponse(
                message=ChatMessage(
                    role="assistant", content="Thought: ok.\nAnswer: ok"
                ),
                delta="Thought: ok.\nAnswer: ok",
            )

        @llm_chat_callback()
        async def achat(self, messages, **kwargs: Any) -> ChatResponse:
            raise NotImplementedError

        @llm_chat_callback()
        async def astream_chat(
            self, messages, **kwargs: Any
        ) -> ChatResponseAsyncGen:
            if mode == "provider_error":
                raise RuntimeError("provider stream failure")

            async def _gen() -> ChatResponseAsyncGen:
                if mode == "mid_stream_error":
                    yield ChatResponse(
                        message=ChatMessage(role="assistant", content="part"),
                        delta="part",
                    )
                    raise RuntimeError("mid-stream failure")
                if mode == "cancel":
                    yield ChatResponse(
                        message=ChatMessage(role="assistant", content="part"),
                        delta="part",
                    )
                    stream_started.set()
                    await cancel_gate.wait()
                for chunk in self.stream_chat(messages, **kwargs):
                    yield chunk

            return _gen()

        def complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        def stream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponseGen:
            raise NotImplementedError

        async def acomplete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ) -> CompletionResponse:
            raise NotImplementedError

        async def astream_complete(
            self, prompt: str, formatted: bool = False, **kwargs: Any
        ):
            raise NotImplementedError

    llm = _FlakyStreamLLM()

    mode = "provider_error"
    with pytest.raises(RuntimeError, match="provider stream failure"):
        await ReActAgent(
            name="stream-provider-err", llm=llm, streaming=True
        ).run(user_msg="hi")

    mode = "mid_stream_error"
    wf_member = ReActAgent(
        name="wf-mid-stream-err",
        description="Fails mid-stream.",
        llm=llm,
        streaming=True,
    )
    with pytest.raises(RuntimeError, match="mid-stream failure"):
        await AgentWorkflow(
            agents=[wf_member], root_agent="wf-mid-stream-err"
        ).run(user_msg="hi")

    mode = "cancel"
    cancelled_agent = ReActAgent(
        name="stream-cancelled", llm=llm, streaming=True
    )

    async def _run_cancelled() -> Any:
        return await cancelled_agent.run(user_msg="hi")

    task = asyncio.create_task(_run_cancelled())
    await stream_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Later calls still count after provider error, mid-stream failure, and cancel.
    mode = "ok"
    await ReActAgent(
        name="stream-after-failures", llm=llm, streaming=True
    ).run(user_msg="hi")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "stream-provider-err": [1],
        "wf-mid-stream-err": [1],
        "stream-cancelled": [1],
        "stream-after-failures": [1],
    }
    assert tools == {
        "stream-provider-err": [0],
        "wf-mid-stream-err": [0],
        "stream-cancelled": [0],
        "stream-after-failures": [0],
    }


@pytest.mark.asyncio
async def test_agent_step_direct_function_tool_counted(
    span_exporter, metric_reader, instrument_llama_index
) -> None:
    """Direct FunctionTool calls from an agent step match execute_tool spans."""
    nested_tool = FunctionTool.from_defaults(
        lambda x: f"inner:{x}", name="inner_tool"
    )
    direct_tool = FunctionTool.from_defaults(
        lambda x: f"outer:{nested_tool(x).raw_output}", name="direct_tool"
    )

    class _DirectToolAgent(FunctionAgent):
        async def take_step(self, ctx, llm_input, tools, memory):
            await direct_tool.acall(x="ok")
            return await super().take_step(ctx, llm_input, tools, memory)

    agent = _DirectToolAgent(
        name="direct-tool-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda *_args, **_kwargs: ChatMessage(
                role="assistant", content="Done."
            ),
        ),
        streaming=False,
    )
    await agent.run(user_msg="Run direct tool")

    workflow_agent = _DirectToolAgent(
        name="workflow-direct-tool-agent",
        description="Calls a tool directly in take_step.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda *_args, **_kwargs: ChatMessage(
                role="assistant", content="Done."
            ),
        ),
        streaming=False,
    )
    await AgentWorkflow(
        agents=[workflow_agent], root_agent="workflow-direct-tool-agent"
    ).run(user_msg="Run direct tool in workflow")

    assert len(_spans_named(span_exporter, "execute_tool direct_tool")) == 2
    assert len(_spans_named(span_exporter, "execute_tool inner_tool")) == 2

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "direct-tool-agent": [1],
        "workflow-direct-tool-agent": [1],
    }
    # Each agent counts its direct_tool execute_tool span once; nested inner_tool
    # runs inside direct_tool's execute_tool boundary and is not double-counted.
    assert tools == {
        "direct-tool-agent": [1],
        "workflow-direct-tool-agent": [1],
    }
