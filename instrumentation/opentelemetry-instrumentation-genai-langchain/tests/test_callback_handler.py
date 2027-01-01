# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline public-API callback integration tests and message-helper unit tests."""

from __future__ import annotations

import base64
import json
import math
import uuid
from collections.abc import Iterator
from io import StringIO
from typing import Any
from unittest import mock

import httpx
import langchain.agents
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeListChatModelError,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    ChatMessage,
    ChatMessageChunk,
    FunctionMessage,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    RemoveMessage,
    SystemMessage,
    SystemMessageChunk,
    ToolMessage,
    ToolMessageChunk,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    LLMResult,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
)
from langchain_openai import ChatOpenAI
from tests._api import (
    FakeChatModel,
    FakeRetriever,
    finished_chat,
    finished_span,
    invoke,
)

from opentelemetry import trace
from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.instrumentation.genai.langchain.agent_context import (
    _PendingAgent,
)
from opentelemetry.instrumentation.genai.langchain.callback_handler import (
    OpenTelemetryLangChainCallbackHandler,
    _document_to_retrieval_document,
    _extract_document_score,
    _extract_prompt_context,
)
from opentelemetry.instrumentation.genai.langchain.utils import (
    _ai_message_parts,
    _legacy_function_call_request,
    _media_part,
    _normalize_role,
    extract_token_details,
    make_input_message,
    make_last_output_message,
    serialize,
    to_input_messages,
    to_output_messages,
)
from opentelemetry.instrumentation.genai.langchain.version import __version__
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    HistogramDataPoint,
    InMemoryMetricReader,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
    LocalAgentInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    ContentCapturingMode,
    FilePart,
    InputMessage,
    RetrievalDocument,
    TextPart,
    ToolCallRequestPart,
    UriPart,
)


def _make_agent_inv_mock() -> mock.MagicMock:
    agent_inv = mock.MagicMock(spec=LocalAgentInvocation)
    agent_inv.agent_id = None
    agent_inv.inference_calls = None
    agent_inv.tool_calls = None
    return agent_inv


def _make_handler():
    telemetry = mock.MagicMock()
    workflow_inv = mock.MagicMock(spec=WorkflowInvocation)
    telemetry.workflow.return_value = workflow_inv
    agent_inv = _make_agent_inv_mock()
    telemetry.invoke_local_agent.return_value = agent_inv
    handler = OpenTelemetryLangChainCallbackHandler(telemetry)
    return handler, telemetry, workflow_inv, agent_inv


def _run_id():
    return uuid.uuid4()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("native_agent", [False, True])
def test_chat_model_start_counts_only_traced_calls(
    enabled: bool, native_agent: bool
) -> None:
    handler, telemetry, _, agent = _make_handler()
    parent_run_id = _run_id()
    with mock.patch(
        "opentelemetry.instrumentation.genai.langchain.callback_handler.claim_agent",
        return_value=_PendingAgent("math_agent") if native_agent else None,
    ):
        handler.on_chain_start(
            {"name": "math_agent"}, {}, run_id=parent_run_id
        )
    initial_count = 0 if native_agent else None
    assert agent.inference_calls == initial_count
    assert agent.tool_calls == initial_count
    handler._enabled = enabled

    for _ in range(2):
        handler.on_chat_model_start(
            {}, [], run_id=_run_id(), parent_run_id=parent_run_id
        )

    traced_calls = 2 if enabled else 0
    assert agent.inference_calls == (
        initial_count + traced_calls if native_agent else None
    )
    assert agent.tool_calls == initial_count
    assert telemetry.inference.call_count == traced_calls


class TestExtractPromptContext:
    @pytest.mark.parametrize(
        "template_type", ["PromptTemplate", "ChatPromptTemplate"]
    )
    def test_extracts_name_and_declared_variables(
        self, template_type: str
    ) -> None:
        history = [HumanMessage(content="Earlier question")]
        context = _extract_prompt_context(
            {
                "id": ["langchain", "prompts", template_type],
                "name": "weather",
                "kwargs": {
                    "input_variables": ["question"],
                    "optional_variables": ["history"],
                    "partial_variables": {"language": "French"},
                },
            },
            {
                "question": "Will it rain?",
                "history": history,
                "unused": "ignored",
            },
            None,
        )

        assert context is not None
        assert context.name == "weather"
        assert context.variables == {
            "question": "Will it rain?",
            "history": history,
            "language": "French",
        }

    def test_name_precedence_and_generic_name_exclusion(self):
        serialized = {
            "id": ["langchain", "prompts", "PromptTemplate"],
            "name": "PromptTemplate",
            "kwargs": {"name": "serialized-name"},
        }

        context = _extract_prompt_context(
            serialized, {}, {"prompt_name": "metadata-name"}
        )
        assert context is not None
        assert context.name == "metadata-name"

        unnamed = _extract_prompt_context(
            {**serialized, "kwargs": {}}, {}, None
        )
        assert unnamed is not None
        assert unnamed.name is None

    @pytest.mark.parametrize("source", ["metadata", "kwargs"])
    def test_explicit_template_class_name_is_preserved(self, source: str):
        serialized = {
            "id": ["langchain", "prompts", "PromptTemplate"],
            "name": "PromptTemplate",
            "kwargs": {},
        }
        metadata = None
        if source == "metadata":
            metadata = {"prompt_name": "PromptTemplate"}
        else:
            serialized["kwargs"] = {"name": "PromptTemplate"}

        context = _extract_prompt_context(serialized, {}, metadata)

        assert context is not None
        assert context.name == "PromptTemplate"

    def test_runtime_values_override_partials_and_scalar_is_mapped(self):
        serialized = {
            "id": ["langchain", "prompts", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["question"],
                "optional_variables": ["history"],
                "partial_variables": {"language": "French"},
            },
        }

        context = _extract_prompt_context(serialized, "runtime", None)

        assert context is not None
        assert context.variables == {
            "question": "runtime",
            "language": "French",
        }

    def test_preserves_none_as_json_null(self):
        context = _extract_prompt_context(
            {
                "id": ["langchain", "prompts", "PromptTemplate"],
                "kwargs": {"input_variables": ["value"]},
            },
            {"value": None},
            None,
        )

        assert context is not None
        assert context.variables == {"value": None}

    def test_passes_declared_values_without_serializing(self):
        callable_value = lambda: "value"
        unsupported_value = object()
        serialized = {
            "id": ["langchain", "prompts", "PromptTemplate"],
            "kwargs": {
                "partial_variables": {
                    "callable": callable_value,
                    "unresolved": {
                        "lc": 1,
                        "type": "not_implemented",
                    },
                },
                "input_variables": ["unsupported"],
            },
        }

        context = _extract_prompt_context(
            serialized, {"unsupported": unsupported_value}, None
        )

        assert context is not None
        assert context.variables == {
            "callable": callable_value,
            "unsupported": unsupported_value,
        }

    def test_ignores_non_prompt_runs(self):
        assert (
            _extract_prompt_context(
                {
                    "id": ["langchain", "schema", "RunnableSequence"],
                    "name": "PromptTemplate",
                },
                {"question": "ignored"},
                {"prompt_name": "ignored"},
            )
            is None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("run_name", "metadata", "expected_name"),
    [
        ("MyLangGraph", {}, "invoke_workflow MyLangGraph"),
        ("LangGraph", {}, "invoke_workflow"),
        (
            "LangGraph",
            {"workflow_name": "custom_workflow"},
            "invoke_workflow custom_workflow",
        ),
        (
            "MyLangGraph",
            {"workflow_name": "custom_workflow"},
            "invoke_workflow custom_workflow",
        ),
        ("math_agent", {}, "invoke_agent math_agent"),
        (
            "calculate",
            {
                "agent_name": "math_agent",
                "agent_description": "does math",
                "agent_id": "ignored",
            },
            "invoke_agent math_agent",
        ),
        ("AgentExecutor", {}, "invoke_agent AgentExecutor"),
    ],
)
async def test_chain_classification_and_completion(
    asynchronous: bool,
    run_name: str,
    metadata: dict[str, object],
    expected_name: str,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    chain = RunnableLambda(
        lambda state: {"messages": [AIMessage(content="Solved")]}
    ).with_config(run_name=run_name, metadata=metadata)
    result = await invoke(
        chain, {"messages": [HumanMessage(content="Solve this")]}, asynchronous
    )
    assert result["messages"][0].content == "Solved"
    span = finished_span(span_exporter, expected_name)
    assert len(span_exporter.get_finished_spans()) == 1
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs is not None
    operation_name, _, agent_name = expected_name.partition(" ")
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == operation_name
    if agent_name:
        assert attrs[GenAI.GEN_AI_AGENT_NAME] == agent_name
    else:
        assert GenAI.GEN_AI_AGENT_NAME not in attrs
    if "agent_description" in metadata:
        assert attrs[GenAI.GEN_AI_AGENT_DESCRIPTION] == "does math"
        assert GenAI.GEN_AI_AGENT_ID not in attrs
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        inputs = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        outputs = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert list(inputs[0]["parts"]) == [
            {"type": "text", "content": "Solve this"}
        ]
        assert list(outputs[0]["parts"]) == [
            {"type": "text", "content": "Solved"}
        ]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs

    data = metric_reader.get_metrics_data()
    assert data is not None
    metric_names = {
        metric.name
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert "gen_ai.invoke_agent.inference_calls" not in metric_names
    assert "gen_ai.invoke_agent.tool_calls" not in metric_names


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("agent", [False, True], ids=["workflow", "agent"])
@pytest.mark.parametrize("inputs", [{}, {"user_query": "plan a trip"}])
@pytest.mark.parametrize(
    "outputs",
    [
        {},
        {"messages": [HumanMessage(content="hi")]},
        {
            "messages": [
                AIMessage(content="intermediate"),
                AIMessage(content="final answer"),
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "final answer"},
            ]
        },
    ],
    ids=["empty", "no-assistant", "last-assistant", "dict-assistant"],
)
async def test_chain_input_and_output_capture(
    asynchronous: bool,
    agent: bool,
    inputs: dict[str, object],
    outputs: dict[str, object],
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    chain = RunnableLambda(lambda state: outputs).with_config(
        run_name="math_agent" if agent else "MyLangGraph"
    )
    assert await invoke(chain, inputs, asynchronous) == outputs
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs is not None
    if content_capture == ContentCapturingMode.SPAN_ONLY and inputs:
        captured = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        assert json.loads(captured[0]["parts"][0]["content"]) == inputs
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
    last = (outputs.get("messages") or [None])[-1]
    if content_capture == ContentCapturingMode.SPAN_ONLY and (
        isinstance(last, AIMessage)
        or (isinstance(last, dict) and last.get("role") == "assistant")
    ):
        captured = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert len(captured) == 1
        assert list(captured[0]["parts"]) == [
            {"type": "text", "content": "final answer"}
        ]
    else:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("run_name", ["custom_workflow", "math_agent"])
async def test_chain_preserves_message_iterators(
    asynchronous: bool,
    run_name: str,
    content_capture: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    # Custom runnables can consume an iterator. LangGraph expects a list.
    inputs = [HumanMessage(content="hello")]
    outputs = [AIMessage(content="reply")]
    replies = iter(outputs)
    chain = RunnableLambda(
        lambda state: {"seen": list(state["messages"]), "messages": replies}
    ).with_config(run_name=run_name)

    messages = iter(inputs)
    state = {"messages": messages}
    result = await invoke(chain, state, asynchronous)

    assert result["seen"] == inputs
    assert result["messages"] is replies
    assert list(replies) == outputs
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert list(message["parts"]) == [{"type": "text", "content": "hello"}]
    else:
        assert state["messages"] is messages
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_chain_error_captures_only_consumed_messages(
    asynchronous: bool,
    content_capture: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    def fail(state: dict[str, Iterator[HumanMessage]]) -> None:
        next(state["messages"])
        raise ValueError("chain failed")

    unread = HumanMessage(content="unread")
    messages = iter([HumanMessage(content="first"), unread])
    with pytest.raises(ValueError, match="chain failed"):
        await invoke(
            RunnableLambda(fail), {"messages": messages}, asynchronous
        )

    assert list(messages) == [unread]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert list(message["parts"]) == [{"type": "text", "content": "first"}]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("nested", [False, True])
async def test_chain_does_not_read_message_file(
    asynchronous: bool,
    nested: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    source = StringIO("unread")
    reply = StringIO("reply")
    messages = [{"role": "user", "content": source}] if nested else source
    output = [("assistant", reply)] if nested else reply
    chain = RunnableLambda(
        lambda state: {"source": state["messages"], "messages": output}
    )
    result = await invoke(chain, {"messages": messages}, asynchronous)

    assert result["source"] is messages
    assert result["messages"] is output
    assert source.tell() == reply.tell() == 0
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_chain_records_resolved_final_answer_after_lazy_history(
    asynchronous: bool,
    content_capture: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    unread = (text for text in ["earlier"])
    history = [
        {"role": "user", "content": unread},
        {"role": "assistant", "content": "done"},
    ]
    chain = RunnableLambda(lambda state: {"messages": history})
    result = await invoke(chain, {"messages": []}, asynchronous)

    assert result["messages"][0]["content"] is unread
    assert list(unread) == ["earlier"]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (answer,) = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert list(answer["parts"]) == [{"type": "text", "content": "done"}]
    else:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
async def test_chain_preserves_nested_generators(
    asynchronous: bool,
    streaming: bool,
    content_capture: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    prompt = (part for part in ["first", "unread"])
    reply = (part for part in ["reply"])
    state = {"messages": [{"role": "user", "content": prompt}]}
    chain = RunnableLambda(
        lambda state: {
            "seen": next(state["messages"][0]["content"]),
            "messages": [{"role": "assistant", "content": reply}],
        }
    )

    if streaming:
        (result,) = (
            [chunk async for chunk in chain.astream(state)]
            if asynchronous
            else list(chain.stream(state))
        )
    else:
        result = await invoke(chain, state, asynchronous)

    assert result["seen"] == "first"
    assert list(prompt) == ["unread"]
    assert list(result["messages"][0]["content"]) == ["reply"]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if content_capture == ContentCapturingMode.NO_CONTENT:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    elif not streaming:
        # Streaming callbacks receive a placeholder instead of the state.
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert list(message["parts"]) == [{"type": "text", "content": "first"}]
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.skipif(
    not hasattr(langchain.agents, "create_agent"),
    reason="create_agent requires a newer langchain version",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_unnamed_agent_respects_content_capture(
    asynchronous: bool,
    content_capture: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    inputs = {"messages": [HumanMessage(content="hello")]}
    agent = langchain.agents.create_agent(
        FakeChatModel(responses=[AIMessage(content="done")]), tools=[]
    )
    if asynchronous:
        await agent.ainvoke(inputs)
    else:
        agent.invoke(inputs)
    span = finished_span(span_exporter, "invoke_agent")
    attrs = span.attributes
    assert attrs is not None
    assert GenAI.GEN_AI_AGENT_NAME not in attrs
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (message,) = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        assert list(message["parts"]) == [{"type": "text", "content": "hello"}]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("parent_name", ["MyLangGraph", "math_agent"])
@pytest.mark.parametrize(
    "child_name", ["weather_agent", "math_agent", "Math_Agent"]
)
async def test_nested_agent_parenting_and_deduplication(
    asynchronous: bool,
    parent_name: str,
    child_name: str,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    child = RunnableLambda(
        lambda state: {"messages": [AIMessage(content="done")]}
    ).with_config(run_name=child_name)

    def run(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return child.invoke(state, config)

    async def arun(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return await child.ainvoke(state, config)

    # The intermediate runnable has no agent/workflow classification of its own.
    intermediate = RunnableLambda(run, afunc=arun).with_config(
        run_name="internal"
    )

    def root(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return intermediate.invoke(state, config)

    async def aroot(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return await intermediate.ainvoke(state, config)

    parent = RunnableLambda(root, afunc=aroot).with_config(
        run_name=parent_name
    )
    result = await invoke(parent, {}, asynchronous)
    assert result["messages"][0].content == "done"
    spans = span_exporter.get_finished_spans()
    deduplicated = parent_name.lower() == child_name.lower()
    assert len(spans) == (1 if deduplicated else 2)
    assert all(s.status.status_code == StatusCode.UNSET for s in spans)
    if not deduplicated:
        child_span = finished_span(span_exporter, f"invoke_agent {child_name}")
        parent_span = next(s for s in spans if s is not child_span)
        assert child_span.parent is not None
        assert child_span.parent.span_id == parent_span.context.span_id
        assert child_span.context.trace_id == parent_span.context.trace_id


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("run_name", ["MyLangGraph", "math_agent"])
async def test_chain_error_and_subsequent_run(
    asynchronous: bool,
    run_name: str,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    error = ValueError("chain failed")

    def fail(state: dict[str, object]) -> dict[str, object]:
        raise error

    failing = RunnableLambda(fail).with_config(run_name=run_name)
    with pytest.raises(ValueError) as raised:
        await invoke(failing, {}, asynchronous)
    assert raised.value is error
    successful = RunnableLambda(lambda state: {}).with_config(
        run_name=run_name
    )
    assert await invoke(successful, {}, asynchronous) == {}
    failed, succeeded = span_exporter.get_finished_spans()
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[error_attributes.ERROR_TYPE] == "ValueError"
    assert succeeded.status.status_code == StatusCode.UNSET
    assert succeeded.parent is None
    assert failed.context.trace_id != succeeded.context.trace_id


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_prompt_sequence_calls_real_callback_managers(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Calculate accurately."), ("human", "{question}")]
    )
    model = FakeChatModel(
        responses=[
            AIMessage(
                content="12",
                usage_metadata={
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "total_tokens": 7,
                },
            )
        ]
    )
    chain = (prompt | model).with_config(
        run_name="arithmetic", metadata={"otel_workflow_span": True}
    )
    assert (
        await invoke(chain, {"question": "What is 3 * 4?"}, asynchronous)
    ).content == "12"
    assert len(span_exporter.get_finished_spans()) == 2
    chat = finished_chat(span_exporter)
    workflow = finished_span(span_exporter, "invoke_workflow arithmetic")
    assert workflow.status.status_code == StatusCode.UNSET
    assert chat.parent is not None
    assert chat.parent.span_id == workflow.context.span_id
    assert chat.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert chat.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 2
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        inputs = chat.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert [m["role"] for m in inputs] == ["system", "user"]
        assert list(inputs[1]["parts"]) == [
            {"type": "text", "content": "What is 3 * 4?"}
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("reason_key", "reason", "legacy", "with_text"),
    [
        ("finish_reason", "tool_calls", False, False),
        ("finish_reason", "tool_calls", False, True),
        ("stopReason", "tool_use", False, False),
        ("stop_reason", "tool_use", False, False),
        ("done_reason", "stop", False, True),
        ("finish_reason", "function_call", True, False),
    ],
)
async def test_chat_response_parts_and_finish_reason(
    asynchronous: bool,
    reason_key: str,
    reason: str,
    legacy: bool,
    with_text: bool,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    call = {"name": "get_weather", "id": "call_123", "args": {"city": "Paris"}}
    response = AIMessage(
        content="Checking the weather..." if with_text else "",
        name="weather_bot",
        tool_calls=[] if legacy else [call],
        additional_kwargs=(
            {
                "function_call": {
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                }
            }
            if legacy
            else {}
        ),
        response_metadata={reason_key: reason}
        if reason_key.startswith("stop")
        else {},
    )
    model = FakeChatModel(
        responses=[response],
        generation_info=None
        if reason_key.startswith("stop")
        else {reason_key: reason},
    )
    result = await invoke(
        model, [HumanMessage(content="Weather?", name="Alice")], asynchronous
    )
    assert result.content == response.content
    span = finished_chat(span_exporter)
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (reason,)
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        inputs = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        assert inputs[0]["name"] == "Alice"
        (output,) = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert output["name"] == "weather_bot"
        assert output["role"] == "assistant"
        assert output["finish_reason"] == reason
        parts = output["parts"]
        assert parts[-1]["type"] == "tool_call"
        assert parts[-1]["name"] == "get_weather"
        assert parts[-1]["arguments"] == {"city": "Paris"}
        if not legacy:
            assert parts[-1]["id"] == "call_123"
        assert len(parts) == (2 if with_text else 1)
        if with_text:
            assert parts[0] == {
                "type": "text",
                "content": "Checking the weather...",
            }
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize(
    ("generation_info", "response_metadata", "expected"),
    [
        pytest.param(
            None,
            {"finish_reason": "stop"},
            "stop",
            id="missing-generation-info",
        ),
        pytest.param(
            {},
            {"finish_reason": "length"},
            "length",
            id="empty-generation-info",
        ),
        pytest.param(
            {"finish_reason": ""},
            {"finish_reason": "tool_calls"},
            "tool_calls",
            id="empty-generation-finish-reason",
        ),
        pytest.param(
            {"finish_reason": "length"},
            {"finish_reason": "stop"},
            "length",
            id="generation-finish-reason-takes-precedence",
        ),
        pytest.param(
            {"done_reason": "stop"},
            {"finish_reason": "length"},
            "stop",
            id="generation-done-reason-takes-precedence",
        ),
        pytest.param(
            None,
            {"finish_reason": "stop", "stop_reason": "end_turn"},
            "stop",
            id="metadata-finish-reason-takes-precedence",
        ),
        pytest.param(
            None,
            {"finish_reason": "", "stop_reason": "end_turn"},
            "end_turn",
            id="empty-metadata-finish-reason-falls-back",
        ),
        pytest.param(None, {}, "error", id="missing-reason-keeps-default"),
    ],
)
async def test_chat_finish_reason_metadata_fallback(
    asynchronous: bool,
    streaming: bool,
    generation_info: dict[str, str] | None,
    response_metadata: dict[str, str],
    expected: str,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[
            AIMessage(content="answer", response_metadata=response_metadata)
        ],
        generation_info=generation_info,
    )
    if streaming:
        if asynchronous:
            chunks = [chunk async for chunk in model.astream("hello")]
        else:
            chunks = list(model.stream("hello"))
        assert "".join(chunk.content for chunk in chunks) == "answer"
    else:
        result = await invoke(model, "hello", asynchronous)
        assert result.content == "answer"

    span = finished_chat(span_exporter)
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (expected,)
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (output,) = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert output["finish_reason"] == expected
        assert list(output["parts"]) == [{"type": "text", "content": "answer"}]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_chat_multiple_generations_keep_finish_reason_alignment(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    generations = [
        ChatGeneration(
            message=AIMessage(content="First"),
            generation_info={"finish_reason": "stop"},
        ),
        ChatGeneration(
            message=AIMessage(content="Second"), generation_info=None
        ),
        ChatGeneration(message=AIMessage(content="Third"), generation_info={}),
        ChatGeneration(
            message=AIMessage(content="Fourth"),
            generation_info={"finish_reason": "length"},
        ),
    ]
    model = FakeChatModel(
        responses=[AIMessage(content="unused")], generations=generations
    )
    messages = [[HumanMessage(content="Give alternatives.")]]
    result = (
        await model.agenerate(messages)
        if asynchronous
        else model.generate(messages)
    )
    assert len(result.generations[0]) == 4
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
        "error",
        "error",
        "length",
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        outputs = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert [m["finish_reason"] for m in outputs] == [
            "stop",
            "error",
            "error",
            "length",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("details", "expected"),
    [
        (
            {
                "input_token_details": {"cache_creation": 3, "cache_read": 2},
                "output_token_details": {"reasoning": 5},
            },
            {
                "gen_ai.usage.cache_write.input_tokens": 3,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 2,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 5,
            },
        ),
        (
            {"input_token_details": {"cache_write": 7, "cache_read": 3}},
            {
                "gen_ai.usage.cache_write.input_tokens": 7,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 3,
            },
        ),
        (
            # Shape produced by langchain-openai for flex-tier requests.
            {
                "input_token_details": {
                    "flex_cache_read": 4,
                    "flex_cache_creation": 2,
                    "flex": 6,
                },
                "output_token_details": {"flex_reasoning": 5, "flex": 15},
            },
            {
                "gen_ai.usage.cache_write.input_tokens": 2,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 4,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 5,
            },
        ),
        (
            {
                "input_token_details": {
                    "audio": 1,
                    "priority_cache_read": 3,
                    "priority": 7,
                },
                "output_token_details": {"priority_reasoning": 8},
            },
            {
                "gen_ai.usage.audio.input_tokens": 1,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 3,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 8,
            },
        ),
        (
            {
                "input_token_details": {"text": 7, "image": 2, "audio": 1},
                "output_token_details": {"text": 14, "image": 4, "audio": 2},
            },
            {
                "gen_ai.usage.text.input_tokens": 7,
                "gen_ai.usage.image.input_tokens": 2,
                "gen_ai.usage.audio.input_tokens": 1,
                "gen_ai.usage.text.output_tokens": 14,
                "gen_ai.usage.image.output_tokens": 4,
                "gen_ai.usage.audio.output_tokens": 2,
            },
        ),
        ({}, {}),
    ],
    ids=[
        "cache-creation",
        "cache-write",
        "flex-tier",
        "priority-tier",
        "modalities",
        "no-details",
    ],
)
async def test_chat_token_details(
    asynchronous: bool,
    details: dict[str, object],
    expected: dict[str, int],
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[
            AIMessage(
                content="hi",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    **details,
                },
            )
        ],
        llm_output={
            "token_usage": {"prompt_tokens": 99, "completion_tokens": 98}
        },
    )
    assert (await invoke(model, "Hello", asynchronous)).content == "hi"
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 20
    for name, value in expected.items():
        assert attrs[name] == value
        assert type(attrs[name]) is int
    detail_names = [
        "gen_ai.usage.cache_write.input_tokens",
        GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
        GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
        *[
            f"gen_ai.usage.{modality}.{direction}_tokens"
            for modality in ("text", "image", "audio")
            for direction in ("input", "output")
        ],
    ]
    assert all(
        name not in attrs for name in detail_names if name not in expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("generation_count", [1, 2])
@pytest.mark.parametrize(
    ("llm_output", "generation_usage", "expected"),
    [
        pytest.param(
            {"token_usage": {"prompt_tokens": 11, "completion_tokens": 7}},
            None,
            (11, 7),
            id="openai",
        ),
        pytest.param(
            {"usage": {"input_tokens": 11, "output_tokens": 7}},
            None,
            (11, 7),
            id="anthropic",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 5,
                }
            },
            None,
            (19, 7),
            id="anthropic-cache-inclusive-input",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 5,
                }
            },
            None,
            (8, 0),
            id="anthropic-zero-uncached-input",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "cache_read_input_tokens": True,
                    "cache_creation_input_tokens": 1.5,
                }
            },
            None,
            (11, 7),
            id="anthropic-invalid-cache-counts",
        ),
        pytest.param(
            None,
            {"prompt_token_count": 11, "candidates_token_count": 7},
            (11, 7),
            id="vertex",
        ),
        pytest.param(
            None,
            {
                "input_tokens": 11,
                "output_tokens": 7,
                "input_token_details": {
                    "cache_read": 3,
                    "cache_creation": 5,
                },
            },
            (11, 7),
            id="normalized-generation-usage",
        ),
        pytest.param(
            {
                "token_usage": {"prompt_tokens": 11, "completion_tokens": 7},
                "usage": {"input_tokens": 13, "output_tokens": 9},
            },
            {"prompt_token_count": 17, "candidates_token_count": 5},
            (11, 7),
            id="response-source-precedence",
        ),
        pytest.param(
            {"token_usage": {}, "usage": {"output_tokens": 7}},
            {"prompt_token_count": 11},
            (None, 7),
            id="empty-source-and-no-cross-source-mixing",
        ),
        pytest.param(
            {"token_usage": {"prompt_tokens": 11}},
            None,
            (11, None),
            id="input-only",
        ),
        pytest.param(
            {"token_usage": {"prompt_tokens": 0, "completion_tokens": 0}},
            {"prompt_token_count": 11, "candidates_token_count": 7},
            (0, 0),
            id="zero-is-not-missing",
        ),
        pytest.param(
            {"token_usage": {"prompt_tokens": True, "completion_tokens": "7"}},
            {"prompt_token_count": 11, "candidates_token_count": 7},
            (11, 7),
            id="invalid-counts-fall-through",
        ),
        pytest.param(
            {
                "token_usage": {
                    "prompt_tokens": 1.5,
                    "completion_tokens": False,
                }
            },
            None,
            (None, None),
            id="invalid-counts-unset",
        ),
        pytest.param(
            {
                "token_usage": {"prompt_tokens": 0, "completion_tokens": "7"},
                "usage": {"input_tokens": 11, "output_tokens": 7},
            },
            None,
            (0, None),
            id="partial-invalid-counts-preserve-zero",
        ),
        pytest.param(
            {
                "token_usage": ["not", "usage"],
                "usage": {"input_tokens": 11, "output_tokens": 7},
            },
            None,
            (11, 7),
            id="invalid-token-usage-container-falls-through",
        ),
        pytest.param(
            {"usage": "not-a-mapping"},
            {"prompt_token_count": 11, "candidates_token_count": 7},
            (11, 7),
            id="invalid-usage-container-falls-through",
        ),
        pytest.param(
            None,
            ["not", "usage"],
            (None, None),
            id="invalid-generation-usage-container",
        ),
        pytest.param(
            {"token_usage": 17, "usage": False},
            None,
            (None, None),
            id="invalid-scalar-containers",
        ),
        pytest.param(
            {"token_usage": ["not", "usage"], "usage": None},
            None,
            (None, None),
            id="invalid-container",
        ),
        pytest.param(None, None, (None, None), id="missing"),
    ],
)
async def test_chat_token_usage_fallbacks(
    asynchronous: bool,
    generation_count: int,
    llm_output: dict[str, object] | None,
    generation_usage: dict[str, object] | list[str] | None,
    expected: tuple[int | None, int | None],
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="hi")],
        generations=[
            ChatGeneration(
                message=AIMessage(content="hi"),
                generation_info={
                    "finish_reason": "stop",
                    "usage_metadata": generation_usage,
                },
            )
            for _ in range(generation_count)
        ],
        llm_output=llm_output,
    )
    assert (await invoke(model, "Hello", asynchronous)).content == "hi"
    attrs = finished_chat(span_exporter).attributes
    for attribute, count in (
        (GenAI.GEN_AI_USAGE_INPUT_TOKENS, expected[0]),
        (GenAI.GEN_AI_USAGE_OUTPUT_TOKENS, expected[1]),
    ):
        if count is None:
            assert attribute not in attrs
        else:
            assert attrs[attribute] == count
            assert type(attrs[attribute]) is int


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "source",
    ["llm_output", "generation_info"],
    ids=["llm-output-token-usage", "generation-info-usage-metadata"],
)
async def test_chat_token_usage_fallback_details(
    asynchronous: bool,
    source: str,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    usage_payload: dict[str, object] = {
        "input_tokens": 11,
        "output_tokens": 7,
        "input_token_details": {
            "cache_read": 3,
            "cache_creation": 5,
            "audio": 4,
        },
        "output_token_details": {
            "reasoning": 2,
            "audio": 6,
        },
    }
    model = FakeChatModel(
        responses=[AIMessage(content="hi")],
        generations=[
            ChatGeneration(
                message=AIMessage(content="hi"),
                generation_info=(
                    {"finish_reason": "stop", "usage_metadata": usage_payload}
                    if source == "generation_info"
                    else {"finish_reason": "stop"}
                ),
            )
        ],
        llm_output=(
            {"token_usage": usage_payload} if source == "llm_output" else None
        ),
    )
    assert (await invoke(model, "Hello", asynchronous)).content == "hi"
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 11
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
    assert attrs[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 3
    assert attrs["gen_ai.usage.cache_write.input_tokens"] == 5
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 2
    assert attrs["gen_ai.usage.audio.input_tokens"] == 4
    assert attrs["gen_ai.usage.audio.output_tokens"] == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_chat_reported_usage_without_generations(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        generations=[],
        llm_output={
            "token_usage": {"prompt_tokens": 11, "completion_tokens": 0}
        },
    )
    messages = [[HumanMessage(content="Hello")]]
    if asynchronous:
        await model.agenerate(messages)
    else:
        model.generate(messages)
    span = finished_span(span_exporter, "chat test-model")
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in attrs
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 11
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
async def test_chat_model_without_model_name(
    asynchronous: bool,
    streaming: bool,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    model = FakeListChatModel(responses=["hi"])
    if streaming:
        chunks = (
            [chunk async for chunk in model.astream("Hello")]
            if asynchronous
            else list(model.stream("Hello"))
        )
        assert "".join(str(chunk.content) for chunk in chunks) == "hi"
    else:
        assert (await invoke(model, "Hello", asynchronous)).content == "hi"

    span = finished_span(span_exporter, "chat")
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert GenAI.GEN_AI_REQUEST_MODEL not in attrs
    if streaming:
        assert attrs[GenAI.GEN_AI_REQUEST_STREAM] is True

    data = metric_reader.get_metrics_data()
    assert data is not None
    (point,) = [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "gen_ai.client.inference.duration"
        for point in metric.data.data_points
    ]
    assert point.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert GenAI.GEN_AI_REQUEST_MODEL not in point.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_chat_model_without_model_name_stream_error(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeListChatModel(responses=["hi"], error_on_chunk_number=1)
    with pytest.raises(FakeListChatModelError):
        if asynchronous:
            async for _ in model.astream("Hello"):
                pass
        else:
            for _ in model.stream("Hello"):
                pass

    span = finished_span(span_exporter, "chat")
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs[error_attributes.ERROR_TYPE] == (
        "langchain_core.language_models.fake_chat_models.FakeListChatModelError"
    )
    assert GenAI.GEN_AI_REQUEST_MODEL not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("message_first", [False, True])
async def test_chat_message_usage_precedes_fallbacks(
    asynchronous: bool,
    message_first: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    generations = [
        ChatGeneration(message=AIMessage(content="hi")),
        ChatGeneration(
            message=AIMessage(
                content="hi",
                usage_metadata={
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
            )
        ),
    ]
    if message_first:
        generations.reverse()
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        generations=generations,
        llm_output={
            "token_usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "input_token_details": {"audio": 4},
                "output_token_details": {"reasoning": 3, "audio": 6},
            }
        },
    )
    assert (await invoke(model, "Hello", asynchronous)).content == "hi"
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 0
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS not in attrs
    assert "gen_ai.usage.audio.input_tokens" not in attrs
    assert "gen_ai.usage.audio.output_tokens" not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_streamed_chat_token_usage_fallback(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(message=AIMessageChunk(content="hi")),
            ChatGenerationChunk(
                message=AIMessageChunk(content=""),
                generation_info={
                    "finish_reason": "stop",
                    "usage_metadata": {
                        "prompt_token_count": 11,
                        "candidates_token_count": 7,
                        "thoughts_token_count": 3,
                    },
                },
            ),
        ],
    )
    chunks = (
        [chunk async for chunk in model.astream("Hello")]
        if asynchronous
        else list(model.stream("Hello"))
    )
    assert "".join(str(chunk.content) for chunk in chunks) == "hi"
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 11
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    (
        "message_id",
        "metadata",
        "generation_info",
        "llm_output",
        "expected_model",
        "expected_id",
    ),
    [
        (
            None,
            {"headers": {"x-ms-served-model": "served"}},
            {},
            None,
            "served",
            None,
        ),
        (
            None,
            {"headers": {"X-MS-Served-Model": "served"}},
            {},
            {"model_name": "body", "id": "resp_123"},
            "served",
            "resp_123",
        ),
        (None, {}, {}, {"model": "body"}, "body", None),
        (
            None,
            {"model_name": "message-model", "id": "msg_123"},
            {"model_name": "generation-model"},
            None,
            "message-model",
            "msg_123",
        ),
        (
            None,
            {},
            {"model_name": "generation-model", "id": "gen_123"},
            None,
            "generation-model",
            "gen_123",
        ),
        (
            None,
            {},
            {"model_name": "generation-model"},
            {"model_name": "body"},
            "body",
            None,
        ),
        (None, {"headers": {"x-request-id": "ignored"}}, {}, None, None, None),
        (None, {"headers": {"x-ms-served-model": " "}}, {}, None, None, None),
        (
            "chatcmpl-abc123",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            "chatcmpl-abc123",
        ),
        (
            "msg_01XYZ",
            {"model": "claude-3-5-sonnet-20241022"},
            {},
            None,
            "claude-3-5-sonnet-20241022",
            "msg_01XYZ",
        ),
        (
            "msg_fallback",
            {"model": "gpt-4o", "id": "meta_id"},
            {"id": "gen_primary_id"},
            None,
            "gpt-4o",
            "meta_id",
        ),
        (
            "msg_fallback",
            {"model": "gpt-4o"},
            {"id": "gen_primary_id"},
            None,
            "gpt-4o",
            "gen_primary_id",
        ),
        (
            "lc_run--00000000-0000-0000-0000-000000000000",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            None,
        ),
        (
            "run-00000000-0000-0000-0000-000000000000",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            None,
        ),
        (
            "run-00000000-0000-0000-0000-000000000000-0",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            None,
        ),
        (
            "run--00000000-0000-0000-0000-000000000000",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            None,
        ),
        (
            "run--00000000-0000-0000-0000-000000000000-0",
            {"model_name": "gpt-4o"},
            {},
            None,
            "gpt-4o",
            None,
        ),
    ],
)
async def test_chat_response_model_and_id_resolution(
    asynchronous: bool,
    message_id: str | None,
    metadata: dict[str, object],
    generation_info: dict[str, object],
    llm_output: dict[str, object] | None,
    expected_model: str | None,
    expected_id: str | None,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[
            AIMessage(
                content="hello", id=message_id, response_metadata=metadata
            )
        ],
        generation_info={"finish_reason": "stop", **generation_info},
        llm_output=llm_output,
    )
    assert (await invoke(model, "Hello", asynchronous)).content == "hello"
    attrs = finished_chat(span_exporter).attributes
    assert attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == expected_model
    if expected_id is None:
        assert GenAI.GEN_AI_RESPONSE_ID not in attrs
    else:
        assert attrs.get(GenAI.GEN_AI_RESPONSE_ID) == expected_id


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("first_message", "first_gen_info", "second_gen_info", "expected_id"),
    [
        (
            AIMessage(content="first", id="item_1"),
            {},
            {"id": "chatcmpl-real"},
            "chatcmpl-real",
        ),
        (
            AIMessage(content="first", id="item_1"),
            {},
            {},
            "item_1",
        ),
    ],
)
async def test_chat_response_id_checks_all_choices_for_primary_id(
    asynchronous: bool,
    first_message: AIMessage,
    first_gen_info: dict[str, object],
    second_gen_info: dict[str, object],
    expected_id: str,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        generations=[
            ChatGeneration(
                message=first_message,
                generation_info={"finish_reason": "stop", **first_gen_info},
            ),
            ChatGeneration(
                message=AIMessage(content="second"),
                generation_info={"finish_reason": "stop", **second_gen_info},
            ),
        ],
    )
    await invoke(model, "Hello", asynchronous)
    attrs = finished_chat(span_exporter).attributes
    assert attrs.get(GenAI.GEN_AI_RESPONSE_ID) == expected_id


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    (
        "message_id",
        "metadata",
        "generation_info",
        "expected_model",
        "expected_id",
    ),
    [
        (
            None,
            {"model_name": "message-model", "id": "msg_123"},
            {},
            "message-model",
            "msg_123",
        ),
        (
            None,
            {},
            {"model_name": "generation-model", "id": "gen_123"},
            "generation-model",
            "gen_123",
        ),
        (
            "chatcmpl-stream-msg",
            {"model_name": "message-model"},
            {},
            "message-model",
            "chatcmpl-stream-msg",
        ),
        (
            "lc_run--00000000-0000-0000-0000-000000000000",
            {"model_name": "message-model"},
            {},
            "message-model",
            None,
        ),
        (
            "run-00000000-0000-0000-0000-000000000000",
            {"model_name": "message-model"},
            {},
            "message-model",
            None,
        ),
        (
            "run--00000000-0000-0000-0000-000000000000",
            {"model_name": "message-model"},
            {},
            "message-model",
            None,
        ),
        (
            None,
            {"model_name": "message-model"},
            {"model_name": "generation-model"},
            "message-model",
            None,
        ),
        (
            None,
            {"headers": {"x-ms-served-model": "served"}},
            {"model_name": "generation-model"},
            "served",
            None,
        ),
        (None, {}, {}, None, None),
    ],
)
async def test_streamed_chat_response(
    asynchronous: bool,
    message_id: str | None,
    metadata: dict[str, object],
    generation_info: dict[str, object],
    expected_model: str | None,
    expected_id: str | None,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="hello",
                    id=message_id,
                    response_metadata=metadata,
                ),
                generation_info={"finish_reason": "stop", **generation_info},
            )
        ],
    )
    chunks = (
        [chunk async for chunk in model.astream("Hello")]
        if asynchronous
        else list(model.stream("Hello"))
    )
    assert "".join(str(chunk.content) for chunk in chunks) == "hello"
    attrs = finished_chat(span_exporter).attributes
    assert attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == expected_model
    if expected_id is None:
        assert GenAI.GEN_AI_RESPONSE_ID not in attrs
    else:
        assert attrs.get(GenAI.GEN_AI_RESPONSE_ID) == expected_id
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (output,) = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert output["role"] == "assistant"
        assert list(output["parts"]) == [{"type": "text", "content": "hello"}]
    else:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
async def test_chat_error(
    asynchronous: bool,
    streaming: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    error = ConnectionError("provider unavailable")
    model = FakeChatModel(
        responses=[AIMessage(content="first chunk")],
        error=None if streaming else error,
        stream_error=error if streaming else None,
    )
    with pytest.raises(ConnectionError) as raised:
        if streaming:
            if asynchronous:
                async for _ in model.astream("Hello"):
                    pass
            else:
                list(model.stream("Hello"))
        else:
            await invoke(model, "Hello", asynchronous)
    assert raised.value is error
    span = finished_span(span_exporter, "chat test-model")
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[error_attributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bound", "expected"),
    [
        ({"service_tier": "flex"}, "flex"),
        ({"extra_body": {"service_tier": "priority"}}, "priority"),
        (
            {
                "service_tier": "flex",
                "extra_body": {"service_tier": "priority"},
            },
            "priority",
        ),
        ({"service_tier": "flex", "extra_body": {"seed": 1}}, "flex"),
        ({"service_tier": "flex", "extra_body": {"service_tier": None}}, None),
        ({"service_tier": ""}, None),
        ({"model_kwargs": {"service_tier": "standard_only"}}, "standard_only"),
        (
            {
                "service_tier": "auto",
                "model_kwargs": {"service_tier": "standard_only"},
            },
            "auto",
        ),
        ({}, None),
    ],
)
async def test_chat_request_service_tier(
    bound: dict[str, object],
    expected: str | None,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(responses=[AIMessage(content="hello")])
    await invoke(model.bind(**bound), "Hello", False)
    attrs = finished_chat(span_exporter).attributes
    assert attrs.get("gen_ai.request.service_tier") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize(
    ("bound", "expected"),
    [
        ({"max_output_tokens": 123}, 123),
        ({"max_tokens": 50, "max_output_tokens": 123}, 50),
        ({"max_completion_tokens": 75, "max_output_tokens": 123}, 75),
    ],
)
async def test_chat_request_max_output_tokens(
    bound: dict[str, int],
    expected: int,
    stream: bool,
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(responses=[AIMessage(content="hello")]).bind(**bound)
    if stream and asynchronous:
        assert [chunk async for chunk in model.astream("Hello")]
    elif stream:
        assert list(model.stream("Hello"))
    else:
        await invoke(model, "Hello", asynchronous)
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize("stop", ["END", ["END"]], ids=["string", "list"])
async def test_chat_request_stop_sequences(
    stop: str | list[str],
    stream: bool,
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stop"] == stop
        message = {"role": "assistant", "content": "hello"}
        payload = {
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "delta" if stream else "message": message,
                }
            ],
        }
        if not stream:
            return httpx.Response(200, json=payload)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            model = ChatOpenAI(
                model="test-model",
                api_key="test",
                http_client=client,
                http_async_client=async_client,
                stop=stop,
            )
            if stream and asynchronous:
                assert [chunk async for chunk in model.astream("Hello")]
            elif stream:
                assert list(model.stream("Hello"))
            else:
                await invoke(model, "Hello", asynchronous)
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_REQUEST_STOP_SEQUENCES] == ("END",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "llm_output", "expected"),
    [
        ({"service_tier": "default"}, None, "default"),
        ({}, {"usage": {"service_tier": "standard"}}, "standard"),
        ({"usage": {"service_tier": "priority"}}, None, "priority"),
        ({"serviceTier": {"type": "flex"}}, None, "flex"),
        ({"usage": {"input_tokens": 1}}, {"usage": {}}, None),
        ({"service_tier": ""}, None, None),
    ],
)
async def test_chat_response_service_tier(
    metadata: dict[str, object],
    llm_output: dict[str, object] | None,
    expected: str | None,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="hello", response_metadata=metadata)],
        llm_output=llm_output,
    )
    await invoke(model, "Hello", False)
    attrs = finished_chat(span_exporter).attributes
    assert attrs.get("gen_ai.response.service_tier") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_stream_error_records_partial_response(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    error = ConnectionError("stream dropped")
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="Hi ",
                    response_metadata={
                        "model_name": "served-model",
                        "id": "resp_123",
                        "service_tier": "default",
                    },
                    usage_metadata={
                        "input_tokens": 5,
                        "output_tokens": 2,
                        "total_tokens": 7,
                    },
                ),
                generation_info={"finish_reason": "length"},
            ),
            ChatGenerationChunk(message=AIMessageChunk(content="there")),
        ],
        stream_error=error,
    )
    with pytest.raises(ConnectionError) as raised:
        if asynchronous:
            async for _ in model.astream("Hello"):
                pass
        else:
            list(model.stream("Hello"))
    assert raised.value is error

    span = finished_span(span_exporter, "chat test-model")
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs[error_attributes.ERROR_TYPE] == "ConnectionError"
    assert attrs["gen_ai.response.service_tier"] == "default"
    assert attrs[GenAI.GEN_AI_RESPONSE_MODEL] == "served-model"
    assert attrs[GenAI.GEN_AI_RESPONSE_ID] == "resp_123"
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 2
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (output,) = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert list(output["parts"]) == [
            {"type": "text", "content": "Hi there"}
        ]
    else:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_stream_close_records_interrupted_finish_reason(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(message=AIMessageChunk(content="Hi ")),
            ChatGenerationChunk(message=AIMessageChunk(content="there")),
            ChatGenerationChunk(message=AIMessageChunk(content="!")),
        ],
    )
    # langchain-core < 1 adds a chunk to the partial result only once the
    # next one is requested.
    if asynchronous:
        stream = model.astream("Hello")
        await anext(stream)
        await anext(stream)
        await stream.aclose()
    else:
        stream = model.stream("Hello")
        next(stream)
        next(stream)
        stream.close()

    attrs = finished_span(span_exporter, "chat test-model").attributes
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("interrupted",)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"ls_vector_store_provider": "Chroma"},
        {
            "ls_vector_store_provider": "Chroma",
            "ls_embedding_model": "embedding-model",
        },
    ],
)
@pytest.mark.parametrize("score", [None, 0.85, 0, True, "high", math.inf])
async def test_retriever_invocation(
    asynchronous: bool,
    metadata: dict[str, str],
    score: object,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    documents = [
        Document(
            page_content="doc one", id="doc-1", metadata={"score": score}
        ),
        Document(page_content="doc two"),
    ]
    retriever = FakeRetriever(documents=documents).with_config(
        metadata=metadata
    )
    assert (
        await invoke(retriever, "semantic search query", asynchronous)
        == documents
    )
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "retrieval"
    assert GenAI.GEN_AI_PROVIDER_NAME not in attrs
    assert attrs.get(GenAI.GEN_AI_REQUEST_MODEL) == metadata.get(
        "ls_embedding_model"
    )
    assert GenAI.GEN_AI_CONVERSATION_ID not in attrs
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert (
            attrs[GenAI.GEN_AI_RETRIEVAL_QUERY_TEXT] == "semantic search query"
        )
        captured = attrs[GenAI.GEN_AI_RETRIEVAL_DOCUMENTS]
        assert len(captured) == 2
        assert captured[0]["id"] == "doc-1"
        expected_score = (
            score
            if type(score) in (int, float) and math.isfinite(score)
            else None
        )
        assert captured[0].get("score") == expected_score
        assert captured[1].get("id") is None
        assert all(d.get("content") is None for d in captured)
    else:
        assert GenAI.GEN_AI_RETRIEVAL_QUERY_TEXT not in attrs
        assert GenAI.GEN_AI_RETRIEVAL_DOCUMENTS not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "error"])
async def test_retriever_parenting_and_error(
    asynchronous: bool,
    fail: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    error = RuntimeError("retrieval failed")
    retriever = FakeRetriever(error=error if fail else None)

    def retrieve(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return {"documents": retriever.invoke("query", config=config)}

    async def aretrieve(
        state: dict[str, object], config: RunnableConfig
    ) -> dict[str, object]:
        return {"documents": await retriever.ainvoke("query", config=config)}

    workflow = RunnableLambda(retrieve, afunc=aretrieve).with_config(
        run_name="MyLangGraph"
    )
    if fail:
        with pytest.raises(RuntimeError) as raised:
            await invoke(workflow, {}, asynchronous)
        assert raised.value is error
    else:
        assert await invoke(workflow, {}, asynchronous) == {"documents": []}
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    parent = finished_span(span_exporter, "invoke_workflow MyLangGraph")
    child = next(
        s
        for s in spans
        if s.attributes[GenAI.GEN_AI_OPERATION_NAME] == "retrieval"
    )
    assert child.parent is not None
    assert child.parent.span_id == parent.context.span_id
    assert all(
        s.status.status_code
        == (StatusCode.ERROR if fail else StatusCode.UNSET)
        for s in spans
    )
    if fail:
        assert all(
            s.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
            for s in spans
        )


class TestPromptContextLifecycle:
    @pytest.mark.parametrize("with_transform", [False, True])
    def test_real_lcel_prompt_context_reaches_model(
        self, with_transform: bool
    ) -> None:
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = True
        prompt = ChatPromptTemplate.from_messages(
            [("human", "Hello {name}")]
        ).model_copy(update={"name": "greeting"})
        model = FakeListChatModel(responses=["Hello Ada"]).with_config(
            metadata={"ls_model_name": "fake-model"}
        )
        if with_transform:
            (prompt | RunnableLambda(lambda value: value) | model).invoke(
                {"name": "Ada"}, config={"callbacks": [handler]}
            )
        else:
            (prompt | model).invoke(
                {"name": "Ada"}, config={"callbacks": [handler]}
            )

        invocation = telemetry.inference.return_value
        assert invocation.prompt_name == "greeting"
        assert invocation.prompt_variables == {"name": "Ada"}

    def test_real_parallel_lcel_keeps_prompt_contexts_isolated(self) -> None:
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = True
        invocations = [
            mock.MagicMock(spec=InferenceInvocation),
            mock.MagicMock(spec=InferenceInvocation),
        ]
        telemetry.inference.side_effect = invocations

        def branch(prompt_name: str, response: str):
            prompt = ChatPromptTemplate.from_messages(
                [("human", "{value}")]
            ).model_copy(update={"name": prompt_name})
            model = FakeListChatModel(responses=[response]).with_config(
                metadata={"ls_model_name": "fake-model"}
            )
            return prompt | model

        chain = RunnableParallel(
            first=branch("first-prompt", "first-response"),
            second=branch("second-prompt", "second-response"),
        )

        chain.invoke({"value": "shared"}, config={"callbacks": [handler]})

        contexts = {
            (invocation.prompt_name, invocation.prompt_variables["value"])
            for invocation in invocations
        }
        assert contexts == {
            ("first-prompt", "shared"),
            ("second-prompt", "shared"),
        }

    def test_successful_prompt_context_is_applied_to_next_model(self):
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = True
        sequence_id = _run_id()
        prompt_id = _run_id()
        handler._invocation_manager.add_invocation_state(
            sequence_id, None, None
        )
        handler.on_chain_start(
            serialized={
                "id": ["langchain", "prompts", "PromptTemplate"],
                "name": "greeting",
                "kwargs": {"input_variables": ["name"]},
            },
            inputs={"name": "Ada"},
            run_id=prompt_id,
            parent_run_id=sequence_id,
        )
        handler.on_chain_end(outputs={"text": "Hello Ada"}, run_id=prompt_id)

        handler.on_chat_model_start(
            serialized={"name": "ChatOpenAI"},
            messages=[[HumanMessage(content="Hello Ada")]],
            run_id=_run_id(),
            parent_run_id=sequence_id,
            metadata={"ls_provider": "openai"},
            invocation_params={"model_name": "gpt-4"},
        )

        invocation = telemetry.inference.return_value
        assert invocation.prompt_name == "greeting"
        assert invocation.prompt_variables == {"name": "Ada"}
        assert (
            handler._invocation_manager.consume_prompt_context(sequence_id)
            is None
        )

    def test_model_without_name_consumes_prompt_context(self):
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = True
        sequence_id = _run_id()
        prompt_id = _run_id()
        handler._invocation_manager.add_invocation_state(
            sequence_id, None, None
        )
        handler.on_chain_start(
            serialized={
                "id": ["langchain", "prompts", "PromptTemplate"],
                "name": "greeting",
                "kwargs": {"input_variables": ["name"]},
            },
            inputs={"name": "Ada"},
            run_id=prompt_id,
            parent_run_id=sequence_id,
        )
        handler.on_chain_end(outputs={"text": "Hello Ada"}, run_id=prompt_id)

        handler.on_chat_model_start(
            serialized={"name": "CustomChatModel"},
            messages=[[HumanMessage(content="Hello Ada")]],
            run_id=_run_id(),
            parent_run_id=sequence_id,
        )

        assert telemetry.inference.call_args.kwargs["request_model"] is None
        invocation = telemetry.inference.return_value
        assert invocation.prompt_name == "greeting"
        assert invocation.prompt_variables == {"name": "Ada"}
        assert (
            handler._invocation_manager.consume_prompt_context(sequence_id)
            is None
        )

    def test_prompt_variables_are_not_processed_when_content_disabled(self):
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = False
        sequence_id = _run_id()
        prompt_id = _run_id()
        handler._invocation_manager.add_invocation_state(
            sequence_id, None, None
        )
        handler.on_chain_start(
            serialized={
                "id": ["langchain", "prompts", "PromptTemplate"],
                "name": "greeting",
                "kwargs": {"input_variables": ["name"]},
            },
            inputs={"name": object()},
            run_id=prompt_id,
            parent_run_id=sequence_id,
        )
        handler.on_chain_end(outputs={}, run_id=prompt_id)

        handler.on_chat_model_start(
            serialized={"name": "ChatOpenAI"},
            messages=[[HumanMessage(content="Hello")]],
            run_id=_run_id(),
            parent_run_id=sequence_id,
            metadata={"ls_provider": "openai"},
            invocation_params={"model_name": "gpt-4"},
        )

        invocation = telemetry.inference.return_value
        assert invocation.prompt_name == "greeting"
        assert invocation.prompt_variables == {}

    def test_failed_prompt_context_is_not_applied(self):
        handler, telemetry, _, _ = _make_handler()
        telemetry.should_capture_content.return_value = True
        telemetry.inference.return_value.prompt_name = None
        telemetry.inference.return_value.prompt_variables = None
        sequence_id = _run_id()
        prompt_id = _run_id()
        handler._invocation_manager.add_invocation_state(
            sequence_id, None, None
        )
        handler.on_chain_start(
            serialized={
                "id": ["langchain", "prompts", "PromptTemplate"],
                "name": "failed",
                "kwargs": {"input_variables": ["value"]},
            },
            inputs={"value": "secret"},
            run_id=prompt_id,
            parent_run_id=sequence_id,
        )
        handler.on_chain_error(RuntimeError("format failed"), run_id=prompt_id)

        handler.on_chat_model_start(
            serialized={"name": "ChatOpenAI"},
            messages=[[HumanMessage(content="unrelated")]],
            run_id=_run_id(),
            parent_run_id=sequence_id,
            metadata={"ls_provider": "openai"},
            invocation_params={"model_name": "gpt-4"},
        )

        invocation = telemetry.inference.return_value
        assert invocation.prompt_name is None
        assert invocation.prompt_variables is None


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_multimodal_input_content_capture(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    monkeypatch: pytest.MonkeyPatch,
    instrument_langchain: None,
) -> None:
    if content_capture == ContentCapturingMode.NO_CONTENT:

        def unexpected_decode(block: object) -> None:
            pytest.fail("Content-disabled calls must not decode media")

        monkeypatch.setattr(
            "opentelemetry.instrumentation.genai.langchain.utils._media_part",
            unexpected_decode,
        )
    model = FakeChatModel(responses=[AIMessage(content="a red pixel")])
    message = HumanMessage(
        name="Alice",
        content=[
            {"type": "text", "text": "What's in this image?"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_REAL_PNG_B64}"},
            },
        ],
    )
    assert (
        await invoke(model, [message], asynchronous)
    ).content == "a red pixel"
    attrs = finished_chat(span_exporter).attributes
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        (captured,) = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        assert captured["name"] == "Alice"
        assert captured["parts"][0] == {
            "type": "text",
            "content": "What's in this image?",
        }
        blob = captured["parts"][1]
        assert blob["type"] == "blob"
        assert blob["content"] == _REAL_PNG_BYTES
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_sync_and_async_execution_context(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    before = trace.get_current_span().get_span_context()
    observed = []

    def run(state: dict[str, object]) -> dict[str, object]:
        observed.append(trace.get_current_span().get_span_context())
        return {}

    async def arun(state: dict[str, object]) -> dict[str, object]:
        observed.append(trace.get_current_span().get_span_context())
        return {}

    chain = RunnableLambda(run, afunc=arun).with_config(run_name="MyLangGraph")
    assert await invoke(chain, {}, asynchronous) == {}
    span = finished_span(span_exporter, "invoke_workflow MyLangGraph")
    assert span.status.status_code == StatusCode.UNSET
    assert observed == [span.context]
    assert trace.get_current_span().get_span_context() == before


# A completed callback without a preceding start is not emitted by LangChain.
@pytest.mark.parametrize("operation", ["chain", "retriever", "llm"])
@pytest.mark.parametrize("error", [False, True], ids=["end", "error"])
def test_unknown_completion_is_ignored(
    operation: str,
    error: bool,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    handler = OpenTelemetryLangChainCallbackHandler(
        TelemetryHandler(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            instrumentation_scope_name="opentelemetry.instrumentation.genai.langchain",
            instrumentation_scope_version=__version__,
        )
    )
    run_id = uuid.uuid4()
    if error:
        getattr(handler, f"on_{operation}_error")(
            RuntimeError("boom"), run_id=run_id
        )
    elif operation == "chain":
        handler.on_chain_end({}, run_id=run_id)
    elif operation == "retriever":
        handler.on_retriever_end([], run_id=run_id)
    else:
        handler.on_llm_end(LLMResult(generations=[]), run_id=run_id)
    assert not span_exporter.get_finished_spans()


# Runnable APIs always supply a name. A nameless, unannounced agent callback
# can only be exercised directly; announced agents are covered via create_agent.
@pytest.mark.parametrize("error", [False, True], ids=["end", "error"])
def test_nameless_unannounced_agent_completion(
    error: bool,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    handler = OpenTelemetryLangChainCallbackHandler(
        TelemetryHandler(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            instrumentation_scope_name="opentelemetry.instrumentation.genai.langchain",
            instrumentation_scope_version=__version__,
        )
    )
    run_id = uuid.uuid4()
    handler.on_chain_start(
        {}, {}, run_id=run_id, metadata={"otel_agent_span": True}
    )
    assert run_id in handler._invocation_manager._invocations
    assert handler._invocation_manager.get_invocation(run_id) is None
    if error:
        handler.on_chain_error(RuntimeError("boom"), run_id=run_id)
    else:
        handler.on_chain_end({}, run_id=run_id)
    assert run_id not in handler._invocation_manager._invocations
    assert not span_exporter.get_finished_spans()


# ---------------------------------------------------------------------------
# utils.make_input_message
# ---------------------------------------------------------------------------


class TestMakeInputMessage:
    def test_returns_empty_list_for_non_dict(self):
        assert make_input_message("not a dict") == []
        assert make_input_message(None) == []
        assert make_input_message(42) == []

    def test_empty_dict_returns_empty_list(self):
        assert make_input_message({}) == []

    def test_messages_key_with_human_message(self):
        msg = HumanMessage(content="Hello")
        result = make_input_message({"messages": [msg]})

        assert len(result) == 1
        assert isinstance(result[0], InputMessage)
        assert result[0].role == "user"
        assert len(result[0].parts) == 1
        assert isinstance(result[0].parts[0], TextPart)
        assert result[0].parts[0].content == "Hello"

    def test_messages_key_skips_empty_content(self):
        msg_empty = HumanMessage(content="")
        msg_valid = HumanMessage(content="Hi")
        result = make_input_message({"messages": [msg_empty, msg_valid]})

        assert len(result) == 1
        assert result[0].parts[0].content == "Hi"

    def test_messages_key_multiple_messages(self):
        msgs = [HumanMessage(content="First"), HumanMessage(content="Second")]
        result = make_input_message({"messages": msgs})

        assert len(result) == 2
        assert result[0].parts[0].content == "First"
        assert result[1].parts[0].content == "Second"

    def test_messages_key_takes_priority_over_other_fields(self):
        msg = HumanMessage(content="hello")
        result = make_input_message(
            {"messages": [msg], "user_query": "should be ignored"}
        )

        assert len(result) == 1
        assert result[0].parts[0].content == "hello"

    def test_messages_key_converts_raw_role_content_tuples(self):
        result = make_input_message(
            {"messages": [("human", "Hello"), HumanMessage(content="Hi")]}
        )

        assert len(result) == 2
        assert result[0].role == "user"
        assert result[0].parts[0].content == "Hello"
        assert result[1].parts[0].content == "Hi"

    def test_messages_key_converts_role_content_dicts(self):
        result = make_input_message(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )

        assert len(result) == 1
        assert result[0].role == "user"
        assert result[0].parts[0].content == "Hello"

    @pytest.mark.parametrize(
        "bad_entry",
        [
            ("human",),  # too few items for (role, content)
            ("human", "hi", "extra"),  # too many items
            ("not_a_real_role", "hi"),  # unknown role string
            {"content": "no role key"},  # dict missing role
            {"role": "user"},  # dict missing content
            None,  # not a message at all
            42,  # not a message at all
            object(),  # arbitrary object
        ],
    )
    def test_messages_key_malformed_entry_does_not_raise(self, bad_entry):
        result = make_input_message(
            {"messages": [bad_entry, HumanMessage(content="Hi")]}
        )

        assert len(result) == 1
        assert result[0].parts[0].content == "Hi"

    def test_messages_key_malformed_entry_keeps_convertible_entries(self):
        result = make_input_message(
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    ("human",),
                    HumanMessage(content="Hi"),
                ]
            }
        )

        assert [m.parts[0].content for m in result] == ["Hello", "Hi"]

    def test_messages_key_all_malformed_returns_empty_without_raising(self):
        result = make_input_message(
            {"messages": [("human",), None, {"content": "x"}]}
        )

        assert result == []

    def test_to_input_messages_never_raises_on_mixed_bad_input(self):
        result = to_input_messages(
            [object(), ("bad", "role", "shape"), HumanMessage(content="ok")]
        )

        assert len(result) == 1
        assert result[0].parts[0].content == "ok"

    def test_to_input_messages_empty_iterable_returns_empty(self):
        assert to_input_messages([]) == []

    def test_fallback_serializes_non_message_state_fields(self):
        result = make_input_message({"user_query": "what is 2+2?"})

        assert len(result) == 1
        assert result[0].role == "user"
        # The content should be a JSON serialization of the dict
        assert "user_query" in result[0].parts[0].content
        assert "what is 2+2?" in result[0].parts[0].content

    def test_fallback_excludes_intermediate_steps_key(self):
        # messages key absent → fallback path runs; intermediate_steps excluded
        result = make_input_message(
            {
                "user_query": "hi",
                "intermediate_steps": [("tool", "result")],
            }
        )

        assert len(result) == 1
        content = result[0].parts[0].content
        assert "intermediate_steps" not in content
        assert "user_query" in content

    def test_messages_key_present_skips_fallback_even_with_other_fields(self):
        # messages key present (even empty list) → early return, fallback not reached
        result = make_input_message(
            {
                "user_query": "ignored",
                "messages": [],
                "intermediate_steps": [("tool", "result")],
            }
        )

        assert result == []

    def test_fallback_returns_empty_when_all_values_are_none(self):
        result = make_input_message({"user_query": None, "context": None})
        assert result == []

    def test_fallback_returns_empty_when_only_excluded_keys(self):
        result = make_input_message(
            {"messages": None, "intermediate_steps": None}
        )
        assert result == []

    def test_messages_key_with_empty_list(self):
        # messages key present but empty → return empty list (no fallback)
        result = make_input_message({"messages": [], "user_query": "ignored"})
        assert result == []


# ---------------------------------------------------------------------------
# utils.to_output_messages / make_last_output_message
# ---------------------------------------------------------------------------


class TestToOutputMessages:
    def test_to_output_messages_propagates_explicit_finish_reason(self):
        # The inference path passes the provider's finish_reason through
        # ``to_output_messages``; the converter must forward it onto every
        # ``OutputMessage`` so util-genai can aggregate it into
        # ``gen_ai.response.finish_reasons``.
        msgs = [
            AIMessage(content="first"),
            AIMessage(content="second"),
        ]
        result = to_output_messages(msgs, finish_reason="tool_calls")
        assert [m.finish_reason for m in result] == [
            "tool_calls",
            "tool_calls",
        ]

    def test_to_output_messages_skips_non_ai_when_finish_reason_set(self):
        # finish_reason should never bleed onto non-AI messages: those are
        # filtered out entirely on the output side.
        result = to_output_messages(
            [HumanMessage(content="q"), AIMessage(content="a")],
            finish_reason="length",
        )
        assert len(result) == 1
        assert result[0].role == "assistant"
        assert result[0].finish_reason == "length"


class TestMakeLastOutputMessage:
    def test_returns_only_last_ai_message(self):
        msgs = [
            AIMessage(content="intermediate"),
            AIMessage(content="final answer"),
        ]
        result = make_last_output_message({"messages": msgs})

        assert len(result) == 1
        assert result[0].parts[0].content == "final answer"

    def test_returns_last_assistant_message_in_dict_form(self):
        msgs = [
            AIMessage(content="intermediate"),
            {"role": "assistant", "content": "final answer"},
        ]
        result = make_last_output_message({"messages": msgs})

        assert len(result) == 1
        assert result[0].parts[0].content == "final answer"

    def test_returns_empty_when_no_ai_messages(self):
        result = make_last_output_message(
            {"messages": [HumanMessage(content="hi")]}
        )
        assert result == []

    def test_returns_empty_for_empty_outputs(self):
        assert make_last_output_message({}) == []

    @pytest.mark.parametrize(
        "data",
        ["not a dict", None, {"output": "hi"}, {"messages": None}],
    )
    def test_returns_empty_without_messages_list(self, data):
        assert make_last_output_message(data) == []

    def test_tuple_assistant_entry_produces_assistant_output(self):
        result = make_last_output_message({"messages": [("ai", "Hello")]})

        assert len(result) == 1
        assert result[0].role == "assistant"
        assert result[0].parts[0].content == "Hello"

    def test_finish_reason_default_is_empty_string(self):
        # Workflow/agent output spans must not fabricate a finish reason:
        # util-genai filters empty strings out of
        # ``gen_ai.response.finish_reasons`` so the rollup span stays silent
        # while the per-call inference spans report the real values.
        result = make_last_output_message(
            {"messages": [AIMessage(content="hi")]}
        )
        assert result[0].finish_reason == ""

    def test_single_ai_message_returned(self):
        ai_msg = AIMessage(content="only response")
        result = make_last_output_message({"messages": [ai_msg]})

        assert len(result) == 1
        assert result[0].parts[0].content == "only response"

    def test_skips_trailing_empty_ai_message(self):
        msgs = [
            AIMessage(content="final answer"),
            AIMessage(content=""),
        ]
        result = make_last_output_message({"messages": msgs})

        assert len(result) == 1
        assert result[0].parts[0].content == "final answer"

    @pytest.mark.parametrize(
        "trailing_entry",
        [
            HumanMessage(content="next question"),
            ToolMessage(content="tool result", tool_call_id="call_1"),
            {"role": "not_a_real_role", "content": "dropped"},
            {"content": "no role key"},
            ("human",),
            None,
        ],
    )
    def test_skips_trailing_non_output_entry(self, trailing_entry):
        msgs = [AIMessage(content="final answer"), trailing_entry]
        result = make_last_output_message({"messages": msgs})

        assert len(result) == 1
        assert result[0].parts[0].content == "final answer"

    @pytest.mark.parametrize(
        "role, expected",
        [
            ("user", "done"),
            ("human", "done"),
            ("tool", "done"),
            ("system", "done"),
            ("developer", "done"),
            ("function", "done"),
            ("assistant", None),
            ("ai", None),
        ],
    )
    @pytest.mark.parametrize("shape", ["pair", "role", "type"])
    def test_trailing_lazy_content(self, role, expected, shape):
        unread = (text for text in ["unread"])
        trailing = (
            (role, unread)
            if shape == "pair"
            else {shape: role, "content": unread}
        )
        result = make_last_output_message(
            {"messages": [("assistant", "done"), trailing]}
        )
        assert list(unread) == ["unread"]
        if expected is None:
            assert result == []
        else:
            (answer,) = result
            assert answer.parts[0].content == expected

    def test_accepts_generator_messages(self):
        msgs = (AIMessage(content=text) for text in ("intermediate", "final"))
        result = make_last_output_message({"messages": msgs})

        assert len(result) == 1
        assert result[0].parts[0].content == "final"

    def test_does_not_convert_earlier_ai_messages(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        converted: list[str] = []

        def recording_parts(message: AIMessage):
            converted.append(str(message.content))
            return _ai_message_parts(message)

        monkeypatch.setattr(
            "opentelemetry.instrumentation.genai.langchain.utils._ai_message_parts",
            recording_parts,
        )
        msgs = [
            AIMessage(content="first"),
            HumanMessage(content="next question"),
            AIMessage(content="final answer"),
        ]
        result = make_last_output_message({"messages": msgs})

        assert result[0].parts[0].content == "final answer"
        assert converted == ["final answer"]


# ---------------------------------------------------------------------------
# utils.serialize
# ---------------------------------------------------------------------------


class TestSerialize:
    def test_none_returns_none(self):
        assert serialize(None) is None

    def test_dict_serialized_to_json(self):
        result = serialize({"key": "value"})
        assert result == '{"key": "value"}'

    def test_list_serialized_to_json(self):
        result = serialize([1, 2, 3])
        assert result == "[1, 2, 3]"

    def test_non_serializable_falls_back_to_str(self):
        class Custom:
            def __str__(self):
                return "custom_repr"

        result = serialize({"obj": Custom()})
        assert result is not None
        assert "custom_repr" in result

    def test_string_value(self):
        result = serialize("hello")
        assert result == '"hello"'


class TestExtractDocumentScore:
    def test_attribute_score(self):
        class Obj:
            score = 0.88

        assert _extract_document_score(Obj()) == 0.88

    def test_metadata_score(self):
        class Obj:
            metadata = {"score": 0.75}

        assert _extract_document_score(Obj()) == 0.75

    def test_metadata_relevance_score_fallback(self):
        class Obj:
            metadata = {"relevance_score": 0.82}

        assert _extract_document_score(Obj()) == 0.82

    def test_attr_relevance_score_fallback(self):
        class Obj:
            relevance_score = 0.91

        assert _extract_document_score(Obj()) == 0.91

    def test_precedence_score_over_relevance_score(self):
        class Obj:
            metadata = {"score": 0.85, "relevance_score": 0.42}

        assert _extract_document_score(Obj()) == 0.85

    def test_precedence_attr_over_metadata(self):
        class Obj:
            score = 0.9
            metadata = {"score": 0.4}

        assert _extract_document_score(Obj()) == 0.9

    def test_attr_none_falls_back_to_metadata(self):
        class Obj:
            score = None
            metadata = {"score": 0.65}

        assert _extract_document_score(Obj()) == 0.65

    def test_zero_scores(self):
        class ObjFloat:
            score = 0.0

        class ObjInt:
            score = 0

        assert _extract_document_score(ObjFloat()) == 0.0
        assert _extract_document_score(ObjInt()) == 0

    def test_negative_score(self):
        class Obj:
            score = -1.25

        assert _extract_document_score(Obj()) == -1.25

    def test_non_numeric_and_bool(self):
        class ObjBool:
            score = True

        class ObjStr:
            score = "0.9"

        assert _extract_document_score(ObjBool()) is None
        assert _extract_document_score(ObjStr()) is None

    def test_non_finite_float_score(self):
        class ObjNaN:
            score = float("nan")

        class ObjInf:
            score = float("inf")

        class ObjNegInf:
            score = float("-inf")

        class ObjMathNaN:
            score = math.nan

        class ObjMathInf:
            score = math.inf

        class ObjMathNegInf:
            score = -math.inf

        assert _extract_document_score(ObjNaN()) is None
        assert _extract_document_score(ObjInf()) is None
        assert _extract_document_score(ObjNegInf()) is None
        assert _extract_document_score(ObjMathNaN()) is None
        assert _extract_document_score(ObjMathInf()) is None
        assert _extract_document_score(ObjMathNegInf()) is None
        assert _extract_document_score({"score": float("nan")}) is None
        assert _extract_document_score({"score": math.nan}) is None
        assert (
            _extract_document_score({"metadata": {"score": float("inf")}})
            is None
        )
        assert (
            _extract_document_score({"metadata": {"score": math.inf}}) is None
        )
        assert (
            _extract_document_score({"metadata": {"score": float("-inf")}})
            is None
        )
        assert (
            _extract_document_score({"metadata": {"score": -math.inf}}) is None
        )

    def test_dict_score(self):
        assert _extract_document_score({"score": 0.82}) == 0.82
        assert _extract_document_score({"metadata": {"score": 0.91}}) == 0.91
        assert (
            _extract_document_score(
                {"score": 0.99, "metadata": {"score": 0.1}}
            )
            == 0.99
        )

    def test_no_score(self):
        assert _extract_document_score(object()) is None
        assert _extract_document_score({}) is None
        assert _extract_document_score({"metadata": None}) is None
        assert _extract_document_score({"metadata": "str"}) is None


class TestDocumentToRetrievalDocument:
    def test_document_with_id_and_score(self):
        doc = Document(
            page_content="doc content", id="d1", metadata={"score": 0.85}
        )
        assert _document_to_retrieval_document(doc) == RetrievalDocument(
            id="d1", score=0.85
        )

    def test_duck_typed_content_is_ignored(self):
        class DuckNoPageContent:
            content = "fallback content"
            id = "d2"
            score = 0.9

        assert _document_to_retrieval_document(
            DuckNoPageContent()
        ) == RetrievalDocument(id="d2", score=0.9)

    def test_duck_typed_none_page_content_is_ignored(self):
        class DuckNonePageContent:
            page_content = None
            content = "fallback content when page_content is None"
            id = "d3"
            score = 0.75

        assert _document_to_retrieval_document(
            DuckNonePageContent()
        ) == RetrievalDocument(id="d3", score=0.75)

    def test_mapping_content_is_ignored(self):
        doc_map = {"content": "mapping fallback", "id": "m1", "score": 0.8}
        assert _document_to_retrieval_document(doc_map) == RetrievalDocument(
            id="m1", score=0.8
        )

    def test_mapping_none_page_content_is_ignored(self):
        doc_map = {
            "page_content": None,
            "content": "mapping fallback when page_content is None",
            "id": "m2",
            "score": 0.7,
        }
        assert _document_to_retrieval_document(doc_map) == RetrievalDocument(
            id="m2", score=0.7
        )

    def test_does_not_access_document_content(self) -> None:
        class LazyDocument:
            id = "lazy"
            score = 0.0

            @property
            def page_content(self) -> str:
                raise AssertionError("document content must not be read")

            @property
            def content(self) -> str:
                raise AssertionError("document content must not be read")

        assert _document_to_retrieval_document(
            LazyDocument()
        ) == RetrievalDocument(id="lazy", score=0.0)

    @pytest.mark.parametrize(
        "doc_id", [None, 42, True, ["doc"], {"id": "doc"}]
    )
    def test_non_string_ids_are_not_recorded(self, doc_id: object) -> None:
        assert (
            _document_to_retrieval_document({"id": doc_id})
            == RetrievalDocument()
        )

    def test_non_finite_scores_omitted(self):
        doc_nan = Document(page_content="c", metadata={"score": math.nan})
        doc_inf = Document(page_content="c", metadata={"score": float("inf")})
        doc_neginf = Document(
            page_content="c", metadata={"score": float("-inf")}
        )

        assert _document_to_retrieval_document(doc_nan) == RetrievalDocument()
        assert _document_to_retrieval_document(doc_inf) == RetrievalDocument()
        assert (
            _document_to_retrieval_document(doc_neginf) == RetrievalDocument()
        )


# ---------------------------------------------------------------------------
# utils.extract_token_details
# ---------------------------------------------------------------------------


def test_extract_token_details_cache_and_reasoning():
    usage = {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "input_token_details": {"cache_creation": 3, "cache_read": 2},
        "output_token_details": {"reasoning": 5},
    }
    details = extract_token_details(usage)
    assert details == {
        "cache_write_input_tokens": 3,
        "cache_read_input_tokens": 2,
        "reasoning_tokens": 5,
    }


def test_extract_token_details_cache_write_key():
    usage = {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "input_token_details": {"cache_write": 4, "cache_read": 2},
        "output_token_details": {"reasoning": 5},
    }
    details = extract_token_details(usage)
    assert details == {
        "cache_write_input_tokens": 4,
        "cache_read_input_tokens": 2,
        "reasoning_tokens": 5,
    }


@pytest.mark.parametrize("tier", ["flex", "priority"])
def test_extract_token_details_service_tier_prefix(tier: str):
    # Shape produced by langchain-openai for flex and priority requests.
    usage = {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "input_token_details": {
            f"{tier}_cache_read": 2,
            f"{tier}_cache_creation": 3,
            tier: 8,
        },
        "output_token_details": {f"{tier}_reasoning": 5, tier: 15},
    }
    details = extract_token_details(usage)
    assert details == {
        "cache_write_input_tokens": 3,
        "cache_read_input_tokens": 2,
        "reasoning_tokens": 5,
    }


def test_extract_token_details_modalities():
    usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "input_token_details": {
            "text": 70,
            "image": 20,
            "audio": 10,
            "cache_write": 15,
            "cache_read": 25,
        },
        "output_token_details": {
            "text": 30,
            "image": 15,
            "audio": 5,
            "reasoning": 10,
        },
    }
    # Modality break-downs are forwarded to InferenceInvocation rather than
    # flattened here, so only cache and reasoning remain.
    details = extract_token_details(usage)
    assert details == {
        "cache_write_input_tokens": 15,
        "cache_read_input_tokens": 25,
        "reasoning_tokens": 10,
    }


def test_extract_token_details_zero_values_omitted():
    usage = {
        "input_tokens": 10,
        "output_tokens": 20,
        "input_token_details": {
            "cache_creation": 0,
            "cache_write": 0,
            "cache_read": 0,
            "text": 0,
            "image": 0,
            "audio": 0,
        },
        "output_token_details": {
            "reasoning": 0,
            "text": 0,
            "image": 0,
            "audio": 0,
        },
    }
    assert extract_token_details(usage) == {}


def test_extract_token_details_no_details_key():
    assert extract_token_details({"input_tokens": 1, "output_tokens": 2}) == {}


def test_extract_token_details_boolean_and_non_int_omitted():
    usage = {
        "input_token_details": {
            "cache_write": True,
            "cache_read": False,
            "text": "10",
            "image": None,
            "audio": -5,
        },
        "output_token_details": {
            "reasoning": True,
            "text": [10],
            "image": 0,
        },
    }
    assert extract_token_details(usage) == {}


# ---------------------------------------------------------------------------
# utils - legacy OpenAI function_call (_legacy_function_call_request)
# ---------------------------------------------------------------------------


def test_legacy_function_call_dict_arguments():
    message = AIMessage(
        content="",
        additional_kwargs={
            "function_call": {
                "name": "get_weather",
                "arguments": {"city": "New York"},
            }
        },
    )
    call = _legacy_function_call_request(message)
    assert isinstance(call, ToolCallRequestPart)
    assert call.name == "get_weather"
    assert call.arguments == {"city": "New York"}


def test_legacy_function_call_string_arguments_parsed():
    message = AIMessage(
        content="",
        additional_kwargs={
            "function_call": {
                "name": "get_weather",
                "arguments": '{"city": "New York"}',
            }
        },
    )
    call = _legacy_function_call_request(message)
    assert isinstance(call, ToolCallRequestPart)
    assert call.arguments == {"city": "New York"}


def test_legacy_function_call_absent_returns_none():
    assert _legacy_function_call_request(AIMessage(content="hi")) is None


def test_to_input_messages_includes_legacy_function_call():
    message = AIMessage(
        content="",
        additional_kwargs={
            "function_call": {"name": "f", "arguments": {"x": 1}},
        },
    )
    messages = to_input_messages([message])
    assert len(messages) == 1
    assert any(
        isinstance(p, ToolCallRequestPart) and p.name == "f"
        for p in messages[0].parts
    )


# ---------------------------------------------------------------------------
# utils._normalize_role
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message,expected_role",
    [
        (AIMessage(content="hi"), "assistant"),
        (AIMessageChunk(content="hi"), "assistant"),
        (HumanMessage(content="hi"), "user"),
        (HumanMessageChunk(content="hi"), "user"),
        (SystemMessage(content="hi"), "system"),
        (SystemMessageChunk(content="hi"), "system"),
        (ToolMessage(content="hi", tool_call_id="call_1"), "tool"),
        (ToolMessageChunk(content="hi", tool_call_id="call_1"), "tool"),
        (FunctionMessage(content="hi", name="f"), "tool"),
        (FunctionMessageChunk(content="hi", name="f"), "tool"),
    ],
)
def test_normalize_role_resolves_chunk_variants(message, expected_role):
    """Chunk classes report their class name as ``.type``
    (``AIMessageChunk.type == "AIMessageChunk"``), so they only resolve to a
    spec role when matched by class."""
    assert _normalize_role(message) == expected_role


@pytest.mark.parametrize(
    "message,expected_role",
    [
        (ChatMessage(content="hi", role="assistant"), "assistant"),
        (ChatMessage(content="hi", role="custom"), "custom"),
        (ChatMessageChunk(content="hi", role="custom"), "custom"),
    ],
)
def test_normalize_role_reads_the_chat_message_role(message, expected_role):
    """``ChatMessage`` keeps its speaker in ``role`` rather than in the class."""
    assert _normalize_role(message) == expected_role


def test_normalize_role_returns_none_for_unmapped_class():
    assert _normalize_role(RemoveMessage(id="abc")) is None


def test_chat_message_role_reaches_the_input_side():
    (message,) = to_input_messages([ChatMessage(content="hi", role="custom")])
    assert message.role == "custom"


# ---------------------------------------------------------------------------
# utils._media_part - LangChain multimodal image block parsing
# ---------------------------------------------------------------------------

_REAL_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00"
    b"\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc"
    b"\xf8\xcf\xc0\xf0\x1f\x00\x05\x05\x02\x00\xa1\r\xf7\xdf\x00\x00\x00"
    b"\x00IEND\xaeB`\x82"
)
_REAL_PNG_B64 = base64.b64encode(_REAL_PNG_BYTES).decode("ascii")


def test_media_part_openai_image_url_dict():
    item = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/a.png"},
    }
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/a.png"


def test_media_part_openai_image_url_string():
    item = {"type": "image_url", "image_url": "https://example.com/b.png"}
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/b.png"


def test_media_part_anthropic_base64_source_returns_blob():
    item = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "R0lGODlh",
        },
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.content == b"GIF89a"


def test_media_part_anthropic_base64_source_without_media_type():
    item = {
        "type": "image",
        "source": {"type": "base64", "data": "QUJD"},
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type is None
    assert part.content == b"ABC"


def test_media_part_base64_source_decodes_real_png():
    item = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": _REAL_PNG_B64,
        },
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.content == _REAL_PNG_BYTES


def test_media_part_anthropic_url_source_returns_uri():
    item = {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/c.png"},
    }
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/c.png"


def test_media_part_unrecognized_returns_none():
    assert _media_part({"type": "text", "text": "hi"}) is None
    assert _media_part({"type": "image_url", "image_url": {}}) is None
    assert (
        _media_part({"type": "image_url", "image_url": {"url": 123}}) is None
    )
    assert _media_part({"type": "image", "source": "nope"}) is None
    assert (
        _media_part({"type": "image", "source": {"type": "base64", "data": 5}})
        is None
    )
    assert (
        _media_part({"type": "image", "source": {"type": "url", "url": ""}})
        is None
    )


def test_media_part_malformed_base64_returns_none():
    item = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "not!valid!base64!",
        },
    }
    assert _media_part(item) is None


def test_media_part_openai_real_png_data_uri_returns_blob():
    item = {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{_REAL_PNG_B64}"},
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.content == _REAL_PNG_BYTES


def test_media_part_anthropic_real_png_source_returns_blob():
    item = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": _REAL_PNG_B64,
        },
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.content == _REAL_PNG_BYTES


def test_media_part_anthropic_real_png_corrupted_base64_returns_none():
    corrupted = _REAL_PNG_B64[:10] + "@@@@" + _REAL_PNG_B64[14:]
    item = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": corrupted,
        },
    }
    assert _media_part(item) is None


def test_media_part_real_png_url_source_returns_uri():
    item = {
        "type": "image",
        "source": {
            "type": "url",
            "url": "https://example.com/real-image.png",
        },
    }
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/real-image.png"


def test_media_part_standard_v1_base64_block_returns_blob():
    item = {
        "type": "image",
        "base64": _REAL_PNG_B64,
        "mime_type": "image/png",
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.content == _REAL_PNG_BYTES


def test_media_part_standard_v1_url_block_returns_uri():
    item = {"type": "image", "url": "https://example.com/a.png"}
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/a.png"


def test_media_part_standard_block_without_mime_type_returns_blob():
    part = _media_part({"type": "image", "base64": _REAL_PNG_B64})
    assert isinstance(part, BlobPart)
    assert part.mime_type is None
    assert part.content == _REAL_PNG_BYTES


def test_media_part_standard_v03_block_without_mime_type_returns_blob():
    part = _media_part(
        {"type": "image", "source_type": "base64", "data": _REAL_PNG_B64}
    )
    assert isinstance(part, BlobPart)
    assert part.mime_type is None


def test_media_part_non_dict_source_falls_through_to_standard_keys():
    """A non-dict ``source`` must not shadow a standard payload."""
    part = _media_part(
        {
            "type": "image",
            "source": "not-a-dict",
            "base64": _REAL_PNG_B64,
            "mime_type": "image/png",
        }
    )
    assert isinstance(part, BlobPart)
    assert part.content == _REAL_PNG_BYTES


def test_media_part_anthropic_source_takes_precedence_over_standard_keys():
    """Anthropic's ``source`` is checked before the standard top-level keys."""
    part = _media_part(
        {
            "type": "image",
            "source": {"type": "url", "url": "https://example.com/from.png"},
            "url": "https://example.com/ignored.png",
        }
    )
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/from.png"


def test_media_part_v03_url_source_type_does_not_fall_through_to_base64():
    """An explicit ``source_type`` pins the variant, even when it is broken."""
    part = _media_part(
        {
            "type": "image",
            "source_type": "url",
            "url": None,
            "base64": _REAL_PNG_B64,
        }
    )
    assert part is None


def test_media_part_standard_v03_base64_block_returns_blob():
    item = {
        "type": "image",
        "source_type": "base64",
        "data": _REAL_PNG_B64,
        "mime_type": "image/png",
    }
    part = _media_part(item)
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.content == _REAL_PNG_BYTES


def test_media_part_standard_v03_url_block_returns_uri():
    item = {
        "type": "image",
        "source_type": "url",
        "url": "https://example.com/b.png",
    }
    part = _media_part(item)
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/b.png"


def test_media_part_standard_block_corrupted_base64_returns_none():
    corrupted = _REAL_PNG_B64[:10] + "@@@@" + _REAL_PNG_B64[14:]
    assert (
        _media_part(
            {"type": "image", "base64": corrupted, "mime_type": "image/png"}
        )
        is None
    )


def test_media_part_standard_block_without_payload_returns_none():
    assert _media_part({"type": "image", "mime_type": "image/png"}) is None


@pytest.mark.parametrize(
    "block,expected,expected_value",
    [
        (
            {
                "type": "image",
                "base64": _REAL_PNG_B64,
                "mime_type": "image/png",
            },
            BlobPart,
            _REAL_PNG_BYTES,
        ),
        (
            {"type": "image", "url": "https://example.com/a.png"},
            UriPart,
            "https://example.com/a.png",
        ),
        (
            {
                "type": "image",
                "source_type": "base64",
                "data": _REAL_PNG_B64,
                "mime_type": "image/png",
            },
            BlobPart,
            _REAL_PNG_BYTES,
        ),
        (
            {
                "type": "image",
                "source_type": "url",
                "url": "https://e/b.png",
            },
            UriPart,
            "https://e/b.png",
        ),
        (
            {"type": "image", "source_type": "id", "id": "file-123"},
            FilePart,
            "file-123",
        ),
        (
            {"type": "image", "id": "file-456"},
            FilePart,
            "file-456",
        ),
        (
            {
                "type": "image",
                "source": {"type": "file", "file_id": "file-789"},
            },
            FilePart,
            "file-789",
        ),
    ],
)
def test_langchain_standard_image_blocks_are_captured(
    block, expected, expected_value
):
    messages = to_input_messages([HumanMessage(content=[block])])
    assert messages, "message dropped entirely - no parts extracted"
    part = next(p for p in messages[0].parts if isinstance(p, expected))
    assert part.modality == "image"
    assert _part_payload(part) == expected_value


@pytest.mark.parametrize(
    "block,expected,expected_value",
    [
        (
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{_REAL_PNG_B64}",
            },
            BlobPart,
            _REAL_PNG_BYTES,
        ),
        (
            {"type": "input_image", "image_url": "https://example.com/a.png"},
            UriPart,
            "https://example.com/a.png",
        ),
        (
            {
                "type": "input_image",
                "image_url": {"url": "https://example.com/a.png"},
            },
            UriPart,
            "https://example.com/a.png",
        ),
        (
            {"type": "input_image", "file_id": "file-123"},
            FilePart,
            "file-123",
        ),
    ],
)
def test_responses_api_input_image_blocks_are_captured(
    block, expected, expected_value
):
    messages = to_input_messages([HumanMessage(content=[block])])
    assert messages, "message dropped entirely - no parts extracted"
    part = next(p for p in messages[0].parts if isinstance(p, expected))
    assert part.modality == "image"
    assert _part_payload(part) == expected_value


def _part_payload(part):
    if isinstance(part, BlobPart):
        return part.content
    if isinstance(part, UriPart):
        return part.uri
    return part.file_id


def test_media_part_responses_api_input_image_base64_url():
    part = _media_part(
        {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{_REAL_PNG_B64}",
        }
    )
    assert isinstance(part, BlobPart)
    assert part.mime_type == "image/png"
    assert part.modality == "image"
    assert part.content == _REAL_PNG_BYTES


def test_media_part_responses_api_input_image_file_id_returns_file_part():
    # Provider-hosted image: no bytes and no URL, but the reference is still
    # worth recording.
    part = _media_part({"type": "input_image", "file_id": "file-123"})
    assert isinstance(part, FilePart)
    assert part.file_id == "file-123"
    assert part.modality == "image"
    assert part.mime_type is None


def test_media_part_anthropic_file_source_returns_file_part():
    part = _media_part(
        {
            "type": "image",
            "source": {
                "type": "file",
                "file_id": "file-789",
                "media_type": "image/png",
            },
        }
    )
    assert isinstance(part, FilePart)
    assert part.file_id == "file-789"
    assert part.mime_type == "image/png"


def test_media_part_anthropic_file_source_without_file_id_returns_none():
    assert _media_part({"type": "image", "source": {"type": "file"}}) is None


def test_responses_api_input_text_block_is_captured():
    messages = to_input_messages(
        [
            HumanMessage(
                content=[{"type": "input_text", "text": "what is this?"}]
            )
        ]
    )
    assert len(messages) == 1
    parts = messages[0].parts
    assert len(parts) == 1
    assert isinstance(parts[0], TextPart)
    assert parts[0].content == "what is this?"


def test_responses_api_output_text_block_is_captured():
    # langchain-openai accepts "output_text" on an assistant turn fed back in
    # as request input.
    messages = to_input_messages(
        [AIMessage(content=[{"type": "output_text", "text": "the answer"}])]
    )
    assert len(messages) == 1
    assert messages[0].role == "assistant"
    parts = messages[0].parts
    assert len(parts) == 1
    assert isinstance(parts[0], TextPart)
    assert parts[0].content == "the answer"


def test_message_survives_unconvertible_image_block():
    # An image block with no bytes, url, or file id has nothing to record.
    messages = to_input_messages(
        [HumanMessage(content=[{"type": "image", "detail": "high"}])]
    )
    assert messages, "message dropped entirely"
    assert messages[0].role == "user"
    assert messages[0].parts == []


def test_text_kept_when_image_block_is_unconvertible():
    messages = to_input_messages(
        [
            HumanMessage(
                content=[
                    {"type": "input_text", "text": "what is in this image?"},
                    {"type": "input_image", "detail": "high"},
                ]
            )
        ]
    )
    assert messages, "message dropped entirely"
    assert any(isinstance(p, TextPart) for p in messages[0].parts)


def test_message_with_only_unknown_blocks_is_kept():
    messages = to_input_messages(
        [HumanMessage(content=[{"type": "input_file", "file_id": "file-1"}])]
    )
    assert messages
    assert messages[0].parts == []


def test_empty_message_is_still_dropped():
    assert to_input_messages([HumanMessage(content="")]) == []
    assert to_input_messages([HumanMessage(content=[])]) == []


@pytest.mark.parametrize("content", [[""], ["", ""], [{}], ["", {}]])
def test_message_of_blank_blocks_is_dropped(content):
    # Blank blocks are empty content, not content we failed to convert.
    assert to_input_messages([HumanMessage(content=content)]) == []


def test_output_message_survives_unconvertible_blocks():
    # A dropped output message would also lose its finish_reason.
    messages = to_output_messages(
        [AIMessage(content=[{"type": "input_file", "file_id": "file-1"}])],
        finish_reason="stop",
    )
    assert messages
    assert messages[0].parts == []
    assert messages[0].finish_reason == "stop"


def test_empty_output_message_is_still_dropped():
    assert to_output_messages([AIMessage(content="")]) == []


def test_to_input_messages_extracts_image_part():
    image_url = "data:image/jpeg;base64,QUJD"
    content = [
        {"type": "text", "text": "What's in this image?"},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
    messages = to_input_messages([HumanMessage(content=content)])
    assert len(messages) == 1
    parts = messages[0].parts

    assert any(isinstance(p, BlobPart) for p in parts)
    blob = next(p for p in parts if isinstance(p, BlobPart))
    assert blob.mime_type == "image/jpeg"
    assert blob.content == b"ABC"


def test_instrumentor_shares_handler_across_callback_managers(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> None:
    from langchain_core.callbacks.manager import (
        AsyncCallbackManager,
        CallbackManager,
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        cm = CallbackManager([])
        sync_handlers = [
            h
            for h in cm.handlers
            if isinstance(h, OpenTelemetryLangChainCallbackHandler)
        ]
        assert len(sync_handlers) == 1
        assert sync_handlers[0].run_inline is False

        acm = AsyncCallbackManager([])
        async_handlers = [
            h
            for h in acm.handlers
            if isinstance(h, OpenTelemetryLangChainCallbackHandler)
        ]
        assert len(async_handlers) == 1
        assert sync_handlers[0] is async_handlers[0]
        assert async_handlers[0].run_inline is False


class _VertexFakeChatModel(FakeChatModel):
    def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "ls_provider": "vertexai",
            "ls_model_type": "chat",
            "ls_model_name": self.model_name,
        }


class _GoogleGenAIFakeChatModel(FakeChatModel):
    def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "ls_provider": "google_genai",
            "ls_model_type": "chat",
            "ls_model_name": self.model_name,
        }


def test_extract_token_usage_vertex_thinking_tokens():
    """Regression test for #1171: include excluded reasoning/thoughts tokens without double-counting."""
    from opentelemetry.instrumentation.genai.langchain.utils import (
        extract_token_usage,
    )

    # Vertex AI: output_tokens excludes reasoning, total_tokens = 10 + 5 + 30
    assert extract_token_usage(
        {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 45,
            "output_token_details": {"reasoning": 30},
        },
        provider="gcp.vertex_ai",
    ) == (10, 35)

    # Vertex AI streaming with tool_use_prompt_token_count (total > input + output + reasoning)
    assert extract_token_usage(
        {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 52,
            "output_token_details": {"reasoning": 30},
        },
        provider="gcp.vertex_ai",
    ) == (10, 35)

    # OpenAI / google-genai: output_tokens already includes reasoning
    assert extract_token_usage(
        {
            "input_tokens": 10,
            "output_tokens": 35,
            "total_tokens": 45,
            "output_token_details": {"reasoning": 30},
        }
    ) == (10, 35)

    # Raw Gemini/Vertex fallback: candidates_token_count + thoughts_token_count
    assert extract_token_usage(
        {
            "candidates_token_count": 5,
            "thoughts_token_count": 30,
        }
    ) == (None, 35)

    # Raw Gemini/Vertex thinking-only payload without candidates_token_count
    assert extract_token_usage(
        {
            "prompt_token_count": 100,
            "thoughts_token_count": 30,
        }
    ) == (100, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_fake_chat_model_vertex_thinking_tokens(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = _VertexFakeChatModel(
        responses=[
            AIMessage(
                content="hi",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 45,
                    "output_token_details": {"reasoning": 30},
                },
            )
        ]
    )
    if asynchronous:
        await model.ainvoke("Hello")
    else:
        model.invoke("Hello")
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_fake_chat_model_vertex_thinking_tokens_with_tool_use_prompt(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = _VertexFakeChatModel(
        responses=[
            AIMessage(
                content="hi",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 52,
                    "output_token_details": {"reasoning": 30},
                },
            )
        ],
        generation_info={
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 5,
                "thoughts_token_count": 30,
                "tool_use_prompt_token_count": 7,
                "total_token_count": 52,
            }
        },
    )
    if asynchronous:
        await model.ainvoke("Hello")
    else:
        model.invoke("Hello")
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_fake_chat_model_vertex_streaming_empty_raw_usage_with_tool_use_prompt(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = _VertexFakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(message=AIMessageChunk(content="hi")),
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    usage_metadata={
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 52,
                        "output_token_details": {"reasoning": 30},
                    },
                ),
                generation_info={"usage_metadata": {}},
            ),
        ],
    )
    if asynchronous:
        async for _ in model.astream("Hello"):
            pass
    else:
        for _ in model.stream("Hello"):
            pass
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 30


def test_google_genai_does_not_double_count_reasoning_with_tool_use_prompt(
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    # langchain-google-genai 4.3.0 already includes reasoning in output_tokens (5+30=35)
    # and omits tool-use prompt tokens (40) from input_tokens (10), with total_tokens=85.
    model = _GoogleGenAIFakeChatModel(
        responses=[
            AIMessage(
                content="ok",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 35,
                    "total_tokens": 85,
                    "output_token_details": {"reasoning": 30},
                },
            )
        ]
    )
    model.invoke("Hello")
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 30

    from opentelemetry.instrumentation.genai.langchain.utils import (
        extract_token_usage,
    )

    assert extract_token_usage(
        {
            "input_tokens": 10,
            "output_tokens": 35,
            "total_tokens": 85,
            "output_token_details": {"reasoning": 30},
        },
        provider="gcp.gen_ai",
    ) == (10, 35)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("usage_metadata", "raw_usage", "expected_input", "expected_output"),
    [
        pytest.param(
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            {"candidates_token_count": 7, "thoughts_token_count": 3},
            0,
            0,
            id="zero-totals",
        ),
        pytest.param(
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            {"candidates_token_count": 0, "thoughts_token_count": 3},
            0,
            0,
            id="zero-totals-zero-candidates",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
            {
                "prompt_token_count": 10,
                "candidates_token_count": 7,
                "thoughts_token_count": 3,
                "total_token_count": 10,
            },
            10,
            20,
            id="nonzero-mismatch",
        ),
    ],
)
async def test_same_generation_message_usage_precedes_raw_usage(
    asynchronous: bool,
    usage_metadata: dict[str, int],
    raw_usage: dict[str, int],
    expected_input: int,
    expected_output: int,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = _VertexFakeChatModel(
        responses=[AIMessage(content="hi", usage_metadata=usage_metadata)],
        generation_info={"usage_metadata": raw_usage},
    )
    if asynchronous:
        await model.ainvoke("Hello")
    else:
        model.invoke("Hello")
    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == expected_input
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == expected_output
    assert GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("tool_use_prompt_tokens", "total_tokens"),
    [(None, 45), (7, 52)],
    ids=["no_tool_use_prompt", "with_tool_use_prompt"],
)
async def test_raw_vertex_thoughts_records_reasoning_tokens_and_output_metric(
    asynchronous: bool,
    tool_use_prompt_tokens: int | None,
    total_tokens: int,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    raw_usage = {
        "prompt_token_count": 10,
        "candidates_token_count": 5,
        "thoughts_token_count": 30,
        "total_token_count": total_tokens,
    }
    if tool_use_prompt_tokens is not None:
        raw_usage["tool_use_prompt_token_count"] = tool_use_prompt_tokens
    model = _VertexFakeChatModel(
        responses=[
            AIMessage(
                content="hi",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": total_tokens,
                },
            )
        ],
        generation_info={"usage_metadata": raw_usage},
    )
    if asynchronous:
        await model.ainvoke("Hello")
    else:
        model.invoke("Hello")

    attrs = finished_chat(span_exporter).attributes
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
    assert attrs[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 30

    data = metric_reader.get_metrics_data()
    assert data is not None
    metrics_by_name = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    output_sums = [
        point.sum
        for point in metrics_by_name[
            "gen_ai.client.inference.operation.output_tokens"
        ].data.data_points
        if isinstance(point, HistogramDataPoint)
    ]
    assert output_sums == [35]
