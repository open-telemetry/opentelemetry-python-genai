# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""LangSmith-only middleware and @traceable runs must not detach callback spans."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import subprocess
import sys
import textwrap
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, TypedDict
from unittest.mock import Mock

import langchain.agents
import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.documents import Document
from langchain_core.language_models.llms import LLM
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk, GenerationChunk
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool, tool
from langgraph.graph import END, START, StateGraph
from langsmith import Client, traceable, tracing_context
from tests._api import (
    FakeChatModel,
    FakeRetriever,
    assert_agent_counts,
    finished_span,
)
from tests._api import invoke as _invoke

from opentelemetry.instrumentation.genai.langchain import (
    LangChainInstrumentor,
)
from opentelemetry.instrumentation.genai.langchain import (
    invocation_manager as invocation_manager_module,
)
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode

create_agent = getattr(langchain.agents, "create_agent", None)
if create_agent is not None:
    from langchain.agents.middleware import AgentMiddleware

    class _PassThrough(AgentMiddleware[Any, Any, Any]):
        def wrap_model_call(
            self, request: Any, handler: Callable[..., Any]
        ) -> Any:
            return handler(request)

        async def awrap_model_call(
            self, request: Any, handler: Callable[..., Awaitable[Any]]
        ) -> Any:
            return await handler(request)

        def wrap_tool_call(
            self, request: Any, handler: Callable[..., Any]
        ) -> Any:
            return handler(request)

        async def awrap_tool_call(
            self, request: Any, handler: Callable[..., Awaitable[Any]]
        ) -> Any:
            return await handler(request)

    class _OuterPassThrough(_PassThrough):
        pass


class _WorkflowState(TypedDict):
    answer: str


class _AsyncStreamChatModel(FakeChatModel):
    async def _astream(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages, stop, run_manager, **kwargs):
            await asyncio.sleep(0)
            yield chunk


class _FakeTextLLM(LLM):
    model_name: str = "test-llm"
    response: str = "hello"
    chunks: list[GenerationChunk] | None = None
    error: Exception | None = None
    stream_error: Exception | None = None

    @property
    def _llm_type(self) -> str:
        return "fake-text-llm"

    @property
    def _identifying_params(self) -> dict[str, object]:
        return {"model_name": self.model_name}

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        if self.error is not None:
            raise self.error
        return self.response

    async def _acall(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        return self.response

    def _stream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        if self.error is not None:
            raise self.error
        chunks = (
            self.chunks
            if self.chunks is not None
            else [
                GenerationChunk(
                    text=self.response,
                    generation_info={"finish_reason": "stop"},
                )
            ]
        )
        for chunk in chunks:
            if run_manager is not None:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
        if self.stream_error is not None:
            raise self.stream_error

    async def _astream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        if self.error is not None:
            raise self.error
        chunks = (
            self.chunks
            if self.chunks is not None
            else [
                GenerationChunk(
                    text=self.response,
                    generation_info={"finish_reason": "stop"},
                )
            ]
        )
        for chunk in chunks:
            await asyncio.sleep(0)
            if run_manager is not None:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
        if self.stream_error is not None:
            raise self.stream_error


def _langsmith_client(*, otel_exporter: object = None) -> Mock:
    # Setting otel_exporter explicitly prevents Mock from fabricating a truthy
    # exporter attribute on newer langsmith versions where that activates
    # LangSmith's own NonRecordingSpan context injection.
    client = Mock(spec=Client)
    client.otel_exporter = otel_exporter
    return client


async def _drain_background_tasks() -> None:
    # Let LangGraph's cancelled node tasks and Python's async-generator
    # finalizer tasks finish their error callbacks before checking spans.
    for _ in range(5):
        await asyncio.sleep(0)
        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        if not pending:
            return
        await asyncio.wait_for(
            asyncio.gather(*pending, return_exceptions=True), timeout=5
        )


def _tracing_ctx(langsmith_mode: str) -> Any:
    if langsmith_mode == "off":
        return tracing_context(enabled=False, client=_langsmith_client())
    if langsmith_mode == "default":
        return tracing_context(enabled=True, client=_langsmith_client())
    return tracing_context(
        enabled=True, client=_langsmith_client(otel_exporter=Mock())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("langsmith_mode", ["off", "default", "otel"])
async def test_traceable_preserves_parent_and_prompt_context(
    asynchronous: bool,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(responses=[AIMessage(content="hello")])
    retriever = FakeRetriever(documents=[Document(page_content="doc", id="1")])
    prompt = ChatPromptTemplate.from_messages(
        [("human", "Hello {name}")]
    ).with_config(metadata={"prompt_name": "greeting"})

    @tool
    def helper_tool() -> str:
        """Return a helper value."""
        return "ok"

    def custom_work(_value: str) -> str:
        with tracer_provider.get_tracer("app").start_as_current_span(
            "custom_step"
        ):
            return "ok"

    async def acustom_work(_value: str) -> str:
        with tracer_provider.get_tracer("app").start_as_current_span(
            "custom_step"
        ):
            return "ok"

    custom_runnable = RunnableLambda(custom_work, afunc=acustom_work)

    # Invoke chain, tool, retriever, and model directly inside @traceable so
    # every callback start hook receives the LangSmith-only parent_run_id on
    # both oldest and latest LangChain versions.
    @traceable
    def wrapped_step(msgs: Any) -> Any:
        custom_runnable.invoke("x")
        helper_tool.invoke({})
        retriever.invoke("query")
        return model.invoke(msgs)

    @traceable
    async def awrapped_step(msgs: Any) -> Any:
        await custom_runnable.ainvoke("x")
        await helper_tool.ainvoke({})
        await retriever.ainvoke("query")
        return await model.ainvoke(msgs)

    chain = (
        prompt | RunnableLambda(wrapped_step, afunc=awrapped_step)
    ).with_config(metadata={"otel_workflow_span": True, "workflow_name": "wf"})

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            result = await _invoke(chain, {"name": "Ada"}, asynchronous)
    assert result.content == "hello"

    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(span_exporter, "invoke_workflow wf")
    custom_span = finished_span(span_exporter, "custom_step")
    tool_span = finished_span(span_exporter, "execute_tool helper_tool")
    retrieval_span = finished_span(span_exporter, "retrieval")
    chat_span = finished_span(span_exporter, "chat test-model")

    assert workflow_span.parent == request_span.context
    for child in (custom_span, tool_span, retrieval_span, chat_span):
        assert child.context.trace_id == request_span.context.trace_id
        assert child.parent == workflow_span.context
    assert (
        chat_span.attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME]
        == "greeting"
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert chat_span.attributes["gen_ai.prompt.variables"] == {
            "name": "Ada"
        }
    else:
        assert "gen_ai.prompt.variables" not in chat_span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("workflow_kind", ["metadata", "state_graph"])
async def test_outer_traceable_preserves_top_level_workflow_span(
    asynchronous: bool,
    workflow_kind: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(responses=[AIMessage(content="hello")])
    if workflow_kind == "metadata":
        workflow: Any = RunnableLambda(
            lambda text: model.invoke(text),
            afunc=lambda text: model.ainvoke(text),
        ).with_config(
            metadata={"otel_workflow_span": True, "workflow_name": "outer_wf"}
        )
        workflow_input: Any = "hi"
        expected_workflow_name = "invoke_workflow outer_wf"
    else:
        graph = StateGraph(_WorkflowState)

        def call_model(_state: _WorkflowState) -> _WorkflowState:
            return {"answer": str(model.invoke("hi").content)}

        async def acall_model(_state: _WorkflowState) -> _WorkflowState:
            return {"answer": str((await model.ainvoke("hi")).content)}

        graph.add_node("run", RunnableLambda(call_model, afunc=acall_model))
        graph.add_edge(START, "run")
        graph.add_edge("run", END)
        workflow = graph.compile()
        workflow_input = {"answer": ""}
        expected_workflow_name = "invoke_workflow"

    @traceable
    def inner_entry() -> Any:
        return workflow.invoke(workflow_input)

    @traceable
    def outer_entry() -> Any:
        return inner_entry()

    @traceable
    async def ainner_entry() -> Any:
        return await workflow.ainvoke(workflow_input)

    @traceable
    async def aouter_entry() -> Any:
        return await ainner_entry()

    with _tracing_ctx("default"):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if asynchronous:
                await aouter_entry()
            else:
                outer_entry()

    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(span_exporter, expected_workflow_name)
    chat_span = finished_span(span_exporter, "chat test-model")
    assert workflow_span.context.trace_id == request_span.context.trace_id
    assert workflow_span.parent == request_span.context
    assert chat_span.context.trace_id == request_span.context.trace_id
    assert chat_span.parent == workflow_span.context


@pytest.mark.skipif(
    create_agent is None,
    reason="create_agent requires a newer langchain version",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("langsmith_mode", ["off", "default", "otel"])
@pytest.mark.parametrize(
    "nested_middleware", [False, True], ids=["single_mw", "nested_mw"]
)
async def test_create_agent_middleware_parents_and_call_counts(
    asynchronous: bool,
    langsmith_mode: str,
    nested_middleware: bool,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    assert create_agent is not None
    middleware = (
        [_OuterPassThrough(), _PassThrough()]
        if nested_middleware
        else [_PassThrough()]
    )
    retriever = FakeRetriever(documents=[Document(page_content="doc", id="1")])

    @tool
    def leaf_tool() -> str:
        """Return a leaf value."""
        return "leaf"

    subagent = create_agent(
        model=FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "leaf_tool", "args": {}, "id": "s1"}],
                ),
                AIMessage(content="sub_done"),
            ],
            model_name="sub-model",
        ),
        tools=[leaf_tool],
        middleware=middleware,
        name="subagent",
    )

    @traceable
    def delegate() -> str:
        """Delegate to a nested agent through a LangSmith-only run."""
        retriever.invoke("query")
        subagent.invoke({"messages": [HumanMessage(content="hi")]})
        return "hello"

    @traceable
    async def adelegate() -> str:
        """Delegate asynchronously to a nested agent."""
        await retriever.ainvoke("query")
        await subagent.ainvoke({"messages": [HumanMessage(content="hi")]})
        return "hello"

    agent = create_agent(
        model=FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "delegate", "args": {}, "id": "o1"}],
                ),
                AIMessage(content="done"),
            ],
            model_name="outer-model",
        ),
        tools=[StructuredTool.from_function(delegate, coroutine=adelegate)],
        middleware=middleware,
        name="outer_agent",
    )

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            result = await _invoke(
                agent, {"messages": [HumanMessage(content="hi")]}, asynchronous
            )
    assert result["messages"][-1].content == "done"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 10
    request_span = finished_span(span_exporter, "request")
    outer_span = finished_span(span_exporter, "invoke_agent outer_agent")
    delegate_span = finished_span(span_exporter, "execute_tool delegate")
    retrieval_span = finished_span(span_exporter, "retrieval")
    subagent_span = finished_span(span_exporter, "invoke_agent subagent")
    leaf_span = finished_span(span_exporter, "execute_tool leaf_tool")

    for span in spans:
        assert span.context.trace_id == request_span.context.trace_id

    assert outer_span.parent == request_span.context
    assert delegate_span.parent == outer_span.context
    assert (
        delegate_span.attributes[gen_ai_attributes.GEN_AI_AGENT_NAME]
        == "outer_agent"
    )
    assert retrieval_span.parent == delegate_span.context
    assert subagent_span.parent == delegate_span.context
    assert leaf_span.parent == subagent_span.context
    assert (
        leaf_span.attributes[gen_ai_attributes.GEN_AI_AGENT_NAME] == "subagent"
    )

    outer_chats = [s for s in spans if s.name == "chat outer-model"]
    sub_chats = [s for s in spans if s.name == "chat sub-model"]
    assert len(outer_chats) == 2
    assert len(sub_chats) == 2
    assert all(s.parent == outer_span.context for s in outer_chats)
    assert all(s.parent == subagent_span.context for s in sub_chats)

    assert_agent_counts(
        metric_reader, {"outer_agent": (2, 1), "subagent": (2, 1)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("langsmith_mode", ["off", "default", "otel"])
@pytest.mark.parametrize("fail", [False, True], ids=["ok", "error"])
async def test_traceable_text_completion(
    asynchronous: bool,
    langsmith_mode: str,
    fail: bool,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    error = RuntimeError("completion failed")
    llm = _FakeTextLLM(error=error if fail else None)
    prompt = PromptTemplate.from_template("Hello {name}").with_config(
        metadata={"prompt_name": "greeting"}
    )

    @traceable
    def wrapped_step(prompt_value: Any) -> str:
        return llm.invoke(prompt_value)

    @traceable
    async def awrapped_step(prompt_value: Any) -> str:
        return await llm.ainvoke(prompt_value)

    chain = (
        prompt | RunnableLambda(wrapped_step, afunc=awrapped_step)
    ).with_config(
        metadata={"otel_workflow_span": True, "workflow_name": "text_wf"}
    )

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if fail:
                with pytest.raises(RuntimeError) as raised:
                    await _invoke(chain, {"name": "Ada"}, asynchronous)
                assert raised.value is error
            else:
                result = await _invoke(chain, {"name": "Ada"}, asynchronous)
                assert result == "hello"

    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(span_exporter, "invoke_workflow text_wf")
    llm_span = finished_span(span_exporter, "text_completion test-llm")

    assert workflow_span.parent == request_span.context
    assert llm_span.context.trace_id == request_span.context.trace_id
    assert llm_span.parent == workflow_span.context
    assert (
        llm_span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
        == gen_ai_attributes.GenAiOperationNameValues.TEXT_COMPLETION.value
    )
    assert (
        llm_span.attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME] == "greeting"
    )
    if fail:
        assert workflow_span.status.status_code == StatusCode.ERROR
        assert (
            workflow_span.attributes[error_attributes.ERROR_TYPE]
            == "RuntimeError"
        )
        assert llm_span.status.status_code == StatusCode.ERROR
        assert (
            llm_span.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
        )
        assert (
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in llm_span.attributes
        )
    else:
        assert workflow_span.status.status_code == StatusCode.UNSET
        assert llm_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in llm_span.attributes

    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert llm_span.attributes["gen_ai.prompt.variables"] == {
            "name": "Ada"
        }
        assert llm_span.attributes[
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES
        ] == (
            {
                "role": "user",
                "parts": ({"type": "text", "content": "Hello Ada"},),
            },
        )
        if not fail:
            assert llm_span.attributes[
                gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES
            ] == (
                {
                    "role": "assistant",
                    "parts": ({"type": "text", "content": "hello"},),
                },
            )
    else:
        assert "gen_ai.prompt.variables" not in llm_span.attributes
        assert (
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in llm_span.attributes
        )
        assert (
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in llm_span.attributes
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("langsmith_mode", ["off", "default", "otel"])
async def test_traceable_retriever_error(
    asynchronous: bool,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    error = RuntimeError("retrieval failed")
    retriever = FakeRetriever(error=error)

    @traceable
    def wrapped_step(query: str) -> Any:
        return retriever.invoke(query)

    @traceable
    async def awrapped_step(query: str) -> Any:
        return await retriever.ainvoke(query)

    chain = RunnableLambda(wrapped_step, afunc=awrapped_step).with_config(
        metadata={"otel_workflow_span": True, "workflow_name": "retriever_wf"}
    )

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            with pytest.raises(RuntimeError) as raised:
                await _invoke(chain, "query", asynchronous)
            assert raised.value is error

    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(
        span_exporter, "invoke_workflow retriever_wf"
    )
    retrieval_span = finished_span(span_exporter, "retrieval")

    assert workflow_span.parent == request_span.context
    assert workflow_span.status.status_code == StatusCode.ERROR
    assert (
        workflow_span.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
    )
    assert retrieval_span.context.trace_id == request_span.context.trace_id
    assert retrieval_span.parent == workflow_span.context
    assert retrieval_span.status.status_code == StatusCode.ERROR
    assert (
        retrieval_span.attributes[error_attributes.ERROR_TYPE]
        == "RuntimeError"
    )
    assert (
        retrieval_span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
        == gen_ai_attributes.GenAiOperationNameValues.RETRIEVAL.value
    )
    assert (
        gen_ai_attributes.GEN_AI_RETRIEVAL_DOCUMENTS
        not in retrieval_span.attributes
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert (
            retrieval_span.attributes[
                gen_ai_attributes.GEN_AI_RETRIEVAL_QUERY_TEXT
            ]
            == "query"
        )
    else:
        assert (
            gen_ai_attributes.GEN_AI_RETRIEVAL_QUERY_TEXT
            not in retrieval_span.attributes
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_kind", ["chat", "text_completion"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "ending",
    ["drain", "close", "provider_error", "caller_close", "caller_drop"],
)
@pytest.mark.parametrize("langsmith_mode", ["default", "otel"])
async def test_traceable_model_streaming(
    model_kind: str,
    asynchronous: bool,
    ending: str,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    provider_error = ConnectionError("stream failed")
    caller_error = ValueError("caller aborted")
    if model_kind == "chat":
        model: Any = _AsyncStreamChatModel(
            responses=[AIMessage(content="hello world")],
            chunks=[
                ChatGenerationChunk(message=AIMessageChunk(content="hello ")),
                ChatGenerationChunk(
                    message=AIMessageChunk(content="world"),
                    generation_info={"finish_reason": "stop"},
                ),
            ],
            stream_error=provider_error
            if ending == "provider_error"
            else None,
        )
        expected_span_name = "chat test-model"
        expected_operation = (
            gen_ai_attributes.GenAiOperationNameValues.CHAT.value
        )
    else:
        model = _FakeTextLLM(
            response="hello world",
            chunks=[
                GenerationChunk(text="hello "),
                GenerationChunk(
                    text="world", generation_info={"finish_reason": "stop"}
                ),
            ],
            stream_error=provider_error
            if ending == "provider_error"
            else None,
        )
        expected_span_name = "text_completion test-llm"
        expected_operation = (
            gen_ai_attributes.GenAiOperationNameValues.TEXT_COMPLETION.value
        )

    def chunk_text(chunk: Any) -> str:
        return chunk if isinstance(chunk, str) else str(chunk.content)

    @traceable
    def run_stream(text: str) -> str:
        stream = model.stream(text)
        if ending == "caller_close":
            with contextlib.closing(stream):
                assert chunk_text(next(stream)) == "hello "
                raise caller_error
        if ending == "caller_drop":
            for chunk in stream:
                assert chunk_text(chunk) == "hello "
                raise caller_error
            return ""
        with contextlib.closing(stream):
            if ending == "close":
                return chunk_text(next(stream))
            return "".join(chunk_text(chunk) for chunk in stream)

    @traceable
    async def arun_stream(text: str) -> str:
        astream = model.astream(text)
        if ending == "caller_close":
            async with contextlib.aclosing(astream):
                assert chunk_text(await anext(astream)) == "hello "
                raise caller_error
        if ending == "caller_drop":
            async for chunk in astream:
                assert chunk_text(chunk) == "hello "
                raise caller_error
            return ""
        async with contextlib.aclosing(astream):
            if ending == "close":
                return chunk_text(await anext(astream))
            return "".join([chunk_text(chunk) async for chunk in astream])

    chain = RunnableLambda(run_stream, afunc=arun_stream).with_config(
        metadata={"otel_workflow_span": True, "workflow_name": "stream_wf"}
    )

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if ending == "provider_error":
                with pytest.raises(ConnectionError) as raised:
                    await _invoke(chain, "hi", asynchronous)
                assert raised.value is provider_error
            elif ending in ("caller_close", "caller_drop"):
                with pytest.raises(ValueError) as raised:
                    await _invoke(chain, "hi", asynchronous)
                assert raised.value is caller_error
                if ending == "caller_drop":
                    # Release frame references held by the traceback so GC can
                    # finalize the dropped stream, matching post-handler cleanup.
                    traceback.clear_frames(raised.tb)
                    del raised
                    gc.collect()
                    if asynchronous:
                        await _drain_background_tasks()
            else:
                output = await _invoke(chain, "hi", asynchronous)
                assert output == (
                    "hello " if ending == "close" else "hello world"
                )

    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(span_exporter, "invoke_workflow stream_wf")
    model_span = finished_span(span_exporter, expected_span_name)
    assert workflow_span.parent == request_span.context
    assert model_span.context.trace_id == request_span.context.trace_id
    assert model_span.parent == workflow_span.context
    assert (
        model_span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
        == expected_operation
    )
    assert (
        model_span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    )

    if ending == "drain":
        assert workflow_span.status.status_code == StatusCode.UNSET
        assert model_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in model_span.attributes
        assert model_span.attributes[
            gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("stop",)
    elif ending == "close":
        assert workflow_span.status.status_code == StatusCode.UNSET
        assert model_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in model_span.attributes
    elif ending == "provider_error":
        assert workflow_span.status.status_code == StatusCode.ERROR
        assert (
            workflow_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
        assert model_span.status.status_code == StatusCode.ERROR
        assert (
            model_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
    elif ending == "caller_close":
        assert workflow_span.status.status_code == StatusCode.ERROR
        assert (
            workflow_span.attributes[error_attributes.ERROR_TYPE]
            == "ValueError"
        )
        assert model_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in model_span.attributes
    else:
        assert workflow_span.status.status_code == StatusCode.ERROR
        assert (
            workflow_span.attributes[error_attributes.ERROR_TYPE]
            == "ValueError"
        )
        assert model_span.status.status_code == StatusCode.ERROR
        assert model_span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"

    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert model_span.attributes[
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES
        ] == (
            {
                "role": "user",
                "parts": ({"type": "text", "content": "hi"},),
            },
        )
        if ending == "drain":
            expected_output: dict[str, Any] = {
                "role": "assistant",
                "parts": ({"type": "text", "content": "hello world"},),
            }
            if model_kind == "chat":
                expected_output["finish_reason"] = "stop"
            assert model_span.attributes[
                gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES
            ] == (expected_output,)
    else:
        assert (
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES
            not in model_span.attributes
        )
        assert (
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES
            not in model_span.attributes
        )


@pytest.mark.skipif(
    create_agent is None,
    reason="create_agent requires a newer langchain version",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "ending",
    ["drain", "close", "provider_error", "caller_close", "caller_drop"],
)
@pytest.mark.parametrize("langsmith_mode", ["default", "otel"])
async def test_create_agent_middleware_streaming(
    asynchronous: bool,
    ending: str,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    assert create_agent is not None
    provider_error = ConnectionError("middleware stream failed")
    caller_error = ValueError("middleware caller aborted")

    @tool
    def next_step() -> str:
        """Perform the follow-up tool step."""
        return "42"

    chunks = [
        ChatGenerationChunk(message=AIMessageChunk(content="hello ")),
        ChatGenerationChunk(
            message=AIMessageChunk(content="world"),
            generation_info={"finish_reason": "stop"},
        ),
    ]
    model = (
        FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "next_step", "args": {}, "id": "c1"}],
                ),
                AIMessage(content="done"),
            ]
        )
        if ending == "close"
        else _AsyncStreamChatModel(
            responses=[AIMessage(content="hello world")],
            chunks=chunks,
            stream_error=provider_error
            if ending == "provider_error"
            else None,
        )
    )
    agent = create_agent(
        model=model,
        tools=[next_step] if ending == "close" else [],
        middleware=[_PassThrough()],
        name="stream_agent",
    )
    inputs = {"messages": [HumanMessage(content="hi")]}
    stream_mode = "updates" if ending == "close" else "messages"

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if ending == "provider_error":
                with pytest.raises(ConnectionError) as raised:
                    if asynchronous:
                        async for _ in agent.astream(
                            inputs, stream_mode=stream_mode
                        ):
                            pass
                    else:
                        list(agent.stream(inputs, stream_mode=stream_mode))
                assert raised.value is provider_error
            elif ending == "caller_close":
                with pytest.raises(ValueError) as raised:
                    if asynchronous:
                        async with contextlib.aclosing(
                            agent.astream(inputs, stream_mode=stream_mode)
                        ) as astream:
                            assert await anext(astream)
                            raise caller_error
                    else:
                        with contextlib.closing(
                            agent.stream(inputs, stream_mode=stream_mode)
                        ) as stream:
                            assert next(stream)
                            raise caller_error
                assert raised.value is caller_error
                if asynchronous:
                    await _drain_background_tasks()
            elif ending == "caller_drop":
                with pytest.raises(ValueError) as raised:
                    if asynchronous:
                        astream = agent.astream(
                            inputs, stream_mode=stream_mode
                        )
                        async for _ in astream:
                            raise caller_error
                    else:
                        stream = agent.stream(inputs, stream_mode=stream_mode)
                        for _ in stream:
                            raise caller_error
                assert raised.value is caller_error
                traceback.clear_frames(raised.tb)
                if asynchronous:
                    del astream
                else:
                    del stream
                del raised
                gc.collect()
                if asynchronous:
                    await _drain_background_tasks()
            elif asynchronous:
                async with contextlib.aclosing(
                    agent.astream(inputs, stream_mode=stream_mode)
                ) as astream:
                    if ending == "close":
                        assert await anext(astream)
                    else:
                        async for _ in astream:
                            pass
            else:
                with contextlib.closing(
                    agent.stream(inputs, stream_mode=stream_mode)
                ) as stream:
                    if ending == "close":
                        assert next(stream)
                    else:
                        list(stream)

    request_span = finished_span(span_exporter, "request")
    agent_span = finished_span(span_exporter, "invoke_agent stream_agent")
    chat_span = finished_span(span_exporter, "chat test-model")
    assert agent_span.parent == request_span.context
    assert chat_span.context.trace_id == request_span.context.trace_id
    assert chat_span.parent == agent_span.context
    if ending == "drain":
        assert agent_span.status.status_code == StatusCode.UNSET
        assert chat_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in chat_span.attributes
    elif ending == "provider_error":
        assert agent_span.status.status_code == StatusCode.ERROR
        assert (
            agent_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
        assert chat_span.status.status_code == StatusCode.ERROR
        assert (
            chat_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
    elif ending in ("caller_close", "caller_drop"):
        assert agent_span.status.status_code == StatusCode.ERROR
        assert agent_span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"
        if asynchronous:
            assert chat_span.status.status_code == StatusCode.ERROR
            assert (
                chat_span.attributes[error_attributes.ERROR_TYPE]
                == "asyncio.exceptions.CancelledError"
            )
        else:
            assert chat_span.status.status_code == StatusCode.UNSET
            assert error_attributes.ERROR_TYPE not in chat_span.attributes
    assert_agent_counts(metric_reader, {"stream_agent": (1, 0)})


@pytest.mark.skipif(
    create_agent is None,
    reason="create_agent requires a newer langchain version",
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "asynchronous"),
    [
        pytest.param("model", False, id="model-sync"),
        pytest.param("model", True, id="model-async"),
        pytest.param("tool", False, id="tool-sync"),
        pytest.param("tool", True, id="tool-async"),
        pytest.param("cancel", True, id="tool-cancel"),
    ],
)
async def test_create_agent_middleware_errors_and_cancellation(
    failure: str,
    asynchronous: bool,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    assert create_agent is not None
    error = RuntimeError("middleware call failed")
    started = asyncio.Event()

    @traceable
    def failing_tool() -> str:
        """Fail synchronously."""
        raise error

    @traceable
    async def afailing_tool() -> str:
        """Fail or wait for cancellation asynchronously."""
        if failure == "cancel":
            started.set()
            await asyncio.sleep(60)
        raise error

    wrapped_tool = StructuredTool.from_function(
        func=failing_tool,
        coroutine=afailing_tool,
        name="failing_tool",
        description="Failing tool.",
    )
    model = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "failing_tool", "args": {}, "id": "err1"}
                ],
            ),
            AIMessage(content="done"),
        ],
        error=error if failure == "model" else None,
    )
    agent = create_agent(
        model=model,
        tools=[wrapped_tool],
        middleware=[_PassThrough()],
        name="err_agent",
    )
    inputs = {"messages": [HumanMessage(content="hi")]}

    with _tracing_ctx("otel"):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if failure == "cancel":

                async def run_agent() -> None:
                    await agent.ainvoke(inputs)

                task = asyncio.create_task(run_agent())
                await asyncio.wait_for(started.wait(), 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
            else:
                with pytest.raises(RuntimeError) as raised:
                    await _invoke(agent, inputs, asynchronous)
                assert raised.value is error

    request_span = finished_span(span_exporter, "request")
    agent_span = finished_span(span_exporter, "invoke_agent err_agent")
    chat_span = finished_span(span_exporter, "chat test-model")
    assert agent_span.parent == request_span.context
    assert agent_span.status.status_code == StatusCode.ERROR
    assert chat_span.context.trace_id == request_span.context.trace_id
    assert chat_span.parent == agent_span.context

    expected_error_type = (
        "asyncio.exceptions.CancelledError"
        if failure == "cancel"
        else "RuntimeError"
    )
    assert agent_span.attributes[error_attributes.ERROR_TYPE] == (
        expected_error_type
    )
    if failure == "model":
        assert chat_span.status.status_code == StatusCode.ERROR
        assert (
            chat_span.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
        )
        assert_agent_counts(metric_reader, {"err_agent": (1, 0)})
    else:
        tool_span = finished_span(span_exporter, "execute_tool failing_tool")
        assert tool_span.context.trace_id == request_span.context.trace_id
        assert tool_span.parent == agent_span.context
        assert (
            tool_span.attributes[gen_ai_attributes.GEN_AI_AGENT_NAME]
            == "err_agent"
        )
        assert tool_span.status.status_code == StatusCode.ERROR
        assert tool_span.attributes[error_attributes.ERROR_TYPE] == (
            expected_error_type
        )
        assert_agent_counts(metric_reader, {"err_agent": (1, 1)})


@pytest.mark.parametrize(
    "preload_langsmith", [False, True], ids=["fresh", "cached"]
)
def test_import_does_not_eagerly_import_langsmith(
    preload_langsmith: bool,
) -> None:
    script = textwrap.dedent(
        """
        import builtins
        import importlib
        import importlib.util
        import sys

        if PRELOAD:
            import langsmith.run_helpers

        INST_PREFIX = "opentelemetry.instrumentation.genai.langchain"
        SKIP_PREFIXES = ("importlib", "_frozen_importlib", "wrapt")
        blocked = []
        real_import = builtins.__import__
        real_import_module = importlib.import_module


        def is_instrumentation(module_name):
            return isinstance(module_name, str) and (
                module_name == INST_PREFIX
                or module_name.startswith(f"{INST_PREFIX}.")
            )


        def is_skipped(module_name):
            return isinstance(module_name, str) and any(
                module_name == prefix or module_name.startswith(f"{prefix}.")
                for prefix in SKIP_PREFIXES
            )


        def is_langsmith(target):
            return target == "langsmith" or target.startswith("langsmith.")


        def originating_module():
            frame = sys._getframe(2)
            while frame is not None:
                module_name = frame.f_globals.get("__name__")
                if not is_skipped(module_name):
                    return module_name
                frame = frame.f_back
            return None


        def guarded_import(
            name, globals=None, locals=None, fromlist=(), level=0
        ):
            target = name
            if level and isinstance(globals, dict):
                package = globals.get("__package__") or ""
                if package:
                    target = importlib.util.resolve_name(
                        "." * level + name, package
                    )
            if is_langsmith(target):
                caller = (
                    globals.get("__name__")
                    if isinstance(globals, dict)
                    else None
                )
                if not isinstance(caller, str) or is_skipped(caller):
                    caller = originating_module()
                if is_instrumentation(caller):
                    blocked.append((caller, target))
            return real_import(name, globals, locals, fromlist, level)


        def guarded_import_module(name, package=None):
            target = (
                importlib.util.resolve_name(name, package)
                if name.startswith(".") and package
                else name
            )
            if is_langsmith(target):
                caller = originating_module()
                if is_instrumentation(caller):
                    blocked.append((caller, target))
            return real_import_module(name, package)


        builtins.__import__ = guarded_import
        importlib.import_module = guarded_import_module

        import opentelemetry.instrumentation.genai.langchain as pkg

        assert not blocked, (
            f"Instrumentation eagerly imported langsmith: {blocked}"
        )
        instrumentor = pkg.LangChainInstrumentor()
        instrumentor.instrument()
        instrumentor.uninstrument()
        assert not blocked, (
            f"instrument() eagerly imported langsmith: {blocked}"
        )
        """
    ).replace("PRELOAD", repr(preload_langsmith))
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_uninstrumented_traceable_does_not_lookup_run_tree(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider)
    instrumentor.uninstrument()

    lookup = Mock()
    monkeypatch.setattr(
        invocation_manager_module, "_get_current_run_tree", lookup
    )
    model = FakeChatModel(responses=[AIMessage(content="hello")])

    @traceable
    def run_model(text: str) -> Any:
        return model.invoke(text)

    with _tracing_ctx("otel"):
        RunnableLambda(run_model).invoke("hi")

    assert not span_exporter.get_finished_spans()
    lookup.assert_not_called()
