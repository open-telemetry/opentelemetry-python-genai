# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""LangSmith-only middleware and @traceable runs must not detach callback spans."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypedDict
from unittest.mock import Mock

import langchain.agents
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.prompts import ChatPromptTemplate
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


def _langsmith_client(*, otel_exporter: object = None) -> Mock:
    # Setting otel_exporter explicitly prevents Mock from fabricating a truthy
    # exporter attribute on newer langsmith versions where that activates
    # LangSmith's own NonRecordingSpan context injection.
    client = Mock(spec=Client)
    client.otel_exporter = otel_exporter
    return client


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
@pytest.mark.parametrize("close_early", [False, True], ids=["drain", "close"])
@pytest.mark.parametrize("langsmith_mode", ["default", "otel"])
async def test_traceable_model_streaming(
    asynchronous: bool,
    close_early: bool,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    chunks = [
        ChatGenerationChunk(message=AIMessageChunk(content="hello ")),
        ChatGenerationChunk(
            message=AIMessageChunk(content="world"),
            generation_info={"finish_reason": "stop"},
        ),
    ]
    model = _AsyncStreamChatModel(
        responses=[AIMessage(content="hello world")],
        chunks=chunks,
    )

    @traceable
    def run_stream(text: str) -> str:
        stream = model.stream(text)
        try:
            if close_early:
                return str(next(stream).content)
            return "".join(str(chunk.content) for chunk in stream)
        finally:
            stream.close()

    @traceable
    async def arun_stream(text: str) -> str:
        astream = model.astream(text)
        try:
            if close_early:
                return str((await anext(astream)).content)
            return "".join([str(chunk.content) async for chunk in astream])
        finally:
            await astream.aclose()

    chain = RunnableLambda(run_stream, afunc=arun_stream).with_config(
        metadata={"otel_workflow_span": True, "workflow_name": "stream_wf"}
    )

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            output = await _invoke(chain, "hi", asynchronous)

    assert output == ("hello " if close_early else "hello world")
    request_span = finished_span(span_exporter, "request")
    workflow_span = finished_span(span_exporter, "invoke_workflow stream_wf")
    chat_span = finished_span(span_exporter, "chat test-model")
    assert workflow_span.parent == request_span.context
    assert chat_span.context.trace_id == request_span.context.trace_id
    assert chat_span.parent == workflow_span.context
    assert chat_span.status.status_code == StatusCode.UNSET


@pytest.mark.skipif(
    create_agent is None,
    reason="create_agent requires a newer langchain version",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("close_early", [False, True], ids=["drain", "close"])
@pytest.mark.parametrize("langsmith_mode", ["default", "otel"])
async def test_create_agent_middleware_streaming(
    asynchronous: bool,
    close_early: bool,
    langsmith_mode: str,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    assert create_agent is not None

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
        if close_early
        else _AsyncStreamChatModel(
            responses=[AIMessage(content="hello world")],
            chunks=chunks,
        )
    )
    agent = create_agent(
        model=model,
        tools=[next_step] if close_early else [],
        middleware=[_PassThrough()],
        name="stream_agent",
    )
    inputs = {"messages": [HumanMessage(content="hi")]}
    stream_mode = "updates" if close_early else "messages"

    with _tracing_ctx(langsmith_mode):
        with tracer_provider.get_tracer("app").start_as_current_span(
            "request"
        ):
            if asynchronous:
                astream = agent.astream(inputs, stream_mode=stream_mode)
                try:
                    if close_early:
                        assert await anext(astream)
                    else:
                        async for _ in astream:
                            pass
                finally:
                    await astream.aclose()
            else:
                stream = agent.stream(inputs, stream_mode=stream_mode)
                try:
                    if close_early:
                        assert next(stream)
                    else:
                        list(stream)
                finally:
                    stream.close()

    request_span = finished_span(span_exporter, "request")
    agent_span = finished_span(span_exporter, "invoke_agent stream_agent")
    chat_span = finished_span(span_exporter, "chat test-model")
    assert agent_span.parent == request_span.context
    assert chat_span.context.trace_id == request_span.context.trace_id
    assert chat_span.parent == agent_span.context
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


def test_import_does_not_eagerly_import_langsmith() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, langchain_core.callbacks; "
                "loaded_by_langchain = 'langsmith' in sys.modules; "
                "import opentelemetry.instrumentation.genai.langchain; "
                "assert loaded_by_langchain or 'langsmith' not in sys.modules"
            ),
        ],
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
