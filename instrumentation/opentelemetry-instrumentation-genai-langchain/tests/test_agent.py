# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Agent telemetry exercised through LangChain's public APIs, without network calls."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, create_react_agent
from openai import OpenAI
from tests._api import FakeChatModel, FakeRetriever, finished_span
from tests._api import invoke as _invoke

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["invoke", "stream"])
@pytest.mark.parametrize(
    ("failure", "use_tool", "retry"),
    [
        pytest.param(None, False, False, id="model-only"),
        pytest.param(None, True, False, id="with-tool"),
        pytest.param("model", True, False, id="model-error"),
        pytest.param("tool", True, False, id="tool-error"),
        pytest.param(None, False, True, id="retry"),
    ],
)
async def test_native_agent_call_counts(
    asynchronous: bool,
    streaming: bool,
    failure: str | None,
    use_tool: bool,
    retry: bool,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    error = RuntimeError("agent call failed")

    @tool
    def calculate() -> str:
        """Return the calculation result."""
        if failure == "tool":
            raise error
        return "42"

    model = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "calculate", "args": {}, "id": "1"}],
            ),
            AIMessage(content="42"),
        ]
        if use_tool
        else [AIMessage(content="42")],
        error=error if failure == "model" or retry else None,
    )

    class RecoverOnError(BaseCallbackHandler):
        def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
            model.error = None

    config: RunnableConfig = {"callbacks": [RecoverOnError()]} if retry else {}
    runnable = (
        model.with_retry(wait_exponential_jitter=False, stop_after_attempt=2)
        if retry
        else model
    )
    agent = create_react_agent(
        runnable,
        ToolNode([calculate], handle_tool_errors=False) if use_tool else [],
        name="counter-agent",
    )
    inputs = {"messages": [("user", "calculate")]}

    async def run() -> None:
        if not streaming:
            result = await _invoke(agent, inputs, asynchronous, config=config)
            assert result["messages"][-1].content == "42"
        elif asynchronous:
            async for _ in agent.astream(inputs, config=config):
                pass
        else:
            list(agent.stream(inputs, config=config))

    if failure:
        with pytest.raises(RuntimeError) as raised:
            await run()
        assert raised.value is error
    else:
        await run()
    spans = span_exporter.get_finished_spans()
    agent_span = finished_span(span_exporter, "invoke_agent counter-agent")
    assert agent_span.parent is None
    assert agent_span.status.status_code == (
        StatusCode.ERROR if failure else StatusCode.UNSET
    )
    if failure:
        assert (
            agent_span.attributes[error_attributes.ERROR_TYPE]
            == "RuntimeError"
        )
    inference_calls = 2 if retry or (use_tool and not failure) else 1
    chats = [
        span
        for span in spans
        if span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    ]
    assert len(chats) == inference_calls
    if retry:
        assert [span.status.status_code for span in chats] == [
            StatusCode.ERROR,
            StatusCode.UNSET,
        ]
        assert (
            chats[0].attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
        )
    _assert_agent_counts(
        metric_reader,
        {
            "counter-agent": (
                inference_calls,
                int(use_tool and failure != "model"),
            )
        },
    )


def _assert_agent_counts(
    metric_reader: InMemoryMetricReader,
    expected: dict[str, tuple[int, int]],
) -> None:
    data = metric_reader.get_metrics_data()
    assert data is not None
    metrics = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    for index, name in enumerate(
        (
            "gen_ai.invoke_agent.inference_calls",
            "gen_ai.invoke_agent.tool_calls",
        )
    ):
        points = metrics[name].data.data_points
        assert len(points) == len(expected)
        assert {
            point.attributes[gen_ai_attributes.GEN_AI_AGENT_NAME]: point.sum
            for point in points
        } == {agent: counts[index] for agent, counts in expected.items()}
        for point in points:
            assert point.count == 1
            assert type(point.sum) is int


def _agent_with_tool(agent_tool: BaseTool, name: str) -> Runnable:
    return create_react_agent(
        FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": agent_tool.name, "args": {}, "id": "1"}
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        [agent_tool],
        name=name,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_agent_counter_ownership(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    inputs = {"messages": [("user", "hi")]}
    inner = create_react_agent(
        FakeChatModel(responses=[AIMessage(content="inner answer")]),
        [],
        name="inner-agent",
    )
    nested_model = FakeChatModel(
        responses=[AIMessage(content="nested answer")], model_name="tool-model"
    )
    retriever = FakeRetriever(
        model=FakeChatModel(
            responses=[AIMessage(content="retrieved answer")],
            model_name="retrieval-model",
        )
    )

    @tool
    def nested_calculation() -> str:
        """Return a nested calculation."""
        return "42"

    def delegate() -> str:
        nested_model.invoke("hi")
        nested_calculation.invoke({})
        retriever.invoke("hi")
        inner.invoke(inputs)
        return "42"

    async def adelegate() -> str:
        await nested_model.ainvoke("hi")
        await nested_calculation.ainvoke({})
        await retriever.ainvoke("hi")
        await inner.ainvoke(inputs)
        return "42"

    dispatch = StructuredTool.from_function(
        func=delegate, coroutine=adelegate, description="Delegate the work."
    )
    await _invoke(
        _agent_with_tool(dispatch, "outer-agent"), inputs, asynchronous
    )

    dispatch_span = finished_span(span_exporter, "execute_tool delegate")
    retrieval_span = finished_span(span_exporter, "retrieval")
    for name, parent in (
        ("invoke_agent inner-agent", dispatch_span),
        ("chat tool-model", dispatch_span),
        ("execute_tool nested_calculation", dispatch_span),
        ("retrieval", dispatch_span),
        ("chat retrieval-model", retrieval_span),
    ):
        assert finished_span(span_exporter, name).parent == parent.context
    _assert_agent_counts(
        metric_reader, {"outer-agent": (2, 1), "inner-agent": (1, 0)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_workflow_does_not_own_agent_call_counts(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    @tool
    def calculate() -> str:
        """Return the calculation result."""
        return "42"

    summarizer = FakeChatModel(
        responses=[AIMessage(content="summary")], model_name="summary-model"
    )

    def summarize(state: MessagesState) -> dict[str, Any]:
        return {"messages": [summarizer.invoke(state["messages"])]}

    async def asummarize(state: MessagesState) -> dict[str, Any]:
        return {"messages": [await summarizer.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", _agent_with_tool(calculate, "member-agent"))
    graph.add_node("summarize", RunnableLambda(summarize, afunc=asummarize))
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "summarize")
    graph.add_edge("summarize", END)
    workflow = graph.compile(name="outer-workflow")

    await _invoke(workflow, {"messages": [("user", "hi")]}, asynchronous)

    workflow_span = finished_span(
        span_exporter, "invoke_workflow outer-workflow"
    )
    agent_span = finished_span(span_exporter, "invoke_agent member-agent")
    assert agent_span.parent == workflow_span.context
    assert (
        finished_span(span_exporter, "chat summary-model").parent
        == workflow_span.context
    )
    _assert_agent_counts(metric_reader, {"member-agent": (2, 1)})


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["sync-close", "async-close", "cancel"])
async def test_native_agent_partial_call_counts(
    ending: str,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_langchain: None,
) -> None:
    started = asyncio.Event()

    def calculate() -> str:
        started.set()
        return "42"

    async def acalculate() -> str:
        started.set()
        await asyncio.sleep(60)
        return "42"

    calculation = StructuredTool.from_function(
        func=calculate,
        coroutine=acalculate,
        description="Calculate an answer.",
    )
    agent = _agent_with_tool(calculation, "partial-agent")
    inputs = {"messages": [("user", "calculate")]}
    if ending == "sync-close":
        stream = agent.stream(inputs, stream_mode="updates")
        try:
            assert next(stream)
        finally:
            stream.close()
    elif ending == "async-close":
        stream = agent.astream(inputs, stream_mode="updates")
        try:
            assert await anext(stream)
        finally:
            await stream.aclose()
    else:

        async def consume() -> None:
            async for _ in agent.astream(inputs):
                pass

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(started.wait(), 5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)

    assert started.is_set() == (ending == "cancel")
    span = finished_span(span_exporter, "invoke_agent partial-agent")
    if ending == "cancel":
        assert (
            span.attributes[error_attributes.ERROR_TYPE]
            == "asyncio.exceptions.CancelledError"
        )
    _assert_agent_counts(
        metric_reader, {"partial-agent": (1, int(ending == "cancel"))}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_agent_records_summed_token_usage(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    inputs = {"messages": [("user", "hi")]}
    nested_model = FakeChatModel(
        responses=[
            AIMessage(
                content="nested answer",
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                },
            )
        ],
        model_name="tool-model",
    )

    @tool
    def nested_call() -> str:
        """Invoke a nested model inside a tool boundary."""
        nested_model.invoke("hi")
        return "42"

    async def anested_call() -> str:
        await nested_model.ainvoke("hi")
        return "42"

    dispatch = StructuredTool.from_function(
        func=nested_call.func,
        coroutine=anested_call,
        name="nested_call",
        description="Invoke a nested model inside a tool boundary.",
    )
    outer = create_react_agent(
        FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "nested_call", "args": {}, "id": "1"}
                    ],
                    usage_metadata={
                        "input_tokens": 12,
                        "output_tokens": 5,
                        "total_tokens": 17,
                    },
                ),
                AIMessage(
                    content="done",
                    usage_metadata={
                        "input_tokens": 20,
                        "output_tokens": 8,
                        "total_tokens": 28,
                    },
                ),
            ]
        ),
        [dispatch],
        name="usage-agent",
    )

    await _invoke(outer, inputs, asynchronous)

    agent_span = finished_span(span_exporter, "invoke_agent usage-agent")
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        == 32
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == 13
    )


def test_native_agent_omits_token_usage_when_unavailable(
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    agent = create_react_agent(
        FakeChatModel(responses=[AIMessage(content="done")]),
        [],
        name="no-usage-agent",
    )
    agent.invoke({"messages": [("user", "hi")]})

    agent_span = finished_span(span_exporter, "invoke_agent no-usage-agent")
    assert (
        gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS
        not in agent_span.attributes
    )
    assert (
        gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS
        not in agent_span.attributes
    )


async def _drain_agent_stream(
    agent: Runnable,
    inputs: dict[str, Any],
    asynchronous: bool,
) -> None:
    if asynchronous:
        async for _ in agent.astream(inputs, stream_mode="messages"):
            pass
    else:
        for _ in agent.stream(inputs, stream_mode="messages"):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_agent_streaming_records_token_usage(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(message=AIMessageChunk(content="Hi ")),
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="there",
                    usage_metadata={
                        "input_tokens": 12,
                        "output_tokens": 5,
                        "total_tokens": 17,
                    },
                )
            ),
        ],
    )
    agent = create_react_agent(model, [], name="stream-usage-agent")
    await _drain_agent_stream(
        agent, {"messages": [("user", "hi")]}, asynchronous
    )

    agent_span = finished_span(
        span_exporter, "invoke_agent stream-usage-agent"
    )
    assert agent_span.status.status_code == StatusCode.UNSET
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        == 12
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == 5
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_agent_streaming_partial_error_records_token_usage(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    error = ConnectionError("stream dropped")
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="Hi ",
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
    agent = create_react_agent(model, [], name="stream-error-usage-agent")
    with pytest.raises(ConnectionError) as raised:
        await _drain_agent_stream(
            agent, {"messages": [("user", "hi")]}, asynchronous
        )
    assert raised.value is error

    agent_span = finished_span(
        span_exporter, "invoke_agent stream-error-usage-agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert (
        agent_span.attributes[error_attributes.ERROR_TYPE] == "ConnectionError"
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 5
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == 2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_agent_streaming_close_records_token_usage(
    asynchronous: bool,
    span_exporter: InMemorySpanExporter,
    instrument_langchain: None,
) -> None:
    model = FakeChatModel(
        responses=[AIMessage(content="unused")],
        chunks=[
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content="Hi ",
                    usage_metadata={
                        "input_tokens": 7,
                        "output_tokens": 3,
                        "total_tokens": 10,
                    },
                )
            ),
            ChatGenerationChunk(message=AIMessageChunk(content="there")),
            ChatGenerationChunk(message=AIMessageChunk(content="!")),
        ],
    )
    agent = create_react_agent(model, [], name="stream-close-usage-agent")
    inputs = {"messages": [("user", "hi")]}
    if asynchronous:
        stream = agent.astream(inputs, stream_mode="messages")
        await anext(stream)
        await anext(stream)
        await stream.aclose()
        # LangGraph < 1.0 returns from aclose() while shielded node cleanup and
        # executor callback tasks are still draining; ignore orphaned queue waits.
        current = asyncio.current_task()
        deadline = asyncio.get_running_loop().time() + 2.0
        while (
            any(
                task is not current
                and not task.done()
                and getattr(task.get_coro(), "__qualname__", None)
                != "AsyncQueue.wait"
                for task in asyncio.all_tasks()
            )
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.005)
    else:
        stream = agent.stream(inputs, stream_mode="messages")
        next(stream)
        next(stream)
        stream.close()

    agent_span = finished_span(
        span_exporter, "invoke_agent stream-close-usage-agent"
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == 3
    )


@pytest.mark.parametrize("fail", [False, True], ids=["success", "error"])
def test_native_agent_records_suppressed_provider_usage(
    fail: bool,
    tracer_provider: TracerProvider,
    meter_provider: Any,
    logger_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 14,
                    "completion_tokens": 6,
                    "total_tokens": 20,
                },
            },
        )

    client = OpenAI(
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    provider_error = RuntimeError("post-provider failure")

    class SuppressedProviderChatModel(FakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
            )
            if fail:
                raise provider_error
            return super()._generate(messages, stop, run_manager, **kwargs)

    with (
        instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        ),
        instrument(
            LangChainInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        ),
    ):
        agent = create_react_agent(
            SuppressedProviderChatModel(responses=[AIMessage(content="hi")]),
            [],
            name="suppressed-provider-agent",
        )
        if fail:
            with pytest.raises(RuntimeError) as raised:
                agent.invoke({"messages": [("user", "hi")]})
            assert raised.value is provider_error
        else:
            agent.invoke({"messages": [("user", "hi")]})

    agent_span = finished_span(
        span_exporter, "invoke_agent suppressed-provider-agent"
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        == 14
    )
    assert (
        agent_span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == 6
    )
