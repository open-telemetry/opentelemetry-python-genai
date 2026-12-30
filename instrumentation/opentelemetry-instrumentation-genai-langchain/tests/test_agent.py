# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Agent telemetry exercised through LangChain's public APIs, without network calls."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import langchain.agents
import pytest
from jsonschema import Draft7Validator
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool, Tool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, create_react_agent
from pydantic import BaseModel
from pydantic.v1 import BaseModel as BaseModelV1
from tests._api import (
    FakeChatModel,
    FakeRetriever,
    finished_span,
)
from tests._api import invoke as _invoke
from tests.conformance.agent import create_agent_with_filtered_tools

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.types import AnyValue

AGENT_FACTORIES = [create_react_agent]
if hasattr(langchain.agents, "create_agent"):
    AGENT_FACTORIES.append(langchain.agents.create_agent)


@pytest.mark.skipif(
    not hasattr(langchain.agents, "create_agent"),
    reason="requires LangChain 1.x",
)
def test_agent_tools_before_model_filtering(
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    @tool
    def lookup(item: str) -> str:
        """Look up an item."""
        return item

    echo = Tool(name="echo", func=str, description="Echo text.")
    agent = create_agent_with_filtered_tools(
        FakeChatModel(responses=[AIMessage(content="done")]), [lookup, echo]
    )
    agent.invoke({"messages": [("user", "hi")]})

    agent_span = finished_span(span_exporter, "invoke_agent")
    chat_span = finished_span(span_exporter, "chat test-model")
    key = gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS
    if content_capture == ContentCapturingMode.NO_CONTENT:
        assert key not in agent_span.attributes
        assert key not in chat_span.attributes
        return

    normal, simple, custom, unsupported = agent_span.attributes[key]
    assert normal["name"] == "lookup"
    assert normal["description"] == "Look up an item."
    assert normal["parameters"]["properties"]["item"]["type"] == "string"
    assert simple["parameters"]["properties"]["__arg1"]["type"] == "string"
    assert custom == {"type": "custom", "name": "buy"}
    assert unsupported["name"] == "run"
    assert unsupported["description"] == "Run a callback."
    assert "parameters" not in unsupported
    assert [t["name"] for t in chat_span.attributes[key]] == ["lookup", "echo"]


class _StoreArgsV1(BaseModelV1):
    data: list[str]


class _RecursiveArgs(BaseModel):
    data: list[_RecursiveArgs]


def _array_args(constraint: dict[str, AnyValue]) -> dict[str, AnyValue]:
    return {
        "type": "object",
        "properties": {"data": {"type": "array", **constraint}},
    }


@pytest.mark.parametrize("agent_factory", AGENT_FACTORIES)
@pytest.mark.parametrize(
    "args_schema",
    [
        pytest.param(_array_args({"items": None}), id="invalid-items"),
        pytest.param(_array_args({"minItems": -1}), id="negative-min-items"),
        pytest.param(
            _array_args({"unevaluatedItems": False}), id="unsupported"
        ),
        pytest.param(_array_args({"$ref": "#"}), id="reference"),
        pytest.param(_RecursiveArgs, id="recursive"),
        pytest.param(_StoreArgsV1, id="pydantic-v1"),
    ],
)
def test_agent_tool_parameter_schemas(
    agent_factory: Callable[..., Runnable],
    args_schema: type[BaseModel | BaseModelV1] | dict[str, AnyValue],
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
    instrument_langchain: None,
) -> None:
    @tool
    def lookup(keys: list[tuple[int, str]]) -> str:
        """Look up entries by key."""
        return str(keys)

    @tool(args_schema=args_schema)
    def store(data: list[str] | list[_RecursiveArgs]) -> str:
        """Store entries."""
        return str(data)

    model = FakeChatModel(responses=[AIMessage(content="done")])
    agent_factory(model, [lookup, store]).invoke(
        {"messages": [("user", "hi")]}
    )
    span = finished_span(span_exporter, "invoke_agent")
    key = gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS
    if content_capture == ContentCapturingMode.NO_CONTENT:
        assert key not in span.attributes
        return

    lookup_def, store_def = json.loads(span.to_json())["attributes"][key]
    Draft7Validator.check_schema(lookup_def["parameters"])
    validator = Draft7Validator(lookup_def["parameters"])
    assert validator.is_valid({"keys": [[1, "a"]]})
    assert not validator.is_valid({"keys": [["a", 1]]})
    if args_schema is _StoreArgsV1:
        data = store_def["parameters"]["properties"]["data"]
        assert data["type"] == "array"
        assert data["items"] == {"type": "string"}
        return
    assert store_def == {
        "type": "function",
        "name": "store",
        "description": "Store entries.",
    }


def _assert_agent_tools(
    span: ReadableSpan, capture: ContentCapturingMode, names: list[str]
) -> None:
    key = gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS
    if names and capture == ContentCapturingMode.SPAN_ONLY:
        assert [t["name"] for t in span.attributes[key]] == names
    else:
        assert key not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_factory", AGENT_FACTORIES)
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
    agent_factory: Callable[..., Runnable],
    asynchronous: bool,
    streaming: bool,
    failure: str | None,
    use_tool: bool,
    retry: bool,
    content_capture: ContentCapturingMode,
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
    tools = [calculate] if use_tool else []
    if agent_factory is create_react_agent and use_tool:
        tools = ToolNode(tools, handle_tool_errors=False)
    agent = agent_factory(runnable, tools, name="counter-agent")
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
    _assert_agent_tools(
        agent_span, content_capture, ["calculate"] if use_tool else []
    )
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


def _agent_with_tool(
    agent_tool: BaseTool,
    name: str,
    agent_factory: Callable[..., Runnable] = create_react_agent,
) -> Runnable:
    return agent_factory(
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
    inner_span = finished_span(span_exporter, "invoke_agent inner-agent")
    assert (
        gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS not in inner_span.attributes
    )
    retrieval_span = finished_span(span_exporter, "retrieval")
    assert inner_span.parent == dispatch_span.context
    for name, parent in (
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
@pytest.mark.parametrize("agent_factory", AGENT_FACTORIES)
@pytest.mark.parametrize("ending", ["sync-close", "async-close", "cancel"])
async def test_native_agent_partial_call_counts(
    agent_factory: Callable[..., Runnable],
    ending: str,
    content_capture: ContentCapturingMode,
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
    agent = _agent_with_tool(calculation, "partial-agent", agent_factory)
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
    _assert_agent_tools(span, content_capture, ["calculate"])
    if ending == "cancel":
        assert (
            span.attributes[error_attributes.ERROR_TYPE]
            == "asyncio.exceptions.CancelledError"
        )
    _assert_agent_counts(
        metric_reader, {"partial-agent": (1, int(ending == "cancel"))}
    )
