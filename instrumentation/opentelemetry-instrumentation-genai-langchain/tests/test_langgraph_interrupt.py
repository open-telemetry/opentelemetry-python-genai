# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""LangGraph interrupt, resume and other control flow are not failures."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

pytest.importorskip("langgraph")
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import ParentCommand
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

try:
    from langgraph.errors import GraphDrained
    from langgraph.runtime import RunControl
except ImportError:  # added in newer LangGraph releases
    GraphDrained = RunControl = None

from opentelemetry.test_util_genai.logs import assert_no_warnings
from opentelemetry.trace import StatusCode

_CALLBACK_LOGGER = "langchain_core.callbacks.manager"


class _State(TypedDict):
    answer: str


def _build_graph() -> Any:
    def ask(_: _State) -> _State:
        return {"answer": interrupt("approve?")}

    builder = StateGraph(_State)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    return builder.compile(checkpointer=InMemorySaver())


def test_invoke_interrupt_and_resume_do_not_log_callback_warnings(
    caplog: pytest.LogCaptureFixture, start_instrumentation
) -> None:
    graph = _build_graph()
    config: Any = {"configurable": {"thread_id": "sync"}}

    with assert_no_warnings(caplog, _CALLBACK_LOGGER):
        graph.invoke({"answer": ""}, config)
        # LangGraph < 0.4 leaves __interrupt__ out of the returned state,
        # so check the pending node instead.
        assert graph.get_state(config).next == ("ask",)
        resumed = graph.invoke(Command(resume="yes"), config)

    assert resumed == {"answer": "yes"}


@pytest.mark.asyncio
async def test_ainvoke_interrupt_and_resume_do_not_log_callback_warnings(
    caplog: pytest.LogCaptureFixture, start_instrumentation
) -> None:
    graph = _build_graph()
    config: Any = {"configurable": {"thread_id": "async"}}

    with assert_no_warnings(caplog, _CALLBACK_LOGGER):
        await graph.ainvoke({"answer": ""}, config)
        # LangGraph < 0.4 leaves __interrupt__ out of the returned state,
        # so check the pending node instead.
        assert (await graph.aget_state(config)).next == ("ask",)
        resumed = await graph.ainvoke(Command(resume="yes"), config)

    assert resumed == {"answer": "yes"}


@tool
def _approve(question: str) -> str:
    """Ask a person to approve."""
    return interrupt(question)


def _single_node_graph(
    node: Any, metadata: dict[str, str] | None = None, **compile_kwargs: Any
) -> Any:
    builder = StateGraph(_State)
    builder.add_node("step", node, metadata=metadata)
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    return builder.compile(**compile_kwargs)


def _graph_with_agent(node: Any) -> Any:
    """A graph whose one step is an agent called ``helper``."""
    return _single_node_graph(
        _single_node_graph(node),
        metadata={"agent_name": "helper"},
        checkpointer=InMemorySaver(),
    )


async def _run(graph: Any, value: Any, mode: str, config: Any) -> None:
    if mode == "invoke":
        graph.invoke(value, config)
    elif mode == "ainvoke":
        await graph.ainvoke(value, config)
    elif mode == "stream":
        list(graph.stream(value, config))
    else:
        async for _ in graph.astream(value, config):
            pass


def _assert_spans_not_failed(
    span_exporter: Any, name: str, *counts: int
) -> None:
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans].count(name) in counts
    for span in spans:
        assert span.status.status_code == StatusCode.UNSET, span.name
        assert "error.type" not in (span.attributes or {}), span.name


_MODES = pytest.mark.parametrize(
    "mode", ["invoke", "ainvoke", "stream", "astream"]
)


@pytest.mark.asyncio
@_MODES
async def test_interrupt_in_tool_does_not_fail_tool_span(
    mode: str, span_exporter, instrument_langchain
) -> None:
    def ask(_: _State, config: RunnableConfig) -> _State:
        return {"answer": _approve.invoke({"question": "ok?"}, config)}

    async def ask_async(_: _State, config: RunnableConfig) -> _State:
        answer = await _approve.ainvoke({"question": "ok?"}, config)
        return {"answer": answer}

    graph = _single_node_graph(
        ask_async if mode.startswith("a") else ask,
        checkpointer=InMemorySaver(),
    )
    config: Any = {"configurable": {"thread_id": "tool"}}

    await _run(graph, {"answer": ""}, mode, config)
    _assert_spans_not_failed(span_exporter, "execute_tool _approve", 1)

    await _run(graph, Command(resume="yes"), mode, config)
    assert graph.get_state(config).values == {"answer": "yes"}
    _assert_spans_not_failed(span_exporter, "execute_tool _approve", 2)


@pytest.mark.asyncio
@_MODES
async def test_interrupt_in_nested_agent_does_not_fail_agent_span(
    mode: str, span_exporter, instrument_langchain
) -> None:
    def ask(_: _State) -> _State:
        return {"answer": interrupt("approve?")}

    graph = _graph_with_agent(ask)
    config: Any = {"configurable": {"thread_id": "agent"}}

    await _run(graph, {"answer": ""}, mode, config)
    _assert_spans_not_failed(span_exporter, "invoke_agent helper", 1)

    await _run(graph, Command(resume="yes"), mode, config)
    assert graph.get_state(config).values == {"answer": "yes"}
    _assert_spans_not_failed(span_exporter, "invoke_agent helper", 2)


@pytest.mark.asyncio
@_MODES
async def test_parent_command_does_not_fail_agent_span(
    mode: str, span_exporter, instrument_langchain
) -> None:
    def hand_off(_: _State) -> Command:
        return Command(graph=Command.PARENT, update={"answer": "handed off"})

    graph = _graph_with_agent(hand_off)
    config: Any = {"configurable": {"thread_id": "handoff"}}

    await _run(graph, {"answer": ""}, mode, config)

    assert graph.get_state(config).values == {"answer": "handed off"}
    # Older LangGraph releases report the handing-off agent twice.
    _assert_spans_not_failed(span_exporter, "invoke_agent helper", 1, 2)


@pytest.mark.asyncio
@_MODES
async def test_parent_command_without_parent_fails_workflow_span(
    mode: str, span_exporter, instrument_langchain
) -> None:
    def hand_off(_: _State) -> Command:
        return Command(graph=Command.PARENT, update={"answer": "handed off"})

    graph = _single_node_graph(hand_off)

    with pytest.raises(ParentCommand):
        await _run(graph, {"answer": ""}, mode, {})

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "invoke_workflow"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "langgraph.errors.ParentCommand"


def test_real_tool_error_still_fails_tool_span(
    span_exporter, instrument_langchain
) -> None:
    @tool
    def broken(question: str) -> str:
        """Always fails."""
        raise ValueError(question)

    with pytest.raises(ValueError):
        broken.invoke({"question": "boom"})

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "execute_tool broken"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"


@pytest.mark.skipif(
    RunControl is None, reason="this LangGraph release cannot drain a run"
)
@pytest.mark.asyncio
@_MODES
async def test_drain_does_not_fail_workflow_span(
    mode: str, span_exporter, instrument_langchain
) -> None:
    control = RunControl()

    def first(_: _State) -> _State:
        control.request_drain()
        return {"answer": "first"}

    def second(_: _State) -> _State:
        return {"answer": "second"}

    builder = StateGraph(_State)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "drain"}}

    with pytest.raises(GraphDrained):
        if mode == "invoke":
            graph.invoke({"answer": ""}, config, control=control)
        elif mode == "ainvoke":
            await graph.ainvoke({"answer": ""}, config, control=control)
        elif mode == "stream":
            list(graph.stream({"answer": ""}, config, control=control))
        else:
            async for _ in graph.astream(
                {"answer": ""}, config, control=control
            ):
                pass

    assert graph.get_state(config).next == ("second",)
    _assert_spans_not_failed(span_exporter, "invoke_workflow", 1)
