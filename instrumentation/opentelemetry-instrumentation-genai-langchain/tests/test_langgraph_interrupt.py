# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""LangGraph interrupt, resume and other control flow are not failures."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langchain_core.tools import tool

pytest.importorskip("langgraph")
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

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


def _single_node_graph(node: Any, **compile_kwargs: Any) -> Any:
    builder = StateGraph(_State)
    builder.add_node("step", node)
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    return builder.compile(**compile_kwargs)


def _agent_graph(node: Any) -> Any:
    return _single_node_graph(node).with_config(
        metadata={"agent_name": "helper"}
    )


def _assert_no_failed_spans(span_exporter: Any) -> None:
    spans = span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert span.status.status_code == StatusCode.UNSET, span.name
        assert "error.type" not in (span.attributes or {}), span.name


def test_interrupt_in_tool_does_not_fail_tool_span(
    span_exporter, start_instrumentation
) -> None:
    def ask(_: _State) -> _State:
        return {"answer": _approve.invoke({"question": "approve?"})}

    graph = _single_node_graph(ask, checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "tool"}}

    graph.invoke({"answer": ""}, config)
    _assert_no_failed_spans(span_exporter)
    assert graph.invoke(Command(resume="yes"), config) == {"answer": "yes"}
    _assert_no_failed_spans(span_exporter)


def test_interrupt_in_nested_agent_does_not_fail_agent_span(
    span_exporter, start_instrumentation
) -> None:
    def ask(_: _State) -> _State:
        return {"answer": interrupt("approve?")}

    graph = _single_node_graph(_agent_graph(ask), checkpointer=InMemorySaver())

    graph.invoke({"answer": ""}, {"configurable": {"thread_id": "agent"}})

    _assert_no_failed_spans(span_exporter)


def test_parent_command_does_not_fail_agent_span(
    span_exporter, start_instrumentation
) -> None:
    def hand_off(_: _State) -> Command:
        return Command(graph=Command.PARENT, update={"answer": "handed off"})

    graph = _single_node_graph(_agent_graph(hand_off))

    assert graph.invoke({"answer": ""}) == {"answer": "handed off"}
    _assert_no_failed_spans(span_exporter)


def test_real_tool_error_still_fails_tool_span(
    span_exporter, start_instrumentation
) -> None:
    @tool
    def broken(question: str) -> str:
        """Always fails."""
        raise ValueError(question)

    with pytest.raises(ValueError):
        broken.invoke({"question": "boom"})

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
