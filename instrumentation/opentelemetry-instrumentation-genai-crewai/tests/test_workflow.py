# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``invoke_workflow`` spans for ``Crew`` and ``Flow`` kickoff."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from crewai import Agent, Crew, Flow, Task
from crewai.flow.flow import start
from crewai.memory.unified_memory import Memory

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import SpanKind, StatusCode

from .scripted import FINAL_ANSWER, ScriptedLLM

TASK_ANSWER = FINAL_ANSWER.format("5")


def _crew(llm: ScriptedLLM | None = None, **kwargs: Any) -> Crew:
    agent = Agent(
        role="Calculator",
        goal="Add numbers",
        backstory="You add numbers.",
        llm=llm or ScriptedLLM(responses=[TASK_ANSWER]),
        max_retry_limit=0,
    )
    task = Task(description="What is 2 + 3?", expected_output="The sum.")
    task.agent = agent
    return Crew(agents=[agent], tasks=[task], **kwargs)


class MathFlow(Flow):
    @start()
    def compute(self) -> str:
        return _crew(name="math_crew").kickoff().raw


class FailingFlow(Flow):
    @start()
    def compute(self) -> str:
        raise RuntimeError("step failed")


def _spans(
    exporter: InMemorySpanExporter, operation: str
) -> list[ReadableSpan]:
    return [
        span
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get(GenAI.GEN_AI_OPERATION_NAME)
        == operation
    ]


def _only(exporter: InMemorySpanExporter, operation: str) -> ReadableSpan:
    spans = _spans(exporter, operation)
    assert len(spans) == 1, [span.name for span in spans]
    return spans[0]


def _assert_child_of(child: ReadableSpan, parent: ReadableSpan) -> None:
    assert child.parent is not None
    assert parent.context is not None
    assert child.parent.span_id == parent.context.span_id


CREW_ENTRY_POINTS = [
    pytest.param(lambda crew: crew.kickoff(), id="kickoff"),
    pytest.param(
        lambda crew: asyncio.run(crew.kickoff_async()), id="kickoff_async"
    ),
    pytest.param(lambda crew: asyncio.run(crew.akickoff()), id="akickoff"),
]


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run", CREW_ENTRY_POINTS)
def test_crew_span(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    run: Callable[[Crew], Any],
) -> None:
    assert run(_crew(name="math_crew")).raw == "5"

    workflow = _only(span_exporter, "invoke_workflow")
    assert workflow.kind is SpanKind.INTERNAL
    assert workflow.name == "invoke_workflow math_crew"
    assert workflow.attributes is not None
    assert workflow.attributes[GenAI.GEN_AI_AGENT_NAME] == "math_crew"
    assert workflow.status.status_code is StatusCode.UNSET
    _assert_child_of(_only(span_exporter, "invoke_agent"), workflow)

    metrics = metric_reader.get_metrics_data()
    assert metrics is not None
    operations = [
        (point.attributes or {}).get(GenAI.GEN_AI_OPERATION_NAME)
        for resource in metrics.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "gen_ai.invoke_agent.duration"
        for point in metric.data.data_points
    ]
    assert operations.count("invoke_workflow") == 1


@pytest.mark.usefixtures("instrument_crewai")
def test_crew_default_name_is_not_recorded(
    span_exporter: InMemorySpanExporter,
) -> None:
    _crew().kickoff()

    workflow = _only(span_exporter, "invoke_workflow")
    assert GenAI.GEN_AI_AGENT_NAME not in (workflow.attributes or {})


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run", CREW_ENTRY_POINTS)
def test_crew_failure(
    span_exporter: InMemorySpanExporter, run: Callable[[Crew], Any]
) -> None:
    error = RuntimeError("model failed")

    with pytest.raises(RuntimeError) as raised:
        run(_crew(ScriptedLLM(responses=[error])))

    assert raised.value is error
    workflow = _only(span_exporter, "invoke_workflow")
    assert workflow.status.status_code is StatusCode.ERROR
    assert (workflow.attributes or {})[
        error_attributes.ERROR_TYPE
    ] == "RuntimeError"


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            lambda crew, inputs: crew.kickoff_for_each(inputs),
            id="kickoff_for_each",
        ),
        pytest.param(
            lambda crew, inputs: asyncio.run(
                crew.kickoff_for_each_async(inputs)
            ),
            id="kickoff_for_each_async",
        ),
    ],
)
def test_crew_for_each_is_one_span_per_input(
    span_exporter: InMemorySpanExporter,
    run: Callable[[Crew, list[dict[str, Any]]], Any],
) -> None:
    run(_crew(), [{}, {}])

    assert len(_spans(span_exporter, "invoke_workflow")) == 2


FLOW_ENTRY_POINTS = [
    pytest.param(lambda flow: flow.kickoff(), id="kickoff"),
    pytest.param(
        lambda flow: asyncio.run(flow.kickoff_async()), id="kickoff_async"
    ),
    pytest.param(lambda flow: asyncio.run(flow.akickoff()), id="akickoff"),
]


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run", FLOW_ENTRY_POINTS)
def test_flow_nests_crew_workflow(
    span_exporter: InMemorySpanExporter, run: Callable[[Flow[Any]], Any]
) -> None:
    assert run(MathFlow(name="math_flow")) == "5"

    workflows = {
        (span.attributes or {}).get(GenAI.GEN_AI_AGENT_NAME): span
        for span in _spans(span_exporter, "invoke_workflow")
    }
    assert set(workflows) == {"math_flow", "math_crew"}
    _assert_child_of(workflows["math_crew"], workflows["math_flow"])
    _assert_child_of(
        _only(span_exporter, "invoke_agent"), workflows["math_crew"]
    )


@pytest.mark.usefixtures("instrument_crewai")
def test_flow_without_name(span_exporter: InMemorySpanExporter) -> None:
    MathFlow().kickoff()

    flow_span = next(
        span
        for span in _spans(span_exporter, "invoke_workflow")
        if (span.attributes or {}).get(GenAI.GEN_AI_AGENT_NAME) != "math_crew"
    )
    assert GenAI.GEN_AI_AGENT_NAME not in (flow_span.attributes or {})


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run", FLOW_ENTRY_POINTS)
def test_flow_failure(
    span_exporter: InMemorySpanExporter, run: Callable[[Flow[Any]], Any]
) -> None:
    with pytest.raises(RuntimeError, match="step failed"):
        run(FailingFlow())

    workflow = _only(span_exporter, "invoke_workflow")
    assert workflow.status.status_code is StatusCode.ERROR
    assert (workflow.attributes or {})[
        error_attributes.ERROR_TYPE
    ] == "RuntimeError"


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    return [[0.1] * 8 for _ in texts]


@pytest.mark.usefixtures("instrument_crewai")
def test_crew_memory_flows_are_not_workflows(
    span_exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    memory = Memory(
        llm=ScriptedLLM(responses=["{}"]),
        embedder=_fake_embedder,
        storage=str(tmp_path),
    )
    try:
        _crew(name="math_crew", memory=memory).kickoff()
        memory.drain_writes()
    finally:
        memory.close()

    workflow = _only(span_exporter, "invoke_workflow")
    assert (workflow.attributes or {})[GenAI.GEN_AI_AGENT_NAME] == "math_crew"
    _assert_child_of(_only(span_exporter, "invoke_agent"), workflow)


@pytest.mark.usefixtures("instrument_crewai")
def test_declarative_flow_span(span_exporter: InMemorySpanExporter) -> None:
    flow = Flow.from_declaration(
        contents={
            "schema": "crewai.flow/v1",
            "name": "sum_flow",
            "methods": {
                "compute": {
                    "start": True,
                    "do": {"call": "expression", "expr": "2 + 3"},
                }
            },
        }
    )

    flow.kickoff()

    _only(span_exporter, "invoke_workflow")
