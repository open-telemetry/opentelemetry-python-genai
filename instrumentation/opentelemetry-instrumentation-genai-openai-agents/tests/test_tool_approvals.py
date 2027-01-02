# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator

import agents
import pytest
from agents.tracing import TracingProcessor

from opentelemetry.instrumentation.genai.openai_agents import (
    OpenAIAgentsInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.instrumentor import instrument

try:
    from agents.testing import ScriptedModel, assistant_message, function_call
except ModuleNotFoundError as exc:
    if exc.name != "agents.testing":
        raise
    pytest.skip("Requires agents.testing", allow_module_level=True)

if not hasattr(TracingProcessor, "on_function_tool_call_id"):
    pytest.skip(
        "Requires the SDK tool call ID callback", allow_module_level=True
    )

RunResult = agents.RunResult | agents.RunResultStreaming
RunAgent = Callable[[agents.Agent, str | agents.RunState], RunResult]


@pytest.fixture(params=["run", "run_sync", "run_streamed"])
def run_agent(
    request: pytest.FixtureRequest,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> Iterator[RunAgent]:
    """Run one segment at a time, restoring approval state across calls."""

    async def stream(
        agent: agents.Agent, data: str | agents.RunState
    ) -> agents.RunResultStreaming:
        result = agents.Runner.run_streamed(agent, data)
        async for _ in result.stream_events():
            pass
        return result

    def run(agent: agents.Agent, data: str | agents.RunState) -> RunResult:
        span_exporter.clear()
        if isinstance(data, agents.RunState):
            data = loop.run(agents.RunState.from_json(agent, data.to_json()))
        if request.param == "run_sync":
            return agents.Runner.run_sync(agent, data)
        if request.param == "run_streamed":
            return loop.run(stream(agent, data))
        return loop.run(agents.Runner.run(agent, data))

    with (
        instrument(
            OpenAIAgentsInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            extra_env={
                "OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT": "true"
            },
        ),
        asyncio.Runner() as loop,
    ):
        yield run


def _approval_agent(name: str, executed: list[str]) -> agents.Agent:
    @agents.function_tool(needs_approval=True)
    async def mark() -> str:
        executed.append(name)
        return "marked"

    # Give each child a distinct item but deliberately reuse the tool call ID.
    call = function_call("mark", {}, call_id="shared", item_id=f"item-{name}")
    return agents.Agent(
        name=name,
        tools=[mark],
        model=ScriptedModel([[call], [assistant_message("done")]]),
    )


def _pending(result: RunResult) -> list[tuple[str, str | None]]:
    return sorted((i.agent.name, i.call_id) for i in result.interruptions)


def _mark_spans(exporter: InMemorySpanExporter) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    for span in exporter.get_finished_spans():
        if span.name != "execute_tool mark":
            continue
        assert span.attributes is not None
        name = span.attributes[GenAI.GEN_AI_AGENT_NAME]
        call_id = span.attributes[GenAI.GEN_AI_TOOL_CALL_ID]
        assert isinstance(name, str)
        assert isinstance(call_id, str)
        calls.append((name, call_id))
    return sorted(calls)


def test_resubmitting_undecided_state(
    run_agent: RunAgent, span_exporter: InMemorySpanExporter
) -> None:
    executed: list[str] = []
    agent = _approval_agent("worker", executed)
    paused = run_agent(agent, "start")
    assert _pending(paused) == [("worker", "shared")]
    assert executed == []

    waiting = run_agent(agent, paused.to_state())
    assert _pending(waiting) == [("worker", "shared")]
    assert isinstance(agent.model, ScriptedModel)
    assert len(agent.model.calls) == 1
    assert executed == []
    assert [
        span.name
        for span in span_exporter.get_finished_spans()
        if span.name.startswith(("invoke_agent", "execute_tool"))
    ] == ["invoke_agent worker"]

    state = waiting.to_state()
    state.approve(state.get_interruptions()[0])
    result = run_agent(agent, state)
    assert result.final_output == "done"
    assert not result.interruptions
    agent.model.assert_complete()
    assert executed == ["worker"]
    assert _mark_spans(span_exporter) == [("worker", "shared")]


@pytest.mark.parametrize(
    ("first", "second"), [("left", "right"), ("right", "left")]
)
def test_nested_approvals_with_same_call_id(
    run_agent: RunAgent,
    span_exporter: InMemorySpanExporter,
    first: str,
    second: str,
) -> None:
    executed: list[str] = []
    names = ("left", "right")
    calls = [
        function_call(name, {"input": "go"}, call_id=f"outer-{name}")
        for name in names
    ]
    parent = agents.Agent(
        name="parent",
        tools=[
            _approval_agent(name, executed).as_tool(
                tool_name=name, tool_description="Run a worker"
            )
            for name in names
        ],
        model=ScriptedModel([calls, [assistant_message("done")]]),
    )

    paused = run_agent(parent, "start")
    assert _pending(paused) == [("left", "shared"), ("right", "shared")]
    assert executed == []

    state = paused.to_state()
    state.approve(
        next(i for i in state.get_interruptions() if i.agent.name == first)
    )
    partial = run_agent(parent, state)
    assert _pending(partial) == [(second, "shared")]
    assert executed == [first]
    assert _mark_spans(span_exporter) == [(first, "shared")]

    state = partial.to_state()
    state.approve(state.get_interruptions()[0])
    result = run_agent(parent, state)
    assert result.final_output == "done"
    assert not result.interruptions
    assert executed == [first, second]
    assert _mark_spans(span_exporter) == [(second, "shared")]
