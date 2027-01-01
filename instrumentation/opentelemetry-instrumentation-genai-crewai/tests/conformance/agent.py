# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from crewai import Agent, Crew, Task

from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument

from ..scripted import (
    FINAL_ANSWER,
    REACT_ADD,
    AddTool,
    ScriptedLLM,
    native_add_call,
)


def _agent(llm: ScriptedLLM) -> Agent:
    return Agent(
        role="Calculator",
        goal="Add numbers",
        backstory="You add numbers.",
        llm=llm,
        tools=[AddTool()],
    )


class CrewAgentScenario(Scenario):
    """An agent run by a crew calls a tool through the ReAct executor."""

    expected_spans = {
        "invoke_workflow": 1,
        "invoke_agent": 1,
        "execute_tool": 1,
    }
    expected_metrics = (
        "gen_ai.invoke_agent.duration",
        "gen_ai.execute_tool.duration",
    )
    expected_violations = (
        ExpectedViolation(
            "genai_expected_attribute_missing", "gen_ai.tool.call.id"
        ),
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            CrewAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            agent = _agent(
                ScriptedLLM(
                    model="scripted-model",
                    responses=[REACT_ADD, FINAL_ANSWER.format("5")],
                )
            )
            task = Task(
                description="What is 2 + 3?",
                expected_output="The sum.",
                agent=agent,
            )
            Crew(agents=[agent], tasks=[task]).kickoff()


class KickoffScenario(Scenario):
    """``Agent.kickoff`` calls a tool through native function calling."""

    expected_spans = {"invoke_agent": 1, "execute_tool": 1}
    expected_metrics = (
        "gen_ai.invoke_agent.duration",
        "gen_ai.execute_tool.duration",
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            CrewAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            _agent(
                ScriptedLLM(
                    model="scripted-model",
                    responses=[[native_add_call()], "5"],
                    native=True,
                )
            ).kickoff("What is 2 + 3?")
