# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from crewai import Agent, Crew, Flow, Task
from crewai.flow.flow import start

from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from ..scripted import FINAL_ANSWER, ScriptedLLM


class _MathFlow(Flow):
    @start()
    def compute(self) -> str:
        agent = Agent(
            role="Calculator",
            goal="Add numbers",
            backstory="You add numbers.",
            llm=ScriptedLLM(responses=[FINAL_ANSWER.format("5")]),
        )
        task = Task(
            description="What is 2 + 3?",
            expected_output="The sum.",
            agent=agent,
        )
        crew = Crew(name="math_crew", agents=[agent], tasks=[task])
        return crew.kickoff().raw


class FlowScenario(Scenario):
    """A flow step kicks off a crew: nested ``invoke_workflow`` spans."""

    expected_spans = {"invoke_workflow": 2, "invoke_agent": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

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
            _MathFlow(name="math_flow").kickoff()
