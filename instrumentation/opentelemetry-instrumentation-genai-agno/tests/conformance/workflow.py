# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: basic workflow run for Agno."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("agno.workflow.workflow")

from agno.workflow.workflow import Workflow

from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class WorkflowScenario(Scenario):
    expected_spans = {"invoke_workflow": 1}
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
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            workflow = Workflow(
                name="test-conformance-workflow",
                steps=[],
                session_id="session-workflow",
            )
            workflow.run("hello workflow conformance")


class WorkflowContinueScenario(Scenario):
    expected_spans = {"invoke_workflow": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)
    stream = False

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from agno.run.workflow import RunStatus, WorkflowRunOutput
        from agno.workflow.types import StepRequirement

        # A rejected review terminates the paused run without a model or database.
        response = WorkflowRunOutput(
            workflow_id="review",
            status=RunStatus.paused,
            paused_step_index=0,
            step_requirements=[
                StepRequirement(
                    step_id="private",
                    requires_confirmation=True,
                    confirmed=False,
                    rejection_feedback="revise",
                )
            ],
        )
        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            workflow = Workflow(name="review", steps=[])
            result = workflow.continue_run(
                run_response=response, stream=self.stream
            )
            if self.stream:
                assert list(result)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        (span,) = [
            item["span"] for item in report["samples"] if "span" in item
        ]
        attrs = {attr["name"]: attr["value"] for attr in span["attributes"]}
        (message,) = attrs["gen_ai.input.messages"]
        assert message["role"] == "user"
        (part,) = message["parts"]
        assert part["type"] == "text"
        assert json.loads(part["content"]) == {
            "confirmed": False,
            "rejection_feedback": "revise",
        }


class WorkflowContinueStreamingScenario(WorkflowContinueScenario):
    stream = True
