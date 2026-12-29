# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: bedrock invoke_agent."""

from __future__ import annotations

from typing import Any

import boto3

from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    Scenario,
    assert_span_only_streaming,
)
from opentelemetry.test_util_genai.instrumentor import instrument

from ..test_agent import _agent_trace, _stub_agent_eventstream


class InvokeAgentScenario(Scenario):
    expected_spans = {"invoke_agent": 1}
    expected_metrics = ("gen_ai.client.invoke_agent.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(
            report,
            "invoke_agent",
            expected_metrics=self.expected_metrics,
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
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette("test_invoke_agent_conformance.yaml"):
                client = boto3.client(
                    "bedrock-agent-runtime", region_name="us-east-1"
                )
                response = client.invoke_agent(
                    agentId="AGENT1234567",
                    agentAliasId="ALIAS1234567",
                    sessionId="conformance-session-1",
                    inputText="What is the capital of France?",
                )
                for _ in response["completion"]:
                    pass


class InvokeAgentTraceScenario(InvokeAgentScenario):
    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        names = {
            attr["name"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
        }
        assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in names
        assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in names

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
        ):
            client = boto3.client(
                "bedrock-agent-runtime", region_name="us-east-1"
            )
            with _stub_agent_eventstream(
                client,
                "InvokeAgent",
                "session-trace",
                events=[
                    _agent_trace(
                        "orchestrationTrace", inputTokens=5, outputTokens=2
                    ),
                ],
            ):
                response = client.invoke_agent(
                    agentId="AGENT1234567",
                    agentAliasId="ALIAS1234567",
                    sessionId="session-trace",
                    inputText="What is the capital of France?",
                    enableTrace=True,
                )
                for _ in response["completion"]:
                    pass
