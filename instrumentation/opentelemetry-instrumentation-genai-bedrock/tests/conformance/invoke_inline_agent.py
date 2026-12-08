# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: bedrock invoke_inline_agent."""

from __future__ import annotations

from typing import Any

import boto3

from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class InvokeInlineAgentScenario(Scenario):
    expected_spans = {"invoke_agent": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        stream_values = [
            attr["value"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
            if attr["name"] == "gen_ai.request.stream"
        ]
        assert stream_values == [True] and type(stream_values[0]) is bool, (
            "invoke_inline_agent should set gen_ai.request.stream=true on the "
            f"span; saw {stream_values!r}"
        )
        metrics = {
            entry["metric"]["name"]: entry["metric"]
            for entry in report["samples"]
            if "metric" in entry
        }
        duration_metric = metrics["gen_ai.client.operation.duration"]
        for point in duration_metric["data_points"]:
            attr_names = {attr["name"] for attr in point["attributes"]}
            assert "gen_ai.request.stream" not in attr_names
        assert "gen_ai.client.operation.time_to_first_chunk" not in metrics
        assert "gen_ai.client.operation.time_per_output_chunk" not in metrics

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
            with vcr.use_cassette("test_invoke_inline_agent_conformance.yaml"):
                client = boto3.client(
                    "bedrock-agent-runtime", region_name="us-east-1"
                )
                response = client.invoke_inline_agent(
                    foundationModel="arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-haiku-20241022-v1:0",
                    instruction="You are a helpful inline assistant for testing OpenTelemetry.",
                    sessionId="conformance-inline-session-1",
                    inputText="What is the capital of France?",
                    agentName="test-inline-agent",
                    actionGroups=[
                        {
                            "actionGroupName": "CustomTools",
                            "functionSchema": {
                                "functions": [
                                    {
                                        "name": "get_weather",
                                        "description": "Get weather for a city",
                                        "parameters": {
                                            "city": {
                                                "type": "string",
                                                "required": True,
                                            },
                                        },
                                    }
                                ]
                            },
                        },
                    ],
                )
                for _ in response["completion"]:
                    pass
