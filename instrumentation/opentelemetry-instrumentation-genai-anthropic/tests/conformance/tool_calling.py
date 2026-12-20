# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: anthropic chat with tool calls."""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from anthropic import Anthropic

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def validate_tool_calling(report: LiveCheckReport, tool_call_id: str) -> None:
    output_messages = [
        attribute["value"]
        for entry in report["samples"]
        if "span" in entry
        for attribute in entry["span"]["attributes"]
        if attribute["name"] == "gen_ai.output.messages"
    ]
    assert len(output_messages) == 1
    parts = output_messages[0][0]["parts"]
    calls = [p for p in parts if p["type"] == "tool_call"]
    assert calls == [
        {
            "type": "tool_call",
            "id": tool_call_id,
            "name": "get_weather",
            "arguments": {"city": "San Francisco"},
        }
    ]


class ToolCallingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        validate_tool_calling(report, "toolu_0158vynsTUvXVpdDAgPPSEJc")

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        key_override = (
            {}
            if os.getenv("ANTHROPIC_API_KEY")
            else {"ANTHROPIC_API_KEY": "test_anthropic_api_key"}
        )
        with mock.patch.dict(os.environ, key_override):
            with instrument(
                AnthropicInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                with vcr.use_cassette("tool_calling_conformance.yaml"):
                    Anthropic().messages.create(
                        model="claude-sonnet-5-5",
                        max_tokens=256,
                        messages=[
                            {
                                "role": "user",
                                "content": "What is the weather in SF?",
                            }
                        ],
                        tools=[
                            {
                                "name": "get_weather",
                                "description": "Get weather by city",
                                "input_schema": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            }
                        ],
                    )
