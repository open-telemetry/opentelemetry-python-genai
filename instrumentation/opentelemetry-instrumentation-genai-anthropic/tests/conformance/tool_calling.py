# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Anthropic chat with a tool call and its result."""

from __future__ import annotations

import os
from typing import Any

from anthropic import Anthropic
from anthropic.types import MessageParam, ToolParam

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


def _tool_ids(
    report: LiveCheckReport, attribute_name: str, part_type: str
) -> list[str]:
    return [
        part["id"]
        for entry in report["samples"]
        if "span" in entry
        for attribute in entry["span"]["attributes"]
        if attribute["name"] == attribute_name
        for message in attribute["value"]
        for part in message["parts"]
        if part["type"] == part_type
    ]


class ToolCallingScenario(Scenario):
    expected_spans = {gen_ai_attributes.GenAiOperationNameValues.CHAT.value: 2}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )
    cassette: str = "tool_calling_conformance.yaml"
    beta: bool = False

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        calls = _tool_ids(
            report, gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES, "tool_call"
        )
        assert len(calls) == 1 and calls[0], (
            f"Expected one tool call ID, saw {calls}"
        )
        inputs = gen_ai_attributes.GEN_AI_INPUT_MESSAGES
        assert _tool_ids(report, inputs, "tool_call") == calls
        assert _tool_ids(report, inputs, "tool_call_response") == calls

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        api_key = os.getenv("ANTHROPIC_API_KEY") or "test_anthropic_api_key"
        messages: list[MessageParam] = [
            {"role": "user", "content": "What is the weather in SF?"}
        ]
        tools: list[ToolParam] = [
            {
                "name": "get_weather",
                "description": "Get weather by city",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        with (
            instrument(
                AnthropicInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ),
            vcr.use_cassette(self.cassette),
            Anthropic(api_key=api_key) as client,
        ):
            api = client.beta.messages if self.beta else client.messages
            first = api.create(
                model="claude-sonnet-5-5",
                max_tokens=256,
                messages=messages,
                tools=tools,
            )
            call = next(
                block for block in first.content if block.type == "tool_use"
            )
            messages.append(first.to_param())
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": "Sunny, 18 degrees Celsius.",
                        }
                    ],
                }
            )
            api.create(
                model="claude-sonnet-5-5",
                max_tokens=256,
                messages=messages,
                tools=tools,
            )
