# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: google-genai tool execution (non-streaming and streaming)."""

from __future__ import annotations

import os
from typing import Any

from google.genai import Client

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None


class ToolCallingScenario(Scenario):
    expected_spans = {"generate_content": 2, "execute_tool": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.execute_tool.duration",
    )
    expected_violations = (
        # The SDK invokes the tool with its arguments only, and the Gemini API
        # does not return a function call id here.
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="gen_ai.tool.call.id",
        ),
    )
    cassette = "tool_calling_conformance.yaml"
    model = "gemini-2.5-flash"
    response_ids = ("SDDyari6N5-o5NoPoc-H2AU", "STDyaoPFMfzMytMP4p6H6AU")
    stream = False

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        def get_weather(location: str) -> str:
            """Get weather for location"""
            return "sunny"

        get_weather.__annotations__ = {"location": str, "return": str}

        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(self.cassette):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                if self.stream:
                    for _ in client.models.generate_content_stream(
                        model=self.model,
                        contents="What is the weather in Boston?",
                        config={"tools": [get_weather]},
                    ):
                        pass
                else:
                    client.models.generate_content(
                        model=self.model,
                        contents="What is the weather in Boston?",
                        config={"tools": [get_weather]},
                    )

    def _get_turn_spans(
        self, report: LiveCheckReport
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        inference_spans = [
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name")
            == "generate_content"
        ]
        assert len(inference_spans) == 2
        spans_by_id = {
            _attr(span, "gen_ai.response.id"): span for span in inference_spans
        }
        return (
            spans_by_id[self.response_ids[0]],
            spans_by_id[self.response_ids[1]],
        )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        turn1, turn2 = self._get_turn_spans(report)

        turn1_outputs = _attr(turn1, "gen_ai.output.messages")
        assert any(
            part.get("type") == "tool_call"
            and part.get("name") == "get_weather"
            and part.get("arguments") == {"location": "Boston"}
            for msg in turn1_outputs
            for part in msg.get("parts", [])
        )

        turn2_inputs = _attr(turn2, "gen_ai.input.messages")
        assert any(
            part.get("type") == "tool_call_response"
            and part.get("response") == {"result": "sunny"}
            for msg in turn2_inputs
            for part in msg.get("parts", [])
        )
        turn2_outputs = _attr(turn2, "gen_ai.output.messages")
        assert any(
            part.get("type") == "text"
            and part.get("content") == "The weather in Boston is sunny."
            for msg in turn2_outputs
            for part in msg.get("parts", [])
        )


class ToolCallingStreamingScenario(ToolCallingScenario):
    cassette = "tool_calling_streaming_conformance.yaml"
    model = "gemini-3.5-flash-lite"
    response_ids = ("6C0ja6HZGezG0PEPxaiC6AQ", "6y0ja5K6LOzSsNYPt8mXsQs")
    stream = True
    expected_metrics = (
        *ToolCallingScenario.expected_metrics,
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        for span in self._get_turn_spans(report):
            assert _attr(span, "gen_ai.request.stream") is True
