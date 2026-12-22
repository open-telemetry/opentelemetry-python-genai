# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: google-genai interactions function tool calling."""

from __future__ import annotations

import os
from typing import Any

from google.genai import Client
from google.genai.interactions import (
    Function,
    FunctionCallStep,
    FunctionResultStep,
    TextContent,
)

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from ..interactions.util import expected_interaction_output_parts

_MODEL = "gemini-3.8-flash"
_PROMPT = "What is the weather in Paris?"
_WEATHER_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
_FORECAST_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
    },
    "required": ["city"],
}
_TOOL_RESULT_TEXT = "22C and sunny"

_EXPECTED_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": _WEATHER_PARAMS,
    },
    {
        "type": "function",
        "name": "get_forecast",
        "description": "Get the multi-day forecast for a city.",
        "parameters": _FORECAST_PARAMS,
    },
]


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None


class InteractionsToolCallingScenario(Scenario):
    expected_spans = {"chat": 2}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
    )

    def __init__(self) -> None:
        self._first_response: Any = None
        self._call_step: FunctionCallStep | None = None
        self._second_response: Any = None

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        api_key = (
            os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or "test_google_genai_api_key"
        )
        tools = [
            Function(
                name="get_weather",
                description="Get the current weather for a city.",
                parameters=_WEATHER_PARAMS,
            ),
            Function(
                name="get_forecast",
                description="Get the multi-day forecast for a city.",
                parameters=_FORECAST_PARAMS,
            ),
        ]
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "interactions_tool_calling_conformance.yaml"
            ):
                client = Client(api_key=api_key, vertexai=False)
                first_response = client.interactions.create(
                    model=_MODEL,
                    input=_PROMPT,
                    tools=tools,
                )
                call_step = next(
                    step
                    for step in (first_response.steps or [])
                    if isinstance(step, FunctionCallStep)
                )
                second_response = client.interactions.create(
                    model=_MODEL,
                    previous_interaction_id=first_response.id,
                    input=[
                        FunctionResultStep(
                            call_id=call_step.id,
                            name=call_step.name,
                            result=[TextContent(text=_TOOL_RESULT_TEXT)],
                        )
                    ],
                    tools=tools,
                )
                self._first_response = first_response
                self._call_step = call_step
                self._second_response = second_response

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert self._first_response is not None
        assert self._call_step is not None
        assert self._second_response is not None
        assert self._first_response.id
        assert self._call_step.id
        assert self._call_step.name == "get_weather"
        assert isinstance(self._call_step.arguments, dict)
        assert (
            "paris" in str(self._call_step.arguments.get("city", "")).lower()
        )

        first_expected_parts = expected_interaction_output_parts(
            self._first_response
        )
        assert any(
            part["type"] == "tool_call"
            and part["id"] == self._call_step.id
            and part["name"] == "get_weather"
            and part["arguments"] == self._call_step.arguments
            for part in first_expected_parts
        )
        second_expected_parts = expected_interaction_output_parts(
            self._second_response
        )
        assert any(
            part["type"] == "text" and part["content"]
            for part in second_expected_parts
        )

        spans = [
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "chat"
        ]
        assert len(spans) == 2
        first_span, second_span = spans

        assert (
            _attr(first_span, "gen_ai.tool.definitions")
            == _EXPECTED_TOOL_DEFINITIONS
        )
        assert _attr(first_span, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [{"type": "text", "content": _PROMPT}],
            }
        ]
        assert _attr(first_span, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": first_expected_parts,
            }
        ]
        assert _attr(first_span, "gen_ai.response.finish_reasons") == [
            "tool_calls"
        ]

        assert (
            _attr(second_span, "gen_ai.tool.definitions")
            == _EXPECTED_TOOL_DEFINITIONS
        )
        assert (
            _attr(second_span, "gen_ai.request.previous_response.id")
            == self._first_response.id
        )
        assert _attr(second_span, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": self._call_step.id,
                        "response": [
                            {"type": "text", "text": _TOOL_RESULT_TEXT}
                        ],
                    }
                ],
            }
        ]
        assert _attr(second_span, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": second_expected_parts,
            }
        ]
        assert _attr(second_span, "gen_ai.response.finish_reasons") == ["stop"]
