# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: Google GenAI server-side tool calls."""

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
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


def _span_attributes(report: LiveCheckReport) -> dict[str, Any]:
    spans = [entry["span"] for entry in report["samples"] if "span" in entry]
    assert len(spans) == 1
    return {attr["name"]: attr["value"] for attr in spans[0]["attributes"]}


def _output_parts(report: LiveCheckReport) -> list[dict[str, Any]]:
    output_messages = [
        attribute["value"]
        for entry in report["samples"]
        if "span" in entry
        for attribute in entry["span"]["attributes"]
        if attribute["name"] == "gen_ai.output.messages"
    ]
    assert len(output_messages) == 1
    return output_messages[0][0]["parts"]


class GenerateContentServerToolCallingScenario(Scenario):
    expected_spans = {"generate_content": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        expected_call = {
            "name": "code_execution",
            "server_tool_call": {
                "code": 'print("one")\n',
                "language": "PYTHON",
                "type": "code_execution",
            },
            "type": "server_tool_call",
        }
        expected_response = {
            "server_tool_call_response": {
                "outcome": "OUTCOME_OK",
                "output": "one\n",
                "type": "code_execution",
            },
            "type": "server_tool_call_response",
        }
        assert _output_parts(report) == [
            expected_call,
            expected_response,
            {
                "type": "text",
                "content": 'I have run the Python code to print "one":\n\n',
            },
            expected_call,
            expected_response,
        ]
        attrs = _span_attributes(report)
        assert attrs["gen_ai.usage.input_tokens"] == 169
        assert attrs["gen_ai.usage.text.input_tokens"] == 169

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "generate_content_server_tool_calling_conformance.yaml"
            ):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="Run Python to print one.",
                    config={"tools": [{"code_execution": {}}]},
                )


class InteractionsServerToolCallingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        parts = _output_parts(report)
        calls = [p for p in parts if p["type"] == "server_tool_call"]
        responses = [
            p for p in parts if p["type"] == "server_tool_call_response"
        ]
        assert len(calls) == 1
        assert calls[0] == {
            "type": "server_tool_call",
            "id": "zpsqtr34",
            "name": "google_search",
            "server_tool_call": {
                "type": "google_search",
                "search_type": "web_search",
                "arguments": {"queries": ["OpenTelemetry"]},
            },
        }
        assert len(responses) == 1
        assert responses[0]["id"] == "zpsqtr34"
        assert (
            responses[0]["server_tool_call_response"]["type"]
            == "google_search"
        )
        assert responses[0]["server_tool_call_response"]["is_error"] is False
        results = responses[0]["server_tool_call_response"]["result"]
        assert isinstance(results, list)
        assert len(results) == 5
        assert all(
            isinstance(r.get("search_suggestions"), str)
            and "OpenTelemetry" in r["search_suggestions"]
            for r in results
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
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "interactions_server_tool_calling_conformance.yaml"
            ):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                client.interactions.create(
                    model="gemini-2.5-flash",
                    input="Search for OpenTelemetry.",
                    tools=[{"type": "google_search"}],
                )
