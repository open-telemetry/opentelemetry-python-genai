# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Google GenAI streaming managed-agent interaction."""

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

_AGENT = "deep-research-preview-04-2026"
_CASSETTE = "interactions_agent_streaming_conformance.yaml"


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None


class InteractionsAgentStreamingScenario(Scenario):
    """Streaming managed-agent interaction sets ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"invoke_agent": 1}
    expected_metrics = (
        "gen_ai.client.operation.duration",
        "gen_ai.client.token.usage",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)

        spans = [
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "invoke_agent"
        ]
        assert len(spans) == 1, "expected exactly one invoke_agent span"
        span = spans[0]

        assert _attr(span, "gen_ai.agent.name") == _AGENT
        stream_value = _attr(span, "gen_ai.request.stream")
        assert stream_value is True and type(stream_value) is bool, (
            "streaming invoke_agent should set gen_ai.request.stream=true "
            f"on the span; saw {stream_value!r}"
        )

        metric_entries = [
            entry["metric"] for entry in report["samples"] if "metric" in entry
        ]
        metric_names = {metric["name"] for metric in metric_entries}
        for metric_name in self.expected_metrics:
            matching_metrics = [
                metric
                for metric in metric_entries
                if metric["name"] == metric_name
            ]
            assert matching_metrics, f"expected {metric_name}"
            for metric in matching_metrics:
                assert metric["data_points"]
                for point in metric["data_points"]:
                    attr_names = {attr["name"] for attr in point["attributes"]}
                    assert "gen_ai.request.stream" not in attr_names
        assert (
            "gen_ai.client.operation.time_to_first_chunk" not in metric_names
        )
        assert (
            "gen_ai.client.operation.time_per_output_chunk" not in metric_names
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
            with vcr.use_cassette(_CASSETTE):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                stream = client.interactions.create(
                    agent=_AGENT,
                    input="What is the capital of France? Reply in one sentence.",
                    background=True,
                    stream=True,
                )
                for _ in stream:
                    pass
