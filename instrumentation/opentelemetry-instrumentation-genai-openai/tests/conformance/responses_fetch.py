# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: OpenAI Responses API fetch by id."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

RESPONSE_ID = "resp_0a7ce3756805d7b1006af3356ea88087d2a5d9d1c9f9a62de4"
STREAM_RESPONSE_ID = "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890"
STREAM_CURSOR = 3


class ResponsesFetchScenario(Scenario):
    """Fetching a stored response emits a ``fetch_response`` span.

    The operation performs no inference, so no token usage is recorded and
    ``gen_ai.client.token.usage`` is intentionally absent.
    """

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette("responses_fetch_conformance.yaml"):
                OpenAI().responses.retrieve(RESPONSE_ID)


class ResponsesFetchStreamingScenario(Scenario):
    """Streaming fetch emits ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"fetch_response": 1}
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
            "streaming fetch_response should set gen_ai.request.stream=true "
            f"on the span; saw {stream_values!r}"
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
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "test_responses_retrieve_streaming[content_mode0].yaml"
            ):
                stream = OpenAI().responses.retrieve(
                    STREAM_RESPONSE_ID,
                    stream=True,
                    starting_after=STREAM_CURSOR,
                )
                for _ in stream:
                    pass
