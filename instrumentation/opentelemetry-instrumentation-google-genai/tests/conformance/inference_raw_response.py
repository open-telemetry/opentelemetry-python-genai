# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: google-genai interactions via raw/streaming accessors."""

from __future__ import annotations

import os
from pathlib import Path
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
    Scenario,
    assert_span_only_streaming,
)
from opentelemetry.test_util_genai.instrumentor import instrument

_STREAM_CASSETTE = str(
    Path(__file__).resolve().parent.parent
    / "interactions"
    / "cassettes"
    / "test_sync_interactions_create_stream.yaml"
)
_STREAM_MODEL = "gemini-3.8-flash"

_BASE_METRICS = (
    "gen_ai.client.inference.duration",
    "gen_ai.client.inference.operation.input_tokens",
    "gen_ai.client.inference.operation.output_tokens",
    "gen_ai.client.inference.usage.input_tokens",
    "gen_ai.client.inference.usage.output_tokens",
    "gen_ai.client.inference.usage.reasoning.output_tokens",
)

_STREAMING_METRICS = (
    *_BASE_METRICS,
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)


def _span_attributes(report: LiveCheckReport) -> dict[str, Any]:
    return {
        attr["name"]: attr["value"]
        for entry in report["samples"]
        if "span" in entry
        for attr in entry["span"]["attributes"]
    }


class InferenceRawResponseScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = _BASE_METRICS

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
            with vcr.use_cassette("inference_conformance.yaml"):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                raw = client.interactions.with_raw_response.create(
                    model="gemini-2.5-flash",
                    input="Hello, how can you help me today?",
                )
                raw.parse()

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        attrs = _span_attributes(report)
        assert attrs.get("gen_ai.response.id") == (
            "v1_ChdMaWM4YXF2ekNMQ1k5TW9QLUpHZ3dBYxIXTGljOGFxdnpDTENZOU1vUC1KR2d3QWM"
        )


class InferenceRawResponseStreamingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = _STREAMING_METRICS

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
            with vcr.use_cassette(_STREAM_CASSETTE):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                raw = client.interactions.with_raw_response.create(
                    model=_STREAM_MODEL,
                    input="Hello, how can you help me today?",
                    stream=True,
                )
                for _ in raw.parse():
                    pass

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "raw streaming chat")
        assert _span_attributes(report).get("gen_ai.request.stream") is True


class InferenceStreamingResponseScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = _STREAMING_METRICS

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
            with vcr.use_cassette(_STREAM_CASSETTE):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                with client.interactions.with_streaming_response.create(
                    model=_STREAM_MODEL,
                    input="Hello, how can you help me today?",
                    stream=True,
                ) as raw:
                    for _ in raw.parse():
                        pass

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "streaming_response chat")
        assert _span_attributes(report).get("gen_ai.request.stream") is True
