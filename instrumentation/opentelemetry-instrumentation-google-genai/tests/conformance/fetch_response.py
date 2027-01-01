# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Google GenAI interaction retrieval."""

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

_INTERACTION_ID = (
    "v1_ChQ0Qzd5YW9ZSjhZbkswd19GZ2Q5URIUNEM3eWFvWUo4WW5LMHdfRmdkOVE"
)
_CACHED_INTERACTION_ID = "v1_example_cached_interaction"
_STREAM_BACKGROUND_MODEL = "gemini-3.8-flash"
_STREAM_CASSETTE = str(
    Path(__file__).resolve().parent.parent
    / "interactions"
    / "cassettes"
    / "test_sync_interactions_get_streaming.yaml"
)


class FetchResponseScenario(Scenario):
    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)
    interaction_id = _INTERACTION_ID
    cassette = "interactions_fetch_response_conformance.yaml"

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from opentelemetry.test_util_genai.instrumentor import instrument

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
                client.interactions.get(self.interaction_id)


class FetchResponseCachedTokensScenario(FetchResponseScenario):
    """Fetch an interaction whose prompt was partly served from cache."""

    interaction_id = _CACHED_INTERACTION_ID
    cassette = "interactions_fetch_response_cached_tokens_conformance.yaml"

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        # Weaver does not require this optional attribute on its own.
        assert any(
            attribute["name"] == "gen_ai.usage.cache_read.input_tokens"
            for entry in report["samples"]
            if "span" in entry
            for attribute in entry["span"]["attributes"]
        )


class FetchResponseStreamingScenario(Scenario):
    """Streaming fetch emits ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "streaming fetch_response")

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from opentelemetry.test_util_genai.instrumentor import instrument

        with vcr.use_cassette(_STREAM_CASSETTE):
            client = Client(
                api_key=os.getenv(
                    "GOOGLE_API_KEY", "test_google_genai_api_key"
                ),
                vertexai=False,
            )
            # Start the background interaction before instrumenting so the
            # scenario stays re-recordable while isolating `fetch_response`.
            created = client.interactions.create(
                model=_STREAM_BACKGROUND_MODEL,
                input="Write a short guide on space exploration.",
                background=True,
            )
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                for _ in client.interactions.get(created.id, stream=True):
                    pass
