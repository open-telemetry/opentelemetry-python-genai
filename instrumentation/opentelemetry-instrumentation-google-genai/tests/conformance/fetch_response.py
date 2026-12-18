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
_STREAM_BACKGROUND_MODEL = "gemini-3.8-flash"
_STREAM_CASSETTE = str(
    Path(__file__).resolve().parent.parent
    / "interactions"
    / "cassettes"
    / "test_sync_interactions_get_streaming.yaml"
)


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None


def _part_types(messages: list[dict[str, Any]] | None) -> list[str]:
    return [
        part["type"]
        for message in (messages or [])
        for part in message["parts"]
    ]


def _assert_fetch_response_span(
    report: LiveCheckReport, expected_response_id: str
) -> None:
    spans = [
        entry["span"]
        for entry in report["samples"]
        if "span" in entry
        and _attr(entry["span"], "gen_ai.operation.name") == "fetch_response"
    ]
    assert len(spans) == 1, "expected exactly one fetch_response span"
    span = spans[0]

    assert _attr(span, "gen_ai.response.id") == expected_response_id
    assert _attr(span, "gen_ai.response.status") == "completed"
    assert _part_types(_attr(span, "gen_ai.output.messages")) == ["text"]
    # A fetch performs no inference: the fetched interaction's token counts
    # belong to the original generation and must not be reported here.
    for name in (
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
    ):
        assert _attr(span, name) is None, f"{name} must not be recorded"
    # A fetched response carries no record of the original request's input.
    assert _attr(span, "gen_ai.input.messages") is None


class FetchResponseScenario(Scenario):
    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        _assert_fetch_response_span(report, _INTERACTION_ID)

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
            with vcr.use_cassette(
                "interactions_fetch_response_conformance.yaml"
            ):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                client.interactions.get(_INTERACTION_ID)


class FetchResponseStreamingScenario(Scenario):
    """Streaming fetch emits ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def __init__(self) -> None:
        self._interaction_id: str | None = None

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "streaming fetch_response")
        assert self._interaction_id is not None
        _assert_fetch_response_span(report, self._interaction_id)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from opentelemetry.test_util_genai.instrumentor import instrument

        self._interaction_id = None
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
            self._interaction_id = created.id
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                for _ in client.interactions.get(created.id, stream=True):
                    pass


class FetchResponseRawResponseScenario(Scenario):
    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        _assert_fetch_response_span(report, _INTERACTION_ID)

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
            with vcr.use_cassette(
                "interactions_fetch_response_conformance.yaml"
            ):
                client = Client(
                    api_key=os.getenv(
                        "GOOGLE_API_KEY", "test_google_genai_api_key"
                    ),
                    vertexai=False,
                )
                raw = client.interactions.with_raw_response.get(_INTERACTION_ID)
                raw.parse()


class FetchResponseRawResponseStreamingScenario(Scenario):
    """Streaming fetch via ``with_streaming_response`` defers until drained."""

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def __init__(self) -> None:
        self._interaction_id: str | None = None

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "raw streaming fetch_response")
        assert self._interaction_id is not None
        _assert_fetch_response_span(report, self._interaction_id)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from opentelemetry.test_util_genai.instrumentor import instrument

        self._interaction_id = None
        with vcr.use_cassette(_STREAM_CASSETTE):
            client = Client(
                api_key=os.getenv(
                    "GOOGLE_API_KEY", "test_google_genai_api_key"
                ),
                vertexai=False,
            )
            created = client.interactions.create(
                model=_STREAM_BACKGROUND_MODEL,
                input="Write a short guide on space exploration.",
                background=True,
            )
            self._interaction_id = created.id
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                with client.interactions.with_streaming_response.get(
                    created.id, stream=True
                ) as raw:
                    for _ in raw.parse():
                        pass
