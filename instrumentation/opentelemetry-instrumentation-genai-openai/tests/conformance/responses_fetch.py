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
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    Scenario,
    assert_span_only_streaming,
)
from opentelemetry.test_util_genai.instrumentor import instrument

from ..test_utils import assert_fetch_usage_details, with_fetch_usage_details

RESPONSE_ID = "resp_0a7ce3756805d7b1006af3356ea88087d2a5d9d1c9f9a62de4"
STREAM_RESPONSE_ID = "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890"
STREAM_CURSOR = 3


def _fetch_attributes(report: LiveCheckReport) -> dict[str, Any]:
    (span,) = (
        sample["span"] for sample in report["samples"] if "span" in sample
    )
    return {attr["name"]: attr["value"] for attr in span["attributes"]}


class ResponsesFetchScenario(Scenario):
    """Fetching a stored response emits a ``fetch_response`` span.

    The operation performs no inference, so no token metrics are recorded.
    """

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_fetch_usage_details(
            _fetch_attributes(report), cache_read=8, cache_write=2, reasoning=3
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
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "responses_fetch_conformance.yaml",
                record_mode="none",
                before_record_response=with_fetch_usage_details,
            ):
                OpenAI().responses.retrieve(RESPONSE_ID)


class ResponsesFetchStreamingScenario(Scenario):
    """Streaming fetch emits ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "streaming fetch_response")
        attributes = _fetch_attributes(report)
        for key, expected in (
            (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, 23),
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, 6),
        ):
            assert type(attributes[key]) is int
            assert attributes[key] == expected
        assert_fetch_usage_details(attributes)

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
