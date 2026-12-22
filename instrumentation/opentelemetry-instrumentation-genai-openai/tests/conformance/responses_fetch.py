# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: OpenAI Responses API fetch by id."""

from __future__ import annotations

from typing import Any, ClassVar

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

from ..test_utils import assert_fetch_usage_details

RESPONSE_ID = "resp_0a7ce3756805d7b1006af3356ea88087d2a5d9d1c9f9a62de4"
STREAM_RESPONSE_ID = "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890"
STREAM_CURSOR = 3


def _assert_fetch_usage(
    report: LiveCheckReport,
    *,
    input_tokens: int = 23,
    output_tokens: int = 6,
    **details: int,
) -> None:
    (span,) = (
        sample["span"] for sample in report["samples"] if "span" in sample
    )
    attributes = {attr["name"]: attr["value"] for attr in span["attributes"]}
    for key, expected in (
        (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens),
        (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens),
    ):
        assert type(attributes[key]) is int
        assert attributes[key] == expected
    assert_fetch_usage_details(attributes, **details)


class ResponsesFetchScenario(Scenario):
    """Fetching a stored response emits a ``fetch_response`` span.

    The operation performs no inference, so no token metrics are recorded.
    """

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)
    cassette: str = "responses_fetch_conformance.yaml"
    expected_usage: ClassVar[dict[str, int]] = {}

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        _assert_fetch_usage(report, **self.expected_usage)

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
            with vcr.use_cassette(self.cassette, record_mode="none"):
                self._retrieve(OpenAI())

    def _retrieve(self, client: OpenAI) -> None:
        client.responses.retrieve(RESPONSE_ID)


class ResponsesFetchUsageScenario(ResponsesFetchScenario):
    """A completed background response reports cache and reasoning tokens."""

    cassette = "responses_fetch_usage.yaml"
    expected_usage = {
        "input_tokens": 13_793,
        "output_tokens": 139,
        "cache_read": 5_568,
        "cache_write": 39,
        "reasoning": 130,
    }

    def _retrieve(self, client: OpenAI) -> None:
        client.responses.retrieve("resp_background_usage", stream=False)


class ResponsesFetchStreamingScenario(Scenario):
    """Streaming fetch emits ``gen_ai.request.stream=true`` on the span only."""

    expected_spans = {"fetch_response": 1}
    expected_metrics = ("gen_ai.client.operation.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_span_only_streaming(report, "streaming fetch_response")
        _assert_fetch_usage(report)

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
