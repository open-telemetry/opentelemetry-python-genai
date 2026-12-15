# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios for OpenAI structured outputs."""

from __future__ import annotations

from abc import abstractmethod

from openai import OpenAI
from vcr import VCR

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from ..structured_outputs_utils import STRUCTURED_OUTPUT_PROMPT, CalendarEvent
from ..test_utils import DEFAULT_MODEL, USER_ONLY_PROMPT


class _StructuredOutputScenario(Scenario):
    expected_spans = {gen_ai_attributes.GenAiOperationNameValues.CHAT.value: 1}
    expected_metrics = (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION,
        gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE,
    )
    cassette: str

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: VCR,
    ) -> None:
        with instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(self.cassette), OpenAI() as client:
                self._parse(client)

    @abstractmethod
    def _parse(self, client: OpenAI) -> None: ...

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        output_types = [
            attr["value"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
            if attr["name"] == gen_ai_attributes.GEN_AI_OUTPUT_TYPE
        ]
        assert output_types == [
            gen_ai_attributes.GenAiOutputTypeValues.JSON.value
        ]


class ChatCompletionsStructuredOutputScenario(_StructuredOutputScenario):
    cassette = "test_structured_output_with_content.yaml"

    def _parse(self, client: OpenAI) -> None:
        client.chat.completions.parse(
            model=DEFAULT_MODEL,
            messages=STRUCTURED_OUTPUT_PROMPT,
            response_format=CalendarEvent,
        )


# The SDK uses the model class name as the schema name in the recorded request.
class _ParseCalendarEvent(CalendarEvent):
    pass


class ResponsesStructuredOutputScenario(_StructuredOutputScenario):
    cassette = "test_responses_parse_basic[content_mode0].yaml"

    def _parse(self, client: OpenAI) -> None:
        client.responses.parse(
            model=DEFAULT_MODEL,
            instructions="You are a helpful assistant.",
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_ParseCalendarEvent,
            stream=False,
        )
