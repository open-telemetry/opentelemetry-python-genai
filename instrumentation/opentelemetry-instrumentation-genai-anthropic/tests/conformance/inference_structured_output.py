# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: anthropic structured output (gen_ai.output.type)."""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from anthropic import Anthropic
from pydantic import BaseModel

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class _Greeting(BaseModel):
    greeting: str


def _api_key_override() -> dict[str, str]:
    if os.getenv("ANTHROPIC_API_KEY"):
        return {}
    return {"ANTHROPIC_API_KEY": "test_anthropic_api_key"}


class InferenceStructuredOutputScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        span_attr_names = {
            attr["name"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
        }
        assert GenAIAttributes.GEN_AI_OUTPUT_TYPE in span_attr_names, (
            f"expected {GenAIAttributes.GEN_AI_OUTPUT_TYPE} on chat span"
        )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with mock.patch.dict(os.environ, _api_key_override()):
            with instrument(
                AnthropicInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                with vcr.use_cassette("test_sync_messages_parse_basic.yaml"):
                    Anthropic().messages.parse(
                        model="claude-haiku-4-5",
                        max_tokens=100,
                        messages=[
                            {
                                "role": "user",
                                "content": "Return JSON with a greeting field set to hello.",
                            }
                        ],
                        output_format=_Greeting,
                    )


class InferenceStructuredOutputStreamingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        span_attr_names = {
            attr["name"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
        }
        assert GenAIAttributes.GEN_AI_OUTPUT_TYPE in span_attr_names, (
            f"expected {GenAIAttributes.GEN_AI_OUTPUT_TYPE} on chat span"
        )
        assert GenAIAttributes.GEN_AI_REQUEST_STREAM in span_attr_names, (
            f"expected {GenAIAttributes.GEN_AI_REQUEST_STREAM} on chat span"
        )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with mock.patch.dict(os.environ, _api_key_override()):
            with instrument(
                AnthropicInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                with vcr.use_cassette("test_sync_messages_stream.yaml"):
                    with Anthropic().messages.stream(
                        model="claude-sonnet-5-5",
                        max_tokens=100,
                        messages=[
                            {
                                "role": "user",
                                "content": "Say hello in one word.",
                            }
                        ],
                        output_config={
                            "format": {
                                "type": "json_schema",
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "greeting": {"type": "string"}
                                    },
                                    "required": ["greeting"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                    ) as stream:
                        for _ in stream:
                            pass
