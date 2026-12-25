# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: Portkey AI chat completions served by OpenAI."""

from __future__ import annotations

import os
from typing import Any

from portkey_ai import Portkey

from opentelemetry.instrumentation.genai.portkey import PortkeyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class OpenAIInferenceScenario(Scenario):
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
        # Weaver doesn't require this attribute.
        (span,) = [
            entry["span"] for entry in report["samples"] if "span" in entry
        ]
        assert "openai.api.type" in {
            attr["name"] for attr in span["attributes"]
        }

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            PortkeyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette("inference_openai_conformance.yaml"):
                client = Portkey(
                    api_key=os.environ.get(
                        "PORTKEY_API_KEY", "test_portkey_api_key"
                    ),
                    provider="openai",
                    Authorization=os.environ.get(
                        "OPENAI_API_KEY", "test_openai_api_key"
                    ),
                )
                client.chat.completions.create(
                    messages=[
                        {"role": "user", "content": "Say this is a test"}
                    ],
                    model="gpt-4o-mini",
                    stream=False,
                )


class OpenAIInferenceStreamingScenario(Scenario):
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
        # Weaver doesn't require this attribute.
        (span,) = [
            entry["span"] for entry in report["samples"] if "span" in entry
        ]
        assert "openai.api.type" in {
            attr["name"] for attr in span["attributes"]
        }

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            PortkeyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "inference_openai_streaming_conformance.yaml"
            ):
                client = Portkey(
                    api_key=os.environ.get(
                        "PORTKEY_API_KEY", "test_portkey_api_key"
                    ),
                    provider="openai",
                    Authorization=os.environ.get(
                        "OPENAI_API_KEY", "test_openai_api_key"
                    ),
                )
                stream = client.chat.completions.create(
                    messages=[
                        {"role": "user", "content": "Say this is a test"}
                    ],
                    model="gpt-4o-mini",
                    stream=True,
                    stream_options={"include_usage": True},
                )
                for _ in stream:
                    pass
