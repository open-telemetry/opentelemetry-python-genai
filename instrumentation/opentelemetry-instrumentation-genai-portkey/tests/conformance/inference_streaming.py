# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Portkey AI streamed chat completion."""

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

from . import assert_service_tier


class InferenceStreamingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_service_tier(report, "flex", "flex")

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
            with vcr.use_cassette("inference_streaming_conformance.yaml"):
                client = Portkey(
                    api_key=os.environ.get(
                        "PORTKEY_API_KEY", "test_portkey_api_key"
                    ),
                    provider="google",
                    Authorization=os.environ.get(
                        "GEMINI_API_KEY", "test_gemini_api_key"
                    ),
                )
                stream = client.chat.completions.create(
                    messages=[
                        {"role": "user", "content": "Say this is a test"}
                    ],
                    model="gemini-3.5-flash",
                    stream=True,
                    service_tier="flex",
                )
                for _ in stream:
                    pass
