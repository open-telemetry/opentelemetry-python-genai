# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Portkey AI embeddings."""

from __future__ import annotations

import os
from typing import Any

from portkey_ai import Portkey

from opentelemetry.instrumentation.genai.portkey import PortkeyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


class EmbeddingScenario(Scenario):
    expected_spans = {"embeddings": 1}
    expected_metrics = (
        "gen_ai.client.embeddings.duration",
        "gen_ai.client.embeddings.operation.input_tokens",
    )
    # Portkey's Google embed response transform hardcodes
    # ``usage: {prompt_tokens: -1, total_tokens: -1}`` because Gemini's
    # ``embedContent`` response omits token counts, so the span attribute is
    # omitted rather than recording a negative value.
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="gen_ai.usage.input_tokens",
        ),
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
            PortkeyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette("embedding_conformance.yaml"):
                client = Portkey(
                    base_url="http://localhost:8787/v1",
                    provider="google",
                    Authorization=os.environ.get(
                        "GEMINI_API_KEY", "test_gemini_api_key"
                    ),
                )
                client.embeddings.create(
                    input="The quick brown fox jumps over the lazy dog",
                    model="gemini-embedding-001",
                    encoding_format="float",
                )
