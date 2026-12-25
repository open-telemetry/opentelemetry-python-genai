# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: openai-v2 embeddings."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class EmbeddingScenario(Scenario):
    expected_spans = {"embeddings": 2}
    expected_metrics = (
        "gen_ai.client.embeddings.duration",
        "gen_ai.client.embeddings.operation.input_tokens",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        for entry in report["samples"]:
            if "span" not in entry:
                continue
            attrs = {
                a["name"]: a["value"] for a in entry["span"]["attributes"]
            }
            assert attrs["gen_ai.response.model"] == "text-embedding-3-small"
            assert attrs["gen_ai.usage.input_tokens"] == 7
            assert attrs["gen_ai.embeddings.dimension.count"] == 1536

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
                "embedding_conformance.yaml", allow_playback_repeats=True
            ):
                client = OpenAI()
                kwargs = {
                    "input": "The quick brown fox jumps over the lazy dog",
                    "model": "text-embedding-3-small",
                }
                client.embeddings.create(**kwargs)
                # Not parsed: the span must not depend on the caller's parse().
                client.embeddings.with_raw_response.create(**kwargs)
