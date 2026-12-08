# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: anthropic beta chat via ``with_raw_response``.

``with_raw_response`` hands the caller the HTTP response and defers
deserialization to ``parse()``, so the instrumentation builds its telemetry on
a different path than a plain ``messages.create``. These scenarios check that
the path still produces a spec-conformant ``chat`` span and metric set, for
both the non-streaming and the streaming response.
"""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from anthropic import Anthropic

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def _api_key_override() -> dict[str, str]:
    if os.getenv("ANTHROPIC_API_KEY"):
        return {}
    return {"ANTHROPIC_API_KEY": "test_anthropic_api_key"}


class InferenceBetaRawResponseScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.operation.duration",
        "gen_ai.client.token.usage",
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
                with vcr.use_cassette(
                    "test_sync_messages_beta_create_with_raw_response.yaml"
                ):
                    raw_response = (
                        Anthropic().beta.messages.with_raw_response.create(
                            model="claude-sonnet-5-5",
                            max_tokens=100,
                            messages=[
                                {
                                    "role": "user",
                                    "content": "Say hello in one word.",
                                }
                            ],
                        )
                    )
                    raw_response.parse()


class InferenceBetaRawResponseStreamingScenario(Scenario):
    expected_spans = {"chat": 1}
    # The recorded beta cassette emits a single text_delta, so TPOC is omitted.
    expected_metrics = (
        "gen_ai.client.operation.duration",
        "gen_ai.client.token.usage",
        "gen_ai.client.operation.time_to_first_chunk",
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        tpoc_count = report["statistics"]["seen_registry_metrics"].get(
            "gen_ai.client.operation.time_per_output_chunk", 0
        )
        assert tpoc_count == 0, (
            "single-output stream should not emit "
            "gen_ai.client.operation.time_per_output_chunk; "
            f"saw {tpoc_count} observation(s)"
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
                with vcr.use_cassette(
                    "test_sync_messages_beta_create_streaming_with_raw_response.yaml"
                ):
                    raw_response = (
                        Anthropic().beta.messages.with_raw_response.create(
                            model="claude-sonnet-5-5",
                            max_tokens=100,
                            messages=[
                                {
                                    "role": "user",
                                    "content": "Say hello in one word.",
                                }
                            ],
                            stream=True,
                        )
                    )
                    for _ in raw_response.parse():
                        pass
