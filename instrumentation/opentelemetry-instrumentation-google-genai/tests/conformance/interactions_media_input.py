# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: google-genai interactions with inline and URI media inputs."""

from __future__ import annotations

import os
from typing import Any

from google.genai import Client
from google.genai.interactions import (
    TextContent,
    UserInputStep,
)

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from ..interactions.util import (
    sample_media_expected_parts,
    sample_media_sdk_items,
)

_PROMPT = "Reply with OK if you received all attachments."


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None


class InteractionsMediaInputScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.cache_read.input_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        api_key = (
            os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or "test_google_genai_api_key"
        )
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette("interactions_media_input_conformance.yaml"):
                client = Client(api_key=api_key, vertexai=False)
                client.interactions.create(
                    model="gemini-2.5-flash",
                    input=[
                        UserInputStep(
                            type="user_input",
                            content=[
                                TextContent(type="text", text=_PROMPT),
                                *sample_media_sdk_items(),
                            ],
                        )
                    ],
                )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        input_parts = {
            (part["type"], part.get("modality"))
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "chat"
            for message in _attr(entry["span"], "gen_ai.input.messages") or ()
            for part in message["parts"]
        }
        expected_parts = {
            (part["type"], part.get("modality"))
            for part in sample_media_expected_parts()
        }
        assert expected_parts <= input_parts
