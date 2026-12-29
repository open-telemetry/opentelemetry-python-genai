# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Anthropic multimodal chat input."""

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
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from ..conftest import multimodal_input_message

_IMAGE_FILE_ID = "file_01Y2U724wHRo2D9zsfYpvQhK"
_PDF_FILE_ID = "file_01Y6v8cAFmoHdUxx9G1vVdcJ"


class MultimodalScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        key_override = (
            {}
            if os.getenv("ANTHROPIC_API_KEY")
            else {"ANTHROPIC_API_KEY": "test_anthropic_api_key"}
        )
        with mock.patch.dict(os.environ, key_override):
            with instrument(
                AnthropicInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                msg = multimodal_input_message()
                msg["content"].extend(
                    [
                        {
                            "type": "image",
                            "source": {
                                "type": "file",
                                "file_id": _IMAGE_FILE_ID,
                            },
                        },
                        {
                            "type": "document",
                            "source": {
                                "type": "file",
                                "file_id": _PDF_FILE_ID,
                            },
                        },
                    ]
                )
                with vcr.use_cassette(
                    "test_chat_anthropic_multimodal_image_llm_call.yaml"
                ):
                    Anthropic().messages.create(
                        model="claude-sonnet-5-5",
                        max_tokens=100,
                        messages=[msg],
                        extra_headers={
                            "anthropic-beta": "files-api-2025-04-14"
                        },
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
        assert {
            ("blob", "image"),
            ("uri", "image"),
            ("blob", "document"),
            ("uri", "document"),
            ("file", "image"),
            ("file", "document"),
        } <= input_parts


def _attr(span: dict[str, Any], name: str) -> Any:
    for attr in span["attributes"]:
        if attr["name"] == name:
            return attr["value"]
    return None
