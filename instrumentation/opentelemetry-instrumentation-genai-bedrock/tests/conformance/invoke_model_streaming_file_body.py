# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: bedrock invoke_model_with_response_stream with a seekable body."""

from __future__ import annotations

import io
import json
from typing import Any

import boto3

from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.instrumentor import instrument

from .invoke_model_file_body import (
    _MAX_GEN_LEN,
    _PROMPT,
    _REQUEST,
    _TEMPERATURE,
    _TOP_P,
)
from .invoke_model_streaming import InvokeModelStreamingScenario


class InvokeModelStreamingFileBodyScenario(InvokeModelStreamingScenario):
    """The streaming chat scenario, with the request body as a seekable file.

    The request is serialized the same way, so the streaming cassette answers
    it; what changes is that the bytes reach the SDK through the ``read`` calls
    the instrumentation records rather than a string it could parse directly.
    """

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        attributes = {
            attr["name"]: attr["value"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
        }
        expected = {
            "gen_ai.request.max_tokens": _MAX_GEN_LEN,
            "gen_ai.request.temperature": _TEMPERATURE,
            "gen_ai.request.top_p": _TOP_P,
        }
        seen = {name: attributes.get(name) for name in expected}
        assert seen == expected, (
            "the file-like streaming body should supply the request parameters; "
            f"expected {expected}, saw {seen}"
        )
        messages = attributes.get("gen_ai.input.messages")
        assert messages, (
            "SPAN_ONLY should record the prompt read from the file-like body; "
            f"saw attributes {sorted(attributes)}"
        )
        assert json.dumps(messages).count(_PROMPT) == 1, messages

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with vcr.use_cassette(
                "test_invoke_model_stream_llama_conformance.yaml"
            ):
                client = boto3.client(
                    "bedrock-runtime", region_name="us-east-1"
                )
                response = client.invoke_model_with_response_stream(
                    modelId="meta.llama3-8b-instruct-v1:0",
                    body=io.BytesIO(json.dumps(_REQUEST).encode()),
                )
                body = response.get("body")
                if body:
                    for _ in body:
                        pass
