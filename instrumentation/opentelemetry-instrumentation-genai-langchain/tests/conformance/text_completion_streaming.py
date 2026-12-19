# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: langchain streaming text completion via the OpenAI LLM.

Exercises ``.stream()`` so the streaming timing metrics (time-to-first-chunk
and time-per-output-chunk) are emitted and validated alongside the duration
metric.
"""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from langchain_openai import OpenAI

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


class TextCompletionStreamingScenario(Scenario):
    expected_spans = {"text_completion": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    )
    # langchain can't populate server.address on text_completion spans.
    # langchain-openai's completion stream keeps only text and finish_reason
    # from each chunk, so the response id, response model and usage never
    # reach the callbacks.
    expected_violations = tuple(
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring=attribute,
        )
        for attribute in (
            "server.address",
            "gen_ai.response.id",
            "gen_ai.response.model",
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
        )
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        stream_values = [
            attr["value"]
            for entry in report["samples"]
            if "span" in entry
            for attr in entry["span"]["attributes"]
            if attr["name"] == "gen_ai.request.stream"
        ]
        assert stream_values == [True], (
            "streaming text completion should set gen_ai.request.stream=true "
            f"on the text_completion span; saw {stream_values}"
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
            if os.getenv("OPENAI_API_KEY")
            else {"OPENAI_API_KEY": "test_openai_api_key"}
        )
        with mock.patch.dict(os.environ, key_override):
            with instrument(
                LangChainInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ):
                llm = OpenAI(
                    model="gpt-3.5-turbo-instruct",
                    temperature=0.1,
                    max_tokens=20,
                    top_p=0.9,
                    frequency_penalty=0.5,
                    presence_penalty=0.5,
                    seed=100,
                    # Older langchain-openai always sends logit_bias; setting
                    # it keeps the request body the same across versions.
                    logit_bias={},
                )
                with vcr.use_cassette(
                    "text_completion_streaming_conformance.yaml"
                ):
                    for _ in llm.stream("What is the capital of France?"):
                        pass
