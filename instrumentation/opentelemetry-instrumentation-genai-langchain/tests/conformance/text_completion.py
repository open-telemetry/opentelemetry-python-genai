# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: langchain text completion via the OpenAI LLM."""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from langchain_openai import OpenAI

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def completion_llm(*, max_retries: int = 2) -> OpenAI:
    """Build the OpenAI completion LLM whose requests the cassettes record."""
    return OpenAI(
        model="gpt-3.5-turbo-instruct",
        temperature=0.1,
        max_tokens=20,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.5,
        seed=100,
        # Older langchain-openai always sends logit_bias; setting it keeps the
        # request body the same across versions.
        logit_bias={},
        max_retries=max_retries,
    )


class TextCompletionScenario(Scenario):
    expected_spans = {"text_completion": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )
    # langchain can't populate server.address on text_completion spans, and
    # langchain-openai's completion LLM doesn't report the response id.
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
        ),
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="gen_ai.response.id",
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
                with vcr.use_cassette("text_completion_conformance.yaml"):
                    completion_llm().invoke("What is the capital of France?")
