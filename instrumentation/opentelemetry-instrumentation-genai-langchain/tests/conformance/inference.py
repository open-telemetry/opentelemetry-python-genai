# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: langchain chat (inference) via ChatOpenAI."""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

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

_TIMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)


def assert_service_tiers(report: LiveCheckReport) -> None:
    """Assert the request tier is on the span only and the response tier is on
    the span and on duration/token metrics. langchain-openai reports the
    response tier only on the last stream chunk, so it must be absent from
    timing metrics.
    """
    (span_attrs,) = [
        {attr["name"]: attr["value"] for attr in entry["span"]["attributes"]}
        for entry in report["samples"]
        if "span" in entry
    ]
    assert span_attrs["gen_ai.request.service_tier"] == "auto"
    assert span_attrs["gen_ai.response.service_tier"] == "default"

    metrics = [
        entry["metric"] for entry in report["samples"] if "metric" in entry
    ]
    assert metrics
    for metric in metrics:
        for point in metric["data_points"]:
            attrs = {
                attr["name"]: attr["value"] for attr in point["attributes"]
            }
            assert "gen_ai.request.service_tier" not in attrs
            expected = None if metric["name"] in _TIMING_METRICS else "default"
            assert attrs.get("gen_ai.response.service_tier") == expected, (
                metric["name"]
            )


class InferenceScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )
    # langchain can't populate server.address on chat spans.
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
        ),
    )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert_service_tiers(report)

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
                llm = ChatOpenAI(
                    model="gpt-3.5-turbo",
                    temperature=0.1,
                    max_tokens=100,
                    top_p=0.9,
                    frequency_penalty=0.5,
                    presence_penalty=0.5,
                    stop_sequences=["\n", "Human:", "AI:"],
                    seed=100,
                    service_tier="auto",
                )
                with vcr.use_cassette("inference_conformance.yaml"):
                    llm.invoke(
                        [
                            SystemMessage(
                                content="You are a helpful assistant!"
                            ),
                            HumanMessage(
                                content="What is the capital of France?"
                            ),
                        ]
                    )
