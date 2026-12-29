# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: LangChain agent via create_agent."""

from __future__ import annotations

import os
from typing import Any
from unittest import mock

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from tests._api import create_agent_with_filtered_tools

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


class AgentScenario(Scenario):
    agent_name: str | None = None
    streaming = False
    expected_spans = {"invoke_agent": 1, "chat": 3, "execute_tool": 2}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.invoke_agent.duration",
        "gen_ai.execute_tool.duration",
        "gen_ai.invoke_agent.inference_calls",
        "gen_ai.invoke_agent.tool_calls",
    )
    # langchain can't populate server.address on chat spans.
    # invoke_agent provider is unknown at span creation; ls_provider is only
    # available on the chat model callback, not the chain callback.
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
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
                llm = ChatOpenAI(
                    model="gpt-3.5-turbo",
                    temperature=0.1,
                    max_tokens=100,
                    top_p=0.9,
                    seed=100,
                )
                metadata = {"session_id": "test-session-conformance"}
                if self.agent_name is not None:
                    metadata["agent_name"] = self.agent_name
                agent = create_agent_with_filtered_tools(
                    llm, [multiply, add]
                ).with_config({"metadata": metadata})
                inputs = {
                    "messages": [HumanMessage(content="What is (3 * 4) + 7?")]
                }
                with vcr.use_cassette("agent_conformance.yaml"):
                    if self.streaming:
                        for _ in agent.stream(inputs):
                            pass
                    else:
                        agent.invoke(inputs)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        for sample in report["samples"]:
            if "span" not in sample:
                continue
            attrs = {
                a["name"]: a["value"] for a in sample["span"]["attributes"]
            }
            if (
                attrs.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
                == gen_ai_attributes.GenAiOperationNameValues.INVOKE_AGENT.value
            ):
                assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS in attrs


class NamedAgentScenario(AgentScenario):
    agent_name = "math_agent"
    streaming = True
