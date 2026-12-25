# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: two prompts streamed into one run.

An ``AsyncIterable`` prompt makes the SDK run one turn per prompt inside a
single invocation, so one agent span carries two user messages, two assistant
messages and two results. ``modelUsage`` on a result is a running total for the
whole run, so the last result holds the run's usage rather than that turn's.
"""

from __future__ import annotations

from typing import Any

import anyio
import claude_agent_sdk
from claude_agent_sdk.types import ClaudeAgentOptions

from opentelemetry.instrumentation.genai.claude_agent_sdk import (
    ClaudeAgentSDKInstrumentor,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from .._replay import ReplayTransport, _message, assistant, result

PROMPTS = ["Read /tmp/a.txt", "Now summarise it"]
USAGE = (350, 62)


def _model_usage(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "claude-sonnet-4-5": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "cacheReadInputTokens": 0,
            "cacheCreationInputTokens": 0,
            "webSearchRequests": 0,
            "costUSD": 0.0,
            "contextWindow": 200000,
            "maxOutputTokens": 8192,
        }
    }


STREAM = [
    _message(session_id="conformance", model="claude-sonnet-4-5"),
    assistant(
        [{"type": "text", "text": "First."}],
        usage=(12, 20),
        session_id="conformance",
        stop_reason="end_turn",
    ),
    result(
        usage=(20, 38),
        session_id="conformance",
        stop_reason="end_turn",
        model_usage=_model_usage(120, 20),
    ),
    assistant(
        [{"type": "text", "text": "Second."}],
        usage=(30, 52),
        session_id="conformance",
        stop_reason="max_tokens",
    ),
    result(
        usage=(30, 52),
        session_id="conformance",
        stop_reason="max_tokens",
        model_usage=_model_usage(*USAGE),
    ),
]


async def _run_turn() -> None:
    async def _prompts():
        for text in PROMPTS:
            yield {
                "type": "user",
                "message": {"role": "user", "content": text},
            }

    options = ClaudeAgentOptions(model="claude-sonnet-4-5")
    async for _ in claude_agent_sdk.query(
        prompt=_prompts(),
        options=options,
        transport=ReplayTransport(STREAM),
    ):
        pass


class StreamedPromptScenario(Scenario):
    expected_spans = {"invoke_agent": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            ClaudeAgentSDKInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            anyio.run(_run_turn)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        agent = next(
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and entry["span"]["name"].startswith("invoke_agent")
        )
        attributes = {a["name"]: a["value"] for a in agent["attributes"]}
        prompts = [
            part["content"]
            for message in attributes["gen_ai.input.messages"]
            for part in message["parts"]
        ]
        assert prompts == PROMPTS
        assert attributes["gen_ai.usage.input_tokens"] == USAGE[0]
        assert attributes["gen_ai.usage.output_tokens"] == USAGE[1]
