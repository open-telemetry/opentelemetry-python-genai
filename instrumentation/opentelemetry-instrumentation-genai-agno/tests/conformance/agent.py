# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: basic agent run for Agno."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

from agno.agent import Agent
from agno.models.response import ModelResponse
from agno.tools.function import Function, FunctionCall
from tests.mock_model import MockModel

from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


def _sample_tool(x: int) -> int:
    """Double a number."""
    return x * 2


def _make_tool_call(call_id: str) -> FunctionCall:
    func = Function.from_callable(_sample_tool)
    return FunctionCall(
        function=func,
        arguments={"x": 5},
        call_id=call_id,
    )


def _tool_agent_names(report: LiveCheckReport) -> list[str | None]:
    names: list[str | None] = []
    for entry in report["samples"]:
        if "span" not in entry:
            continue
        attrs = {
            attr["name"]: attr["value"] for attr in entry["span"]["attributes"]
        }
        if attrs.get("gen_ai.operation.name") == "execute_tool":
            names.append(attrs.get("gen_ai.agent.name"))
    return names


class AgentScenario(Scenario):
    expected_spans = {"invoke_agent": 1, "execute_tool": 1}
    expected_metrics = (
        "gen_ai.invoke_agent.duration",
        "gen_ai.invoke_agent.inference_calls",
        "gen_ai.invoke_agent.tool_calls",
        "gen_ai.execute_tool.duration",
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):

            def fake_response(*args: Any, **kwargs: Any) -> ModelResponse:
                _make_tool_call("call-conformance").execute()
                return ModelResponse(content="Conformance Hello back!")

            agent = Agent(
                name="test-conformance-agent",
                model=MockModel(id="mock-model"),
                session_id="session-conformance",
                tools=[_sample_tool],
            )
            with (
                patch.object(Agent, "run", wraps=agent.run),
                patch(
                    "agno.models.base.Model.response",
                    side_effect=fake_response,
                ),
            ):
                agent.run("hello conformance world")

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert _tool_agent_names(report) == ["test-conformance-agent"]


class AgentStreamingToolScenario(Scenario):
    """Named Agno agents executing tools during sync and async streaming."""

    expected_spans = {"invoke_agent": 2, "execute_tool": 2}
    expected_metrics = (
        "gen_ai.invoke_agent.duration",
        "gen_ai.invoke_agent.inference_calls",
        "gen_ai.invoke_agent.tool_calls",
        "gen_ai.execute_tool.duration",
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            sync_agent = Agent(
                name="test-conformance-stream-agent",
                model=MockModel(id="mock-model"),
                session_id="session-conformance-stream",
                tools=[_sample_tool],
            )

            def fake_stream(*args: Any, **kwargs: Any):
                _make_tool_call("call-conformance-sync-stream").execute()
                yield ModelResponse(content="Sync stream response")

            with patch(
                "agno.models.base.Model.response_stream",
                side_effect=fake_stream,
            ):
                for _ in sync_agent.run("hello sync stream", stream=True):
                    pass

            async_agent = Agent(
                name="test-conformance-async-stream-agent",
                model=MockModel(id="mock-model"),
                session_id="session-conformance-async-stream",
                tools=[_sample_tool],
            )

            async def fake_astream(*args: Any, **kwargs: Any):
                await _make_tool_call(
                    "call-conformance-async-stream"
                ).aexecute()
                yield ModelResponse(content="Async stream response")

            async def _run_async() -> None:
                with patch(
                    "agno.models.base.Model.aresponse_stream",
                    side_effect=fake_astream,
                ):
                    async for _ in async_agent.arun(
                        "hello async stream", stream=True
                    ):
                        pass

            asyncio.run(_run_async())

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        assert sorted(
            name for name in _tool_agent_names(report) if name is not None
        ) == [
            "test-conformance-async-stream-agent",
            "test-conformance-stream-agent",
        ]
