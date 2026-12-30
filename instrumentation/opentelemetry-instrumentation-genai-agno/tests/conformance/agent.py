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


class AgentTokenUsageScenario(Scenario):
    """Require optional usage attributes that Weaver alone cannot require."""

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        for entry in report["samples"]:
            if "span" not in entry:
                continue
            attrs = {
                attr["name"]: attr["value"]
                for attr in entry["span"]["attributes"]
            }
            if attrs.get("gen_ai.operation.name") == "invoke_agent":
                assert "gen_ai.usage.input_tokens" in attrs
                assert "gen_ai.usage.output_tokens" in attrs


class AgentUsageScenario(AgentTokenUsageScenario):
    """A real agent run with usage-bearing provider responses."""

    expected_spans = {"invoke_agent": 1, "chat": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from tests.mock_model import ScriptedModel

        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            agent = Agent(
                name="test-conformance-usage-agent",
                model=ScriptedModel(
                    [_usage_response()], base_url="https://api.anthropic.com"
                ),
                session_id="session-conformance-usage",
            )
            agent.run("hello conformance usage")


class AgentEventStreamScenario(AgentTokenUsageScenario):
    """Conformance scenario: an agent event stream that reports token usage."""

    expected_spans = {"invoke_agent": 1, "chat": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from tests.mock_model import ScriptedModel, message_metrics_cls

        metrics_cls = message_metrics_cls()
        response = ModelResponse(
            content="Conformance stream usage back!",
            provider_data={
                "id": "msg-conformance",
                "model": "claude-sonnet",
                "finish_reason": "end_turn",
            },
            response_usage=metrics_cls(
                input_tokens=12,
                output_tokens=8,
                total_tokens=1020,
                cache_read_tokens=1000,
            ),
        )
        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            agent = Agent(
                name="test-conformance-event-stream-agent",
                model=ScriptedModel(
                    [response],
                    provider="Anthropic",
                    base_url="https://api.anthropic.com",
                ),
                session_id="session-conformance-stream",
            )
            list(
                agent.run(
                    "hello conformance stream",
                    stream=True,
                    stream_events=True,
                )
            )


def _usage_response(response_id: str = "msg-usage") -> ModelResponse:
    from tests.mock_model import message_metrics_cls

    return ModelResponse(
        content="Conformance usage back!",
        provider_data={
            "id": response_id,
            "model": "claude-sonnet",
            "finish_reason": "end_turn",
        },
        response_usage=message_metrics_cls()(
            input_tokens=12,
            output_tokens=8,
            total_tokens=1020,
            cache_read_tokens=1000,
        ),
    )


class AgentAsyncUsageScenario(AgentTokenUsageScenario):
    """Usage-bearing async agent direct and event-stream responses."""

    expected_spans = {"invoke_agent": 2, "chat": 2}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from tests.mock_model import ScriptedModel

        async def run() -> None:
            agent = Agent(
                name="usage-async-direct",
                model=ScriptedModel(
                    [_usage_response("msg-direct")],
                    base_url="https://api.anthropic.com",
                ),
            )
            await agent.arun("Async direct usage")
            stream_agent = Agent(
                name="usage-async-stream",
                model=ScriptedModel(
                    [_usage_response("msg-stream")],
                    base_url="https://api.anthropic.com",
                ),
            )
            async for _ in stream_agent.arun(
                "Async stream usage", stream=True, stream_events=True
            ):
                pass

        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
        ):
            asyncio.run(run())


class TeamUsageScenario(AgentTokenUsageScenario):
    """A team result reports its leader's usage on the team invocation."""

    expected_spans = {"invoke_agent": 1, "chat": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from agno.team import Team
        from tests.mock_model import ScriptedModel

        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            team = Team(
                name="usage-team",
                members=[
                    Agent(
                        name="unused-member", model=MockModel(id="mock-member")
                    )
                ],
                model=ScriptedModel(
                    [_usage_response()], base_url="https://api.anthropic.com"
                ),
            )
            list(team.run("Team usage", stream=True, stream_events=True))


class AgentContinuationUsageScenario(AgentTokenUsageScenario):
    """A real external-tool pause and resumed stream both report usage."""

    expected_spans = {"invoke_agent": 2, "chat": 2}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from agno.tools import tool
        from tests.mock_model import ScriptedModel, message_metrics_cls

        @tool(external_execution=True)
        def lookup_order(order_id: str) -> str:
            """Look up an order."""
            raise AssertionError("external tool must run outside Agno")

        paused = ModelResponse(
            provider_data={
                "id": "msg-paused",
                "model": "claude-sonnet",
                "finish_reason": "tool_use",
            },
            tool_calls=[
                {
                    "id": "call-usage",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": '{"order_id":"1"}',
                    },
                }
            ],
            response_usage=message_metrics_cls()(
                input_tokens=6, output_tokens=2, total_tokens=8
            ),
        )
        with instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            agent = Agent(
                name="usage-continued",
                model=ScriptedModel(
                    [paused, _usage_response()],
                    base_url="https://api.anthropic.com",
                ),
                tools=[lookup_order],
            )
            first = agent.run("Lookup order 1")
            first.tools_awaiting_external_execution[0].result = "delivered"
            list(
                agent.continue_run(
                    run_response=first, stream=True, stream_events=True
                )
            )
