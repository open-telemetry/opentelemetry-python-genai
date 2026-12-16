# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import builtins
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import pytest
from agents import Usage, function_tool

from opentelemetry.instrumentation.genai.openai_agents import (
    OpenAIAgentsInstrumentor,
)
from opentelemetry.logs import SeverityNumber
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    OutputMessage,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    TranscriptionPart,
)

try:
    from agents.realtime import (
        OpenAIRealtimeWebSocketModel,
        RealtimeAgent,
        RealtimeModel,
        RealtimeModelConfig,
        RealtimeModelListener,
        RealtimeRunner,
    )
    from agents.realtime.items import (
        InputAudio,
        InputImage,
        InputText,
        UserMessageItem,
    )
    from agents.realtime.model_events import (
        RealtimeModelAudioEvent,
        RealtimeModelAudioInterruptedEvent,
        RealtimeModelConnectionStatusEvent,
        RealtimeModelErrorEvent,
        RealtimeModelEvent,
        RealtimeModelExceptionEvent,
        RealtimeModelInputAudioTranscriptionCompletedEvent,
        RealtimeModelItemUpdatedEvent,
        RealtimeModelRawServerEvent,
        RealtimeModelToolCallEvent,
        RealtimeModelTranscriptDeltaEvent,
        RealtimeModelTurnEndedEvent,
        RealtimeModelTurnStartedEvent,
    )
    from agents.realtime.model_inputs import RealtimeModelSendEvent

    _HAS_REALTIME = True
except ImportError:
    _HAS_REALTIME = False

try:
    from agents.realtime.model_events import (
        RealtimeModelOutputTextDeltaEvent,
    )

    _HAS_OUTPUT_TEXT_DELTA_EVENT = True
except ImportError:
    _HAS_OUTPUT_TEXT_DELTA_EVENT = False

try:
    from agents.realtime.model_events import (
        RealtimeModelCachedTokensDetails,
        RealtimeModelInputTokensDetails,
        RealtimeModelOutputTokensDetails,
        RealtimeModelUsageEvent,
    )

    _HAS_USAGE_EVENT = True
except ImportError:
    _HAS_USAGE_EVENT = False

requires_realtime = pytest.mark.skipif(
    not _HAS_REALTIME,
    reason="agents.realtime optional dependency (websockets) is not installed",
)


if _HAS_REALTIME:

    class FakeRealtimeModel(RealtimeModel):
        """In-memory RealtimeModel driving real RealtimeSession lifecycles."""

        def __init__(
            self,
            *,
            model_name: str | None = "gpt-realtime-test",
            emit_on_connect: list[RealtimeModelEvent] | None = None,
            connect_error: BaseException | None = None,
        ) -> None:
            if model_name is not None:
                self.model = model_name
            self._emit_on_connect = list(emit_on_connect or [])
            self._connect_error = connect_error
            self._listeners: list[RealtimeModelListener] = []
            self.sent_events: list[RealtimeModelSendEvent] = []
            self.closed = False

        async def connect(self, options: RealtimeModelConfig) -> None:
            if self._connect_error is not None:
                raise self._connect_error
            for event in self._emit_on_connect:
                await self.emit(event)

        def add_listener(self, listener: RealtimeModelListener) -> None:
            if listener not in self._listeners:
                self._listeners.append(listener)

        def remove_listener(self, listener: RealtimeModelListener) -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        async def send_event(self, event: RealtimeModelSendEvent) -> None:
            self.sent_events.append(event)

        async def close(self) -> None:
            self.closed = True

        async def emit(self, event: RealtimeModelEvent) -> None:
            for listener in list(self._listeners):
                await listener.on_event(event)

    class FakeWebSocket:
        """Minimal async WebSocket fake for OpenAIRealtimeWebSocketModel."""

        def __init__(self, incoming: list[dict[str, Any]]) -> None:
            self._queue: asyncio.Queue[str | None] = asyncio.Queue()
            for msg in incoming:
                self._queue.put_nowait(json.dumps(msg))
            self.sent: list[dict[str, Any]] = []
            self.closed = False

        def push(self, msg: dict[str, Any]) -> None:
            self._queue.put_nowait(json.dumps(msg))

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

        async def close(self) -> None:
            if not self.closed:
                self.closed = True
                self._queue.put_nowait(None)

        def __aiter__(self) -> AsyncIterator[str]:
            return self

        async def __anext__(self) -> str:
            item = await self._queue.get()
            if item is None:
                raise StopAsyncIteration
            return item


def _collect_metric_names(metric_reader: Any) -> set[str]:
    metrics_data = metric_reader.get_metrics_data()
    if metrics_data is None:
        return set()
    return {
        metric.name
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


def _session_logs(log_exporter: Any) -> list[Any]:
    return [
        entry.log_record
        for entry in log_exporter.get_finished_logs()
        if entry.log_record.event_name
        in (
            "gen_ai.client.realtime_session.started",
            "gen_ai.client.realtime_session.ended",
        )
    ]


@requires_realtime
def test_realtime_happy_path_spans_events_and_usage(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    metric_reader,
    log_exporter,
):
    async def _run() -> None:
        session_created = RealtimeModelRawServerEvent(
            data={
                "type": "session.created",
                "session": {
                    "id": "sess_happy_1",
                    "model": "gpt-realtime-2025-08-28",
                },
            }
        )
        model = FakeRealtimeModel(
            model_name="gpt-realtime",
            emit_on_connect=[session_created],
        )
        agent = RealtimeAgent(name="assistant", instructions="Be helpful.")
        runner = RealtimeRunner(agent, model=model)

        tracer = tracer_provider.get_tracer("test")
        with tracer.start_as_current_span("parent_call") as parent_span:
            parent_ctx = parent_span.get_span_context()
            async with await runner.run(
                model_config={
                    "url": "wss://realtime.example.com:8443/v1/realtime",
                    "initial_model_settings": {"model_name": "gpt-realtime"},
                }
            ):
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={"type": "input_audio_buffer.speech_started"}
                    )
                )
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={"type": "input_audio_buffer.speech_stopped"}
                    )
                )
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={
                            "type": "response.created",
                            "response": {
                                "id": "resp_1",
                                "conversation_id": "conv_1",
                                "max_output_tokens": 512,
                                "output_modalities": ["audio"],
                            },
                        }
                    )
                )
                await model.emit(
                    RealtimeModelTurnStartedEvent(response_id="resp_1")
                )
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={
                            "type": "response.done",
                            "response": {
                                "id": "resp_1",
                                "status": "completed",
                                "output": [{"type": "message"}],
                                "usage": {
                                    "input_tokens": 120,
                                    "output_tokens": 45,
                                    "input_token_details": {
                                        "cached_tokens": 30,
                                        "text_tokens": 50,
                                        "audio_tokens": 60,
                                        "image_tokens": 10,
                                        "cached_tokens_details": {
                                            "text_tokens": 20,
                                            "audio_tokens": 10,
                                        },
                                    },
                                    "output_token_details": {
                                        "text_tokens": 15,
                                        "audio_tokens": 30,
                                    },
                                },
                            },
                        }
                    )
                )
                if _HAS_USAGE_EVENT:
                    await model.emit(
                        RealtimeModelUsageEvent(
                            usage=Usage(
                                requests=1,
                                input_tokens=120,
                                output_tokens=45,
                                total_tokens=165,
                            ),
                            input_tokens_details=RealtimeModelInputTokensDetails(
                                text_tokens=50,
                                audio_tokens=60,
                                image_tokens=10,
                                cached_tokens=30,
                                cached_tokens_details=RealtimeModelCachedTokensDetails(
                                    text_tokens=20,
                                    audio_tokens=10,
                                ),
                            ),
                            output_tokens_details=RealtimeModelOutputTokensDetails(
                                text_tokens=15,
                                audio_tokens=30,
                            ),
                        )
                    )
                await model.emit(
                    RealtimeModelTurnEndedEvent(response_id="resp_1")
                )

        assert model.closed is True
        assert model._listeners == []

        spans = [
            s
            for s in span_exporter.get_finished_spans()
            if s.name != "parent_call"
        ]
        assert len(spans) == 2

        speech_span, inf_span = spans
        assert speech_span.name == "user_speech"
        assert speech_span.kind == SpanKind.INTERNAL
        assert speech_span.status.status_code == StatusCode.UNSET
        assert speech_span.parent is not None
        assert speech_span.parent.span_id == parent_ctx.span_id
        speech_attrs = dict(speech_span.attributes or {})
        assert speech_attrs[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"
        assert isinstance(speech_attrs[GenAI.GEN_AI_OPERATION_NAME], str)
        assert speech_attrs[GenAI.GEN_AI_PROVIDER_NAME] == "openai"
        assert speech_attrs["gen_ai.realtime_session.id"] == "sess_happy_1"

        assert inf_span.name == "realtime_inference gpt-realtime"
        assert inf_span.kind == SpanKind.CLIENT
        assert inf_span.status.status_code == StatusCode.UNSET
        assert inf_span.parent is not None
        assert inf_span.parent.span_id == parent_ctx.span_id
        inf_attrs = dict(inf_span.attributes or {})
        assert inf_attrs[GenAI.GEN_AI_OPERATION_NAME] == "realtime_inference"
        assert inf_attrs[GenAI.GEN_AI_PROVIDER_NAME] == "openai"
        assert inf_attrs[GenAI.GEN_AI_REQUEST_MODEL] == "gpt-realtime"
        assert (
            inf_attrs[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-realtime-2025-08-28"
        )
        assert inf_attrs[GenAI.GEN_AI_RESPONSE_ID] == "resp_1"
        assert inf_attrs["gen_ai.realtime_session.id"] == "sess_happy_1"
        assert inf_attrs[GenAI.GEN_AI_CONVERSATION_ID] == "conv_1"
        assert inf_attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 512
        assert isinstance(inf_attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS], int)
        assert inf_attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "speech"
        assert inf_attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
        assert (
            inf_attrs[server_attributes.SERVER_ADDRESS]
            == "realtime.example.com"
        )
        assert inf_attrs[server_attributes.SERVER_PORT] == 8443
        assert isinstance(inf_attrs[server_attributes.SERVER_PORT], int)

        assert inf_attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 120
        assert inf_attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 45
        assert inf_attrs[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 30
        assert inf_attrs["gen_ai.usage.text.input_tokens"] == 50
        assert inf_attrs["gen_ai.usage.audio.input_tokens"] == 60
        assert inf_attrs["gen_ai.usage.image.input_tokens"] == 10
        assert inf_attrs["gen_ai.usage.text.cache_read.input_tokens"] == 20
        assert inf_attrs["gen_ai.usage.audio.cache_read.input_tokens"] == 10
        assert inf_attrs["gen_ai.usage.text.output_tokens"] == 15
        assert inf_attrs["gen_ai.usage.audio.output_tokens"] == 30

        assert _collect_metric_names(metric_reader) == set()

        logs = _session_logs(log_exporter)
        assert len(logs) == 2
        started, ended = logs
        assert started.event_name == "gen_ai.client.realtime_session.started"
        assert started.severity_number == SeverityNumber.INFO
        assert started.trace_id == parent_ctx.trace_id
        assert started.span_id == parent_ctx.span_id
        assert dict(started.attributes or {}) == {
            GenAI.GEN_AI_PROVIDER_NAME: "openai",
            GenAI.GEN_AI_REQUEST_MODEL: "gpt-realtime",
            "gen_ai.realtime_session.id": "sess_happy_1",
            server_attributes.SERVER_ADDRESS: "realtime.example.com",
            server_attributes.SERVER_PORT: 8443,
        }

        assert ended.event_name == "gen_ai.client.realtime_session.ended"
        assert ended.severity_number == SeverityNumber.INFO
        assert error_attributes.ERROR_TYPE not in (ended.attributes or {})
        assert dict(ended.attributes or {}) == {
            GenAI.GEN_AI_PROVIDER_NAME: "openai",
            GenAI.GEN_AI_REQUEST_MODEL: "gpt-realtime",
            "gen_ai.realtime_session.id": "sess_happy_1",
            server_attributes.SERVER_ADDRESS: "realtime.example.com",
            server_attributes.SERVER_PORT: 8443,
        }

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_openai_websocket_model_end_to_end(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        fake_ws = FakeWebSocket(
            [
                {
                    "type": "session.created",
                    "event_id": "evt_1",
                    "session": {
                        "id": "sess_ws_1",
                        "type": "realtime",
                        "model": "gpt-realtime",
                    },
                },
                {
                    "type": "input_audio_buffer.speech_started",
                    "event_id": "evt_2",
                    "audio_start_ms": 0,
                    "item_id": "item_u1",
                },
                {
                    "type": "input_audio_buffer.speech_stopped",
                    "event_id": "evt_3",
                    "audio_end_ms": 400,
                    "item_id": "item_u1",
                },
                {
                    "type": "response.created",
                    "event_id": "evt_4",
                    "response": {
                        "id": "resp_ws_1",
                        "conversation_id": "conv_ws_1",
                        "max_output_tokens": "inf",
                        "output_modalities": ["text"],
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.done",
                    "event_id": "evt_5",
                    "response": {
                        "id": "resp_ws_1",
                        "conversation_id": "conv_ws_1",
                        "status": "completed",
                        "output": [],
                        "usage": {
                            "input_tokens": 18,
                            "output_tokens": 7,
                            "total_tokens": 25,
                            "input_token_details": {
                                "text_tokens": 18,
                                "cached_tokens": 5,
                            },
                            "output_token_details": {
                                "text_tokens": 7,
                            },
                        },
                    },
                },
            ]
        )

        ws_model = OpenAIRealtimeWebSocketModel()

        async def _fake_connect(**_kwargs: Any) -> Any:
            return fake_ws

        with patch.object(
            ws_model, "_create_websocket_connection", side_effect=_fake_connect
        ):
            agent = RealtimeAgent(name="ws_agent", instructions="Hi")
            runner = RealtimeRunner(agent, model=ws_model)
            async with await runner.run(
                model_config={"api_key": "test-key"}
            ) as session:
                async for event in session:
                    if event.type == "agent_end":
                        break

        spans = span_exporter.get_finished_spans()
        assert [s.attributes[GenAI.GEN_AI_OPERATION_NAME] for s in spans] == [
            "user_speech",
            "realtime_inference",
        ]
        inf_attrs = dict(spans[1].attributes or {})
        assert inf_attrs["gen_ai.realtime_session.id"] == "sess_ws_1"
        assert inf_attrs[server_attributes.SERVER_ADDRESS] == "api.openai.com"
        assert server_attributes.SERVER_PORT not in inf_attrs
        assert inf_attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "text"
        assert GenAI.GEN_AI_REQUEST_MAX_TOKENS not in inf_attrs
        assert inf_attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 18
        assert inf_attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
        assert inf_attrs[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 5
        assert inf_attrs["gen_ai.usage.text.input_tokens"] == 18
        assert inf_attrs["gen_ai.usage.text.output_tokens"] == 7

        logs = _session_logs(log_exporter)
        assert [log.event_name for log in logs] == [
            "gen_ai.client.realtime_session.started",
            "gen_ai.client.realtime_session.ended",
        ]
        assert logs[0].attributes["gen_ai.realtime_session.id"] == "sess_ws_1"
        assert (
            logs[0].attributes[server_attributes.SERVER_ADDRESS]
            == "api.openai.com"
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_manual_enter_and_close_idempotent(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {"id": "sess_manual"},
                    }
                )
            ]
        )
        agent = RealtimeAgent(name="manual_agent", instructions="Hi")
        session = await RealtimeRunner(agent, model=model).run()
        await session.enter()
        await model.emit(RealtimeModelTurnStartedEvent(response_id="resp_m1"))
        await model.emit(RealtimeModelTurnEndedEvent(response_id="resp_m1"))
        await session.close()
        await session.close()

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].attributes[GenAI.GEN_AI_OPERATION_NAME]
            == "realtime_inference"
        )
        logs = _session_logs(log_exporter)
        assert [log.event_name for log in logs] == [
            "gen_ai.client.realtime_session.started",
            "gen_ai.client.realtime_session.ended",
        ]

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
@pytest.mark.parametrize("async_tool_calls", [True, False])
@pytest.mark.parametrize("content_capture", ["NO_CONTENT", "SPAN_ONLY"])
def test_realtime_function_tool_execution_content_capture(
    async_tool_calls,
    content_capture,
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    metric_reader,
):
    @function_tool
    def get_weather(city: str) -> str:
        """Look up the weather for a city."""
        return f"Sunny in {city}"

    async def _run() -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {"id": "sess_tool"},
                    }
                )
            ]
        )
        agent = RealtimeAgent(
            name="weather_agent",
            instructions="Use get_weather.",
            tools=[get_weather],
        )
        runner = RealtimeRunner(
            agent,
            model=model,
            config={"async_tool_calls": async_tool_calls},
        )
        async with await runner.run() as session:
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_tool_1")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_tool_1",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "function_call",
                                    "call_id": "call_weather_1",
                                    "name": "get_weather",
                                    "arguments": '{"city": "Barcelona"}',
                                }
                            ],
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_tool_1")
            )
            await model.emit(
                RealtimeModelToolCallEvent(
                    name="get_weather",
                    call_id="call_weather_1",
                    arguments='{"city": "Barcelona"}',
                    id="item_fc_1",
                )
            )
            async for event in session:
                if event.type == "tool_end":
                    break

        spans = span_exporter.get_finished_spans()
        by_op = {s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans}
        assert set(by_op) == {"realtime_inference", "execute_tool"}

        inf_span = by_op["realtime_inference"]
        inf_attrs = dict(inf_span.attributes or {})
        assert inf_attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
            "tool_call",
        )

        tool_span = by_op["execute_tool"]
        assert tool_span.name == "execute_tool get_weather"
        assert tool_span.kind == SpanKind.INTERNAL
        assert tool_span.status.status_code == StatusCode.UNSET
        tool_attrs = dict(tool_span.attributes or {})
        assert tool_attrs[GenAI.GEN_AI_OPERATION_NAME] == "execute_tool"
        assert tool_attrs[GenAI.GEN_AI_TOOL_NAME] == "get_weather"
        assert tool_attrs[GenAI.GEN_AI_TOOL_CALL_ID] == "call_weather_1"
        assert tool_attrs[GenAI.GEN_AI_TOOL_TYPE] == "function"
        assert (
            tool_attrs[GenAI.GEN_AI_TOOL_DESCRIPTION]
            == "Look up the weather for a city."
        )
        assert tool_attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
        if content_capture == "SPAN_ONLY":
            assert tool_attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {
                "city": "Barcelona"
            }
            assert (
                tool_attrs[GenAI.GEN_AI_TOOL_CALL_RESULT]
                == "Sunny in Barcelona"
            )
            assert inf_attrs[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
                {
                    "role": "assistant",
                    "parts": (
                        {
                            "type": "tool_call",
                            "id": "call_weather_1",
                            "name": "get_weather",
                            "arguments": {"city": "Barcelona"},
                        },
                    ),
                },
            )
        else:
            assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in tool_attrs
            assert GenAI.GEN_AI_TOOL_CALL_RESULT not in tool_attrs
            assert GenAI.GEN_AI_OUTPUT_MESSAGES not in inf_attrs
            assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in inf_attrs
            assert GenAI.GEN_AI_TOOL_DEFINITIONS not in inf_attrs

        assert "gen_ai.execute_tool.duration" in _collect_metric_names(
            metric_reader
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=content_capture,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_function_tool_error_marks_span_failed(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    @function_tool(failure_error_function=None)
    def broken_tool(city: str) -> str:
        """Always fails."""
        raise ValueError(f"failed for {city}")

    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(
            name="error_agent",
            instructions="Call broken_tool.",
            tools=[broken_tool],
        )
        runner = RealtimeRunner(
            agent,
            model=model,
            config={"async_tool_calls": False},
        )
        async with await runner.run():
            with pytest.raises(ValueError, match="failed for Paris"):
                await model.emit(
                    RealtimeModelToolCallEvent(
                        name="broken_tool",
                        call_id="call_broken_1",
                        arguments='{"city": "Paris"}',
                    )
                )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        tool_span = spans[0]
        assert tool_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == (
            "execute_tool"
        )
        assert tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID] == (
            "call_broken_1"
        )
        assert tool_span.status.status_code == StatusCode.ERROR
        assert tool_span.attributes[error_attributes.ERROR_TYPE] == (
            "ValueError"
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_handoff_does_not_emit_execute_tool(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel()
        specialist = RealtimeAgent(
            name="billing_specialist", instructions="Handle billing."
        )
        triage = RealtimeAgent(
            name="triage",
            instructions="Hand off to billing.",
            handoffs=[specialist],
        )
        runner = RealtimeRunner(
            triage,
            model=model,
            config={"async_tool_calls": False},
        )
        handoff_seen = False
        async with await runner.run() as session:
            await model.emit(
                RealtimeModelToolCallEvent(
                    name="transfer_to_billing_specialist",
                    call_id="call_handoff_1",
                    arguments="{}",
                )
            )
            async for event in session:
                if event.type == "handoff":
                    handoff_seen = True
                    assert event.from_agent.name == "triage"
                    assert event.to_agent.name == "billing_specialist"
                    break

        assert handoff_seen is True
        tool_spans = [
            s
            for s in span_exporter.get_finished_spans()
            if (s.attributes or {}).get(GenAI.GEN_AI_OPERATION_NAME)
            == "execute_tool"
        ]
        assert tool_spans == []

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_custom_model_without_raw_events(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel(
            model_name=None,
            emit_on_connect=[
                RealtimeModelConnectionStatusEvent(status="connected")
            ],
        )
        agent = RealtimeAgent(name="custom_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            await model.emit(RealtimeModelTurnStartedEvent())
            await model.emit(RealtimeModelTurnEndedEvent())

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        inf_span = spans[0]
        assert inf_span.name == "realtime_inference"
        assert inf_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == (
            "realtime_inference"
        )
        assert inf_span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "openai"
        assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in inf_span.attributes
        assert "gen_ai.realtime_session.id" not in inf_span.attributes

        logs = _session_logs(log_exporter)
        assert [log.event_name for log in logs] == [
            "gen_ai.client.realtime_session.started",
            "gen_ai.client.realtime_session.ended",
        ]
        assert logs[0].severity_number == SeverityNumber.INFO
        assert logs[1].severity_number == SeverityNumber.INFO

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_interrupted_incomplete_and_failed_responses(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(name="edge_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            # 1) Interrupted without raw response.done
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_int")
            )
            await model.emit(
                RealtimeModelAudioInterruptedEvent(
                    item_id="item_1", content_index=0
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_int")
            )

            # 2) Incomplete due to max_output_tokens
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_len")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_len",
                            "status": "incomplete",
                            "status_details": {
                                "type": "incomplete",
                                "reason": "max_output_tokens",
                            },
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_len")
            )

            # 3) Incomplete due to content_filter
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_cf")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_cf",
                            "status": "incomplete",
                            "status_details": {
                                "type": "incomplete",
                                "reason": "content_filter",
                            },
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_cf")
            )

            # 4) Failed response
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_fail")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_fail",
                            "status": "failed",
                            "status_details": {
                                "type": "failed",
                                "error": {
                                    "code": "rate_limit_exceeded",
                                    "type": "rate_limit_error",
                                    "message": "Too many requests",
                                },
                            },
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_fail")
            )

            # 5) Incomplete without status_details.reason leaves finish_reasons unset
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_inc_no_reason")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_inc_no_reason",
                            "status": "incomplete",
                            "status_details": {"type": "incomplete"},
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_inc_no_reason")
            )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 5
        by_resp = {s.attributes[GenAI.GEN_AI_RESPONSE_ID]: s for s in spans}

        assert by_resp["resp_int"].attributes[
            GenAI.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("interrupted",)
        assert by_resp["resp_int"].status.status_code == StatusCode.UNSET

        assert by_resp["resp_len"].attributes[
            GenAI.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("length",)
        assert by_resp["resp_cf"].attributes[
            GenAI.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("content_filter",)

        assert (
            GenAI.GEN_AI_RESPONSE_FINISH_REASONS
            not in by_resp["resp_inc_no_reason"].attributes
        )
        assert (
            by_resp["resp_inc_no_reason"].status.status_code
            == StatusCode.UNSET
        )

        failed = by_resp["resp_fail"]
        assert failed.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
            "error",
        )
        assert failed.status.status_code == StatusCode.ERROR
        assert (
            failed.attributes[error_attributes.ERROR_TYPE]
            == "rate_limit_exceeded"
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_caller_exception_fails_active_spans_and_warns_ended(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {"id": "sess_boom"},
                    }
                )
            ]
        )
        agent = RealtimeAgent(name="boom_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        with pytest.raises(RuntimeError, match="caller boom"):
            async with await runner.run():
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={"type": "input_audio_buffer.speech_started"}
                    )
                )
                await model.emit(
                    RealtimeModelTurnStartedEvent(response_id="resp_open")
                )
                raise RuntimeError("caller boom")

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 2
        for span in spans:
            assert span.status.status_code == StatusCode.ERROR
            assert (
                span.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
            )

        logs = _session_logs(log_exporter)
        assert len(logs) == 2
        ended = logs[1]
        assert ended.event_name == "gen_ai.client.realtime_session.ended"
        assert ended.severity_number == SeverityNumber.WARN
        assert ended.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_model_exception_event_and_error_event(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(name="exc_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        with pytest.raises(ConnectionError, match="ws lost"):
            async with await runner.run() as session:
                await model.emit(
                    RealtimeModelErrorEvent(
                        error={"code": "transient", "message": "retry"}
                    )
                )
                await model.emit(
                    RealtimeModelTurnStartedEvent(response_id="resp_drop")
                )
                await model.emit(
                    RealtimeModelExceptionEvent(
                        exception=ConnectionError("ws lost"),
                        context="disconnect",
                    )
                )
                async for _ in session:
                    pass

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code == StatusCode.ERROR
        assert (
            spans[0].attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )

        logs = _session_logs(log_exporter)
        assert len(logs) == 2
        ended = logs[1]
        assert ended.severity_number == SeverityNumber.WARN
        assert (
            ended.attributes[error_attributes.ERROR_TYPE] == "ConnectionError"
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_turn_events_without_response_id_fallback_and_raw_usage(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    inst = OpenAIAgentsInstrumentor()

    async def _run() -> None:
        model = FakeRealtimeModel(
            model_name="gpt-realtime",
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {
                            "id": "sess_legacy_1",
                            "model": "gpt-realtime-2025-08-28",
                        },
                    }
                )
            ],
        )
        agent = RealtimeAgent(name="legacy_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run() as session:
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.created",
                        "response": {
                            "id": "resp_legacy_1",
                            "conversation_id": "conv_legacy_1",
                            "max_output_tokens": 256,
                            "output_modalities": ["audio"],
                        },
                    }
                )
            )
            await model.emit(RealtimeModelTurnStartedEvent())
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_legacy_1",
                            "status": "completed",
                            "output": [{"type": "message"}],
                            "usage": {
                                "input_tokens": 90,
                                "output_tokens": 35,
                                "input_token_details": {
                                    "cached_tokens": 25,
                                    "text_tokens": 40,
                                    "audio_tokens": 45,
                                    "image_tokens": 5,
                                    "cached_tokens_details": {
                                        "text_tokens": 15,
                                        "audio_tokens": 10,
                                    },
                                },
                                "output_token_details": {
                                    "text_tokens": 12,
                                    "audio_tokens": 23,
                                },
                            },
                        },
                    }
                )
            )
            await model.emit(RealtimeModelTurnEndedEvent())

            assert inst._realtime_state is not None
            tracker = inst._realtime_state.trackers[session]
            assert tracker._pending_create_meta == {}
            assert tracker._pending_done_meta == {}
            assert tracker._fallback_create_meta is None
            assert tracker._fallback_done_meta is None
            assert tracker._last_done_response_id is None
            assert tracker.active_responses == {}
            assert tracker.fallback_response is None

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        inf_attrs = dict(spans[0].attributes or {})
        assert inf_attrs[GenAI.GEN_AI_RESPONSE_ID] == "resp_legacy_1"
        assert inf_attrs[GenAI.GEN_AI_CONVERSATION_ID] == "conv_legacy_1"
        assert inf_attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 256
        assert inf_attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "speech"
        assert inf_attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
        assert inf_attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 90
        assert inf_attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 35
        assert inf_attrs[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 25
        assert inf_attrs["gen_ai.usage.text.input_tokens"] == 40
        assert inf_attrs["gen_ai.usage.audio.input_tokens"] == 45
        assert inf_attrs["gen_ai.usage.image.input_tokens"] == 5
        assert inf_attrs["gen_ai.usage.text.cache_read.input_tokens"] == 15
        assert inf_attrs["gen_ai.usage.audio.cache_read.input_tokens"] == 10
        assert inf_attrs["gen_ai.usage.text.output_tokens"] == 12
        assert inf_attrs["gen_ai.usage.audio.output_tokens"] == 23

    with instrument(
        inst,
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_recoverable_error_does_not_fail_later_turn_on_clean_close(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    inst = OpenAIAgentsInstrumentor()

    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(name="recover_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run() as session:
            # Recoverable error before a turn starts.
            await model.emit(
                RealtimeModelErrorEvent(
                    error={"code": "transient", "message": "recoverable 1"}
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_1")
            )
            # Recoverable error during a turn that still ends cleanly.
            await model.emit(
                RealtimeModelErrorEvent(
                    error={"code": "transient", "message": "recoverable 2"}
                )
            )
            await model.emit(RealtimeModelTurnEndedEvent(response_id="resp_1"))

            assert inst._realtime_state is not None
            tracker = inst._realtime_state.trackers[session]
            assert tracker.last_error is None

            # Another recoverable error before a later turn that remains open
            # when the session closes cleanly.
            await model.emit(
                RealtimeModelErrorEvent(
                    error={"code": "transient", "message": "recoverable 3"}
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_2")
            )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 2
        for span in spans:
            assert span.status.status_code == StatusCode.UNSET
            assert error_attributes.ERROR_TYPE not in (span.attributes or {})

        logs = _session_logs(log_exporter)
        assert len(logs) == 2
        ended = logs[1]
        assert ended.severity_number == SeverityNumber.INFO
        assert error_attributes.ERROR_TYPE not in (ended.attributes or {})

    with instrument(
        inst,
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_connect_error_does_not_emit_session_events(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel(
            connect_error=ConnectionError("handshake failed")
        )
        agent = RealtimeAgent(name="conn_err_agent", instructions="Hi")
        runner = RealtimeRunner(agent, model=model)
        with pytest.raises(ConnectionError, match="handshake failed"):
            async with await runner.run():
                pass
        assert model._listeners == []
        assert span_exporter.get_finished_spans() == ()
        assert _session_logs(log_exporter) == []

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_uninstrument_restores_clean_state(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(name="uninst_agent", instructions="Hi")
        async with await RealtimeRunner(agent, model=model).run():
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r1"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r1"))

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        pass

    asyncio.run(_run())
    assert span_exporter.get_finished_spans() == ()
    assert _session_logs(log_exporter) == []


def test_missing_realtime_module_does_not_break_instrument_or_uninstrument(
    tracer_provider,
    meter_provider,
    logger_provider,
):
    real_import = builtins.__import__

    def _blocking_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if name.startswith("agents.realtime"):
            raise ImportError("simulated missing agents.realtime")
        return real_import(name, globals, locals, fromlist, level)

    with patch("builtins.__import__", side_effect=_blocking_import):
        with instrument(
            OpenAIAgentsInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        ) as inst:
            assert inst._realtime_state is None


class _RecordingCompletionHook:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_completion(
        self,
        *,
        inputs: Any,
        outputs: Any,
        system_instruction: Any,
        tool_definitions: Any = None,
        span: Any = None,
        log_record: Any = None,
    ) -> None:
        self.calls.append(
            {
                "inputs": list(inputs),
                "outputs": list(outputs),
                "system_instruction": list(system_instruction),
                "tool_definitions": (
                    list(tool_definitions)
                    if tool_definitions is not None
                    else None
                ),
                "span": span,
                "log_record": log_record,
            }
        )


@requires_realtime
@pytest.mark.parametrize(
    "content_capture,use_hook",
    [
        ("NO_CONTENT", False),
        ("SPAN_ONLY", False),
        ("EVENT_ONLY", False),
        ("EVENT_ONLY", True),
        ("SPAN_AND_EVENT", False),
    ],
)
def test_realtime_inference_content_capture_modes_and_multiturn(
    content_capture,
    use_hook,
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    hook = _RecordingCompletionHook() if use_hook else None

    async def _run() -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {
                            "id": "sess_content_1",
                            "model": "gpt-realtime",
                            "instructions": "Initial prompt.",
                        },
                    }
                )
            ]
        )
        agent = RealtimeAgent(name="voice_agent", instructions="Fallback.")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            # Update session instructions and tool definitions (function + generic).
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.updated",
                        "session": {
                            "id": "sess_content_1",
                            "instructions": "Be concise and call tools.",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "get_weather",
                                    "description": "Lookup city weather.",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "city": {"type": "string"}
                                        },
                                    },
                                },
                                {
                                    "type": "mcp",
                                    "server_label": "docs_mcp",
                                },
                            ],
                        },
                    }
                )
            )
            # Turn 1: user text + raw audio bytes with inline transcript, plus
            # late transcription (both raw and typed -> deduplicated by item_id).
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.created",
                        "item": {
                            "id": "item_u1",
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Hi there."},
                                {
                                    "type": "input_audio",
                                    "audio": "UklGRg==",
                                    "transcript": "Inline clip.",
                                },
                            ],
                        },
                    }
                )
            )
            # Duplicate raw + typed transcription for item_u1 must be ignored.
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "item_u1",
                        "transcript": "Inline clip.",
                    }
                )
            )
            await model.emit(
                RealtimeModelInputAudioTranscriptionCompletedEvent(
                    item_id="item_u1",
                    transcript="Inline clip.",
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_c1")
            )
            # Async transcription arriving mid-turn (raw + typed -> deduped).
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "item_u2",
                        "transcript": "What is the weather in Barcelona?",
                    }
                )
            )
            await model.emit(
                RealtimeModelInputAudioTranscriptionCompletedEvent(
                    item_id="item_u2",
                    transcript="What is the weather in Barcelona?",
                )
            )
            # Raw PCM output audio event must never be captured inline.
            await model.emit(
                RealtimeModelAudioEvent(
                    data=b"\x01\x02\x03\x04",
                    response_id="resp_c1",
                    item_id="item_a1",
                    content_index=0,
                )
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_c1",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_audio",
                                            "audio": "AAAA",
                                            "transcript": "Checking weather.",
                                        }
                                    ],
                                },
                                {
                                    "type": "function_call",
                                    "call_id": "call_1",
                                    "name": "get_weather",
                                    "arguments": '{"city": "Barcelona"}',
                                },
                            ],
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_c1")
            )

            # Turn 2: tool output only (isolated from Turn 1 inputs);
            # JSON-encoded string output parses into a structured dict.
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.added",
                        "item": {
                            "id": "item_fco_1",
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": '{"condition": "sunny", "temp_c": 24}',
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_c2")
            )
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "response.done",
                        "response": {
                            "id": "resp_c2",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "It is sunny and 24C.",
                                        },
                                        {
                                            "type": "output_audio",
                                            "audio": "BBBB",
                                            "transcript": "Sunny and 24C!",
                                        },
                                    ],
                                }
                            ],
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_c2")
            )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 2
        turn1_attrs = dict(spans[0].attributes or {})
        turn2_attrs = dict(spans[1].attributes or {})

        content_keys = (
            GenAI.GEN_AI_INPUT_MESSAGES,
            GenAI.GEN_AI_OUTPUT_MESSAGES,
            GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
            GenAI.GEN_AI_TOOL_DEFINITIONS,
        )

        if content_capture in ("SPAN_ONLY", "SPAN_AND_EVENT"):
            expected_instructions = (
                {"type": "text", "content": "Be concise and call tools."},
            )
            expected_tools = (
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Lookup city weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
                {
                    "type": "mcp",
                    "name": "docs_mcp",
                },
            )
            assert (
                turn1_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
                == expected_instructions
            )
            assert turn1_attrs[GenAI.GEN_AI_TOOL_DEFINITIONS] == expected_tools
            assert turn1_attrs[GenAI.GEN_AI_INPUT_MESSAGES] == (
                {
                    "role": "user",
                    "parts": (
                        {"type": "text", "content": "Hi there."},
                        {"type": "transcription", "content": "Inline clip."},
                    ),
                },
                {
                    "role": "user",
                    "parts": (
                        {
                            "type": "transcription",
                            "content": "What is the weather in Barcelona?",
                        },
                    ),
                },
            )
            assert turn1_attrs[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
                {
                    "role": "assistant",
                    "parts": (
                        {
                            "type": "transcription",
                            "content": "Checking weather.",
                        },
                        {
                            "type": "tool_call",
                            "id": "call_1",
                            "name": "get_weather",
                            "arguments": {"city": "Barcelona"},
                        },
                    ),
                },
            )

            assert (
                turn2_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
                == expected_instructions
            )
            assert turn2_attrs[GenAI.GEN_AI_TOOL_DEFINITIONS] == expected_tools
            assert turn2_attrs[GenAI.GEN_AI_INPUT_MESSAGES] == (
                {
                    "role": "tool",
                    "parts": (
                        {
                            "type": "tool_call_response",
                            "id": "call_1",
                            "response": {"condition": "sunny", "temp_c": 24},
                        },
                    ),
                },
            )
            assert turn2_attrs[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
                {
                    "role": "assistant",
                    "parts": (
                        {"type": "text", "content": "It is sunny and 24C."},
                        {
                            "type": "transcription",
                            "content": "Sunny and 24C!",
                        },
                    ),
                },
            )
            # Verify no BlobPart or raw audio bytes anywhere.
            for attrs in (turn1_attrs, turn2_attrs):
                for key in (
                    GenAI.GEN_AI_INPUT_MESSAGES,
                    GenAI.GEN_AI_OUTPUT_MESSAGES,
                ):
                    for msg in attrs[key]:
                        for part in msg["parts"]:
                            assert part["type"] != "blob"
                            assert "audio" not in part
        else:
            for attrs in (turn1_attrs, turn2_attrs):
                for key in content_keys:
                    assert key not in attrs

        if hook is not None:
            assert len(hook.calls) == 2
            call1, call2 = hook.calls
            assert call1["system_instruction"] == [
                TextPart(content="Be concise and call tools.")
            ]
            assert call1["tool_definitions"] == [
                FunctionToolDefinition(
                    name="get_weather",
                    description="Lookup city weather.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                ),
                GenericToolDefinition(name="docs_mcp", type="mcp"),
            ]
            assert call1["inputs"] == [
                InputMessage(
                    role="user",
                    parts=[
                        TextPart(content="Hi there."),
                        TranscriptionPart(content="Inline clip."),
                    ],
                ),
                InputMessage(
                    role="user",
                    parts=[
                        TranscriptionPart(
                            content="What is the weather in Barcelona?"
                        )
                    ],
                ),
            ]
            assert call1["outputs"] == [
                OutputMessage(
                    role="assistant",
                    parts=[
                        TranscriptionPart(content="Checking weather."),
                        ToolCallRequestPart(
                            id="call_1",
                            name="get_weather",
                            arguments={"city": "Barcelona"},
                        ),
                    ],
                )
            ]
            assert call2["inputs"] == [
                InputMessage(
                    role="tool",
                    parts=[
                        ToolCallResponsePart(
                            id="call_1",
                            response={"condition": "sunny", "temp_c": 24},
                        )
                    ],
                )
            ]
            assert call2["outputs"] == [
                OutputMessage(
                    role="assistant",
                    parts=[
                        TextPart(content="It is sunny and 24C."),
                        TranscriptionPart(content="Sunny and 24C!"),
                    ],
                )
            ]

    inst_kwargs: dict[str, Any] = {
        "tracer_provider": tracer_provider,
        "meter_provider": meter_provider,
        "logger_provider": logger_provider,
        "content_capture": content_capture,
    }
    if hook is not None:
        inst_kwargs["completion_hook"] = hook
    with instrument(OpenAIAgentsInstrumentor(), **inst_kwargs):
        asyncio.run(_run())


@requires_realtime
def test_realtime_custom_model_fallback_content_and_agent_fallbacks(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order status."""
        return f"Order {order_id} shipped"

    async def _run() -> None:
        model = FakeRealtimeModel(
            model_name="custom-rt-1",
            emit_on_connect=[
                RealtimeModelConnectionStatusEvent(status="connected")
            ],
        )
        agent = RealtimeAgent(
            name="support_agent",
            instructions="Help with orders.",
            tools=[lookup_order],
        )
        runner = RealtimeRunner(
            agent,
            model=model,
            config={"async_tool_calls": False},
        )
        async with await runner.run():
            # Typed user item (no raw conversation.item.created).
            await model.emit(
                RealtimeModelItemUpdatedEvent(
                    item=UserMessageItem(
                        item_id="item_typed_u1",
                        content=[
                            InputText(text="Check order 42."),
                            InputAudio(audio="AAAA", transcript=None),
                        ],
                    )
                )
            )
            # Duplicate item_updated for same item_id must be ignored.
            await model.emit(
                RealtimeModelItemUpdatedEvent(
                    item=UserMessageItem(
                        item_id="item_typed_u1",
                        content=[InputText(text="Check order 42.")],
                    )
                )
            )
            # Typed transcription attaches to item_typed_u1 and dedupes.
            await model.emit(
                RealtimeModelInputAudioTranscriptionCompletedEvent(
                    item_id="item_typed_u1",
                    transcript="Order forty two please.",
                )
            )
            await model.emit(
                RealtimeModelInputAudioTranscriptionCompletedEvent(
                    item_id="item_typed_u1",
                    transcript="Order forty two please.",
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="resp_custom_1")
            )
            if _HAS_OUTPUT_TEXT_DELTA_EVENT:
                await model.emit(
                    RealtimeModelOutputTextDeltaEvent(
                        item_id="item_out_1",
                        delta="Checking ",
                        response_id="resp_custom_1",
                    )
                )
                await model.emit(
                    RealtimeModelOutputTextDeltaEvent(
                        item_id="item_out_1",
                        delta="order 42.",
                        response_id="resp_custom_1",
                    )
                )
            await model.emit(
                RealtimeModelTranscriptDeltaEvent(
                    item_id="item_out_1",
                    delta="Let me ",
                    response_id="resp_custom_1",
                )
            )
            await model.emit(
                RealtimeModelTranscriptDeltaEvent(
                    item_id="item_out_1",
                    delta="check that.",
                    response_id="resp_custom_1",
                )
            )
            await model.emit(
                RealtimeModelToolCallEvent(
                    name="lookup_order",
                    call_id="call_ord_1",
                    arguments='{"order_id": "42"}',
                )
            )
            await model.emit(
                RealtimeModelTurnEndedEvent(response_id="resp_custom_1")
            )

        spans = span_exporter.get_finished_spans()
        by_op = {s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans}
        inf_attrs = dict(by_op["realtime_inference"].attributes or {})
        tool_attrs = dict(by_op["execute_tool"].attributes or {})

        assert inf_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
            {"type": "text", "content": "Help with orders."},
        )
        assert inf_attrs[GenAI.GEN_AI_TOOL_DEFINITIONS] == (
            {
                "type": "function",
                "name": "lookup_order",
                "description": "Look up an order status.",
                "parameters": {
                    "additionalProperties": False,
                    "properties": {
                        "order_id": {"title": "Order Id", "type": "string"}
                    },
                    "required": ("order_id",),
                    "title": "lookup_order_args",
                    "type": "object",
                },
            },
        )
        assert inf_attrs[GenAI.GEN_AI_INPUT_MESSAGES] == (
            {
                "role": "user",
                "parts": (
                    {"type": "text", "content": "Check order 42."},
                    {
                        "type": "transcription",
                        "content": "Order forty two please.",
                    },
                ),
            },
        )
        expected_out_parts: list[dict[str, Any]] = []
        if _HAS_OUTPUT_TEXT_DELTA_EVENT:
            expected_out_parts.append(
                {"type": "text", "content": "Checking order 42."}
            )
        expected_out_parts.extend(
            [
                {"type": "transcription", "content": "Let me check that."},
                {
                    "type": "tool_call",
                    "id": "call_ord_1",
                    "name": "lookup_order",
                    "arguments": {"order_id": "42"},
                },
            ]
        )
        assert inf_attrs[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
            {
                "role": "assistant",
                "parts": tuple(expected_out_parts),
            },
        )
        assert tool_attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {
            "order_id": "42"
        }
        assert tool_attrs[GenAI.GEN_AI_TOOL_CALL_RESULT] == "Order 42 shipped"

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_callable_instructions_not_invoked_and_pending_buffer_bounded(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    instr_calls = 0

    async def _dynamic_instructions(_ctx: Any, _agent: Any) -> str:
        nonlocal instr_calls
        instr_calls += 1
        return "Dynamic prompt"

    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(
            name="dynamic_agent",
            instructions=_dynamic_instructions,
        )
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            # Reset count after RealtimeSession's own connect/init call so we
            # assert instrumentation never invokes the callable on turn start.
            calls_after_connect = instr_calls
            for idx in range(70):
                await model.emit(
                    RealtimeModelRawServerEvent(
                        data={
                            "type": "conversation.item.created",
                            "item": {
                                "id": f"item_u_{idx}",
                                "type": "message",
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": f"msg-{idx}",
                                    }
                                ],
                            },
                        }
                    )
                )
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_b"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_b"))
            assert instr_calls == calls_after_connect

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = dict(spans[0].attributes or {})
        assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
        assert GenAI.GEN_AI_TOOL_DEFINITIONS not in attrs
        in_msgs = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
        assert len(in_msgs) == 64
        assert in_msgs[0] == {
            "role": "user",
            "parts": ({"type": "text", "content": "msg-6"},),
        }
        assert in_msgs[-1] == {
            "role": "user",
            "parts": ({"type": "text", "content": "msg-69"},),
        }

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        asyncio.run(_run())


@requires_realtime
def test_realtime_no_content_skips_session_buffering(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    async def _run(inst: OpenAIAgentsInstrumentor) -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {
                            "id": "sess_nobuf",
                            "instructions": "Secret instructions.",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "secret_tool",
                                    "description": "Secret.",
                                }
                            ],
                        },
                    }
                )
            ]
        )
        agent = RealtimeAgent(name="nobuf_agent", instructions="Secret.")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run() as session:
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.created",
                        "item": {
                            "id": "item_secret",
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Secret input"}
                            ],
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelInputAudioTranscriptionCompletedEvent(
                    item_id="item_secret_audio",
                    transcript="Secret speech",
                )
            )
            assert inst._realtime_state is not None
            tracker = inst._realtime_state.trackers[session]
            assert tracker._session_instructions is None
            assert tracker._session_tool_definitions is None
            assert tracker._pending_inputs is None
            assert tracker._seen_input_item_ids is None
            assert tracker._transcribed_item_ids is None
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_nb"))
            await model.emit(
                RealtimeModelTranscriptDeltaEvent(
                    item_id="item_a",
                    delta="Secret reply",
                    response_id="r_nb",
                )
            )
            active_turn = tracker.active_responses["r_nb"]
            assert active_turn.input_messages is None
            assert active_turn.output_text_deltas is None
            assert active_turn.output_transcript_deltas is None
            assert active_turn.output_tool_calls is None
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_nb"))

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = dict(spans[0].attributes or {})
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
        assert GenAI.GEN_AI_TOOL_DEFINITIONS not in attrs

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ) as inst:
        asyncio.run(_run(inst))


@requires_realtime
def test_realtime_session_updated_clears_and_preserves_instructions_and_tools(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    @function_tool
    def agent_fallback_tool(query: str) -> str:
        """Fallback agent tool."""
        return query

    async def _run() -> None:
        model = FakeRealtimeModel(
            emit_on_connect=[
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.created",
                        "session": {
                            "id": "sess_upd_1",
                            "instructions": "Initial server prompt.",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "server_search",
                                    "description": "Search docs.",
                                },
                                {
                                    "type": "mcp",
                                    "server_label": "docs_mcp",
                                },
                            ],
                        },
                    }
                )
            ]
        )
        agent = RealtimeAgent(
            name="cfg_agent",
            instructions="Agent fallback prompt.",
            tools=[agent_fallback_tool],
        )
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            # Turn 1: initial instructions + tools from session.created.
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_1"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_1"))

            # Partial session.updated omitting instructions & tools preserves them.
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.updated",
                        "session": {
                            "id": "sess_upd_1",
                            "voice": "alloy",
                        },
                    }
                )
            )
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_2"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_2"))

            # Explicit empty instructions="" and tools=[] clears prior values
            # without falling back to agent defaults.
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.updated",
                        "session": {
                            "id": "sess_upd_1",
                            "instructions": "",
                            "tools": [],
                        },
                    }
                )
            )
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_3"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_3"))

            # Subsequent session.updated restores new instructions & tools.
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "session.updated",
                        "session": {
                            "id": "sess_upd_1",
                            "instructions": "Updated prompt.",
                            "tools": [
                                {
                                    "type": "mcp",
                                    "server_label": "kb_mcp",
                                }
                            ],
                        },
                    }
                )
            )
            await model.emit(RealtimeModelTurnStartedEvent(response_id="r_4"))
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_4"))

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 4
        by_resp = {s.attributes[GenAI.GEN_AI_RESPONSE_ID]: s for s in spans}

        initial_instructions = (
            {"type": "text", "content": "Initial server prompt."},
        )
        initial_tools = (
            {
                "type": "function",
                "name": "server_search",
                "description": "Search docs.",
            },
            {"type": "mcp", "name": "docs_mcp"},
        )
        for resp_id in ("r_1", "r_2"):
            attrs = dict(by_resp[resp_id].attributes or {})
            assert (
                attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == initial_instructions
            )
            assert attrs[GenAI.GEN_AI_TOOL_DEFINITIONS] == initial_tools

        cleared_attrs = dict(by_resp["r_3"].attributes or {})
        assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in cleared_attrs
        assert GenAI.GEN_AI_TOOL_DEFINITIONS not in cleared_attrs

        updated_attrs = dict(by_resp["r_4"].attributes or {})
        assert updated_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
            {"type": "text", "content": "Updated prompt."},
        )
        assert updated_attrs[GenAI.GEN_AI_TOOL_DEFINITIONS] == (
            {"type": "mcp", "name": "kb_mcp"},
        )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        asyncio.run(_run())


@requires_realtime
@pytest.mark.parametrize("content_capture", ["NO_CONTENT", "SPAN_ONLY"])
def test_realtime_input_image_raw_and_typed(
    content_capture,
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
):
    png_b64 = "iVBORw0KGgo="
    png_bytes = b"\x89PNG\r\n\x1a\n"
    data_url = f"data:image/png;base64,{png_b64}"

    async def _run() -> None:
        model = FakeRealtimeModel()
        agent = RealtimeAgent(name="vision_agent", instructions="Describe.")
        runner = RealtimeRunner(agent, model=model)
        async with await runner.run():
            await model.emit(
                RealtimeModelRawServerEvent(
                    data={
                        "type": "conversation.item.created",
                        "item": {
                            "id": "item_raw_img",
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_image",
                                    "image_url": "https://example.com/raw.png",
                                },
                                {
                                    "type": "input_image",
                                    "image_url": data_url,
                                },
                                {
                                    "type": "input_image",
                                    "image_url": "data:image/png;base64,!!!invalid!!!",
                                },
                            ],
                        },
                    }
                )
            )
            await model.emit(
                RealtimeModelItemUpdatedEvent(
                    item=UserMessageItem(
                        item_id="item_typed_img",
                        content=[
                            InputImage(
                                image_url="https://example.com/typed.jpg"
                            ),
                            InputImage(image_url=data_url),
                        ],
                    )
                )
            )
            await model.emit(
                RealtimeModelTurnStartedEvent(response_id="r_img")
            )
            await model.emit(RealtimeModelTurnEndedEvent(response_id="r_img"))

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = dict(spans[0].attributes or {})
        if content_capture == "SPAN_ONLY":
            assert attrs[GenAI.GEN_AI_INPUT_MESSAGES] == (
                {
                    "role": "user",
                    "parts": (
                        {
                            "type": "uri",
                            "modality": "image",
                            "uri": "https://example.com/raw.png",
                        },
                        {
                            "type": "blob",
                            "mime_type": "image/png",
                            "modality": "image",
                            "content": png_bytes,
                        },
                    ),
                },
                {
                    "role": "user",
                    "parts": (
                        {
                            "type": "uri",
                            "modality": "image",
                            "uri": "https://example.com/typed.jpg",
                        },
                        {
                            "type": "blob",
                            "mime_type": "image/png",
                            "modality": "image",
                            "content": png_bytes,
                        },
                    ),
                },
            )
        else:
            assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=content_capture,
    ):
        asyncio.run(_run())
