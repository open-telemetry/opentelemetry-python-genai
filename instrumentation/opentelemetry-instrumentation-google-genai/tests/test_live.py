# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Google GenAI Live API (realtime) instrumentation (PR #394)."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
import json
import time
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import live as genai_live
from google.genai import types as genai_types
from google.genai.live import AsyncLive

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai import (
    live as live_module,
)
from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import SpanKind, StatusCode, get_current_span
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
    OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
)
from opentelemetry.util.genai.handler import TelemetryHandler

from .common.live_transport import (
    FakeLiveWebSocket as _FakeWebSocket,
)
from .common.live_transport import (
    make_fake_ws_connect as _make_fake_ws_connect,
)


class _FakeAsyncSession:
    """Fake google.genai.live.AsyncSession for deterministic unit tests."""

    def __init__(
        self,
        messages: list[genai_types.LiveServerMessage | BaseException],
        session_id: str | None = "test-live-session-123",
    ) -> None:
        self._messages = list(messages)
        self.session_id = session_id
        self.sent_realtime_inputs: list[dict[str, Any]] = []
        self.sent_client_contents: list[dict[str, Any]] = []
        self.sent_tool_responses: list[dict[str, Any]] = []

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.sent_realtime_inputs.append(kwargs)

    async def send_client_content(self, **kwargs: Any) -> None:
        self.sent_client_contents.append(kwargs)

    async def send_tool_response(self, **kwargs: Any) -> None:
        self.sent_tool_responses.append(kwargs)

    async def send(self, **kwargs: Any) -> None:
        pass

    async def _receive(self) -> genai_types.LiveServerMessage:
        if not self._messages:
            return genai_types.LiveServerMessage()
        item = self._messages.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def receive(self) -> AsyncIterator[genai_types.LiveServerMessage]:
        while self._messages:
            msg = await self._receive()
            yield msg
            if msg.server_content and msg.server_content.turn_complete is True:
                break


_HAS_SERVER_VAD = hasattr(genai_types, "VoiceActivity") and hasattr(
    genai_types, "VoiceActivityType"
)


def _server_vad_messages() -> list[genai_types.LiveServerMessage]:
    if not _HAS_SERVER_VAD:
        return []
    return [
        genai_types.LiveServerMessage(
            voice_activity=genai_types.VoiceActivity(
                voice_activity_type=genai_types.VoiceActivityType.ACTIVITY_START
            )
        ),
        genai_types.LiveServerMessage(
            voice_activity=genai_types.VoiceActivity(
                voice_activity_type=genai_types.VoiceActivityType.ACTIVITY_END
            )
        ),
    ]


def _make_fake_connect(fake_session: _FakeAsyncSession):
    @contextlib.asynccontextmanager
    async def _fake_connect(
        self: Any,
        *,
        model: str,
        config: genai_types.LiveConnectConfigOrDict | None = None,
    ) -> AsyncIterator[_FakeAsyncSession]:
        yield fake_session

    return _fake_connect


@pytest.mark.asyncio
async def test_live_voice_turn_spans_events_and_metrics(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        *_server_vad_messages(),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Say hello in three words."
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            thought=True,
                            text="Thinking of three word greeting",
                        ),
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x00\x01" * 1200,
                                mime_type="audio/pcm;rate=24000",
                            )
                        ),
                    ],
                ),
                output_transcription=genai_types.Transcription(
                    text="Hello there friend."
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                generation_complete=True,
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=38,
                response_token_count=41,
                total_token_count=79,
                prompt_tokens_details=[
                    genai_types.ModalityTokenCount(
                        modality=genai_types.MediaModality.AUDIO,
                        token_count=32,
                    ),
                    genai_types.ModalityTokenCount(
                        modality=genai_types.MediaModality.TEXT,
                        token_count=6,
                    ),
                ],
                response_tokens_details=[
                    genai_types.ModalityTokenCount(
                        modality=genai_types.MediaModality.AUDIO,
                        token_count=30,
                    ),
                    genai_types.ModalityTokenCount(
                        modality=genai_types.MediaModality.TEXT,
                        token_count=11,
                    ),
                ],
            ),
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-voice-1")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.AUDIO],
                system_instruction="Be concise.",
                max_output_tokens=256,
            )
            async with live.connect(
                model="models/gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                if not _HAS_SERVER_VAD:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x00" * 800,
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                if not _HAS_SERVER_VAD:
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )
                else:
                    await session.send_realtime_input(audio_stream_end=True)
                async for _ in session.receive():
                    pass

    # Verify spans: user_speech finishes before realtime_inference starts
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    speech_span, span = spans[0], spans[1]
    assert speech_span.name == "user_speech"
    assert speech_span.kind == SpanKind.INTERNAL
    assert speech_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"
    assert speech_span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.gemini"
    assert (
        speech_span.attributes["gen_ai.realtime_session.id"] == "sess-voice-1"
    )
    assert speech_span.end_time <= span.start_time

    assert (
        span.name
        == "realtime_inference gemini-2.5-flash-native-audio-preview-12-2025"
    )
    assert span.kind == SpanKind.CLIENT
    attrs = dict(span.attributes)
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "realtime_inference"
    assert attrs[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.gemini"
    assert (
        attrs[GenAI.GEN_AI_REQUEST_MODEL]
        == "gemini-2.5-flash-native-audio-preview-12-2025"
    )
    assert attrs["gen_ai.realtime_session.id"] == "sess-voice-1"
    assert attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "speech"
    assert attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 256
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 38
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 41
    assert attrs["gen_ai.usage.audio.input_tokens"] == 32
    assert attrs["gen_ai.usage.text.input_tokens"] == 6
    assert attrs["gen_ai.usage.audio.output_tokens"] == 30
    assert attrs["gen_ai.usage.text.output_tokens"] == 11
    assert (
        attrs[ServerAttributes.SERVER_ADDRESS]
        == "generativelanguage.googleapis.com"
    )
    assert attrs[ServerAttributes.SERVER_PORT] == 443

    input_msgs = attrs[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert input_msgs[0]["parts"] == (
        {
            "type": "transcription",
            "content": "Say hello in three words.",
        },
    )

    output_msgs = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert "finish_reason" not in output_msgs[0]
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    part_types = [p["type"] for p in output_msgs[0]["parts"]]
    assert part_types == ["reasoning", "blob", "transcription"]
    assert output_msgs[0]["parts"][2]["content"] == "Hello there friend."

    sys_instr = attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
    assert sys_instr == ({"type": "text", "content": "Be concise."},)

    # Verify events: only realtime_session.started and realtime_session.ended
    logs = log_exporter.get_finished_logs()
    event_names = [log.log_record.event_name for log in logs]
    assert event_names == [
        "gen_ai.client.realtime_session.started",
        "gen_ai.client.realtime_session.ended",
    ]

    started_log = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.started"
    )
    assert started_log.severity_number == SeverityNumber.INFO
    assert started_log.body is None
    assert (
        started_log.attributes["gen_ai.realtime_session.id"] == "sess-voice-1"
    )
    assert started_log.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.gemini"

    ended_log = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended_log.severity_number == SeverityNumber.INFO
    assert ended_log.body is None
    assert ended_log.attributes["gen_ai.realtime_session.id"] == "sess-voice-1"

    # Realtime semconv defines no client metrics on realtime_inference or user_speech.
    metrics_data = metric_reader.get_metrics_data()
    metric_names: set[str] = set()
    if metrics_data is not None:
        for rm in metrics_data.resource_metrics:
            for sm in rm.scope_metrics:
                for m in sm.metrics:
                    metric_names.add(m.name)
    assert metric_names == set()


@pytest.mark.asyncio
async def test_live_gemini_2_5_two_generation_tool_call(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    gen1_messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="What is the weather in Paris?"
                )
            )
        ),
        genai_types.LiveServerMessage(
            tool_call=genai_types.LiveServerToolCall(
                function_calls=[
                    genai_types.FunctionCall(
                        id="call-weather-1",
                        name="get_weather",
                        args={"city": "Paris"},
                    )
                ]
            )
        ),
        # Trailing completion frame after tool_call carries usage_metadata and
        # closes the tool-call generation cleanly.
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                generation_complete=True,
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=40,
                response_token_count=8,
            ),
        ),
    ]
    gen2_messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x01\x02" * 500,
                                mime_type="audio/pcm;rate=24000",
                            )
                        )
                    ],
                ),
                output_transcription=genai_types.Transcription(
                    text="It is 18 degrees and sunny in Paris."
                ),
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=90,
                response_token_count=45,
            ),
        ),
    ]
    fake_session = _FakeAsyncSession(
        gen1_messages + gen2_messages, session_id="sess-tool-25"
    )

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.AUDIO],
                tools=[
                    genai_types.Tool(
                        function_declarations=[
                            genai_types.FunctionDeclaration(
                                name="get_weather",
                                description="Get weather for a city",
                            )
                        ]
                    )
                ],
            )
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x00" * 400,
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                # Receive gen 1 (input transcription + tool_call + trailing completion frame)
                msg1 = await session._receive()
                assert msg1.server_content is not None
                msg2 = await session._receive()
                assert msg2.tool_call is not None
                msg_trailing = await session._receive()
                assert msg_trailing.server_content is not None

                # Send tool response
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="call-weather-1",
                            name="get_weather",
                            response={"temp_c": 18, "condition": "sunny"},
                        )
                    ]
                )

                # Receive gen 2 (spoken answer + turn_complete)
                msg3 = await session._receive()
                assert msg3.server_content is not None
                assert msg3.server_content.turn_complete is True

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    span1, span2 = spans[0], spans[1]
    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert span1.attributes[GenAI.GEN_AI_OUTPUT_TYPE] == "speech"
    assert span1.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 40
    assert span1.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    s1_out = span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert "finish_reason" not in s1_out[0]
    assert s1_out[0]["parts"][0]["type"] == "tool_call"
    assert s1_out[0]["parts"][0]["name"] == "get_weather"

    assert span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span2.attributes[GenAI.GEN_AI_OUTPUT_TYPE] == "speech"
    assert span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call-weather-1",
                    "response": {"temp_c": 18, "condition": "sunny"},
                },
            ),
        },
    )


@pytest.mark.asyncio
async def test_live_gemini_3_single_generation_parallel_tool_calls_and_followup_turn(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Compare weather in Tokyo and Osaka."
                )
            )
        ),
        genai_types.LiveServerMessage(
            tool_call=genai_types.LiveServerToolCall(
                function_calls=[
                    genai_types.FunctionCall(
                        id="call-tokyo-1",
                        name="get_weather",
                        args={"city": "Tokyo"},
                    ),
                    genai_types.FunctionCall(
                        id="call-osaka-2",
                        name="get_weather",
                        args={"city": "Osaka"},
                    ),
                ]
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x01\x02" * 500,
                                mime_type="audio/pcm;rate=24000",
                            )
                        )
                    ],
                ),
                output_transcription=genai_types.Transcription(
                    text="Tokyo is 22C and Osaka is 24C."
                ),
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=110,
                response_token_count=55,
            ),
        ),
        # Second user turn after the parallel tool turn
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="You are welcome!")],
                ),
                turn_complete=True,
            ),
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-tool-31")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-3.1-flash-live-preview",
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x00" * 400,
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                await session._receive()
                await session._receive()
                # Send two separate tool responses for the two function calls
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="call-tokyo-1",
                            name="get_weather",
                            response={"temp_c": 22},
                        )
                    ]
                )
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="call-osaka-2",
                            name="get_weather",
                            response={"temp_c": 24},
                        )
                    ]
                )
                await session._receive()

                # Follow-up user turn
                await session.send_realtime_input(text="Thanks!")
                await session._receive()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]
    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    # Per PR #394, gen_ai.input.messages and gen_ai.output.messages
    # on a single-generation tool exchange omit intermediate tool call and
    # tool result events.
    in_msgs_1 = span1.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(in_msgs_1) == 1
    assert in_msgs_1[0]["role"] == "user"

    out_msgs_1 = span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(out_msgs_1) == 1
    assert "finish_reason" not in out_msgs_1[0]

    # Second turn sent client-side text without server input_transcription, so
    # gen_ai.input.messages is omitted
    assert span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span2.attributes
    assert span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "You are welcome!"},),
        },
    )


@pytest.mark.asyncio
async def test_live_user_speech_and_interrupted_and_session_error(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x01\x02" * 200,
                                mime_type="audio/pcm;rate=24000",
                            )
                        )
                    ],
                ),
                interrupted=True,
                turn_complete=True,
            )
        )
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-err-1")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            with pytest.raises(RuntimeError, match="websocket dropped"):
                async with live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025"
                ) as session:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                    await session.send_realtime_input(
                        audio=genai_types.Blob(
                            data=b"\x00\x00" * 100,
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )
                    await session._receive()
                    raise RuntimeError("websocket dropped")

    spans = span_exporter.get_finished_spans()
    span_by_op = {s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans}
    assert "user_speech" in span_by_op
    assert "realtime_inference" in span_by_op

    speech_span = span_by_op["user_speech"]
    assert speech_span.name == "user_speech"
    assert speech_span.kind == SpanKind.INTERNAL
    assert speech_span.attributes["gen_ai.realtime_session.id"] == "sess-err-1"

    inf_span = span_by_op["realtime_inference"]
    assert inf_span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )

    logs = log_exporter.get_finished_logs()
    ended_log = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended_log.severity_number == SeverityNumber.WARN
    assert ended_log.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_live_interleaved_events_speech_across_generations_and_error_spans(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(text="What is "),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="the weather?"
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                output_transcription=genai_types.Transcription(text="It is "),
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x01\x02" * 100,
                                mime_type="audio/pcm",
                            )
                        )
                    ],
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                interrupted=True,
                turn_complete=True,
            ),
        ),
        # Turn 2: both user_speech and realtime_inference are active when receive raises
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                output_transcription=genai_types.Transcription(
                    text="Partial answer"
                ),
            )
        ),
        ConnectionError("mock connection failure"),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-interleaved")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.AUDIO],
            )
            with pytest.raises(
                ConnectionError, match="mock connection failure"
            ):
                async with live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                    config=config,
                ) as session:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                    # Drain Turn 1 (until turn_complete) while speech span remains open
                    async for _ in session.receive():
                        pass
                    # End Turn 1 speech after turn_complete
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )
                    # Turn 2 starts speech and generation, then receive raises ConnectionError
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                    async for _ in session.receive():
                        pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4

    # First generation completed on interrupted turn_complete before activity_end arrived
    gen1_span = spans[0]
    assert (
        gen1_span.attributes[GenAI.GEN_AI_OPERATION_NAME]
        == "realtime_inference"
    )
    assert gen1_span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    gen1_in = gen1_span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(gen1_in) == 1
    assert gen1_in[0]["role"] == "user"
    assert gen1_in[0]["parts"] == (
        {"type": "transcription", "content": "What is the weather?"},
    )

    # First speech span preserved across generation boundary and ended cleanly on activity_end
    speech1_span = spans[1]
    assert (
        speech1_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"
    )
    assert speech1_span.status.status_code == StatusCode.UNSET

    # Second speech span and second generation span both closed with error on receive failure
    error_spans = {
        s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans[2:]
    }
    assert set(error_spans.keys()) == {"user_speech", "realtime_inference"}
    for err_span in error_spans.values():
        assert err_span.status.status_code == StatusCode.ERROR
        assert (
            err_span.attributes[ErrorAttributes.ERROR_TYPE]
            == "ConnectionError"
        )
    assert error_spans["realtime_inference"].attributes[
        GenAI.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("error",)


@pytest.mark.asyncio
async def test_live_public_client_transport_replay_zero_settings_and_client_content(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    server_frames: list[dict[str, Any] | BaseException] = [
        {"setupComplete": {}},
        {
            "voiceActivityDetectionSignal": {
                "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
            }
        },
        {
            "voiceActivityDetectionSignal": {
                "vadSignalType": "VAD_SIGNAL_TYPE_EOS"
            }
        },
        {
            "serverContent": {
                "modelTurn": {
                    "role": "model",
                    "parts": [{"text": "Hello back!"}],
                },
                "turnComplete": True,
            },
            "usageMetadata": {
                "promptTokenCount": 12,
                "responseTokenCount": 4,
                "totalTokenCount": 16,
            },
        },
        # Trailing usage-only and completion-only frames must not start phantom generations
        {
            "usageMetadata": {
                "promptTokenCount": 12,
                "responseTokenCount": 4,
                "totalTokenCount": 16,
            }
        },
        {
            "serverContent": {
                "generationComplete": True,
                "turnComplete": True,
            }
        },
    ]
    fake_ws = _FakeWebSocket(server_frames)

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(
                api_key="test-key",
                vertexai=False,
                http_options=genai_types.HttpOptions(
                    base_url="https://custom-live.example.com:8443",
                    api_version="v1beta",
                ),
            )
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.TEXT],
                temperature=0.0,
                top_p=0.0,
                top_k=0.0,
                seed=0,
                max_output_tokens=0,
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                if not _HAS_SERVER_VAD:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )
                # 1) Single Content object
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text="First turn")],
                    ),
                    turn_complete=False,
                )
                # 2) Content dictionary
                await session.send_client_content(
                    turns={
                        "role": "user",
                        "parts": [{"text": "Second turn"}],
                    },
                    turn_complete=False,
                )
                # 3) List containing both Content and dict
                await session.send_client_content(
                    turns=[
                        genai_types.Content(
                            role="user",
                            parts=[genai_types.Part(text="Third turn")],
                        ),
                        {"role": "user", "parts": [{"text": "Fourth turn"}]},
                    ],
                    turn_complete=True,
                )
                async for _ in session.receive():
                    pass
                # Consume trailing usage-only and completion-only frames; should not create extra spans
                await session._receive()
                await session._receive()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    speech_span, span = spans[0], spans[1]
    assert speech_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"

    attrs = dict(span.attributes)
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "realtime_inference"
    assert attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "text"
    assert attrs[ServerAttributes.SERVER_ADDRESS] == "custom-live.example.com"
    assert attrs[ServerAttributes.SERVER_PORT] == 8443
    assert attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 0
    # Sampling parameters not in gen_ai.realtime_inference.client must not be set
    assert GenAI.GEN_AI_REQUEST_TEMPERATURE not in attrs
    assert GenAI.GEN_AI_REQUEST_TOP_P not in attrs
    assert GenAI.GEN_AI_REQUEST_TOP_K not in attrs
    assert GenAI.GEN_AI_REQUEST_SEED not in attrs

    # Client-side outbound send_client_content inputs are omitted from gen_ai.input.messages
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
    assert attrs[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Hello back!"},),
        },
    )


@pytest.mark.asyncio
async def test_live_no_content_capture_skips_payload_buffering_and_session_http_options(
    span_exporter,
    log_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "NO_CONTENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        *_server_vad_messages(),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Sensitive user speech"
                ),
                model_turn=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            thought=True,
                            text="Sensitive reasoning",
                        ),
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                data=b"\x01\x02" * 400,
                                mime_type="audio/pcm",
                            )
                        ),
                    ],
                ),
                output_transcription=genai_types.Transcription(
                    text="Sensitive spoken response"
                ),
            ),
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=20,
                response_token_count=10,
            ),
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-no-content")

    created_trackers: list[live_module._LiveSessionTracker] = []
    orig_tracker_init = live_module._LiveSessionTracker.__init__

    def _spy_tracker_init(self, *args, **kwargs):
        orig_tracker_init(self, *args, **kwargs)
        created_trackers.append(self)

    with (
        patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)),
        patch.object(
            live_module._LiveSessionTracker, "__init__", _spy_tracker_init
        ),
        patch.object(
            live_module,
            "_to_part",
            wraps=live_module._to_part,
        ) as spy_to_part,
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            config = {
                "response_modalities": ["AUDIO"],
                "system_instruction": "Secret system instruction",
                "http_options": {
                    "base_url": "https://session-override.example.com:9443"
                },
            }
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                tracker = created_trackers[0]
                assert tracker.system_instruction == []
                assert tracker.tool_definitions == []

                if not _HAS_SERVER_VAD:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x01" * 400,
                        mime_type="audio/pcm;rate=16000",
                    )
                )

                if not _HAS_SERVER_VAD:
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )
                else:
                    await session.send_realtime_input(audio_stream_end=True)
                await session.send_client_content(
                    turns={"role": "user", "parts": [{"text": "Secret text"}]}
                )

                # Receive VAD (if _HAS_SERVER_VAD) + content chunk (before turn_complete)
                if _HAS_SERVER_VAD:
                    await session._receive()
                    await session._receive()
                await session._receive()
                assert not tracker._pending_input_transcripts
                assert tracker._active_gen is not None
                assert tracker._active_gen.input_transcript_deltas == []
                assert tracker._active_gen.output_transcript_deltas == []
                assert tracker._active_gen.output_thought_deltas == []
                assert tracker._active_gen.output_text_deltas == []
                assert tracker._active_gen.output_audio_chunks == []

                # Receive turn_complete
                await session._receive()

        spy_to_part.assert_not_called()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    speech_span, inf_span = spans[0], spans[1]
    assert speech_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"

    attrs = dict(inf_span.attributes)
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "realtime_inference"
    assert (
        attrs[ServerAttributes.SERVER_ADDRESS]
        == "session-override.example.com"
    )
    assert attrs[ServerAttributes.SERVER_PORT] == 9443
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 20
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
    assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs
    assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
    assert GenAI.GEN_AI_TOOL_DEFINITIONS not in attrs


@pytest.mark.asyncio
async def test_live_barge_in_overlapping_speech_and_transcription(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        # Turn 1 input transcript + model starts speaking
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Tell me about Paris."
                ),
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Paris is the capital ")],
                ),
            )
        ),
        # While Turn 1 is still active, user barges in; server sends Turn 2's input_transcription
        # before Turn 1's interrupted/turn_complete frame arrives.
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Stop, tell me about Rome instead."
                ),
            )
        ),
        # Turn 1 ends as interrupted
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                interrupted=True,
                turn_complete=True,
            )
        ),
        # Turn 2 model response
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Rome is in Italy.")],
                ),
                turn_complete=True,
            )
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-barge-in")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Turn 1 user audio
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x01" * 100,
                        mime_type="audio/pcm",
                    ),
                )
                await session.send_realtime_input(audio_stream_end=True)
                # Receive Turn 1 model output start
                await session._receive()
                # User barges in with Turn 2 audio while Turn 1 is still active
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x02\x03" * 100,
                        mime_type="audio/pcm",
                    ),
                )
                await session.send_realtime_input(audio_stream_end=True)
                # Receive Turn 2 input_transcription (while Turn 1 active), Turn 1 interrupted, Turn 2 response
                await session._receive()
                await session._receive()
                await session._receive()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]

    in1 = span1.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(in1) == 1
    assert in1[0]["parts"] == (
        {
            "type": "transcription",
            "content": "Tell me about Paris.",
        },
    )

    in2 = span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(in2) == 1
    assert in2[0]["parts"] == (
        {
            "type": "transcription",
            "content": "Stop, tell me about Rome instead.",
        },
    )


@pytest.mark.asyncio
async def test_live_generation_complete_before_turn_complete_preserves_end_timestamp(
    span_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Done speaking.")],
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                generation_complete=True,
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                turn_complete=True,
            ),
            usage_metadata=genai_types.UsageMetadata(
                prompt_token_count=15,
                response_token_count=5,
            ),
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-gen-end")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session._receive()
                await session._receive()
                after_gen_complete_ns = time.time_ns()
                # Delay between generation_complete and turn_complete must not inflate duration
                await asyncio.sleep(0.06)
                before_turn_complete_ns = time.time_ns()
                await session._receive()

    (span,) = span_exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.end_time <= after_gen_complete_ns
    assert span.end_time < before_turn_complete_ns
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 15
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5

    # Realtime semconv defines no client duration metric.
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is None or not any(
        m.name == "gen_ai.client.operation.duration"
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    )


@pytest.mark.asyncio
async def test_live_session_closed_before_generation_completes_records_interrupted(
    span_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Partial output...")],
                ),
            )
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-early-exit")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Receive first chunk, then exit session deliberately without error
                await session._receive()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is None or not any(
        m.name == "gen_ai.client.operation.duration"
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    )


@pytest.mark.asyncio
async def test_live_caught_receive_error_marks_session_ended_event_as_error(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Starting...")],
                ),
            )
        ),
        ConnectionError("terminal transport failure"),
    ]
    fake_session = _FakeAsyncSession(messages, session_id="sess-caught-err")

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                with pytest.raises(
                    ConnectionError, match="terminal transport failure"
                ):
                    async for _ in session.receive():
                        pass

    logs = log_exporter.get_finished_logs()
    ended_log = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended_log.severity_number == SeverityNumber.WARN
    assert (
        ended_log.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    )


@pytest.mark.asyncio
async def test_live_fallback_session_id_and_continuous_audio_coalescing(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    messages: list[genai_types.LiveServerMessage | BaseException] = [
        # Turn 1: multiple model output chunks while mic audio is streaming concurrently
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="First chunk ")],
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="second chunk ")],
                ),
            )
        ),
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="done.")],
                ),
                turn_complete=True,
            )
        ),
        # Turn 2: model responds to the continuous audio sent during Turn 1
        genai_types.LiveServerMessage(
            server_content=genai_types.LiveServerContent(
                input_transcription=genai_types.Transcription(
                    text="Follow up question"
                ),
                model_turn=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Follow up answer.")],
                ),
                turn_complete=True,
            )
        ),
    ]
    fake_session = _FakeAsyncSession(messages, session_id=None)

    with patch.object(AsyncLive, "connect", _make_fake_connect(fake_session)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            live = AsyncLive(api_client=None)  # type: ignore[arg-type]
            async with live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Start Turn 1
                await session._receive()
                # Continuous mic audio arrives interleaved with Turn 1 server chunks
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x01\x02", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session._receive()
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x03\x04", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session._receive()  # Turn 1 completes
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x05\x06", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session._receive()  # Turn 2 completes

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]

    session_id = span1.attributes.get("gen_ai.realtime_session.id")
    assert isinstance(session_id, str) and len(session_id) > 0
    assert span2.attributes.get("gen_ai.realtime_session.id") == session_id

    logs = log_exporter.get_finished_logs()
    for log in logs:
        assert (
            log.log_record.attributes.get("gen_ai.realtime_session.id")
            == session_id
        )

    # Turn 1 had no prior input messages; streamed input audio chunks are not
    # buffered, while Turn 2's input transcription is still recorded.
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span1.attributes
    turn2_in = span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(turn2_in) == 1
    assert turn2_in[0]["role"] == "user"
    assert turn2_in[0]["parts"] == (
        {"type": "transcription", "content": "Follow up question"},
    )


@pytest.mark.asyncio
async def test_live_public_client_tool_exchange_2_5_and_3_1_and_callable_tools(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )

    def get_weather(city: str) -> dict[str, Any]:
        """Get weather for a city."""
        return {"city": city, "temp_c": 21}

    ws_25 = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Weather in Paris?"},
                }
            },
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call-paris-1",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "generationComplete": True,
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 25,
                    "responseTokenCount": 6,
                },
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "It is 21C in Paris."}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "responseTokenCount": 12,
                },
            },
        ]
    )
    ws_31 = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call-tokyo-1",
                            "name": "get_weather",
                            "args": {"city": "Tokyo"},
                        },
                        {
                            "id": "call-osaka-2",
                            "name": "get_weather",
                            "args": {"city": "Osaka"},
                        },
                    ]
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Tokyo and Osaka are both 21C."}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 55,
                    "responseTokenCount": 16,
                },
            },
        ]
    )
    sockets = [ws_25, ws_31]

    @contextlib.asynccontextmanager
    async def _multi_ws_connect(
        uri: str,  # pylint: disable=unused-argument
        additional_headers: Any = None,  # pylint: disable=unused-argument
        **kwargs: Any,  # pylint: disable=unused-argument
    ) -> AsyncIterator[_FakeWebSocket]:
        yield sockets.pop(0)

    with patch("google.genai.live.ws_connect", _multi_ws_connect):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            has_live_thinking = (
                "thinking_config" in genai_types.LiveConnectConfig.model_fields
                and hasattr(genai_types, "ThinkingLevel")
            )
            config_kwargs: dict[str, Any] = {
                "response_modalities": [genai_types.Modality.TEXT],
                "tools": [get_weather],
            }
            if has_live_thinking:
                config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                    thinking_level=genai_types.ThinkingLevel.HIGH
                )
            config = genai_types.LiveConnectConfig(**config_kwargs)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x01" * 64,
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                async for msg in session.receive():
                    if msg.tool_call:
                        await session.send_tool_response(
                            function_responses=[
                                genai_types.FunctionResponse(
                                    id="call-paris-1",
                                    name="get_weather",
                                    response={"temp_c": 21},
                                )
                            ]
                        )
                async for _ in session.receive():
                    pass

            async with client.aio.live.connect(
                model="gemini-3.1-flash-live-preview",
                config=config,
            ) as session:
                await session.send(
                    input="Compare Tokyo and Osaka.", end_of_turn=True
                )
                async for msg in session.receive():
                    if msg.tool_call:
                        for fc in msg.tool_call.function_calls or []:
                            await session.send_tool_response(
                                function_responses=[
                                    genai_types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response={"temp_c": 21},
                                    )
                                ]
                            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    s25_1, s25_2, s31 = spans

    if has_live_thinking:
        assert s25_1.attributes["gen_ai.request.reasoning.level"] == "HIGH"
    assert s25_1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert s25_1.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
    assert s25_1.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    tools_defs = s25_1.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
    assert tools_defs[0]["name"] == "get_weather"

    assert s25_1.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "transcription", "content": "Weather in Paris?"},
            ),
        },
    )
    assert s25_2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert s25_2.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call-paris-1",
                    "response": {"temp_c": 21},
                },
            ),
        },
    )

    if has_live_thinking:
        assert s31.attributes["gen_ai.request.reasoning.level"] == "HIGH"
    assert s31.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert GenAI.GEN_AI_INPUT_MESSAGES not in s31.attributes


@pytest.mark.asyncio
async def test_live_public_client_barge_in_interruption_and_receive_error(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Tell me about Paris."},
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Paris is the capital "}],
                    },
                }
            },
            # User barges in: server sends Turn 2 inputTranscription before Turn 1 interrupted/turnComplete
            {
                "serverContent": {
                    "inputTranscription": {
                        "text": "Stop, tell me about Rome."
                    },
                }
            },
            {
                "serverContent": {
                    "interrupted": True,
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Rome is in Italy..."}],
                    },
                }
            },
            ConnectionError("transport lost mid-turn"),
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x01" * 32, mime_type="audio/pcm"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)

                seen_chunks = 0
                async for _ in session.receive():
                    seen_chunks += 1
                    if seen_chunks == 1:
                        # Barge-in audio sent while Turn 1 is active
                        await session.send_realtime_input(
                            audio=genai_types.Blob(
                                data=b"\x02\x03" * 32, mime_type="audio/pcm"
                            )
                        )
                        await session.send_realtime_input(
                            audio_stream_end=True
                        )

                with pytest.raises(
                    ConnectionError, match="transport lost mid-turn"
                ):
                    async for _ in session.receive():
                        pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]

    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    in1 = span1.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert in1[0]["parts"] == (
        {"type": "transcription", "content": "Tell me about Paris."},
    )

    assert span2.status.status_code == StatusCode.ERROR
    assert span2.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    assert span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("error",)
    in2 = span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert in2[0]["parts"] == (
        {"type": "transcription", "content": "Stop, tell me about Rome."},
    )

    logs = log_exporter.get_finished_logs()
    ended = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended.severity_number == SeverityNumber.WARN
    assert ended.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
async def test_live_transactional_sends_failed_requests_retries_and_session_send(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            *[
                {
                    "serverContent": {
                        "modelTurn": {
                            "role": "model",
                            "parts": [{"text": f"Reply {idx}."}],
                        },
                        "turnComplete": True,
                    }
                }
                for idx in range(1, 6)
            ],
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # 1. Rejected send_realtime_input (multiple args) must not record input or start speech
                with pytest.raises(ValueError):
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart(),
                        text="Rejected text",
                    )
                # Retry with valid send_realtime_input
                await session.send_realtime_input(text="Valid realtime text")

                # 2. Rejected send_client_content (malformed dict in list) raises SDK error, not recorded
                with pytest.raises(Exception):
                    await session.send_client_content(
                        turns=[{"parts": "invalid-not-a-list"}]  # type: ignore[list-item]
                    )
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text="Valid client content")],
                    )
                )

                # 3. Rejected send_tool_response (missing id on non-Vertex) raises ValueError, not recorded
                with pytest.raises(ValueError):
                    await session.send_tool_response(
                        function_responses=genai_types.FunctionResponse(
                            name="fn", response={"rejected": True}
                        )
                    )
                await session.send_tool_response(
                    function_responses=genai_types.FunctionResponse(
                        id="call-ok",
                        name="fn",
                        response={"accepted": True},
                    )
                )

                # 4. Rejected session.send(input=12345) followed by valid session.send calls
                with pytest.raises(ValueError):
                    await session.send(input=12345)  # type: ignore[arg-type]
                await session.send(input="Sent via send()", end_of_turn=True)
                await session.send(
                    input=genai_types.Blob(
                        data=b"\xaa\xbb", mime_type="image/png"
                    )
                )
                await session.send(
                    input=genai_types.FunctionResponse(
                        id="call-send-fn",
                        name="fn",
                        response={"via": "send"},
                    )
                )

                for _ in range(5):
                    async for _ in session.receive():
                        pass

                # 5. Transport failure during send_realtime_input(activity_end=...) fails open speech span
                await session.send_realtime_input(
                    activity_start=genai_types.ActivityStart()
                )
                with patch.object(
                    fake_ws,
                    "send",
                    side_effect=ConnectionError("ws send failed"),
                ):
                    with pytest.raises(
                        ConnectionError, match="ws send failed"
                    ):
                        await session.send_realtime_input(
                            activity_end=genai_types.ActivityEnd()
                        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    inf_spans = spans[:5]
    speech_span = spans[5]

    # Accepted send_tool_response and session.send(FunctionResponse) are captured
    # on the next generation, while rejected sends and audio/text sends are not.
    assert inf_spans[0].attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call-ok",
                    "response": {"accepted": True},
                },
                {
                    "type": "tool_call_response",
                    "id": "call-send-fn",
                    "response": {"via": "send"},
                },
            ),
        },
    )
    for idx, span in enumerate(inf_spans, start=1):
        assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
            "stop",
        )
        if idx > 1:
            assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
            {
                "role": "assistant",
                "parts": ({"type": "text", "content": f"Reply {idx}."},),
            },
        )

    assert speech_span.name == "user_speech"
    assert speech_span.status.status_code == StatusCode.ERROR
    assert (
        speech_span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    )

    logs = log_exporter.get_finished_logs()
    ended = next(
        l.log_record
        for l in logs
        if l.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended.severity_number == SeverityNumber.WARN
    assert ended.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
async def test_live_send_context_update_snapshot_and_missing_method_branch(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    def tool_v1(x: str) -> str:
        """Tool v1."""
        return x

    def tool_v2(y: str) -> str:
        """Tool v2."""
        return y

    has_context_update = hasattr(
        genai_types, "LiveClientContextUpdate"
    ) and hasattr(genai_live.AsyncSession, "send_context_update")

    if not has_context_update:
        # Oldest SDK branch: verify AsyncSession has no send_context_update and wrapping succeeds
        fake_ws = _FakeWebSocket([{"setupComplete": {}}])
        with patch(
            "google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)
        ):
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
            ):
                client = genai.Client(api_key="test-key", vertexai=False)
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                ) as session:
                    assert not hasattr(session, "send_context_update")
        return

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Turn 1 streaming..."}],
                    },
                }
            },
            {
                "serverContent": {
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Turn 2 with updated context."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.TEXT],
                system_instruction="Initial system instruction",
                tools=[tool_v1],
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                # Start Turn 1 (first chunk)
                await session._receive()
                # Mid-generation context update: Turn 1 must keep Initial instruction & tool_v1,
                # while Turn 2 gets Updated instruction & tool_v2.
                await session.send_context_update(
                    system_instruction="Updated system instruction",
                    tools=[tool_v2],
                )
                # Failed context update (both args None raises ValueError) must not overwrite Turn 2's config
                with pytest.raises(ValueError):
                    await session.send_context_update()
                # Finish Turn 1
                await session._receive()
                # Run Turn 2
                await session._receive()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]

    sys1 = span1.attributes[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
    tools1 = span1.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
    assert sys1 == ({"type": "text", "content": "Initial system instruction"},)
    assert [t["name"] for t in tools1] == ["tool_v1"]

    sys2 = span2.attributes[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
    tools2 = span2.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
    assert sys2 == ({"type": "text", "content": "Updated system instruction"},)
    assert [t["name"] for t in tools2] == ["tool_v2"]

    # Also verify send_context_update with NO_CONTENT and EVENT_ONLY does not record instructions/tools
    span_exporter.clear()
    for mode in ("NO_CONTENT", "EVENT_ONLY"):
        monkeypatch.setenv(
            OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, mode
        )
        ws_nc = _FakeWebSocket(
            [
                {"setupComplete": {}},
                {
                    "serverContent": {
                        "modelTurn": {
                            "role": "model",
                            "parts": [{"text": "Silent"}],
                        },
                        "turnComplete": True,
                    }
                },
            ]
        )
        with patch(
            "google.genai.live.ws_connect", _make_fake_ws_connect(ws_nc)
        ):
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
            ):
                client = genai.Client(api_key="test-key", vertexai=False)
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                ) as session:
                    await session.send_context_update(
                        system_instruction="Should not be captured",
                        tools=[tool_v1],
                    )
                    await session.send_realtime_input(
                        audio=genai_types.Blob(
                            data=b"\x01\x02", mime_type="audio/pcm"
                        )
                    )
                    async for _ in session.receive():
                        pass

    nc_spans = span_exporter.get_finished_spans()
    assert len(nc_spans) == 2
    for s in nc_spans:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in s.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in s.attributes
        assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in s.attributes
        assert GenAI.GEN_AI_TOOL_DEFINITIONS not in s.attributes


@pytest.mark.asyncio
async def test_live_in_progress_turn_complete_does_not_freeze_mark_end(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    if not hasattr(genai_types, "InteractionStatus"):
        pytest.skip("google-genai SDK does not expose InteractionStatus")

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Step 1..."}],
                    },
                    "turnComplete": True,
                    "interactionStatus": "IN_PROGRESS",
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Step 2 done."}],
                    },
                    "turnComplete": True,
                    "interactionStatus": "IDLE",
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-3.8-live-extended-thinking",
            ) as session:
                received_chunks = 0
                async for _ in session.receive():
                    received_chunks += 1
                    if received_chunks == 1:
                        # Generation must remain open while interactionStatus is IN_PROGRESS.
                        assert span_exporter.get_finished_spans() == ()
                        await asyncio.sleep(0.05)

    (span,) = span_exporter.get_finished_spans()
    assert received_chunks == 2
    span_duration_s = (span.end_time - span.start_time) / 1e9
    assert span_duration_s >= 0.04
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Step 1...Step 2 done."},),
        },
    )


@pytest.mark.asyncio
async def test_live_bounded_media_buffering_during_prolonged_silence(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    import base64

    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    out_chunks = [b"11111111", b"22222222", b"33333333"]
    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            *[
                {
                    "serverContent": {
                        "modelTurn": {
                            "role": "model",
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": base64.b64encode(chunk).decode(
                                            "ascii"
                                        ),
                                    }
                                }
                            ],
                        },
                        "turnComplete": idx == len(out_chunks) - 1,
                    }
                }
                for idx, chunk in enumerate(out_chunks)
            ],
        ]
    )

    with (
        patch.object(live_module, "_MAX_BUFFERED_MEDIA_BYTES", 16),
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Prolonged silence: streamed input audio is not buffered and
                # repeated idle video frames must not grow pending media past cap.
                for chunk in (b"AAAA", b"BBBB", b"CCCC", b"DDDD"):
                    await session.send_realtime_input(
                        audio=genai_types.Blob(
                            data=chunk, mime_type="audio/pcm;rate=16000"
                        )
                    )
                for frame in (b"VVVVVVVV", b"WWWWWWWW", b"XXXXXXXX"):
                    await session.send_realtime_input(
                        video=genai_types.Blob(
                            data=frame, mime_type="image/jpeg"
                        )
                    )
                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    # Client-side audio/video frames are not buffered in gen_ai.input.messages.
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes

    out_msgs = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(out_msgs) == 1
    out_blob = out_msgs[0]["parts"][0]
    assert out_blob["type"] == "blob"
    assert out_blob["modality"] == "audio"
    assert len(out_blob["content"]) == 16
    assert out_blob["content"] == b"1111111122222222"


@pytest.mark.asyncio
async def test_live_camelcase_dict_config_aliases(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):

    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )
    has_thinking_level = (
        "thinking_config" in genai_types.LiveConnectConfig.model_fields
        and hasattr(genai_types, "ThinkingConfig")
        and "thinking_level" in genai_types.ThinkingConfig.model_fields
    )
    supports_config_http_options = "does not support" not in inspect.getsource(
        genai_live.AsyncLive.connect
    )

    ws1 = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Camel reply 1"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )
    ws2 = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Camel reply 2"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )
    sockets = [ws1, ws2]

    @contextlib.asynccontextmanager
    async def _multi_ws_connect(
        uri: str,  # pylint: disable=unused-argument
        additional_headers: Any = None,  # pylint: disable=unused-argument
        **kwargs: Any,  # pylint: disable=unused-argument
    ) -> AsyncIterator[_FakeWebSocket]:
        yield sockets.pop(0)

    config1: dict[str, Any] = {
        "responseModalities": ["AUDIO"],
        "maxOutputTokens": 128,
        "systemInstruction": "Be concise.",
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "lookup_camel",
                        "description": "Camel tool",
                    }
                ]
            }
        ],
    }
    if supports_config_http_options:
        config1["httpOptions"] = {
            "baseUrl": "https://custom-camel.example.com:8443"
        }
    if has_thinking_level:
        config1["thinkingConfig"] = {"thinkingLevel": "HIGH"}

    config2: dict[str, Any] = {
        "generationConfig": {
            "responseModalities": ["TEXT"],
            "maxOutputTokens": 64,
        }
    }

    with patch("google.genai.live.ws_connect", _multi_ws_connect):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client_kwargs: dict[str, Any] = {
                "api_key": "test-key",
                "vertexai": False,
            }
            if not supports_config_http_options:
                client_kwargs["http_options"] = {
                    "baseUrl": "https://custom-camel.example.com:8443"
                }
            client = genai.Client(**client_kwargs)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config1,  # type: ignore[arg-type]
            ) as session:
                async for _ in session.receive():
                    pass

            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config2,  # type: ignore[arg-type]
            ) as session:
                async for _ in session.receive():
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    attrs1 = dict(spans[0].attributes)
    assert (
        attrs1[GenAI.GEN_AI_OUTPUT_TYPE]
        == GenAI.GenAiOutputTypeValues.SPEECH.value
    )
    assert attrs1[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 128
    assert (
        attrs1[ServerAttributes.SERVER_ADDRESS] == "custom-camel.example.com"
    )
    assert attrs1[ServerAttributes.SERVER_PORT] == 8443
    assert attrs1[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
        {"type": "text", "content": "Be concise."},
    )
    assert [t["name"] for t in attrs1[GenAI.GEN_AI_TOOL_DEFINITIONS]] == [
        "lookup_camel"
    ]
    if has_thinking_level:
        assert attrs1["gen_ai.request.reasoning.level"] == "HIGH"

    attrs2 = dict(spans[1].attributes)
    assert (
        attrs2[GenAI.GEN_AI_OUTPUT_TYPE]
        == GenAI.GenAiOutputTypeValues.TEXT.value
    )
    assert attrs2[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 64


@pytest.mark.asyncio
async def test_live_independent_of_outer_inference_context(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "EVENT_ONLY"
    )
    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "First frame reply"}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 9,
                    "responseTokenCount": 4,
                },
            },
        ]
    )
    outer_handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            with outer_handler.inference(
                GenAI.GenAiProviderNameValues.GCP_GEMINI.value,
                request_model="outer-model",
            ):
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                ) as session:
                    await session.send_client_content(
                        turns=genai_types.Content(
                            role="user",
                            parts=[genai_types.Part(text="Nested prompt")],
                        ),
                        turn_complete=True,
                    )
                    async for _ in session.receive():
                        pass

    spans = span_exporter.get_finished_spans()
    ops = [s.attributes[GenAI.GEN_AI_OPERATION_NAME] for s in spans]
    assert ops == ["realtime_inference", "chat"]
    rt_span = spans[0]
    assert rt_span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 9
    assert rt_span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert GenAI.GEN_AI_INPUT_MESSAGES not in rt_span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in rt_span.attributes

    detail_events = [
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name
        == "gen_ai.client.inference.operation.details"
    ]
    assert len(detail_events) == 1


@pytest.mark.asyncio
async def test_live_send_transport_error_during_active_generation_fails_inference_immediately(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Partial chunk..."}],
                    },
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Start an active realtime_inference generation.
                await session._receive()
                # Terminal send failure must finalize the active generation
                # immediately with ConnectionError rather than waiting for close.
                with patch.object(
                    fake_ws,
                    "send",
                    side_effect=ConnectionError("send broken mid-turn"),
                ):
                    with pytest.raises(
                        ConnectionError, match="send broken mid-turn"
                    ):
                        await session.send_realtime_input(
                            audio=genai_types.Blob(
                                data=b"\x01\x02", mime_type="audio/pcm"
                            )
                        )
                after_send_error_ns = time.time_ns()
                assert len(span_exporter.get_finished_spans()) == 1
                # Delay before exiting session must not inflate span duration.
                await asyncio.sleep(0.06)
                before_exit_ns = time.time_ns()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "realtime_inference"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("error",)
    assert span.end_time is not None
    assert span.end_time <= after_send_error_ns
    assert span.end_time < before_exit_ns

    ended = next(
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended.severity_number == SeverityNumber.WARN
    assert ended.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
async def test_live_setup_handshake_failure_and_receive_cancellation(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    tracer = tracer_provider.get_tracer(__name__)

    @contextlib.asynccontextmanager
    async def _failing_ws_connect(
        uri: str,  # pylint: disable=unused-argument
        additional_headers: Any = None,  # pylint: disable=unused-argument
        **kwargs: Any,  # pylint: disable=unused-argument
    ) -> AsyncIterator[_FakeWebSocket]:
        raise ConnectionError("dial refused")
        yield _FakeWebSocket([])  # pragma: no cover

    # Part 1: websocket connect & pre-setupComplete handshake failures emit no
    # spans or lifecycle events, propagate the original error, and keep context.
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        client = genai.Client(api_key="test-key", vertexai=False)
        with tracer.start_as_current_span("caller-setup-fail") as caller_span:
            with patch("google.genai.live.ws_connect", _failing_ws_connect):
                with pytest.raises(ConnectionError, match="dial refused"):
                    async with client.aio.live.connect(
                        model="gemini-2.5-flash-native-audio-preview-12-2025",
                    ):
                        pass
            assert get_current_span() is caller_span

            handshake_ws = _FakeWebSocket(
                [ConnectionError("handshake dropped before setupComplete")]
            )
            with patch(
                "google.genai.live.ws_connect",
                _make_fake_ws_connect(handshake_ws),
            ):
                with pytest.raises(
                    ConnectionError,
                    match="handshake dropped before setupComplete",
                ):
                    async with client.aio.live.connect(
                        model="gemini-2.5-flash-native-audio-preview-12-2025",
                    ):
                        pass
            assert get_current_span() is caller_span

    live_spans_after_setup = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name != "caller-setup-fail"
    ]
    assert live_spans_after_setup == []
    assert not log_exporter.get_finished_logs()
    span_exporter.clear()

    # Part 2: cancelling a receive task while both user_speech and
    # realtime_inference are active propagates CancelledError unmodified,
    # finalizes both spans once without exception events, emits ended WARN,
    # and restores caller context.
    recv_blocked = asyncio.Event()
    never_set = asyncio.Event()

    class _BlockingSecondRecvWebSocket(_FakeWebSocket):
        async def recv(self, decode: bool = True) -> bytes | str:
            if not self._frames:
                recv_blocked.set()
                await never_set.wait()
            return await super().recv(decode=decode)

    cancel_ws = _BlockingSecondRecvWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Speaking when cancelled..."}],
                    },
                }
            },
        ]
    )

    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(cancel_ws)
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            with tracer.start_as_current_span("caller-cancel") as caller_span:
                context_after_cancel: Any = None

                async def _run_live_session() -> None:
                    nonlocal context_after_cancel
                    try:
                        async with client.aio.live.connect(
                            model="gemini-2.5-flash-native-audio-preview-12-2025",
                        ) as session:
                            await session.send_realtime_input(
                                activity_start=genai_types.ActivityStart()
                            )
                            async for _ in session.receive():
                                pass
                    finally:
                        context_after_cancel = get_current_span()

                task = asyncio.create_task(_run_live_session())
                await asyncio.wait_for(recv_blocked.wait(), timeout=5.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

                assert context_after_cancel is caller_span
                assert get_current_span() is caller_span

    finished_live_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name != "caller-cancel"
    ]
    assert len(finished_live_spans) == 2
    by_op = {
        s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s
        for s in finished_live_spans
    }
    assert set(by_op.keys()) == {"user_speech", "realtime_inference"}
    expected_cancel_error_type = (
        f"{asyncio.CancelledError.__module__}."
        f"{asyncio.CancelledError.__qualname__}"
    )
    for op_span in by_op.values():
        assert op_span.status.status_code == StatusCode.ERROR
        assert (
            op_span.attributes[ErrorAttributes.ERROR_TYPE]
            == expected_cancel_error_type
        )
        assert op_span.events == ()
    assert by_op["realtime_inference"].attributes[
        GenAI.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("error",)

    logs = [log.log_record for log in log_exporter.get_finished_logs()]
    assert [log.event_name for log in logs] == [
        "gen_ai.client.realtime_session.started",
        "gen_ai.client.realtime_session.ended",
    ]
    assert logs[0].severity_number == SeverityNumber.INFO
    assert logs[1].severity_number == SeverityNumber.WARN
    assert (
        logs[1].attributes[ErrorAttributes.ERROR_TYPE]
        == expected_cancel_error_type
    )


@pytest.mark.asyncio
async def test_live_vertex_output_tokens_include_thoughts(
    span_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai
    from google.auth.credentials import Credentials

    class _FakeCredentials(Credentials):
        def __init__(self) -> None:
            super().__init__()
            self.token = "fake-vertex-token"

        @property
        def valid(self) -> bool:
            return True

        def refresh(self, request: Any) -> None:  # pylint: disable=unused-argument
            pass

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Vertex answer with reasoning"}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 18,
                    "thoughtsTokenCount": 4,
                    "totalTokenCount": 32,
                },
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(
                vertexai=True,
                project="test-proj",
                location="us-central1",
                credentials=_FakeCredentials(),
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    attrs = dict(span.attributes)
    assert (
        attrs[GenAI.GEN_AI_PROVIDER_NAME]
        == GenAI.GenAiProviderNameValues.GCP_VERTEX_AI.value
    )
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 22
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 4

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is None or not any(
        m.name == "gen_ai.client.token.usage"
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    )


@pytest.mark.asyncio
async def test_live_developer_api_output_tokens_include_thoughts(
    span_exporter,
    metric_reader,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [
                            {"text": "Gemini API answer with reasoning"}
                        ],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "responseTokenCount": 18,
                    "thoughtsTokenCount": 4,
                    "totalTokenCount": 32,
                },
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(
                api_key="test-gemini-api-key",
                vertexai=False,
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    attrs = dict(span.attributes)
    assert (
        attrs[GenAI.GEN_AI_PROVIDER_NAME]
        == GenAI.GenAiProviderNameValues.GCP_GEMINI.value
    )
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 22
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 4

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is None or not any(
        m.name == "gen_ai.client.token.usage"
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["NO_CONTENT", "EVENT_ONLY"])
async def test_live_completion_hook_capture_and_independent_of_outer_inference(
    mode: str,
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    import base64

    from google import genai

    from opentelemetry.util.genai.completion_hook import CompletionHook
    from opentelemetry.util.genai.types import (
        BlobPart,
        FunctionToolDefinition,
        Modality,
        TextPart,
        TranscriptionPart,
    )

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, mode
    )

    class _RecordingHook(CompletionHook):
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def on_completion(
            self,
            *,
            inputs,
            outputs,
            system_instruction,
            tool_definitions=None,
            span=None,
            log_record=None,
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

    def hook_tool(query: str) -> str:
        """Search documentation."""
        return query

    def _make_ws() -> _FakeWebSocket:
        return _FakeWebSocket(
            [
                {"setupComplete": {}},
                {
                    "serverContent": {
                        "inputTranscription": {"text": "Hi Gemini"},
                        "modelTurn": {
                            "role": "model",
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": base64.b64encode(
                                            b"\x05\x06\x07\x08"
                                        ).decode("ascii"),
                                    }
                                }
                            ],
                        },
                        "outputTranscription": {"text": "Hello user"},
                        "turnComplete": True,
                    }
                },
            ]
        )

    # Case 1: Unsuppressed Live session with a recording completion hook in
    # NO_CONTENT / EVENT_ONLY forwards exact audio, transcriptions, instructions,
    # and tool definitions to the hook while keeping spans and lifecycle events
    # free of content payloads.
    hook = _RecordingHook()
    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(_make_ws())
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            completion_hook=hook,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.AUDIO],
                system_instruction="Hook system prompt",
                tools=[hook_tool],
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x01\x02\x03\x04",
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                async for _ in session.receive():
                    pass

    assert len(hook.calls) == 1
    call = hook.calls[0]
    assert len(call["inputs"]) == 1
    assert call["inputs"][0].role == "user"
    assert call["inputs"][0].parts == [
        TranscriptionPart(content="Hi Gemini"),
    ]
    assert len(call["outputs"]) == 1
    assert call["outputs"][0].role == "assistant"
    assert call["outputs"][0].parts == [
        BlobPart(
            mime_type="audio/pcm;rate=24000",
            modality=Modality.AUDIO,
            content=b"\x05\x06\x07\x08",
        ),
        TranscriptionPart(content="Hello user"),
    ]
    assert call["system_instruction"] == [
        TextPart(content="Hook system prompt")
    ]
    assert call["tool_definitions"] is not None
    assert len(call["tool_definitions"]) == 1
    assert isinstance(call["tool_definitions"][0], FunctionToolDefinition)
    assert call["tool_definitions"][0].name == "hook_tool"
    assert call["log_record"] is None

    (span,) = span_exporter.get_finished_spans()
    for content_attr in (
        GenAI.GEN_AI_INPUT_MESSAGES,
        GenAI.GEN_AI_OUTPUT_MESSAGES,
        GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
        GenAI.GEN_AI_TOOL_DEFINITIONS,
    ):
        assert content_attr not in span.attributes

    logs = [log.log_record for log in log_exporter.get_finished_logs()]
    assert [log.event_name for log in logs] == [
        "gen_ai.client.realtime_session.started",
        "gen_ai.client.realtime_session.ended",
    ]
    for log_record in logs:
        for content_attr in (
            GenAI.GEN_AI_INPUT_MESSAGES,
            GenAI.GEN_AI_OUTPUT_MESSAGES,
            GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
            GenAI.GEN_AI_TOOL_DEFINITIONS,
        ):
            assert content_attr not in log_record.attributes

    # Case 2: Realtime inference is independent of an enclosing outer
    # TelemetryHandler.inference(), so it still emits its own span and invokes
    # its completion hook without leaking content onto spans or lifecycle logs.
    span_exporter.clear()
    log_exporter.clear()
    nested_hook = _RecordingHook()
    outer_handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(_make_ws())
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            completion_hook=nested_hook,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.AUDIO],
                system_instruction="Nested hook prompt",
                tools=[hook_tool],
            )
            with outer_handler.inference(
                GenAI.GenAiProviderNameValues.GCP_GEMINI.value,
                request_model="outer-no-upload",
            ):
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                    config=config,
                ) as session:
                    await session.send_realtime_input(
                        audio=genai_types.Blob(
                            data=b"\x01\x02\x03\x04",
                            mime_type="audio/pcm;rate=16000",
                        )
                    )
                    await session.send_realtime_input(audio_stream_end=True)
                    async for _ in session.receive():
                        pass

    assert len(nested_hook.calls) == 1
    assert nested_hook.calls[0]["system_instruction"] == [
        TextPart(content="Nested hook prompt")
    ]
    nested_spans = span_exporter.get_finished_spans()
    assert len(nested_spans) == 2
    assert any(
        s.attributes.get(GenAI.GEN_AI_OPERATION_NAME) == "realtime_inference"
        for s in nested_spans
    )
    for nested_span in nested_spans:
        for content_attr in (
            GenAI.GEN_AI_INPUT_MESSAGES,
            GenAI.GEN_AI_OUTPUT_MESSAGES,
            GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
            GenAI.GEN_AI_TOOL_DEFINITIONS,
        ):
            assert content_attr not in nested_span.attributes
    for log in log_exporter.get_finished_logs():
        for content_attr in (
            GenAI.GEN_AI_INPUT_MESSAGES,
            GenAI.GEN_AI_OUTPUT_MESSAGES,
            GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
            GenAI.GEN_AI_TOOL_DEFINITIONS,
        ):
            assert content_attr not in log.log_record.attributes


@pytest.mark.asyncio
async def test_live_user_speech_emitted_only_with_explicit_speech_boundaries(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    # Without explicit client activity_start/activity_end or server VAD
    # signals, only realtime_inference is emitted (no user_speech span).
    ws_no_vad = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Audio reply"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )
    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(ws_no_vad)
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x01\x02\x03\x04",
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                async for _ in session.receive():
                    pass

    no_vad_spans = span_exporter.get_finished_spans()
    assert [
        s.attributes[GenAI.GEN_AI_OPERATION_NAME] for s in no_vad_spans
    ] == ["realtime_inference"]
    assert GenAI.GEN_AI_INPUT_MESSAGES not in no_vad_spans[0].attributes

    # With explicit client activity_start/activity_end or server VAD signals,
    # user_speech spans are emitted without any opt-in environment variable.
    span_exporter.clear()
    ws_with_vad = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
                }
            },
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_EOS"
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Speech reply"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )
    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(ws_with_vad)
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    activity_start=genai_types.ActivityStart()
                )
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x01\x02\x03\x04",
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                await session.send_realtime_input(
                    activity_end=genai_types.ActivityEnd()
                )
                async for _ in session.receive():
                    pass

    vad_ops = [
        s.attributes[GenAI.GEN_AI_OPERATION_NAME]
        for s in span_exporter.get_finished_spans()
    ]
    assert "user_speech" in vad_ops
    assert vad_ops[-1] == "realtime_inference"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send_mode",
    ["modern_audio", "legacy_blob", "legacy_realtime_input"],
)
async def test_live_continuous_audio_streaming_preserves_current_turn_transcription_ownership(
    send_mode: str,
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    has_vad_signal = (
        "voice_activity_detection_signal"
        in genai_types.LiveServerMessage.model_fields
    )

    frames: list[dict[str, Any]] = [
        {"setupComplete": {}},
        # Turn 1 starts with first inputTranscription delta + model output.
        {
            "serverContent": {
                "inputTranscription": {"text": "Hello "},
                "modelTurn": {
                    "role": "model",
                    "parts": [{"text": "Hi there, "}],
                },
            }
        },
        # Late inputTranscription delta for Turn 1 arrives AFTER continued
        # silent microphone chunks are streamed by the client.
        {
            "serverContent": {
                "inputTranscription": {"text": "world!"},
            }
        },
    ]
    if has_vad_signal:
        # Automatic VAD detects genuine new user speech (barge-in boundary).
        frames.append(
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
                }
            }
        )
    frames.extend(
        [
            # Turn 2's transcription arrives after the genuine speech boundary
            # while Turn 1 is still awaiting interrupted/turnComplete.
            {
                "serverContent": {
                    "inputTranscription": {"text": "Next question"},
                }
            },
            {
                "serverContent": {
                    "interrupted": True,
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Sure, answering Turn 2."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    fake_ws = _FakeWebSocket(frames)

    async def _stream_audio(session: Any, data: bytes) -> None:
        blob = genai_types.Blob(data=data, mime_type="audio/pcm;rate=16000")
        if send_mode == "modern_audio":
            await session.send_realtime_input(audio=blob)
        elif send_mode == "legacy_blob":
            await session.send(input=blob)
        else:
            await session.send(
                input=genai_types.LiveClientRealtimeInput(media_chunks=[blob])
            )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Turn 1 initial audio (no audio_stream_end: automatic VAD).
                await _stream_audio(session, b"\x01\x02" * 8)

                # Frame 1: Turn 1 begins ("Hello ").
                await session._receive()

                # Client continues streaming silent microphone audio while
                # Turn 1 is active (no speech boundary).
                await _stream_audio(session, b"\x00\x00" * 8)

                # Frame 2: Late delta ("world!") must still belong to Turn 1.
                await session._receive()

                # Now a genuine speech boundary starts Turn 2: server VAD SOS
                # on latest SDK, or client activity_start on oldest SDK.
                if has_vad_signal:
                    await session._receive()
                else:
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                await _stream_audio(session, b"\x03\x04" * 8)

                # Receive Turn 2 inputTranscription, Turn 1 interrupted, Turn 2.
                await session._receive()
                await session._receive()
                await session._receive()

    spans = [
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(GenAI.GEN_AI_OPERATION_NAME)
        == "realtime_inference"
    ]
    assert len(spans) == 2
    span1, span2 = spans[0], spans[1]

    in1 = span1.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(in1) == 1
    assert in1[0]["parts"] == (
        {
            "type": "transcription",
            "content": "Hello world!",
        },
    )

    in2 = span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(in2) == 1
    assert in2[0]["parts"] == (
        {
            "type": "transcription",
            "content": "Next question",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("completion_field", "expected_finish_reason", "fail_on"),
    [
        ("generationComplete", "stop", "recv"),
        ("generationComplete", "stop", "send"),
        ("interrupted", "interrupted", "recv"),
    ],
)
async def test_live_transport_error_after_generation_complete_or_interrupted_preserves_success(
    completion_field: str,
    expected_finish_reason: str,
    fail_on: str,
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    frames: list[dict[str, Any] | BaseException] = [
        {"setupComplete": {}},
        {
            "serverContent": {
                "modelTurn": {
                    "role": "model",
                    "parts": [{"text": "Completed response"}],
                },
                completion_field: True,
            }
        },
    ]
    if fail_on == "recv":
        frames.append(ConnectionError("transport dropped after completion"))

    fake_ws = _FakeWebSocket(frames)

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Receive completed frame (end timestamp frozen via mark_end).
                await session._receive()
                after_complete_ns = time.time_ns()
                await asyncio.sleep(0.05)
                before_error_ns = time.time_ns()

                if fail_on == "recv":
                    with pytest.raises(
                        ConnectionError,
                        match="transport dropped after completion",
                    ):
                        await session._receive()
                else:
                    with patch.object(
                        fake_ws,
                        "send",
                        side_effect=ConnectionError(
                            "transport dropped on later send"
                        ),
                    ):
                        with pytest.raises(
                            ConnectionError,
                            match="transport dropped on later send",
                        ):
                            await session.send_client_content(
                                turns=genai_types.Content(
                                    role="user",
                                    parts=[genai_types.Part(text="Next turn")],
                                ),
                                turn_complete=True,
                            )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        expected_finish_reason,
    )
    assert span.end_time <= after_complete_ns
    assert span.end_time < before_error_ns

    ended_log = next(
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.client.realtime_session.ended"
    )
    assert ended_log.severity_number == SeverityNumber.WARN
    assert (
        ended_log.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    )


@pytest.mark.asyncio
async def test_live_explicit_session_close_finalizes_once_including_close_errors(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    # Part A: Explicit session.close() finalizes active speech/inference spans
    # and emits realtime_session.ended immediately, before post-close cleanup
    # inside the connect context; repeated close() and context exit are no-ops.
    ws_ok = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Partial chunk"}],
                    },
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws_ok)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    activity_start=genai_types.ActivityStart()
                )
                await session._receive()
                await session.close()
                after_close_a_ns = time.time_ns()
                # Finalization must happen immediately on close(), before
                # post-close cleanup and before exiting the connect context.
                assert len(span_exporter.get_finished_spans()) == 2
                assert (
                    sum(
                        1
                        for log in log_exporter.get_finished_logs()
                        if log.log_record.event_name
                        == "gen_ai.client.realtime_session.ended"
                    )
                    == 1
                )
                await session.close()
                # Slow cleanup after explicit close must not extend durations.
                await asyncio.sleep(0.06)

    spans_a = span_exporter.get_finished_spans()
    assert len(spans_a) == 2
    by_op_a = {s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans_a}
    speech_a = by_op_a["user_speech"]
    inf_a = by_op_a["realtime_inference"]
    assert speech_a.status.status_code == StatusCode.UNSET
    assert speech_a.end_time is not None
    assert speech_a.end_time <= after_close_a_ns
    assert inf_a.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in inf_a.attributes
    assert inf_a.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    assert inf_a.end_time is not None
    assert inf_a.end_time <= after_close_a_ns

    logs_a = [log.log_record for log in log_exporter.get_finished_logs()]
    started_a = [
        r
        for r in logs_a
        if r.event_name == "gen_ai.client.realtime_session.started"
    ]
    ended_a = [
        r
        for r in logs_a
        if r.event_name == "gen_ai.client.realtime_session.ended"
    ]
    assert len(started_a) == 1
    assert len(ended_a) == 1
    assert ended_a[0].severity_number == SeverityNumber.INFO
    assert ErrorAttributes.ERROR_TYPE not in ended_a[0].attributes
    ended_ts_a = ended_a[0].timestamp or ended_a[0].observed_timestamp
    if ended_ts_a is not None:
        assert ended_ts_a <= after_close_a_ns

    # Part B: Explicit session.close() failure finalizes active operations with
    # the close error immediately and emits realtime_session.ended once with
    # WARN + error.type even when caught before slow post-close cleanup.
    span_exporter.clear()
    log_exporter.clear()

    class _FailingCloseWebSocket(_FakeWebSocket):
        async def close(self) -> None:
            raise ConnectionError("close handshake failed")

    ws_fail = _FailingCloseWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Incomplete before close error"}],
                    },
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws_fail)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    activity_start=genai_types.ActivityStart()
                )
                await session._receive()
                with pytest.raises(
                    ConnectionError, match="close handshake failed"
                ):
                    await session.close()
                after_close_b_ns = time.time_ns()
                assert len(span_exporter.get_finished_spans()) == 2
                assert (
                    sum(
                        1
                        for log in log_exporter.get_finished_logs()
                        if log.log_record.event_name
                        == "gen_ai.client.realtime_session.ended"
                    )
                    == 1
                )
                await asyncio.sleep(0.06)

    spans_b = span_exporter.get_finished_spans()
    assert len(spans_b) == 2
    by_op_b = {s.attributes[GenAI.GEN_AI_OPERATION_NAME]: s for s in spans_b}
    for s in (by_op_b["user_speech"], by_op_b["realtime_inference"]):
        assert s.status.status_code == StatusCode.ERROR
        assert s.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
        assert s.end_time is not None
        assert s.end_time <= after_close_b_ns

    logs_b = [log.log_record for log in log_exporter.get_finished_logs()]
    started_b = [
        r
        for r in logs_b
        if r.event_name == "gen_ai.client.realtime_session.started"
    ]
    ended_b = [
        r
        for r in logs_b
        if r.event_name == "gen_ai.client.realtime_session.ended"
    ]
    assert len(started_b) == 1
    assert len(ended_b) == 1
    assert ended_b[0].severity_number == SeverityNumber.WARN
    assert (
        ended_b[0].attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    )
    ended_ts_b = ended_b[0].timestamp or ended_b[0].observed_timestamp
    if ended_ts_b is not None:
        assert ended_ts_b <= after_close_b_ns

    # Part C: Explicit session.close() failure after generationComplete still
    # preserves generation success while recording the close error on the
    # session-ended event.
    span_exporter.clear()
    log_exporter.clear()
    ws_complete_then_fail_close = _FailingCloseWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Done before close error"}],
                    },
                    "generationComplete": True,
                }
            },
        ]
    )

    with patch(
        "google.genai.live.ws_connect",
        _make_fake_ws_connect(ws_complete_then_fail_close),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session._receive()
                with pytest.raises(
                    ConnectionError, match="close handshake failed"
                ):
                    await session.close()

    (span_c,) = span_exporter.get_finished_spans()
    assert span_c.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span_c.attributes
    assert span_c.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)

    ended_c = [
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.client.realtime_session.ended"
    ]
    assert len(ended_c) == 1
    assert ended_c[0].severity_number == SeverityNumber.WARN
    assert (
        ended_c[0].attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    )


@pytest.mark.asyncio
async def test_live_close_during_outstanding_receive_ignores_late_buffered_frames(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    has_vad_signal = (
        "voice_activity_detection_signal"
        in genai_types.LiveServerMessage.model_fields
    )

    started_spans: list[str] = []

    class _StartRecorder(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            started_spans.append(span.name)

    tracer_provider.add_span_processor(_StartRecorder())

    late_frames: list[dict[str, Any]] = [
        {
            "serverContent": {
                "modelTurn": {
                    "role": "model",
                    "parts": [{"text": "Late buffered model output"}],
                },
            }
        }
    ]
    if has_vad_signal:
        late_frames.append(
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
                }
            }
        )

    for late_frame in late_frames:
        span_exporter.clear()
        log_exporter.clear()
        started_spans.clear()

        recv_entered = asyncio.Event()
        release_recv = asyncio.Event()
        recv_calls = 0

        class _BufferedAfterCloseWebSocket(_FakeWebSocket):
            async def recv(self, decode: bool = True) -> bytes | str:
                nonlocal recv_calls
                recv_calls += 1
                if recv_calls == 2:
                    recv_entered.set()
                    await asyncio.wait_for(release_recv.wait(), timeout=5.0)
                return await super().recv(decode=decode)

        fake_ws = _BufferedAfterCloseWebSocket(
            [{"setupComplete": {}}, late_frame]
        )

        with patch(
            "google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)
        ):
            with instrument(
                GoogleGenAiSdkInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_AND_EVENT",
            ):
                client = genai.Client(api_key="test-key", vertexai=False)
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                ) as session:
                    recv_iter = session.receive()
                    recv_task = asyncio.create_task(recv_iter.__anext__())
                    await asyncio.wait_for(recv_entered.wait(), timeout=5.0)

                    # Another task closes the session while receive() is
                    # suspended waiting on the websocket.
                    await session.close()

                    # Release the buffered frame after finalization; it must
                    # still return to the caller without starting any span.
                    release_recv.set()
                    late_msg = await asyncio.wait_for(recv_task, timeout=5.0)
                    assert late_msg is not None
                    await recv_iter.aclose()

        assert started_spans == []
        assert span_exporter.get_finished_spans() == ()
        logs = [log.log_record for log in log_exporter.get_finished_logs()]
        assert [log.event_name for log in logs] == [
            "gen_ai.client.realtime_session.started",
            "gen_ai.client.realtime_session.ended",
        ]
        assert logs[1].severity_number == SeverityNumber.INFO
        assert ErrorAttributes.ERROR_TYPE not in logs[1].attributes


@pytest.mark.asyncio
async def test_live_interrupted_before_first_output_retires_queued_input_without_phantom_span(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            # Case A: Turn 1 interrupted before any model output.
            {
                "serverContent": {
                    "interrupted": True,
                    "turnComplete": True,
                }
            },
            # Turn 2 succeeds normally.
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Answer to Turn 2"}],
                    },
                    "turnComplete": True,
                }
            },
            # Case B: stray trailing completion frame while Turn 3 is queued.
            {
                "serverContent": {
                    "generationComplete": True,
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Answer to Turn 3"}],
                    },
                    "turnComplete": True,
                }
            },
            # Case C: audio + inputTranscription interrupted before output,
            # followed by a successful audio turn.
            {
                "serverContent": {
                    "inputTranscription": {"text": "Aborted audio speech"},
                }
            },
            {
                "serverContent": {
                    "interrupted": True,
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "Kept audio speech"},
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Answer to audio 2"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # Case A: Queue Turn 1 and Turn 2 before reading Turn 1's
                # no-output interruption frame.
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text="Interrupted prompt")],
                    ),
                    turn_complete=True,
                )
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text="Successful prompt")],
                    ),
                    turn_complete=True,
                )
                async for _ in session.receive():
                    pass
                async for _ in session.receive():
                    pass

                # Case B: Queue Turn 3 before consuming a stray trailing
                # generationComplete+turnComplete frame.
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(
                                text="Turn 3 after stray completion"
                            )
                        ],
                    ),
                    turn_complete=True,
                )
                async for _ in session.receive():
                    pass
                async for _ in session.receive():
                    pass

                # Case C: Audio + inputTranscription interrupted before output,
                # then followed by a successful audio turn.
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"AAAA", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                async for _ in session.receive():
                    pass

                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"BBBB", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                async for _ in session.receive():
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    span1, span2, span3 = spans

    assert GenAI.GEN_AI_INPUT_MESSAGES not in span1.attributes
    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Answer to Turn 2"},),
        },
    )

    assert GenAI.GEN_AI_INPUT_MESSAGES not in span2.attributes
    assert span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Answer to Turn 3"},),
        },
    )

    assert span3.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "transcription", "content": "Kept audio speech"},
            ),
        },
    )
    assert span3.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span3.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Answer to audio 2"},),
        },
    )


@pytest.mark.asyncio
async def test_live_two_queued_audio_turns_preserve_distinct_transcripts_in_order(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    has_vad_signal = (
        "voice_activity_detection_signal"
        in genai_types.LiveServerMessage.model_fields
    )

    # Part A: Two audio turns queued before reading buffered transcripts/replies.
    ws_a = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "First audio question"},
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "First answer"}],
                    },
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "Second audio question"},
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Second answer"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws_a)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"1111", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"2222", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)

                async for _ in session.receive():
                    pass
                async for _ in session.receive():
                    pass

    spans_a = span_exporter.get_finished_spans()
    assert len(spans_a) == 2
    assert spans_a[0].attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "transcription", "content": "First audio question"},
            ),
        },
    )
    assert spans_a[1].attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "transcription", "content": "Second audio question"},
            ),
        },
    )

    if not has_vad_signal:
        return

    # Part B: Both transcripts (separated by server VAD SOS/EOS) arrive before
    # either modelTurn reply.
    span_exporter.clear()
    ws_b = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "VAD turn 1"},
                }
            },
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_EOS"
                }
            },
            # Trailing ASR delta arriving after EOS still belongs to turn 1.
            {
                "serverContent": {
                    "inputTranscription": {"text": " tail"},
                }
            },
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_SOS"
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "VAD turn 2"},
                }
            },
            {
                "voiceActivityDetectionSignal": {
                    "vadSignalType": "VAD_SIGNAL_TYPE_EOS"
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "VAD reply 1"}],
                    },
                    "turnComplete": True,
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "VAD reply 2"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws_b)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"3333", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"4444", mime_type="audio/pcm;rate=16000"
                    )
                )
                await session.send_realtime_input(audio_stream_end=True)

                async for _ in session.receive():
                    pass
                async for _ in session.receive():
                    pass

    all_spans_b = span_exporter.get_finished_spans()
    spans_b = [
        span
        for span in all_spans_b
        if span.attributes.get(GenAI.GEN_AI_OPERATION_NAME)
        == "realtime_inference"
    ]
    user_speech_spans_b = [
        span
        for span in all_spans_b
        if span.attributes.get(GenAI.GEN_AI_OPERATION_NAME) == "user_speech"
    ]
    assert len(spans_b) == 2
    assert len(user_speech_spans_b) == 2
    assert spans_b[0].attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "transcription", "content": "VAD turn 1 tail"},
            ),
        },
    )
    assert spans_b[1].attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": ({"type": "transcription", "content": "VAD turn 2"},),
        },
    )


@pytest.mark.asyncio
async def test_live_mcp_tool_definitions_preserved_in_connect_and_context_update(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    import sys
    import types as py_types

    from google import genai
    from pydantic import BaseModel

    from opentelemetry.instrumentation.google_genai import (
        generate_content as gc_module,
    )

    try:
        from mcp.types import Tool as RealMcpTool

        mcp_tool_cls: Any = RealMcpTool
    except ImportError:
        if not hasattr(genai_types, "_validate_tool_list"):
            pytest.skip(
                "google-genai SDK requires mcp installed before import for MCP tools"
            )

        class _StubMcpTool(BaseModel):
            name: str
            description: str | None = None
            inputSchema: dict[str, Any] = {}

        class _StubMcpClientSession:
            pass

        mcp_mod = py_types.ModuleType("mcp")
        mcp_types_mod = py_types.ModuleType("mcp.types")
        setattr(mcp_types_mod, "Tool", _StubMcpTool)
        setattr(mcp_mod, "Tool", _StubMcpTool)
        setattr(mcp_mod, "ClientSession", _StubMcpClientSession)
        setattr(mcp_mod, "types", mcp_types_mod)
        monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
        monkeypatch.setitem(sys.modules, "mcp.types", mcp_types_mod)
        monkeypatch.setattr(gc_module, "_is_mcp_imported", True)
        monkeypatch.setattr(gc_module, "McpTool", _StubMcpTool)
        monkeypatch.setattr(
            gc_module, "McpClientSession", _StubMcpClientSession
        )
        mcp_tool_cls = _StubMcpTool

    mcp_tool_initial = mcp_tool_cls(
        name="mcp_weather",
        description="Get weather via MCP",
        inputSchema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    )
    mcp_tool_updated = mcp_tool_cls(
        name="mcp_calendar",
        description="Search calendar via MCP",
        inputSchema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
        },
    )

    has_context_update = hasattr(
        genai_types, "LiveClientContextUpdate"
    ) and hasattr(genai_live.AsyncSession, "send_context_update")

    frames: list[dict[str, Any]] = [
        {"setupComplete": {}},
        {
            "serverContent": {
                "modelTurn": {
                    "role": "model",
                    "parts": [{"text": "Initial MCP reply"}],
                },
                "turnComplete": True,
            }
        },
    ]
    if has_context_update:
        frames.append(
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Updated MCP reply"}],
                    },
                    "turnComplete": True,
                }
            }
        )

    fake_ws = _FakeWebSocket(frames)
    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.TEXT],
                tools=[mcp_tool_initial],
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                await session.send_client_content(
                    turns=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part(text="Turn 1")],
                    ),
                    turn_complete=True,
                )
                async for _ in session.receive():
                    pass

                if has_context_update:
                    await session.send_context_update(tools=[mcp_tool_updated])
                    await session.send_client_content(
                        turns=genai_types.Content(
                            role="user",
                            parts=[genai_types.Part(text="Turn 2")],
                        ),
                        turn_complete=True,
                    )
                    async for _ in session.receive():
                        pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == (2 if has_context_update else 1)

    tools_turn1 = spans[0].attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
    assert [t["name"] for t in tools_turn1] == ["mcp_weather"]
    assert tools_turn1[0]["description"] == "Get weather via MCP"

    if has_context_update:
        tools_turn2 = spans[1].attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
        assert [t["name"] for t in tools_turn2] == ["mcp_calendar"]
        assert tools_turn2[0]["description"] == "Search calendar via MCP"


@pytest.mark.asyncio
async def test_live_2x_transcription_after_tool_call_keeps_two_spans_and_usage(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [
                            {
                                "inlineData": {
                                    "data": "AQEBAQ==",
                                    "mimeType": "audio/pcm;rate=24000",
                                }
                            }
                        ],
                    }
                }
            },
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "c1",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "outputTranscription": {"text": "Let me check."}
                }
            },
            {
                "serverContent": {
                    "generationComplete": True,
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "responseTokenCount": 5,
                },
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "18C"}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "responseTokenCount": 3,
                },
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                async for _ in session.receive():
                    pass
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="c1",
                            name="get_weather",
                            response={"t": 18},
                        )
                    ]
                )
                async for _ in session.receive():
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans

    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert span1.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span1.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    out1 = span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(out1) == 1
    assert [p["type"] for p in out1[0]["parts"]] == [
        "blob",
        "transcription",
        "tool_call",
    ]
    assert out1[0]["parts"][1]["content"] == "Let me check."
    assert out1[0]["parts"][2]["name"] == "get_weather"

    assert span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span2.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 20
    assert span2.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 3
    out2 = span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert out2[0]["parts"] == ({"type": "text", "content": "18C"},)


@pytest.mark.asyncio
async def test_live_gemini_4_non_blocking_and_thinking_tool_exchanges(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    has_interaction_status = hasattr(genai_types, "InteractionStatus")

    # Session 1: gemini-4-live non-blocking tool call (filler + turnComplete,
    # then result starts a second turn -> 2 spans).
    ws_non_blocking = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "nb-1",
                            "name": "get_weather",
                            "args": {"city": "Berlin"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Checking Berlin weather..."}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "responseTokenCount": 6,
                },
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Berlin is 15C."}],
                    },
                    "turnComplete": True,
                },
                "usageMetadata": {
                    "promptTokenCount": 24,
                    "responseTokenCount": 7,
                },
            },
        ]
    )

    # Session 2: gemini-4-live with thinking: turnComplete carries
    # interactionStatus=IN_PROGRESS until IDLE -> 1 span, intermediate tool
    # call excluded from gen_ai.output.messages.
    ws_thinking = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "th-1",
                            "name": "get_weather",
                            "args": {"city": "Rome"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Let me look that up."}],
                    },
                    "generationComplete": True,
                    "turnComplete": True,
                    "interactionStatus": "IN_PROGRESS",
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": " Rome is 25C."}],
                    },
                    "turnComplete": True,
                    "interactionStatus": "IDLE",
                },
                "usageMetadata": {
                    "promptTokenCount": 30,
                    "responseTokenCount": 14,
                },
            },
        ]
    )

    sockets = (
        [ws_non_blocking, ws_thinking]
        if has_interaction_status
        else [ws_non_blocking]
    )

    @contextlib.asynccontextmanager
    async def _multi_ws_connect(
        uri: str,  # pylint: disable=unused-argument
        additional_headers: Any = None,  # pylint: disable=unused-argument
        **kwargs: Any,  # pylint: disable=unused-argument
    ) -> AsyncIterator[_FakeWebSocket]:
        yield sockets.pop(0)

    with patch("google.genai.live.ws_connect", _multi_ws_connect):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-4-live",
            ) as session:
                async for _ in session.receive():
                    pass
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="nb-1",
                            name="get_weather",
                            response={"temp_c": 15},
                        )
                    ]
                )
                async for _ in session.receive():
                    pass

            if has_interaction_status:
                async with client.aio.live.connect(
                    model="gemini-4-live",
                ) as session:
                    async for msg in session.receive():
                        if msg.tool_call:
                            await session.send_tool_response(
                                function_responses=[
                                    genai_types.FunctionResponse(
                                        id="th-1",
                                        name="get_weather",
                                        response={"temp_c": 25},
                                    )
                                ]
                            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == (3 if has_interaction_status else 2)

    nb_span1, nb_span2 = spans[0], spans[1]
    assert nb_span1.attributes[GenAI.GEN_AI_REQUEST_MODEL] == "gemini-4-live"
    assert nb_span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert nb_span1.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert nb_span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "Checking Berlin weather..."},
        {
            "type": "tool_call",
            "id": "nb-1",
            "name": "get_weather",
            "arguments": {"city": "Berlin"},
        },
    )

    assert nb_span2.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert nb_span2.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 24
    assert nb_span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "nb-1",
                    "response": {"temp_c": 15},
                },
            ),
        },
    )
    assert nb_span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "Berlin is 15C."},
    )

    if has_interaction_status:
        th_span = spans[2]
        assert th_span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
            "stop",
        )
        assert th_span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 30
        assert th_span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 14
        th_parts = th_span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"]
        assert all(p["type"] != "tool_call" for p in th_parts)
        assert th_parts == (
            {"type": "text", "content": "Let me look that up. Rome is 25C."},
        )


@pytest.mark.asyncio
async def test_live_non_blocking_tool_result_while_model_talks(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    def text(t: str, done: bool = False) -> dict[str, Any]:
        content: dict[str, Any] = {
            "modelTurn": {"role": "model", "parts": [{"text": t}]}
        }
        if done:
            content["turnComplete"] = True
        return {"serverContent": content}

    ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "nb-1",
                            "name": "get_weather",
                            "args": {"city": "Berlin"},
                        }
                    ]
                }
            },
            text("Let me check..."),
            text("...the weather for you.", done=True),
            text("Berlin is 15C.", done=True),
        ]
    )
    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-4-live"
            ) as session:
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc and sc.model_turn and not sc.turn_complete:
                        await session.send_tool_response(
                            function_responses=[
                                genai_types.FunctionResponse(
                                    id="nb-1",
                                    name="get_weather",
                                    response={"temp_c": 15},
                                )
                            ]
                        )
                async for _ in session.receive():
                    pass

    span1, span2 = span_exporter.get_finished_spans()
    assert span1.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span1.attributes
    assert {
        "type": "tool_call",
        "id": "nb-1",
        "name": "get_weather",
        "arguments": {"city": "Berlin"},
    } in span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"]
    assert span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "nb-1",
                    "response": {"temp_c": 15},
                },
            ),
        },
    )


@pytest.mark.asyncio
async def test_live_close_mid_turn_clears_deferred_tool_response(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    created_trackers: list[live_module._LiveSessionTracker] = []
    orig_tracker_init = live_module._LiveSessionTracker.__init__

    def _spy_tracker_init(self, *args, **kwargs):
        orig_tracker_init(self, *args, **kwargs)
        created_trackers.append(self)

    ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "nb-close-1",
                            "name": "get_weather",
                            "args": {"city": "Berlin"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Let me check..."}],
                    }
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Still talking."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )
    with (
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)),
        patch.object(
            live_module._LiveSessionTracker, "__init__", _spy_tracker_init
        ),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-4-live"
            ) as session:
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc and sc.model_turn and not sc.turn_complete:
                        await session.send_tool_response(
                            function_responses=[
                                genai_types.FunctionResponse(
                                    id="nb-close-1",
                                    name="get_weather",
                                    response={"temp_c": 15},
                                )
                            ]
                        )
                        break

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    assert len(created_trackers) == 1
    assert len(created_trackers[0]._pending_tool_responses) == 0


@pytest.mark.asyncio
async def test_live_tool_call_no_content_records_finish_reason(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "nc-1",
                            "name": "get_weather",
                            "args": {"city": "London"},
                        }
                    ]
                }
            },
            {
                "serverContent": {"turnComplete": True},
                "usageMetadata": {
                    "promptTokenCount": 14,
                    "responseTokenCount": 4,
                },
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 14
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name,expected_model",
    [
        (
            "gemini-3.5-live-translate-preview",
            "gemini-3.5-live-translate-preview",
        ),
        ("models/gemini-4-live-translate", "gemini-4-live-translate"),
        ("gemini-3.5-transcribe-live", "gemini-3.5-transcribe-live"),
    ],
)
async def test_live_non_conversational_models_skip_realtime_inference(
    model_name: str,
    expected_model: str,
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Bonjour"},
                    "modelTurn": {
                        "role": "model",
                        "parts": [
                            {
                                "inlineData": {
                                    "data": "AQEBAQ==",
                                    "mimeType": "audio/pcm;rate=24000",
                                }
                            },
                            {"text": "Hello"},
                        ],
                    },
                    "outputTranscription": {"text": "Hello"},
                }
            },
            {
                "serverContent": {"turnComplete": True},
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "responseTokenCount": 20,
                },
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_AND_EVENT",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(model=model_name) as session:
                await session.send_realtime_input(
                    audio=genai_types.Blob(
                        data=b"\x00\x01" * 32,
                        mime_type="audio/pcm;rate=16000",
                    )
                )
                async for _ in session.receive():
                    pass

    assert span_exporter.get_finished_spans() == ()

    events = [
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name
    ]
    assert [e.event_name for e in events] == [
        "gen_ai.client.realtime_session.started",
        "gen_ai.client.realtime_session.ended",
    ]
    for ev in events:
        assert ev.attributes[GenAI.GEN_AI_REQUEST_MODEL] == expected_model
        assert ev.attributes["gen_ai.realtime_session.id"]
        assert "error.type" not in ev.attributes


@pytest.mark.asyncio
async def test_live_non_conversational_model_session_error_records_ended_event(
    span_exporter,
    log_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            ConnectionError("socket dropped"),
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            with pytest.raises(ConnectionError, match="socket dropped"):
                async with client.aio.live.connect(
                    model="gemini-3.5-transcribe-live",
                ) as session:
                    async for _ in session.receive():
                        pass

    assert span_exporter.get_finished_spans() == ()
    events = [
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name
    ]
    assert [e.event_name for e in events] == [
        "gen_ai.client.realtime_session.started",
        "gen_ai.client.realtime_session.ended",
    ]
    assert events[1].attributes["error.type"] == "ConnectionError"


@pytest.mark.asyncio
async def test_live_event_only_without_hook_omits_span_content_attributes(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    from google import genai

    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "EVENT_ONLY"
    )
    # Even if an unresolvable hook entry point is configured, spans in
    # EVENT_ONLY must omit content and Live must align with TelemetryHandler.
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK, "nonexistent-hook-entry"
    )

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Prompt in EVENT_ONLY"}
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Reply"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.TEXT],
                system_instruction="Be concise.",
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert GenAI.GEN_AI_TOOL_DEFINITIONS not in span.attributes


@pytest.mark.asyncio
async def test_live_concurrent_send_realtime_input_preserves_speech_boundary_order(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    start_entered = asyncio.Event()
    release_start = asyncio.Event()

    class _OutOfOrderWebSocket(_FakeWebSocket):
        async def send(self, payload: str | bytes) -> None:
            raw = (
                payload.decode("utf-8")
                if isinstance(payload, bytes)
                else str(payload)
            )
            frame = json.loads(raw)
            realtime_input = (
                frame.get("realtime_input") or frame.get("realtimeInput") or {}
            )
            if (
                "activity_start" in realtime_input
                or "activityStart" in realtime_input
            ):
                start_entered.set()
                await release_start.wait()
            await super().send(payload)

    ws = _OutOfOrderWebSocket([{"setupComplete": {}}])

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                start_task = asyncio.create_task(
                    session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                )
                await start_entered.wait()
                # activity_end finishes its await while activity_start is still blocked.
                await session.send_realtime_input(
                    activity_end=genai_types.ActivityEnd()
                )
                release_start.set()
                await start_task
                # Both spans must have opened and closed in call order before session exit.
                assert len(span_exporter.get_finished_spans()) == 1
                await asyncio.sleep(0.03)

    (speech_span,) = span_exporter.get_finished_spans()
    assert speech_span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"
    assert (speech_span.end_time - speech_span.start_time) / 1e9 < 0.02

    # Failed activity_start (e.g. validation error) must be discarded cleanly
    # so subsequent boundary updates still run in order.
    span_exporter.clear()
    ws_retry = _FakeWebSocket([{"setupComplete": {}}])
    with patch(
        "google.genai.live.ws_connect", _make_fake_ws_connect(ws_retry)
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                with pytest.raises(ValueError):
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart(),
                        activity_end=genai_types.ActivityEnd(),
                    )
                await session.send_realtime_input(
                    activity_start=genai_types.ActivityStart()
                )
                await session.send_realtime_input(
                    activity_end=genai_types.ActivityEnd()
                )

    (speech_span_2,) = span_exporter.get_finished_spans()
    assert (
        speech_span_2.attributes[GenAI.GEN_AI_OPERATION_NAME] == "user_speech"
    )


@pytest.mark.asyncio
async def test_live_mcp_client_session_tools_resolved_through_public_client(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    monkeypatch,
):
    import sys
    import types as py_types
    from unittest.mock import AsyncMock

    from google import genai
    from pydantic import BaseModel

    if not hasattr(genai_types, "_validate_tool_list"):
        pytest.skip(
            "google-genai SDK requires mcp installed before import for MCP tools"
        )

    class _StubMcpTool(BaseModel):
        name: str
        description: str | None = None
        inputSchema: dict[str, Any] = {}

    class _StubListToolsResult(BaseModel):
        tools: list[_StubMcpTool]

    class _StubMcpClientSession:
        def __init__(self, tools: list[_StubMcpTool]) -> None:
            self.list_tools = AsyncMock(
                return_value=_StubListToolsResult(tools=tools)
            )

    mcp_mod = py_types.ModuleType("mcp")
    mcp_types_mod = py_types.ModuleType("mcp.types")
    setattr(mcp_types_mod, "Tool", _StubMcpTool)
    setattr(mcp_mod, "Tool", _StubMcpTool)
    setattr(mcp_mod, "ClientSession", _StubMcpClientSession)
    setattr(mcp_mod, "types", mcp_types_mod)
    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.types", mcp_types_mod)

    mcp_tool = _StubMcpTool(
        name="mcp_search",
        description="Search docs via MCP session",
        inputSchema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
        },
    )
    mcp_session = _StubMcpClientSession([mcp_tool])

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Done"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            config = genai_types.LiveConnectConfig(
                response_modalities=[genai_types.Modality.TEXT],
                tools=[mcp_session],
            )
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                async for _ in session.receive():
                    pass

    mcp_session.list_tools.assert_awaited_once()
    (span,) = span_exporter.get_finished_spans()
    tool_defs = span.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS]
    assert [t["name"] for t in tool_defs] == ["mcp_search"]
    assert tool_defs[0]["description"] == "Search docs via MCP session"


@pytest.mark.asyncio
async def test_live_ensure_active_generation_fails_invocation_on_context_error(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Hello"}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with (
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)),
        patch.object(
            live_module,
            "_ActiveGeneration",
            side_effect=RuntimeError("boom"),
        ),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            with pytest.raises(RuntimeError, match="boom"):
                async with client.aio.live.connect(
                    model="gemini-2.5-flash-native-audio-preview-12-2025",
                ) as session:
                    async for _ in session.receive():
                        pass

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_live_async_tool_response_during_ongoing_span_and_trailing_close(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    created_trackers: list[live_module._LiveSessionTracker] = []
    orig_tracker_init = live_module._LiveSessionTracker.__init__

    def _spy_tracker_init(self, *args, **kwargs):
        orig_tracker_init(self, *args, **kwargs)
        created_trackers.append(self)

    fake_ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            # Turn 1: non-blocking tool call followed by filler reply and turnComplete
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "nb-async-1",
                            "name": "lookup_doc",
                            "args": {"doc": "spec"},
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Looking that up."}],
                    },
                    "turnComplete": True,
                }
            },
            # Turn 2 starts while the async tool completes mid-generation
            {
                "serverContent": {
                    "inputTranscription": {"text": "Also say hi."},
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Hi! "}],
                    },
                }
            },
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Doc says ready."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with (
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(fake_ws)),
        patch.object(
            live_module._LiveSessionTracker, "__init__", _spy_tracker_init
        ),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-4-live",
            ) as session:
                # Consume Turn 1 cleanly
                async for _ in session.receive():
                    pass
                # Turn 2 begins and stays open after its first chunk
                msg = await session._receive()
                assert msg.server_content is not None
                # Background async tool response completes while Turn 2 is ongoing
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="nb-async-1",
                            name="lookup_doc",
                            response={"status": "ready"},
                        )
                    ]
                )
                # Finish Turn 2
                async for _ in session.receive():
                    pass
                # A trailing tool response with no subsequent span is cleaned up
                # at session close without starting a phantom span.
                await session.send_tool_response(
                    function_responses=[
                        genai_types.FunctionResponse(
                            id="trailing-1",
                            name="lookup_doc",
                            response={"unused": True},
                        )
                    ]
                )

    assert len(created_trackers) == 1
    assert len(created_trackers[0]._pending_tool_responses) == 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1, span2 = spans
    assert span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "Looking that up."},
        {
            "type": "tool_call",
            "id": "nb-async-1",
            "name": "lookup_doc",
            "arguments": {"doc": "spec"},
        },
    )
    assert span2.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "nb-async-1",
                    "response": {"status": "ready"},
                },
            ),
        },
        {
            "role": "user",
            "parts": ({"type": "transcription", "content": "Also say hi."},),
        },
    )
    assert span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Hi! Doc says ready."},),
        },
    )


@pytest.mark.asyncio
async def test_live_deferred_send_callback_uses_originating_context(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    class _BlockingFirstTextWebSocket(_FakeWebSocket):
        async def send(self, payload: str | bytes) -> None:
            raw = (
                payload.decode("utf-8")
                if isinstance(payload, bytes)
                else str(payload)
            )
            frame = json.loads(raw)
            realtime_input = (
                frame.get("realtime_input") or frame.get("realtimeInput") or {}
            )
            if realtime_input.get("text") == "blocker":
                first_entered.set()
                await release_first.wait()
            await super().send(payload)

    ws = _BlockingFirstTextWebSocket([{"setupComplete": {}}])
    tracer = tracer_provider.get_tracer(__name__)

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:

                async def _send_a():
                    with tracer.start_as_current_span("parent-a") as parent_a:
                        await session.send_realtime_input(text="blocker")
                        # Draining B's and C's callbacks must restore A's context.
                        assert (
                            get_current_span().get_span_context().span_id
                            == parent_a.get_span_context().span_id
                        )
                        return parent_a.get_span_context()

                async def _send_b():
                    with tracer.start_as_current_span("parent-b") as parent_b:
                        await session.send_realtime_input(
                            activity_start=genai_types.ActivityStart()
                        )
                        await session.send_realtime_input(
                            activity_end=genai_types.ActivityEnd()
                        )
                        return parent_b.get_span_context()

                async def _send_c_root():
                    await session.send_realtime_input(
                        activity_start=genai_types.ActivityStart()
                    )
                    await session.send_realtime_input(
                        activity_end=genai_types.ActivityEnd()
                    )

                task_a = asyncio.create_task(_send_a())
                await first_entered.wait()

                parent_b_ctx = await asyncio.create_task(_send_b())
                await asyncio.create_task(_send_c_root())

                # Both speech spans remain deferred until send A finishes.
                assert not [
                    s
                    for s in span_exporter.get_finished_spans()
                    if s.attributes.get(GenAI.GEN_AI_OPERATION_NAME)
                    == "user_speech"
                ]

                release_first.set()
                parent_a_ctx = await task_a

    speech_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes.get(GenAI.GEN_AI_OPERATION_NAME) == "user_speech"
    ]
    assert len(speech_spans) == 2
    speech_b, speech_c = speech_spans

    assert speech_b.parent is not None
    assert speech_b.parent.span_id == parent_b_ctx.span_id
    assert speech_b.parent.span_id != parent_a_ctx.span_id
    assert speech_b.context.trace_id == parent_b_ctx.trace_id
    assert speech_c.parent is None


def _reachable_from_pending_sends(
    pending_sends: Any,
    tracker: live_module._LiveSessionTracker,
) -> set[int]:
    """Return object ids transitively referenced by queued pending-send entries."""
    import types as py_types

    seen: set[int] = set()
    stack: list[object] = list(pending_sends)
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if (
            obj_id in seen
            or obj is tracker
            or isinstance(obj, (type, py_types.ModuleType))
        ):
            continue
        seen.add(obj_id)
        if isinstance(obj, py_types.FunctionType):
            # Walk closures/defaults without traversing module __globals__.
            stack.extend(
                [obj.__closure__, obj.__defaults__, obj.__kwdefaults__]
            )
        else:
            stack.extend(gc.get_referents(obj))
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_mode", ["NO_CONTENT", "SPAN_ONLY"])
async def test_live_deferred_sends_do_not_retain_raw_payloads(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    capture_mode: str,
):
    from google import genai

    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    created_trackers: list[live_module._LiveSessionTracker] = []
    orig_tracker_init = live_module._LiveSessionTracker.__init__

    def _spy_tracker_init(self, *args, **kwargs):
        orig_tracker_init(self, *args, **kwargs)
        created_trackers.append(self)

    class _BlockingFirstTextWebSocket(_FakeWebSocket):
        async def send(self, payload: str | bytes) -> None:
            raw = (
                payload.decode("utf-8")
                if isinstance(payload, bytes)
                else str(payload)
            )
            frame = json.loads(raw)
            realtime_input = (
                frame.get("realtime_input") or frame.get("realtimeInput") or {}
            )
            if realtime_input.get("text") == "blocker":
                first_entered.set()
                await release_first.wait()

    has_context_update = hasattr(
        genai_types, "LiveClientContextUpdate"
    ) and hasattr(genai_live.AsyncSession, "send_context_update")

    ws = _BlockingFirstTextWebSocket([{"setupComplete": {}}])

    with (
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)),
        patch.object(
            live_module._LiveSessionTracker, "__init__", _spy_tracker_init
        ),
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=capture_mode,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                tracker = created_trackers[0]
                blocker = asyncio.create_task(
                    session.send_realtime_input(text="blocker")
                )
                await first_entered.wait()

                audio_bytes = b"\x11" * 2048
                audio_blob = genai_types.Blob(
                    data=audio_bytes, mime_type="audio/pcm;rate=16000"
                )
                video_bytes = b"\x22" * 2048
                video_blob = genai_types.Blob(
                    data=video_bytes, mime_type="image/jpeg"
                )
                await session.send_realtime_input(audio=audio_blob)
                await session.send_realtime_input(video=video_blob)
                # No-op media sends are pruned immediately instead of accumulating.
                assert len(tracker._pending_sends) == 1

                legacy_bytes = b"\x33" * 2048
                legacy_blob = genai_types.Blob(
                    data=legacy_bytes, mime_type="image/png"
                )
                await session.send(input=legacy_blob)

                secret_text = "secret-realtime-" + ("q" * 512)
                activity_start = genai_types.ActivityStart()
                activity_end = genai_types.ActivityEnd()
                await session.send_realtime_input(text=secret_text)
                await session.send_realtime_input(
                    activity_start=activity_start
                )
                await session.send_realtime_input(activity_end=activity_end)

                client_bytes = b"\x44" * 2048
                client_blob = genai_types.Blob(
                    data=client_bytes, mime_type="audio/pcm"
                )
                client_content = genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(inline_data=client_blob)],
                )
                await session.send_client_content(turns=client_content)

                tool_nested: list[str] = ["secret-item"]
                tool_resp_dict: dict[str, Any] = {
                    "secret": "val",
                    "nested": tool_nested,
                }
                fn_resp = genai_types.FunctionResponse(
                    id="call-retain-1",
                    name="fn",
                    response=tool_resp_dict,
                )
                fn_resp_list = [fn_resp]
                await session.send_tool_response(
                    function_responses=fn_resp_list
                )

                legacy_nested: list[str] = ["legacy-item"]
                legacy_fn_dict: dict[str, Any] = {
                    "legacy_secret": "val",
                    "nested": legacy_nested,
                }
                legacy_fn = genai_types.FunctionResponse(
                    id="call-retain-2",
                    name="fn",
                    response=legacy_fn_dict,
                )
                await session.send(input=legacy_fn)

                forbidden: list[object] = [
                    audio_bytes,
                    audio_blob,
                    video_bytes,
                    video_blob,
                    legacy_bytes,
                    legacy_blob,
                    secret_text,
                    activity_start,
                    activity_end,
                    client_bytes,
                    client_blob,
                    client_content,
                    tool_nested,
                    tool_resp_dict,
                    fn_resp,
                    fn_resp.response,
                    fn_resp_list,
                    legacy_nested,
                    legacy_fn_dict,
                    legacy_fn,
                    legacy_fn.response,
                ]

                if has_context_update:
                    sys_content = genai_types.Content(
                        parts=[genai_types.Part(text="Secret instruction")]
                    )
                    ctx_schema: dict[str, Any] = {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    }
                    ctx_tool = genai_types.Tool(
                        function_declarations=[
                            genai_types.FunctionDeclaration(
                                name="ctx_fn",
                                description="desc",
                                parameters_json_schema=ctx_schema,
                            )
                        ]
                    )
                    ctx_tools_list = [ctx_tool]
                    await session.send_context_update(
                        system_instruction=sys_content,
                        tools=ctx_tools_list,
                    )
                    forbidden.extend(
                        [sys_content, ctx_schema, ctx_tool, ctx_tools_list]
                    )

                reachable = _reachable_from_pending_sends(
                    tracker._pending_sends, tracker
                )
                for obj in forbidden:
                    assert id(obj) not in reachable

                if capture_mode == "NO_CONTENT":
                    # Only blocker + text + activity_start + activity_end + client_content.
                    assert len(tracker._pending_sends) == 5

                release_first.set()
                await blocker

    assert len(span_exporter.get_finished_spans()) == 1
    assert (
        span_exporter.get_finished_spans()[0].attributes[
            GenAI.GEN_AI_OPERATION_NAME
        ]
        == "user_speech"
    )


@pytest.mark.asyncio
async def test_live_deferred_sends_isolate_post_send_mutations(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    class _BlockingFirstTextWebSocket(_FakeWebSocket):
        async def send(self, payload: str | bytes) -> None:
            raw = (
                payload.decode("utf-8")
                if isinstance(payload, bytes)
                else str(payload)
            )
            frame = json.loads(raw)
            realtime_input = (
                frame.get("realtime_input") or frame.get("realtimeInput") or {}
            )
            if realtime_input.get("text") == "blocker":
                first_entered.set()
                await release_first.wait()
            await super().send(payload)

    has_context_update = hasattr(
        genai_types, "LiveClientContextUpdate"
    ) and hasattr(genai_live.AsyncSession, "send_context_update")

    ws = _BlockingFirstTextWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Done."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                blocker = asyncio.create_task(
                    session.send_realtime_input(text="blocker")
                )
                await first_entered.wait()

                nested_items = ["alpha", "beta"]
                resp_payload: dict[str, Any] = {
                    "status": "original",
                    "nested": {"items": nested_items},
                }
                fn_resp = genai_types.FunctionResponse(
                    id="call-1",
                    name="lookup",
                    response=resp_payload,
                )
                dict_vals = [1, 2]
                dict_resp: dict[str, Any] = {
                    "id": "call-dict",
                    "name": "dict_fn",
                    "response": {"vals": dict_vals},
                }
                fr_list: list[Any] = [fn_resp, dict_resp]
                await session.send_tool_response(function_responses=fr_list)

                fr_list.clear()
                fn_resp.id = "mutated-id"
                fn_resp.name = "mutated-name"
                if fn_resp.response is not None:
                    fn_resp.response["status"] = "mutated"
                resp_payload["status"] = "mutated"
                resp_payload["extra"] = "injected"
                nested_items.append("mutated")
                dict_resp["id"] = "mutated-dict-id"
                dict_resp["response"]["extra"] = True
                dict_vals.append(99)

                legacy_tags = ["v1"]
                legacy_resp_payload: dict[str, Any] = {
                    "source": "legacy",
                    "tags": legacy_tags,
                }
                legacy_fr = genai_types.FunctionResponse(
                    id="call-2",
                    name="legacy_fn",
                    response=legacy_resp_payload,
                )
                await session.send(input=legacy_fr)

                legacy_fr.id = "mutated-legacy-id"
                if legacy_fr.response is not None:
                    legacy_fr.response["source"] = "mutated"
                legacy_resp_payload["source"] = "mutated"
                legacy_tags.append("mutated")

                if has_context_update:
                    sys_part = genai_types.Part(text="Original instruction")
                    sys_content = genai_types.Content(parts=[sys_part])
                    schema_props: dict[str, Any] = {"city": {"type": "string"}}
                    schema: dict[str, Any] = {
                        "type": "object",
                        "properties": schema_props,
                    }
                    fn_decl = genai_types.FunctionDeclaration(
                        name="get_weather",
                        description="Original description",
                        parameters_json_schema=schema,
                    )
                    tool = genai_types.Tool(function_declarations=[fn_decl])
                    tools_list = [tool]
                    await session.send_context_update(
                        system_instruction=sys_content,
                        tools=tools_list,
                    )

                    sys_part.text = "Mutated instruction"
                    sys_content.parts = []
                    schema_props["city"]["type"] = "integer"
                    schema_props["extra"] = {"type": "boolean"}
                    fn_decl.name = "mutated_weather"
                    fn_decl.description = "Mutated description"
                    tools_list.clear()

                release_first.set()
                await blocker

                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call-1",
                    "response": {
                        "status": "original",
                        "nested": {"items": ("alpha", "beta")},
                    },
                },
                {
                    "type": "tool_call_response",
                    "id": "call-dict",
                    "response": {"vals": (1, 2)},
                },
                {
                    "type": "tool_call_response",
                    "id": "call-2",
                    "response": {
                        "source": "legacy",
                        "tags": ("v1",),
                    },
                },
            ),
        },
    )
    if has_context_update:
        assert span.attributes[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
            {"type": "text", "content": "Original instruction"},
        )
        assert span.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS] == (
            {
                "type": "function",
                "name": "get_weather",
                "description": "Original description",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_mode", ["SPAN_ONLY", "NO_CONTENT"])
async def test_live_connect_isolates_post_connect_config_mutations(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    capture_mode: str,
):
    from google import genai

    ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Hello."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    sys_part = genai_types.Part(text="Original instruction")
    sys_content = genai_types.Content(parts=[sys_part])
    has_json_schema_field = (
        "parameters_json_schema"
        in genai_types.FunctionDeclaration.model_fields
    )
    schema_props: dict[str, Any] = {"city": {"type": "string"}}
    schema: dict[str, Any] = {
        "type": "object",
        "properties": schema_props,
    }
    if has_json_schema_field:
        fn_decl = genai_types.FunctionDeclaration(
            name="get_weather",
            description="Original description",
            parameters_json_schema=schema,
        )
    else:
        fn_decl = genai_types.FunctionDeclaration(
            name="get_weather",
            description="Original description",
        )
    tool = genai_types.Tool(function_declarations=[fn_decl])
    tools_list = [tool]
    config = genai_types.LiveConnectConfig(
        response_modalities=[genai_types.Modality.TEXT],
        system_instruction=sys_content,
        tools=tools_list,
    )

    with (
        patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)),
        patch.object(
            live_module,
            "_extract_system_instruction",
            wraps=live_module._extract_system_instruction,
        ) as spy_extract_sys,
        patch.object(
            live_module,
            "_extract_tool_definitions",
            wraps=live_module._extract_tool_definitions,
        ) as spy_extract_tools,
    ):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=capture_mode,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
                config=config,
            ) as session:
                # Mutate nested objects after connect yields but before first reply.
                sys_part.text = "Mutated instruction"
                sys_content.parts = []
                schema_props["city"]["type"] = "integer"
                schema_props["extra"] = {"type": "boolean"}
                fn_decl.name = "mutated_weather"
                fn_decl.description = "Mutated description"
                tool.function_declarations = []
                tools_list.clear()

                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    if capture_mode == "NO_CONTENT":
        spy_extract_sys.assert_not_called()
        spy_extract_tools.assert_not_called()
        assert GenAI.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
        assert GenAI.GEN_AI_TOOL_DEFINITIONS not in span.attributes
    else:
        assert span.attributes[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
            {"type": "text", "content": "Original instruction"},
        )
        expected_tool: dict[str, Any] = {
            "type": "function",
            "name": "get_weather",
            "description": "Original description",
        }
        if has_json_schema_field:
            expected_tool["parameters"] = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            }
        assert span.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS] == (
            expected_tool,
        )


@pytest.mark.asyncio
async def test_live_send_isolates_in_flight_mutations_and_discards_on_failure(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    send_entered = asyncio.Event()
    release_send = asyncio.Event()
    fail_next_send = False

    class _GatedSendWebSocket(_FakeWebSocket):
        async def send(self, payload: str | bytes) -> None:
            nonlocal fail_next_send
            raw = (
                payload.decode("utf-8")
                if isinstance(payload, bytes)
                else str(payload)
            )
            frame = json.loads(raw)
            if "setup" not in frame:
                send_entered.set()
                await release_send.wait()
                if fail_next_send:
                    fail_next_send = False
                    raise RuntimeError("send failed")
            await super().send(payload)

    async def _run_with_in_flight_mutation(coro, mutate_fn):
        send_entered.clear()
        release_send.clear()
        task = asyncio.create_task(coro)
        await send_entered.wait()
        mutate_fn()
        release_send.set()
        await task

    has_context_update = hasattr(
        genai_types, "LiveClientContextUpdate"
    ) and hasattr(genai_live.AsyncSession, "send_context_update")

    ws = _GatedSendWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Done."}],
                    },
                    "turnComplete": True,
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                # 1. send_tool_response mutated while blocked in ws.send.
                nested_items = ["alpha", "beta"]
                resp_payload: dict[str, Any] = {
                    "status": "original",
                    "nested": {"items": nested_items},
                }
                fn_resp = genai_types.FunctionResponse(
                    id="call-1",
                    name="lookup",
                    response=resp_payload,
                )
                dict_vals = [1, 2]
                dict_resp: dict[str, Any] = {
                    "id": "call-dict",
                    "name": "dict_fn",
                    "response": {"vals": dict_vals},
                }
                fr_list: list[Any] = [fn_resp, dict_resp]

                def _mutate_tool_resp() -> None:
                    fr_list.clear()
                    fn_resp.id = "mutated-id"
                    fn_resp.name = "mutated-name"
                    if fn_resp.response is not None:
                        fn_resp.response["status"] = "mutated"
                    resp_payload["status"] = "mutated"
                    nested_items.append("mutated")
                    dict_resp["id"] = "mutated-dict-id"
                    dict_vals.append(99)

                await _run_with_in_flight_mutation(
                    session.send_tool_response(function_responses=fr_list),
                    _mutate_tool_resp,
                )

                # 2. Legacy session.send mutated while blocked in ws.send.
                legacy_tags = ["v1"]
                legacy_payload: dict[str, Any] = {
                    "source": "legacy",
                    "tags": legacy_tags,
                }
                legacy_fr = genai_types.FunctionResponse(
                    id="call-2",
                    name="legacy_fn",
                    response=legacy_payload,
                )

                def _mutate_legacy() -> None:
                    legacy_fr.id = "mutated-legacy-id"
                    if legacy_fr.response is not None:
                        legacy_fr.response["source"] = "mutated"
                    legacy_payload["source"] = "mutated"
                    legacy_tags.append("mutated")

                await _run_with_in_flight_mutation(
                    session.send(input=legacy_fr),
                    _mutate_legacy,
                )

                # 3. send_context_update mutated while blocked in ws.send.
                if has_context_update:
                    sys_part = genai_types.Part(text="Original instruction")
                    sys_content = genai_types.Content(parts=[sys_part])
                    schema_props: dict[str, Any] = {"city": {"type": "string"}}
                    schema: dict[str, Any] = {
                        "type": "object",
                        "properties": schema_props,
                    }
                    fn_decl = genai_types.FunctionDeclaration(
                        name="get_weather",
                        description="Original description",
                        parameters_json_schema=schema,
                    )
                    tool = genai_types.Tool(function_declarations=[fn_decl])
                    tools_list = [tool]

                    def _mutate_ctx() -> None:
                        sys_part.text = "Mutated instruction"
                        sys_content.parts = []
                        schema_props["city"]["type"] = "integer"
                        fn_decl.name = "mutated_weather"
                        fn_decl.description = "Mutated description"
                        tools_list.clear()

                    await _run_with_in_flight_mutation(
                        session.send_context_update(
                            system_instruction=sys_content,
                            tools=tools_list,
                        ),
                        _mutate_ctx,
                    )

                # 4. Rejected (validation error) and failed (transport error)
                # sends must not apply their pre-built snapshots, and a
                # top-level iterator input must not be consumed before the SDK.
                with pytest.raises(ValueError):
                    await session.send_tool_response(
                        function_responses=genai_types.FunctionResponse(
                            name="missing_id",
                            response={"rejected": True},
                        )
                    )

                consumed = False

                def _gen_responses():
                    nonlocal consumed
                    consumed = True
                    yield genai_types.FunctionResponse(
                        id="gen-1", name="gen_fn", response={}
                    )

                gen_input: Any = _gen_responses()
                with pytest.raises(ValueError):
                    await session.send_tool_response(
                        function_responses=gen_input
                    )
                assert not consumed

                fail_next_send = True
                with pytest.raises(RuntimeError, match="send failed"):
                    await _run_with_in_flight_mutation(
                        session.send_tool_response(
                            function_responses=genai_types.FunctionResponse(
                                id="call-failed",
                                name="fail_fn",
                                response={"failed": True},
                            )
                        ),
                        lambda: None,
                    )

                if has_context_update:
                    fail_next_send = True
                    with pytest.raises(RuntimeError, match="send failed"):
                        await _run_with_in_flight_mutation(
                            session.send_context_update(
                                system_instruction="Rejected instruction"
                            ),
                            lambda: None,
                        )

                async for _ in session.receive():
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call-1",
                    "response": {
                        "status": "original",
                        "nested": {"items": ("alpha", "beta")},
                    },
                },
                {
                    "type": "tool_call_response",
                    "id": "call-dict",
                    "response": {"vals": (1, 2)},
                },
                {
                    "type": "tool_call_response",
                    "id": "call-2",
                    "response": {
                        "source": "legacy",
                        "tags": ("v1",),
                    },
                },
            ),
        },
    )
    if has_context_update:
        assert span.attributes[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS] == (
            {"type": "text", "content": "Original instruction"},
        )
        assert span.attributes[GenAI.GEN_AI_TOOL_DEFINITIONS] == (
            {
                "type": "function",
                "name": "get_weather",
                "description": "Original description",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        )


@pytest.mark.asyncio
async def test_live_received_tool_call_isolates_nested_arg_mutations(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
):
    from google import genai

    from opentelemetry.util.genai.completion_hook import CompletionHook
    from opentelemetry.util.genai.types import ToolCallRequestPart

    class _RecordingHook(CompletionHook):
        def __init__(self) -> None:
            self.outputs: list[list[Any]] = []

        def on_completion(
            self,
            *,
            inputs,
            outputs,
            system_instruction,
            tool_definitions=None,
            span=None,
            log_record=None,
        ) -> None:
            self.outputs.append(list(outputs))

    ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call-nested-1",
                            "name": "search_places",
                            "args": {
                                "query": "coffee",
                                "filters": {
                                    "open_now": True,
                                    "tags": ["quiet", "wifi"],
                                },
                                "bounds": [1, 2],
                            },
                        }
                    ]
                }
            },
            {
                "serverContent": {
                    "generationComplete": True,
                    "turnComplete": True,
                }
            },
        ]
    )

    hook = _RecordingHook()
    mutated = False
    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        with instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
            completion_hook=hook,
        ):
            client = genai.Client(api_key="test-key", vertexai=False)
            async with client.aio.live.connect(
                model="gemini-2.5-flash-native-audio-preview-12-2025",
            ) as session:
                async for msg in session.receive():
                    if msg.tool_call and msg.tool_call.function_calls:
                        assert not span_exporter.get_finished_spans()
                        assert not hook.outputs
                        (fc,) = msg.tool_call.function_calls
                        assert fc.args is not None
                        fc.args["query"] = "mutated"
                        fc.args["extra"] = "added"
                        fc.args["filters"]["open_now"] = False
                        fc.args["filters"]["extra"] = "added"
                        fc.args["filters"]["tags"].append("mutated")
                        fc.args["bounds"][0] = 999
                        fc.args["bounds"].append(3)
                        mutated = True

    assert mutated
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": (
                {
                    "type": "tool_call",
                    "id": "call-nested-1",
                    "name": "search_places",
                    "arguments": {
                        "query": "coffee",
                        "filters": {
                            "open_now": True,
                            "tags": ("quiet", "wifi"),
                        },
                        "bounds": (1, 2),
                    },
                },
            ),
        },
    )
    assert len(hook.outputs) == 1
    (output_msg,) = hook.outputs[0]
    assert output_msg.role == "assistant"
    assert output_msg.parts == [
        ToolCallRequestPart(
            id="call-nested-1",
            name="search_places",
            arguments={
                "query": "coffee",
                "filters": {
                    "open_now": True,
                    "tags": ["quiet", "wifi"],
                },
                "bounds": [1, 2],
            },
        )
    ]


@pytest.mark.asyncio
async def test_fake_live_websocket_raises_on_exhaustion():
    from google import genai

    ws = _FakeWebSocket(
        [
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "role": "model",
                        "parts": [{"text": "Unfinished turn"}],
                    },
                }
            },
        ]
    )

    with patch("google.genai.live.ws_connect", _make_fake_ws_connect(ws)):
        client = genai.Client(api_key="test-key", vertexai=False)
        async with client.aio.live.connect(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
        ) as session:
            received = []
            with pytest.raises(AssertionError, match="exhausted"):
                async for msg in session.receive():
                    received.append(msg)

    assert len(received) == 1
