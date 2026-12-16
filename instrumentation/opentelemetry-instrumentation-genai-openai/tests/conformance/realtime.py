# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: OpenAI Realtime API session."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

from openai import OpenAI
from openai.resources.realtime.realtime import RealtimeConnectionManager
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument

_REALTIME_EVENTS: tuple[dict[str, Any], ...] = (
    {
        "type": "session.created",
        "event_id": "evt_session_created",
        "session": {
            "type": "realtime",
            "id": "sess_conformance",
            "model": "gpt-realtime-2025-08-28",
            "instructions": "You are a concise voice assistant.",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                        },
                        "required": ["city"],
                    },
                }
            ],
        },
    },
    {
        "type": "input_audio_buffer.speech_started",
        "event_id": "evt_speech_started",
        "audio_start_ms": 100,
        "item_id": "item_1",
    },
    {
        "type": "input_audio_buffer.speech_stopped",
        "event_id": "evt_speech_stopped",
        "audio_end_ms": 1200,
        "item_id": "item_1",
    },
    {
        "type": "conversation.item.added",
        "event_id": "evt_item_user_1",
        "item": {
            "id": "item_1",
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "audio": "AAAA",
                    "transcript": None,
                }
            ],
        },
    },
    {
        "type": "response.created",
        "event_id": "evt_response_created_1",
        "response": {
            "id": "resp_conformance_1",
            "object": "realtime.response",
            "status": "in_progress",
            "conversation_id": "conv_conformance",
            "output": [],
        },
    },
    {
        "type": "conversation.item.input_audio_transcription.completed",
        "event_id": "evt_transcript_1",
        "item_id": "item_1",
        "content_index": 0,
        "transcript": "What is the weather in Seattle?",
        "usage": {
            "type": "tokens",
            "total_tokens": 8,
            "input_tokens": 3,
            "output_tokens": 5,
        },
    },
    {
        "type": "response.done",
        "event_id": "evt_response_done_1",
        "response": {
            "id": "resp_conformance_1",
            "object": "realtime.response",
            "status": "completed",
            "conversation_id": "conv_conformance",
            "output_modalities": ["audio"],
            "max_output_tokens": 1024,
            "output": [
                {
                    "id": "item_assistant_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_audio",
                            "audio": "BBBB",
                            "transcript": "Let me check Seattle weather.",
                        }
                    ],
                },
                {
                    "id": "item_fn_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Seattle"}',
                },
            ],
            "usage": {
                "total_tokens": 90,
                "input_tokens": 50,
                "output_tokens": 40,
                "input_token_details": {
                    "text_tokens": 10,
                    "audio_tokens": 40,
                    "cached_tokens": 15,
                    "cached_tokens_details": {
                        "text_tokens": 5,
                        "audio_tokens": 10,
                    },
                },
                "output_token_details": {
                    "text_tokens": 10,
                    "audio_tokens": 30,
                },
            },
        },
    },
    {
        "type": "conversation.item.added",
        "event_id": "evt_tool_output_1",
        "item": {
            "id": "item_tool_1",
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"temp_f": 55, "conditions": "rain"}',
        },
    },
    {
        "type": "response.created",
        "event_id": "evt_response_created_2",
        "response": {
            "id": "resp_conformance_2",
            "object": "realtime.response",
            "status": "in_progress",
            "conversation_id": "conv_conformance",
            "output": [],
        },
    },
    {
        "type": "response.done",
        "event_id": "evt_response_done_2",
        "response": {
            "id": "resp_conformance_2",
            "object": "realtime.response",
            "status": "completed",
            "conversation_id": "conv_conformance",
            "output_modalities": ["text"],
            "max_output_tokens": 1024,
            "output": [
                {
                    "id": "item_assistant_2",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "It is 55 degrees and raining in Seattle.",
                        }
                    ],
                }
            ],
            "usage": {
                "total_tokens": 60,
                "input_tokens": 40,
                "output_tokens": 20,
                "input_token_details": {
                    "text_tokens": 40,
                    "audio_tokens": 0,
                },
                "output_token_details": {
                    "text_tokens": 20,
                    "audio_tokens": 0,
                },
            },
        },
    },
)


class _ConformanceWebSocket:
    def __init__(self) -> None:
        self._frames = [
            json.dumps(event).encode("utf-8") for event in _REALTIME_EVENTS
        ]
        self._index = 0

    def recv(self, decode: bool = False) -> bytes | str:
        if self._index >= len(self._frames):
            raise ConnectionClosedOK(Close(1000, ""), None)
        frame = self._frames[self._index]
        self._index += 1
        return frame.decode("utf-8") if decode else frame

    def send(self, data: str | bytes) -> None:
        del data

    def close(self, code: int = 1000, reason: str = "") -> None:
        del code, reason


class RealtimeScenario(Scenario):
    """Realtime WebSocket session emits ``user_speech``, ``realtime_inference``,
    and realtime session lifecycle events with no metrics.
    """

    expected_spans = {"user_speech": 1, "realtime_inference": 2}
    expected_metrics = ()
    # Realtime spans, events, and session id were added in
    # open-telemetry/semantic-conventions-genai#394 after the pinned registry.
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_operation_name_unknown",
            message_substring="realtime_inference",
        ),
        ExpectedViolation(
            advice_id="genai_operation_name_unknown",
            message_substring="user_speech",
        ),
        ExpectedViolation(
            advice_id="missing_event",
            message_substring="gen_ai.client.realtime_session.started",
        ),
        ExpectedViolation(
            advice_id="missing_event",
            message_substring="gen_ai.client.realtime_session.ended",
        ),
        ExpectedViolation(
            advice_id="missing_attribute",
            message_substring="gen_ai.realtime_session.id",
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
        del vcr
        ws = _ConformanceWebSocket()
        with instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            with patch.object(
                RealtimeConnectionManager,
                "_connect_ws",
                lambda self, extra_query, extra_headers: ws,
            ):
                with OpenAI().realtime.connect(model="gpt-realtime") as conn:
                    for _ in conn:
                        pass

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        event_names = [
            entry["log"].get("event_name")
            for entry in report["samples"]
            if "log" in entry
        ]
        assert "gen_ai.client.realtime_session.started" in event_names
        assert "gen_ai.client.realtime_session.ended" in event_names

        inf_spans = [
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name")
            == "realtime_inference"
        ]
        assert len(inf_spans) == 2

        input_part_types: set[str] = set()
        output_part_types: set[str] = set()
        for span in inf_spans:
            assert _attr(span, "gen_ai.system_instructions")
            assert _attr(span, "gen_ai.tool.definitions")
            for message in _attr(span, "gen_ai.input.messages") or []:
                for part in message["parts"]:
                    input_part_types.add(part["type"])
            for message in _attr(span, "gen_ai.output.messages") or []:
                for part in message["parts"]:
                    output_part_types.add(part["type"])

        assert {"transcription", "tool_call_response"} <= input_part_types, (
            f"expected transcription and tool_call_response in inputs, saw {input_part_types}"
        )
        assert {"transcription", "tool_call", "text"} <= output_part_types, (
            f"expected transcription, tool_call, and text in outputs, saw {output_part_types}"
        )
        assert "blob" not in input_part_types
        assert "blob" not in output_part_types


def _attr(span: dict[str, Any], name: str) -> Any:
    for attribute in span["attributes"]:
        if attribute["name"] == name:
            return attribute["value"]
    return None
