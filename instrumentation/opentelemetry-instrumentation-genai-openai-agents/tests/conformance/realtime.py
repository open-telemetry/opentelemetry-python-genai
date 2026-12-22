# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: OpenAI Agents Realtime session with speech, turns, and tool call."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

from agents import function_tool
from agents.realtime import (
    OpenAIRealtimeWebSocketModel,
    RealtimeAgent,
    RealtimeRunner,
)

from opentelemetry.instrumentation.genai.openai_agents import (
    OpenAIAgentsInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument

_SYSTEM_INSTRUCTIONS = "Answer weather questions using get_weather."
_TOOL_DESCRIPTION = "Return a canned weather forecast for the requested city."
_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
_USER_TRANSCRIPT = "What is the weather in Barcelona?"
_TOOL_RESULT_TEXT = "The forecast for Barcelona is sunny with a high of 24C."
_ASSISTANT_TEXT = "Sunny and 24C in Barcelona."
_ASSISTANT_TRANSCRIPT = "It is sunny in Barcelona with a high of 24C."


@function_tool
def get_weather(city: str) -> str:
    """Return a canned weather forecast for the requested city."""
    return f"The forecast for {city} is sunny with a high of 24C."


def _attr(span: dict[str, Any], name: str) -> Any:
    for attribute in span["attributes"]:
        if attribute["name"] == name:
            return attribute["value"]
    return None


class _ConformanceFakeWebSocket:
    """Deterministic in-memory WebSocket driving OpenAIRealtimeWebSocketModel."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._turn_two_sent = False
        self._closed = False
        for msg in (
            {
                "type": "session.created",
                "event_id": "evt_1",
                "session": {
                    "id": "sess_conformance_1",
                    "type": "realtime",
                    "model": "gpt-realtime",
                    "instructions": _SYSTEM_INSTRUCTIONS,
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_weather",
                            "description": _TOOL_DESCRIPTION,
                            "parameters": _TOOL_PARAMETERS,
                        }
                    ],
                },
            },
            {
                "type": "input_audio_buffer.speech_started",
                "event_id": "evt_2",
                "audio_start_ms": 0,
                "item_id": "item_user_1",
            },
            {
                "type": "input_audio_buffer.speech_stopped",
                "event_id": "evt_3",
                "audio_end_ms": 500,
                "item_id": "item_user_1",
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": "evt_3b",
                "item_id": "item_user_1",
                "content_index": 0,
                "transcript": _USER_TRANSCRIPT,
                "usage": {
                    "type": "tokens",
                    "total_tokens": 10,
                    "input_tokens": 4,
                    "output_tokens": 6,
                },
            },
            {
                "type": "response.created",
                "event_id": "evt_4",
                "response": {
                    "id": "resp_conf_1",
                    "conversation_id": "conv_conf_1",
                    "max_output_tokens": 256,
                    "output_modalities": ["audio"],
                    "status": "in_progress",
                },
            },
            {
                "type": "response.output_item.done",
                "event_id": "evt_5",
                "response_id": "resp_conf_1",
                "output_index": 0,
                "item": {
                    "id": "item_fc_1",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": "call_conf_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Barcelona"}',
                },
            },
            {
                "type": "response.done",
                "event_id": "evt_6",
                "response": {
                    "id": "resp_conf_1",
                    "conversation_id": "conv_conf_1",
                    "status": "completed",
                    "output": [
                        {
                            "id": "item_fc_1",
                            "type": "function_call",
                            "status": "completed",
                            "call_id": "call_conf_1",
                            "name": "get_weather",
                            "arguments": '{"city": "Barcelona"}',
                        }
                    ],
                    "usage": {
                        "input_tokens": 50,
                        "output_tokens": 20,
                        "total_tokens": 70,
                        "input_token_details": {
                            "text_tokens": 10,
                            "audio_tokens": 40,
                        },
                        "output_token_details": {
                            "text_tokens": 20,
                        },
                    },
                },
            },
        ):
            self._queue.put_nowait(json.dumps(msg))

    async def send(self, payload: str) -> None:
        data = json.loads(payload)
        if data.get("type") == "response.create" and not self._turn_two_sent:
            self._turn_two_sent = True
            for msg in (
                {
                    "type": "conversation.item.created",
                    "event_id": "evt_6b",
                    "item": {
                        "id": "item_fco_1",
                        "type": "function_call_output",
                        "call_id": "call_conf_1",
                        "output": _TOOL_RESULT_TEXT,
                    },
                },
                {
                    "type": "response.created",
                    "event_id": "evt_7",
                    "response": {
                        "id": "resp_conf_2",
                        "conversation_id": "conv_conf_1",
                        "max_output_tokens": 256,
                        "output_modalities": ["audio"],
                        "status": "in_progress",
                    },
                },
                {
                    "type": "response.done",
                    "event_id": "evt_8",
                    "response": {
                        "id": "resp_conf_2",
                        "conversation_id": "conv_conf_1",
                        "status": "completed",
                        "output": [
                            {
                                "id": "item_asst_2",
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": _ASSISTANT_TEXT,
                                    },
                                    {
                                        "type": "output_audio",
                                        "transcript": _ASSISTANT_TRANSCRIPT,
                                    },
                                ],
                            }
                        ],
                        "usage": {
                            "input_tokens": 80,
                            "output_tokens": 35,
                            "total_tokens": 115,
                            "input_token_details": {
                                "text_tokens": 40,
                                "audio_tokens": 40,
                                "cached_tokens": 20,
                            },
                            "output_token_details": {
                                "text_tokens": 10,
                                "audio_tokens": 25,
                            },
                        },
                    },
                },
            ):
                self._queue.put_nowait(json.dumps(msg))

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


async def _drive_realtime_session() -> None:
    fake_ws = _ConformanceFakeWebSocket()
    ws_model = OpenAIRealtimeWebSocketModel()

    async def _fake_connect(**_kwargs: Any) -> Any:
        return fake_ws

    with patch.object(
        ws_model, "_create_websocket_connection", side_effect=_fake_connect
    ):
        agent = RealtimeAgent(
            name="weather_voice_agent",
            instructions="Answer weather questions using get_weather.",
            tools=[get_weather],
        )
        runner = RealtimeRunner(agent, model=ws_model)
        turns_ended = 0
        async with await runner.run(
            model_config={"api_key": "test-key"}
        ) as session:
            async for event in session:
                if event.type == "agent_end":
                    turns_ended += 1
                    if turns_ended >= 2:
                        break


class RealtimeScenario(Scenario):
    expected_spans = {
        "user_speech": 1,
        "realtime_inference": 2,
        "execute_tool": 1,
    }
    expected_metrics = ("gen_ai.execute_tool.duration",)
    # Realtime semconv additions (semantic-conventions-genai#394) are not yet
    # in the pinned registry SHA in versions.env.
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
        with instrument(
            OpenAIAgentsInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            asyncio.run(_drive_realtime_session())

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        event_names = [
            entry["log"]["event_name"]
            for entry in report["samples"]
            if "log" in entry
        ]
        assert "gen_ai.client.realtime_session.started" in event_names
        assert "gen_ai.client.realtime_session.ended" in event_names

        inf_spans = {
            _attr(entry["span"], "gen_ai.response.id"): entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name")
            == "realtime_inference"
        }
        assert set(inf_spans) == {"resp_conf_1", "resp_conf_2"}

        expected_instructions = [
            {"type": "text", "content": _SYSTEM_INSTRUCTIONS}
        ]
        expected_tool_defs = [
            {
                "type": "function",
                "name": "get_weather",
                "description": _TOOL_DESCRIPTION,
                "parameters": _TOOL_PARAMETERS,
            }
        ]
        for span in inf_spans.values():
            assert (
                _attr(span, "gen_ai.system_instructions")
                == expected_instructions
            )
            assert _attr(span, "gen_ai.tool.definitions") == expected_tool_defs

        turn_one = inf_spans["resp_conf_1"]
        assert _attr(turn_one, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [
                    {"type": "transcription", "content": _USER_TRANSCRIPT}
                ],
            }
        ]
        assert _attr(turn_one, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "tool_call",
                        "id": "call_conf_1",
                        "name": "get_weather",
                        "arguments": {"city": "Barcelona"},
                    }
                ],
            }
        ]

        turn_two = inf_spans["resp_conf_2"]
        assert _attr(turn_two, "gen_ai.input.messages") == [
            {
                "role": "tool",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": "call_conf_1",
                        "response": _TOOL_RESULT_TEXT,
                    }
                ],
            }
        ]
        assert _attr(turn_two, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": [
                    {"type": "text", "content": _ASSISTANT_TEXT},
                    {
                        "type": "transcription",
                        "content": _ASSISTANT_TRANSCRIPT,
                    },
                ],
            }
        ]

        tool_spans = [
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "execute_tool"
        ]
        assert len(tool_spans) == 1
        assert _attr(tool_spans[0], "gen_ai.tool.call.arguments") == {
            "city": "Barcelona"
        }
        assert (
            _attr(tool_spans[0], "gen_ai.tool.call.result")
            == _TOOL_RESULT_TEXT
        )
