# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator

import pytest
from openai.types.chat import ChatCompletionChunk

from opentelemetry.instrumentation.genai.openai.chat_wrappers import (
    AsyncChatStreamWrapper,
    ChatStreamWrapper,
)
from opentelemetry.util.genai.handler import TelemetryHandler

from .test_utils import (
    DEFAULT_MODEL,
    WEATHER_TOOL_PROMPT,
    get_current_weather_tool_definition,
)


def _chunk(
    delta: dict, finish_reason: str | None = None
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
    )


# A streamed tool call as vLLM sends it: the role and finish chunks carry
# `content: ""` even though the model produced no text.
_TOOL_CALL_CHUNKS = [
    _chunk({"role": "assistant", "content": ""}),
    _chunk(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": ""},
                }
            ]
        }
    ),
    _chunk(
        {
            "tool_calls": [
                {"index": 0, "function": {"arguments": '{"city": "Paris"}'}}
            ]
        }
    ),
    _chunk({"content": ""}, finish_reason="tool_calls"),
]

_TEXT_CHUNKS = [
    _chunk({"role": "assistant", "content": ""}),
    _chunk({"content": "Paris"}),
    _chunk({"content": ""}, finish_reason="stop"),
]


async def _drain(
    chunks: list[ChatCompletionChunk], tracer_provider, asynchronous: bool
) -> None:
    invocation = TelemetryHandler(tracer_provider=tracer_provider).inference(
        "openai", request_model="Qwen/Qwen2.5-7B-Instruct"
    )

    def produce() -> Iterator[ChatCompletionChunk]:
        yield from chunks

    async def aproduce() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks:
            await asyncio.sleep(0)
            yield chunk

    if asynchronous:
        stream = AsyncChatStreamWrapper(aproduce(), invocation, True)
        assert len([chunk async for chunk in stream]) == len(chunks)
    else:
        stream = ChatStreamWrapper(produce(), invocation, True)
        assert len(list(stream)) == len(chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_streamed_tool_call_with_empty_content_has_no_text_part(
    tracer_provider, span_exporter, instrument_with_content, asynchronous: bool
) -> None:
    await _drain(_TOOL_CALL_CHUNKS, tracer_provider, asynchronous)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.output.messages"] == (
        {
            "role": "assistant",
            "parts": (
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "get_weather",
                    "arguments": {"city": "Paris"},
                },
            ),
            "finish_reason": "tool_call",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_streamed_text_keeps_content_around_empty_chunks(
    tracer_provider, span_exporter, instrument_with_content, asynchronous: bool
) -> None:
    await _drain(_TEXT_CHUNKS, tracer_provider, asynchronous)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.output.messages"] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Paris"},),
            "finish_reason": "stop",
        },
    )


class _StreamBroken(Exception):
    pass


async def _drain_until_error(
    chunks: list[ChatCompletionChunk], tracer_provider, asynchronous: bool
) -> None:
    invocation = TelemetryHandler(tracer_provider=tracer_provider).inference(
        "openai", request_model="Qwen/Qwen2.5-7B-Instruct"
    )

    def produce() -> Iterator[ChatCompletionChunk]:
        yield from chunks
        raise _StreamBroken

    async def aproduce() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks:
            await asyncio.sleep(0)
            yield chunk
        raise _StreamBroken

    with pytest.raises(_StreamBroken):
        if asynchronous:
            async for _ in AsyncChatStreamWrapper(
                aproduce(), invocation, True
            ):
                pass
        else:
            for _ in ChatStreamWrapper(produce(), invocation, True):
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_stream_broken_after_empty_role_chunk_records_no_output(
    tracer_provider, span_exporter, instrument_with_content, asynchronous: bool
) -> None:
    await _drain_until_error(_TEXT_CHUNKS[:1], tracer_provider, asynchronous)

    (span,) = span_exporter.get_finished_spans()
    assert "gen_ai.output.messages" not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_stream_broken_after_text_keeps_partial_output(
    tracer_provider, span_exporter, instrument_with_content, asynchronous: bool
) -> None:
    await _drain_until_error(_TEXT_CHUNKS[:2], tracer_provider, asynchronous)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.output.messages"] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "Paris"},),
            "finish_reason": "error",
        },
    )


# Replays of a real two-tool-call stream, with `content: ""` on the role and
# finish chunks where vLLM sends it (OpenAI sends `null` and no content).
def _streamed_tool_calls(seattle_id: str, san_francisco_id: str) -> tuple:
    return (
        {
            "role": "assistant",
            "parts": (
                {
                    "type": "tool_call",
                    "id": seattle_id,
                    "name": "get_current_weather",
                    "arguments": {"location": "Seattle, WA"},
                },
                {
                    "type": "tool_call",
                    "id": san_francisco_id,
                    "name": "get_current_weather",
                    "arguments": {"location": "San Francisco, CA"},
                },
            ),
            "finish_reason": "tool_call",
        },
    )


_TOOL_CALL_REQUEST = {
    "messages": WEATHER_TOOL_PROMPT,
    "model": DEFAULT_MODEL,
    "tool_choice": "auto",
    "tools": [get_current_weather_tool_definition()],
    "stream": True,
    "stream_options": {"include_usage": True},
}


def test_chat_completion_streaming_tool_calls_empty_content(
    span_exporter, openai_client, instrument_with_content, vcr
) -> None:
    with vcr.use_cassette(
        "test_chat_completion_streaming_tool_calls_empty_content.yaml"
    ):
        for _ in openai_client.chat.completions.create(**_TOOL_CALL_REQUEST):
            pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.output.messages"] == _streamed_tool_calls(
        "call_j7L00WV19wwQCvKOIVZewXZm", "call_sAIOI3dvcd1YMsEqD8DI3l8B"
    )


@pytest.mark.asyncio
async def test_async_chat_completion_streaming_tool_calls_empty_content(
    span_exporter, async_openai_client, instrument_with_content, vcr
) -> None:
    with vcr.use_cassette(
        "test_async_chat_completion_streaming_tool_calls_empty_content.yaml"
    ):
        stream = await async_openai_client.chat.completions.create(
            **_TOOL_CALL_REQUEST
        )
        async for _ in stream:
            pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.output.messages"] == _streamed_tool_calls(
        "call_hqkL24CLEwnniv4GDrjk14Iu", "call_0s1enkFttXjIR7ozHoGMcnUu"
    )
