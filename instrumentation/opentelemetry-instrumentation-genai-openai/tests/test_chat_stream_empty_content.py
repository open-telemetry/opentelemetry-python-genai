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
