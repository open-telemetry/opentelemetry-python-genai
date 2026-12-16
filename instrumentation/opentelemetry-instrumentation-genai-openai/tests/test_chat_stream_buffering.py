# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator

import pytest
from openai.types.chat import ChatCompletionChunk

from opentelemetry.instrumentation.genai.openai.chat_wrappers import (
    ChatStreamWrapper,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_utils import (
    DEFAULT_MODEL,
    USER_ONLY_PROMPT,
    assert_all_attributes,
)


def _chunk(
    delta: dict, finish_reason: str | None = None
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
    )


_CHUNKS = [
    _chunk({"role": "assistant", "content": ""}),
    _chunk({"content": "a long streamed answer"}),
    _chunk({"refusal": "I can't help with that."}),
    _chunk(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q": "x"}'},
                }
            ]
        }
    ),
    _chunk({}, finish_reason="stop"),
]


def _drain(tracer_provider, capture_content: bool) -> ChatStreamWrapper:
    capturing_mode = (
        ContentCapturingMode.SPAN_ONLY
        if capture_content
        else ContentCapturingMode.NO_CONTENT
    )
    invocation = TelemetryHandler(
        tracer_provider=tracer_provider,
        content_capturing_mode=capturing_mode,
    ).inference("openai", request_model="gpt-4o")

    def produce() -> Iterator[ChatCompletionChunk]:
        yield from _CHUNKS

    stream = ChatStreamWrapper(produce(), invocation, capture_content)
    assert len(list(stream)) == len(_CHUNKS)
    return stream


def test_streamed_content_is_not_buffered_when_capture_is_off(
    tracer_provider, span_exporter
) -> None:
    """#1236: no content capture means no content in memory."""
    stream = _drain(tracer_provider, capture_content=False)

    (choice,) = stream._self_choice_buffers
    assert choice.text_content == []
    assert choice.refusal == []
    assert choice.tool_calls_buffers == []

    # Everything that is still reported must stay accurate.
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert "gen_ai.output.messages" not in span.attributes


def test_streamed_content_is_still_buffered_when_capture_is_on(
    tracer_provider, span_exporter
) -> None:
    stream = _drain(tracer_provider, capture_content=True)

    (choice,) = stream._self_choice_buffers
    assert "".join(choice.text_content) == "a long streamed answer"
    assert "".join(choice.refusal) == "I can't help with that."

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert "gen_ai.output.messages" in span.attributes


def test_public_stream_capture_off_does_not_buffer_content(
    span_exporter, openai_client, instrument_no_content, vcr
) -> None:
    """#1236: the instrumented sync client carries capture off end to end."""
    response_id = response_model = None
    usage = None
    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        stream = openai_client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=USER_ONLY_PROMPT,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.id:
                response_id = chunk.id
            if chunk.model:
                response_model = chunk.model
            if chunk.usage is not None:
                usage = chunk.usage

    (choice,) = stream._self_choice_buffers
    assert choice.text_content == []
    assert choice.refusal == []
    assert choice.tool_calls_buffers == []

    assert usage is not None
    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        is_experimental_mode(),
        response_id,
        response_model,
        usage.prompt_tokens,
        usage.completion_tokens,
    )
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert "gen_ai.output.messages" not in span.attributes


@pytest.mark.asyncio()
async def test_async_public_stream_capture_off_does_not_buffer_content(
    span_exporter, async_openai_client, instrument_no_content, vcr
) -> None:
    """#1236: the instrumented async client carries capture off end to end."""
    response_id = response_model = None
    usage = None
    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        stream = await async_openai_client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=USER_ONLY_PROMPT,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.id:
                response_id = chunk.id
            if chunk.model:
                response_model = chunk.model
            if chunk.usage is not None:
                usage = chunk.usage

    (choice,) = stream._self_choice_buffers
    assert choice.text_content == []
    assert choice.refusal == []
    assert choice.tool_calls_buffers == []

    assert usage is not None
    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        is_experimental_mode(),
        response_id,
        response_model,
        usage.prompt_tokens,
        usage.completion_tokens,
    )
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert "gen_ai.output.messages" not in span.attributes
