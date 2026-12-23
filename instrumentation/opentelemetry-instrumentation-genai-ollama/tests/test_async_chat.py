# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``AsyncClient.chat``."""

from __future__ import annotations

import asyncio
import contextlib
import gc

import ollama
import pytest

from opentelemetry import trace
from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode

from .conftest import CHAT_MODEL, HOST

MESSAGES = [{"role": "user", "content": "Say hello in three words."}]


@pytest.mark.asyncio
async def test_async_chat_records_a_chat_span(
    instrument_with_content, span_exporter, vcr
):
    with vcr.use_cassette("test_async_chat_records_a_chat_span.yaml"):
        response = await ollama.AsyncClient(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES
        )

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == response.eval_count
    (output,) = get_content_attribute(attrs, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {"type": "text", "content": response.message.content}
    ]


@pytest.mark.asyncio
async def test_async_chat_stream_records_the_drained_response(
    instrument_with_content, span_exporter, vcr
):
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await ollama.AsyncClient(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES, stream=True
        )
        chunks = [chunk async for chunk in stream]

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == chunks[-1].eval_count
    (output,) = get_content_attribute(attrs, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {
            "type": "text",
            "content": "".join(chunk.message.content for chunk in chunks),
        }
    ]


@pytest.mark.asyncio
async def test_concurrent_async_chats_record_their_own_usage(
    instrument_no_content, span_exporter, vcr
):
    prompts = ["Say one.", "Say two words now.", "Count to three please."]
    with vcr.use_cassette(
        "test_concurrent_async_chats_record_their_own_usage.yaml"
    ):
        client = ollama.AsyncClient(host=HOST)
        responses = await asyncio.gather(
            *(
                client.chat(
                    model=CHAT_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                )
                for prompt in prompts
            )
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    assert sorted(
        s.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] for s in spans
    ) == sorted(response.eval_count for response in responses)
    assert len({s.context.trace_id for s in spans}) == 3


@pytest.mark.asyncio
async def test_async_chat_error_is_recorded_and_reraised(
    instrument_no_content, span_exporter, vcr
):
    with vcr.use_cassette("test_chat_error_is_recorded_and_reraised.yaml"):
        with pytest.raises(ollama.ResponseError):
            await ollama.AsyncClient(host=HOST).chat(
                model="no-such-model:1b", messages=MESSAGES
            )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


@pytest.mark.asyncio
async def test_async_chat_closed_mid_request_is_recorded(
    instrument_no_content, span_exporter
):
    class _Suspend:
        def __await__(self):
            yield

    async def _suspend(_request):
        await _Suspend()

    coroutine = ollama.AsyncClient(
        host=HOST, event_hooks={"request": [_suspend]}
    ).chat(model=CHAT_MODEL, messages=MESSAGES)
    coroutine.send(None)
    coroutine.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[error_attributes.ERROR_TYPE] == "GeneratorExit"
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.asyncio
async def test_async_chat_stream_error_is_recorded(
    instrument_no_content, span_exporter, vcr
):
    with vcr.use_cassette("test_chat_stream_error_is_recorded.yaml"):
        stream = await ollama.AsyncClient(host=HOST).chat(
            model="no-such-model:1b", messages=MESSAGES, stream=True
        )
        with pytest.raises(ollama.ResponseError):
            [chunk async for chunk in stream]

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


@pytest.mark.asyncio
async def test_async_chat_stream_closed_after_caller_error_ends_span(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    vcr,
    content_capture,
):
    with (
        instrument(
            OllamaInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture.name,
        ),
        vcr.use_cassette(
            "test_async_chat_stream_records_the_drained_response.yaml"
        ),
    ):
        stream = await ollama.AsyncClient(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES, stream=True
        )
        first_chunk = None
        with pytest.raises(ValueError):
            async for chunk in stream:
                first_chunk = chunk
                raise ValueError("boom")
        assert span_exporter.get_finished_spans() == ()
        await stream.aclose()

    # An error raised in the loop body never reaches the stream, so closing
    # it ends the span like any other early close.
    assert first_chunk is not None
    assert first_chunk.message.content == "Hello"
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert error_attributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert get_content_attribute(
            span.attributes, GenAI.GEN_AI_INPUT_MESSAGES
        ) == [
            {
                "role": "user",
                "parts": [{"type": "text", "content": MESSAGES[0]["content"]}],
            }
        ]
        assert get_content_attribute(
            span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
        ) == [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": "Hello"}],
            }
        ]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_async_chat_stream_caller_error_in_aclosing_ends_span(
    instrument_no_content, span_exporter, vcr
):
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await ollama.AsyncClient(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES, stream=True
        )
        with pytest.raises(ValueError, match="boom"):
            async with contextlib.aclosing(stream):
                async for _ in stream:
                    raise ValueError("boom")

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert error_attributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_error", [True, False], ids=["raise", "break"])
async def test_async_chat_stream_dropped_mid_iteration_ends_span(
    caller_error, instrument_no_content, span_exporter, vcr
):
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await ollama.AsyncClient(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES, stream=True
        )
        with (
            pytest.raises(ValueError, match="boom")
            if caller_error
            else contextlib.nullcontext()
        ):
            async for _ in stream:
                if caller_error:
                    raise ValueError("boom")
                break
        del stream
        gc.collect()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.asyncio
async def test_async_chat_stream_span_is_not_current_between_reads(
    instrument_no_content, span_exporter, vcr
):
    seen: list[int] = []

    async def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await ollama.AsyncClient(
            host=HOST, event_hooks={"request": [hook]}
        ).chat(model=CHAT_MODEL, messages=MESSAGES, stream=True)
        assert not trace.get_current_span().get_span_context().is_valid
        await asyncio.create_task(anext(stream))
        assert not trace.get_current_span().get_span_context().is_valid
        async for _ in stream:
            assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


@pytest.mark.asyncio
async def test_async_chat_span_is_current_only_during_the_request(
    instrument_no_content, span_exporter, vcr
):
    seen: list[int] = []

    async def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    with vcr.use_cassette("test_async_chat_records_a_chat_span.yaml"):
        await ollama.AsyncClient(
            host=HOST, event_hooks={"request": [hook]}
        ).chat(model=CHAT_MODEL, messages=MESSAGES)
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]
