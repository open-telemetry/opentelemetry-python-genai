# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``AsyncClient.chat``."""

from __future__ import annotations

import asyncio
import contextlib
import gc
from collections.abc import Coroutine, Generator
from typing import Any, cast

import ollama
import pytest

from opentelemetry import trace
from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.trace import StatusCode

from .conftest import (
    CHAT_MODEL,
    HOST,
    HasChatMethod,
    VcrFixture,
    async_client_chat,
)

MESSAGES = [{"role": "user", "content": "Say hello in three words."}]


@pytest.mark.asyncio
async def test_async_chat_records_a_chat_span(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_async_chat_records_a_chat_span.yaml"):
        response = await async_client_chat(
            ollama.AsyncClient(host=HOST), model=CHAT_MODEL, messages=MESSAGES
        )

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs is not None
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == response.eval_count
    (output,) = get_content_attribute(attrs, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {"type": "text", "content": response.message.content}
    ]


@pytest.mark.asyncio
async def test_async_chat_stream_records_the_drained_response(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs is not None
    assert attrs[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == chunks[-1].eval_count
    (output,) = get_content_attribute(attrs, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {
            "type": "text",
            "content": "".join(
                chunk.message.content or "" for chunk in chunks
            ),
        }
    ]


@pytest.mark.asyncio
async def test_concurrent_async_chats_record_their_own_usage(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    prompts = ["Say one.", "Say two words now.", "Count to three please."]
    with vcr.use_cassette(
        "test_concurrent_async_chats_record_their_own_usage.yaml"
    ):
        client = ollama.AsyncClient(host=HOST)
        responses = await asyncio.gather(
            *(
                async_client_chat(
                    client,
                    model=CHAT_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                )
                for prompt in prompts
            )
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    span_output_tokens: list[int] = []
    trace_ids: set[int] = set()
    for span in spans:
        assert span.attributes is not None
        assert span.context is not None
        span_output_tokens.append(
            cast(int, span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS])
        )
        trace_ids.add(span.context.trace_id)
    response_output_tokens: list[int] = []
    for response in responses:
        assert response.eval_count is not None
        response_output_tokens.append(response.eval_count)
    assert sorted(span_output_tokens) == sorted(response_output_tokens)
    assert len(trace_ids) == 3


@pytest.mark.asyncio
async def test_async_chat_error_is_recorded_and_reraised(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_error_is_recorded_and_reraised.yaml"):
        with pytest.raises(ollama.ResponseError):
            await async_client_chat(
                ollama.AsyncClient(host=HOST),
                model="no-such-model:1b",
                messages=MESSAGES,
            )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


@pytest.mark.asyncio
async def test_async_chat_closed_mid_request_is_recorded(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    class _Suspend:
        def __await__(self) -> Generator[None, None, None]:
            yield

    async def _suspend(_request: object) -> None:
        await _Suspend()

    client = ollama.AsyncClient(host=HOST, event_hooks={"request": [_suspend]})
    coroutine = cast(
        Coroutine[Any, Any, Any],
        cast(Any, cast(HasChatMethod, client).chat)(
            model=CHAT_MODEL, messages=MESSAGES
        ),
    )
    coroutine.send(None)
    coroutine.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes[error_attributes.ERROR_TYPE] == "GeneratorExit"
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.asyncio
async def test_async_chat_stream_error_is_recorded(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_stream_error_is_recorded.yaml"):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST),
            model="no-such-model:1b",
            messages=MESSAGES,
            stream=True,
        )
        with pytest.raises(ollama.ResponseError):
            _ = [chunk async for chunk in stream]

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


@pytest.mark.asyncio
async def test_async_chat_stream_closed_after_caller_error_ends_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        with pytest.raises(ValueError):
            async for _ in stream:
                raise ValueError("boom")
        assert span_exporter.get_finished_spans() == ()
        await stream.aclose()

    # An error raised in the loop body never reaches the stream, so closing
    # it ends the span like any other early close.
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_async_chat_stream_caller_error_in_aclosing_ends_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        with pytest.raises(ValueError, match="boom"):
            async with contextlib.aclosing(stream):
                async for _ in stream:
                    raise ValueError("boom")

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes is not None
    assert error_attributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_error", [True, False], ids=["raise", "break"])
async def test_async_chat_stream_dropped_mid_iteration_ends_span(
    caller_error: bool,
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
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
    assert span.attributes is not None
    assert span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.asyncio
async def test_async_chat_stream_span_is_not_current_between_reads(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    seen: list[int] = []

    async def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    with vcr.use_cassette(
        "test_async_chat_stream_records_the_drained_response.yaml"
    ):
        stream = await async_client_chat(
            ollama.AsyncClient(host=HOST, event_hooks={"request": [hook]}),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        assert not trace.get_current_span().get_span_context().is_valid

        async def _read_one() -> ollama.ChatResponse:
            return await anext(stream)

        await asyncio.create_task(_read_one())
        assert not trace.get_current_span().get_span_context().is_valid
        async for _ in stream:
            assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert span.context is not None
    assert seen == [span.context.span_id]


@pytest.mark.asyncio
async def test_async_chat_span_is_current_only_during_the_request(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    seen: list[int] = []

    async def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    with vcr.use_cassette("test_async_chat_records_a_chat_span.yaml"):
        await async_client_chat(
            ollama.AsyncClient(host=HOST, event_hooks={"request": [hook]}),
            model=CHAT_MODEL,
            messages=MESSAGES,
        )
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert span.context is not None
    assert seen == [span.context.span_id]
