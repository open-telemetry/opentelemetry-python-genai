# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``messages.stream()`` reads run under the chat span, caller code doesn't."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from anthropic import APIConnectionError

from opentelemetry import trace
from opentelemetry.instrumentation.genai.anthropic import (
    AnthropicInstrumentor,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.types import ContentCapturingMode

from ._sse_transport import (
    FAIL_AFTER_TEXT,
    MESSAGE_ID,
    MODEL,
    TEXT,
    assert_no_detach_errors,
    assert_reads_under_chat,
    async_observed_client,
    observed_client,
)

_MESSAGES = [{"role": "user", "content": "Say hello in one word."}]
# anthropic>=2.17 wraps stream read errors in APIConnectionError.
_READ_ERRORS = (ConnectionError, APIConnectionError)


def _iterate(stream: Any, caller: trace.Span) -> None:
    for _ in stream:
        assert trace.get_current_span() is caller


def _text_stream(stream: Any, caller: trace.Span) -> None:
    for _ in stream.text_stream:
        assert trace.get_current_span() is caller


def _helper(name: str) -> Callable[[Any, trace.Span], None]:
    def consume(stream: Any, caller: trace.Span) -> None:
        getattr(stream, name)()
        assert trace.get_current_span() is caller

    return consume


async def _aiterate(stream: Any, caller: trace.Span) -> None:
    async for _ in stream:
        assert trace.get_current_span() is caller


async def _atext_stream(stream: Any, caller: trace.Span) -> None:
    async for _ in stream.text_stream:
        assert trace.get_current_span() is caller


def _ahelper(name: str) -> Callable[[Any, trace.Span], Any]:
    async def consume(stream: Any, caller: trace.Span) -> None:
        await getattr(stream, name)()
        assert trace.get_current_span() is caller

    return consume


_HELPERS = ("until_done", "get_final_message", "get_final_text")
_CONSUMERS = {
    "iterate": _iterate,
    "text_stream": _text_stream,
    **{name: _helper(name) for name in _HELPERS},
}
_ASYNC_CONSUMERS = {
    "iterate": _aiterate,
    "text_stream": _atext_stream,
    **{name: _ahelper(name) for name in _HELPERS},
}


@pytest.fixture
def instrument_content_capture(
    tracer_provider, logger_provider, meter_provider, content_capture
) -> Any:
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        yield content_capture


def _assert_chat(
    span_exporter, caller: trace.Span, seen: list[trace.SpanContext], caplog
) -> Any:
    chat = assert_reads_under_chat(span_exporter, caller, seen)
    assert_no_detach_errors(caplog)
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == MESSAGE_ID
    return chat


def _assert_partial_failure(chat: Any, mode: ContentCapturingMode) -> None:
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes["error.type"].endswith("ConnectionError")
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == MODEL
    if mode is ContentCapturingMode.SPAN_ONLY:
        (message,) = get_content_attribute(
            chat.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        )
        assert message["role"] == "assistant"
        assert message["parts"] == [{"type": "text", "content": TEXT}]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in chat.attributes


@pytest.mark.parametrize("consumer", list(_CONSUMERS))
def test_sync_stream_reads_under_chat_span(
    consumer, tracer_provider, span_exporter, instrument_no_content, caplog
):
    seen: list[trace.SpanContext] = []
    client = observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with client.messages.stream(
            model=MODEL, max_tokens=10, messages=_MESSAGES
        ) as stream:
            assert trace.get_current_span() is caller
            _CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.UNSET


@pytest.mark.parametrize("consumer", list(_CONSUMERS))
def test_sync_stream_read_error_keeps_partial_response(
    consumer,
    tracer_provider,
    span_exporter,
    instrument_content_capture,
    caplog,
):
    seen: list[trace.SpanContext] = []
    client = observed_client(seen, FAIL_AFTER_TEXT)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(_READ_ERRORS):
            with client.messages.stream(
                model=MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                _CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_chat(span_exporter, caller, seen, caplog)
    _assert_partial_failure(chat, instrument_content_capture)


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", list(_ASYNC_CONSUMERS))
async def test_async_stream_reads_under_chat_span(
    consumer, tracer_provider, span_exporter, instrument_no_content, caplog
):
    seen: list[trace.SpanContext] = []
    client = async_observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        async with client.messages.stream(
            model=MODEL, max_tokens=10, messages=_MESSAGES
        ) as stream:
            assert trace.get_current_span() is caller
            await _ASYNC_CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.UNSET


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", list(_ASYNC_CONSUMERS))
async def test_async_stream_read_error_keeps_partial_response(
    consumer,
    tracer_provider,
    span_exporter,
    instrument_content_capture,
    caplog,
):
    seen: list[trace.SpanContext] = []
    client = async_observed_client(seen, FAIL_AFTER_TEXT)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(_READ_ERRORS):
            async with client.messages.stream(
                model=MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                await _ASYNC_CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_chat(span_exporter, caller, seen, caplog)
    _assert_partial_failure(chat, instrument_content_capture)


def _messages_api(client: Any, api: str) -> Any:
    return client.beta.messages if api == "beta" else client.messages


def _assert_caller_error_after_drain(chat: Any) -> None:
    assert chat.status.status_code is trace.StatusCode.UNSET
    assert "error.type" not in chat.attributes
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.parametrize("api", ["messages", "beta"])
@pytest.mark.parametrize("consumer", list(_CONSUMERS))
def test_sync_caller_error_after_drain_keeps_chat_span_status(
    consumer,
    api,
    tracer_provider,
    span_exporter,
    instrument_no_content,
    caplog,
):
    seen: list[trace.SpanContext] = []
    client = observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ValueError, match="caller failed"):
            with _messages_api(client, api).stream(
                model=MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                _CONSUMERS[consumer](stream, caller)
                (chat,) = span_exporter.get_finished_spans()
                _assert_caller_error_after_drain(chat)
                raise ValueError("caller failed")

    _assert_chat(span_exporter, caller, seen, caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["messages", "beta"])
@pytest.mark.parametrize("consumer", list(_ASYNC_CONSUMERS))
async def test_async_caller_error_after_drain_keeps_chat_span_status(
    consumer,
    api,
    tracer_provider,
    span_exporter,
    instrument_no_content,
    caplog,
):
    seen: list[trace.SpanContext] = []
    client = async_observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ValueError, match="caller failed"):
            async with _messages_api(client, api).stream(
                model=MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                await _ASYNC_CONSUMERS[consumer](stream, caller)
                (chat,) = span_exporter.get_finished_spans()
                _assert_caller_error_after_drain(chat)
                raise ValueError("caller failed")

    _assert_chat(span_exporter, caller, seen, caplog)
