# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``messages.stream()`` reads run under the chat span, caller code doesn't."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from ._sse_transport import (
    FAIL_AFTER_TEXT,
    async_observed_client,
    observed_client,
)

_MODEL = "claude-sonnet-4-20250514"
_MESSAGES = [{"role": "user", "content": "Say hello in one word."}]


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


def _assert_reads_under_chat(
    span_exporter, caller: trace.Span, seen: list[trace.SpanContext], caplog
) -> Any:
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    assert chat.parent is not None
    assert chat.parent.span_id == caller.get_span_context().span_id
    assert seen
    assert all(
        span_context == chat.get_span_context() for span_context in seen
    )
    assert not [
        r
        for r in caplog.records
        if r.name == "opentelemetry.context" and r.levelno >= 40
    ]
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_1"
    return chat


@pytest.mark.parametrize("consumer", list(_CONSUMERS))
def test_sync_stream_reads_under_chat_span(
    consumer, tracer_provider, span_exporter, instrument_no_content, caplog
):
    seen: list[trace.SpanContext] = []
    client = observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with client.messages.stream(
            model=_MODEL, max_tokens=10, messages=_MESSAGES
        ) as stream:
            assert trace.get_current_span() is caller
            _CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_reads_under_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.UNSET


@pytest.mark.parametrize("consumer", list(_CONSUMERS))
def test_sync_stream_read_error_keeps_partial_response(
    consumer, tracer_provider, span_exporter, instrument_no_content, caplog
):
    seen: list[trace.SpanContext] = []
    client = observed_client(seen, FAIL_AFTER_TEXT)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ConnectionError):
            with client.messages.stream(
                model=_MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                _CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_reads_under_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes["error.type"] == "ConnectionError"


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
            model=_MODEL, max_tokens=10, messages=_MESSAGES
        ) as stream:
            assert trace.get_current_span() is caller
            await _ASYNC_CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_reads_under_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.UNSET


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", list(_ASYNC_CONSUMERS))
async def test_async_stream_read_error_keeps_partial_response(
    consumer, tracer_provider, span_exporter, instrument_no_content, caplog
):
    seen: list[trace.SpanContext] = []
    client = async_observed_client(seen, FAIL_AFTER_TEXT)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ConnectionError):
            async with client.messages.stream(
                model=_MODEL, max_tokens=10, messages=_MESSAGES
            ) as stream:
                await _ASYNC_CONSUMERS[consumer](stream, caller)
        assert trace.get_current_span() is caller

    chat = _assert_reads_under_chat(span_exporter, caller, seen, caplog)
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes["error.type"] == "ConnectionError"
