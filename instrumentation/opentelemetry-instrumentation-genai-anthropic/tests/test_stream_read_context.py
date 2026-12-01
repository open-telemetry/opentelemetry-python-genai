# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``messages.stream()`` reads run under the chat span, caller code doesn't."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import Anthropic, AsyncAnthropic

from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

_MODEL = "claude-sonnet-4-20250514"
_MESSAGES = [{"role": "user", "content": "Say hello in one word."}]


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


_CHUNKS = [
    _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": _MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
    ),
    _sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    _sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hi"},
        },
    ),
    _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
    ),
    _sse("message_stop", {"type": "message_stop"}),
]
# After the text delta, so the SDK snapshot holds a partial response.
_FAIL_AT = 3


class _Body(_http_lib.SyncByteStream):
    def __init__(self, seen: list[trace.Span], fail: bool) -> None:
        self._seen = seen
        self._fail = fail

    def __iter__(self) -> Iterator[bytes]:
        for index, chunk in enumerate(_CHUNKS):
            self._seen.append(trace.get_current_span())
            if self._fail and index == _FAIL_AT:
                raise ConnectionError("connection dropped")
            yield chunk


class _AsyncBody(_http_lib.AsyncByteStream):
    def __init__(self, seen: list[trace.Span], fail: bool) -> None:
        self._seen = seen
        self._fail = fail

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(_CHUNKS):
            await asyncio.sleep(0)
            self._seen.append(trace.get_current_span())
            if self._fail and index == _FAIL_AT:
                raise ConnectionError("connection dropped")
            yield chunk


def _response(body: Any) -> Any:
    return _http_lib.Response(
        200, headers={"content-type": "text/event-stream"}, stream=body
    )


def _client(seen: list[trace.Span], fail: bool) -> Anthropic:
    return Anthropic(
        api_key="test",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.Client(
            transport=_http_lib.MockTransport(
                lambda request: _response(_Body(seen, fail))
            )
        ),
    )


def _async_client(seen: list[trace.Span], fail: bool) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda request: _response(_AsyncBody(seen, fail))
            )
        ),
    )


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
    span_exporter, caller: trace.Span, seen: list[trace.Span], caplog
) -> Any:
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    assert chat.parent is not None
    assert chat.parent.span_id == caller.get_span_context().span_id
    assert seen
    assert all(
        span.get_span_context() == chat.get_span_context() for span in seen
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
    seen: list[trace.Span] = []
    client = _client(seen, fail=False)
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
    seen: list[trace.Span] = []
    client = _client(seen, fail=True)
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
    seen: list[trace.Span] = []
    client = _async_client(seen, fail=False)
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
    seen: list[trace.Span] = []
    client = _async_client(seen, fail=True)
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
