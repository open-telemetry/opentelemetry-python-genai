# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""A public Anthropic client over a mock SSE transport that records the
current span at every body chunk read, and the assertions on what it saw."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import Anthropic, APIConnectionError, AsyncAnthropic

from opentelemetry import trace

# anthropic>=2.17 wraps stream read errors in APIConnectionError; >=2.18 does
# the same for raw response body iteration.
READ_ERRORS = (ConnectionError, APIConnectionError)

MODEL = "claude-sonnet-4-20250514"
MESSAGE_ID = "msg_1"
TEXT = "Hi"


def sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


MESSAGE_START = sse(
    "message_start",
    {
        "type": "message_start",
        "message": {
            "id": MESSAGE_ID,
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0},
        },
    },
)
CHUNKS = [
    MESSAGE_START,
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": TEXT},
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
    ),
    sse("message_stop", {"type": "message_stop"}),
]
# Fail after ``message_start``, so the SDK snapshot already holds the message.
FAIL_AFTER_START = 1
# Fail after the text delta, so the snapshot also holds the partial text.
FAIL_AFTER_TEXT = 3


class ObservedSSE(_http_lib.SyncByteStream):
    """Serves ``CHUNKS``, recording the current span at every chunk read."""

    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None = None
    ) -> None:
        self._seen = seen
        self._fail_at = fail_at

    def __iter__(self) -> Iterator[bytes]:
        for index, chunk in enumerate(CHUNKS):
            self._seen.append(trace.get_current_span().get_span_context())
            if index == self._fail_at:
                raise ConnectionError("connection dropped")
            yield chunk


class AsyncObservedSSE(_http_lib.AsyncByteStream):
    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None = None
    ) -> None:
        self._seen = seen
        self._fail_at = fail_at

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(CHUNKS):
            await asyncio.sleep(0)
            self._seen.append(trace.get_current_span().get_span_context())
            if index == self._fail_at:
                raise ConnectionError("connection dropped")
            yield chunk


def sse_response(stream: Any) -> Any:
    return _http_lib.Response(
        200, headers={"content-type": "text/event-stream"}, stream=stream
    )


def observed_client(
    seen: list[trace.SpanContext],
    fail_at: int | None = None,
    body: Any = ObservedSSE,
) -> Anthropic:
    return Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.Client(
            transport=_http_lib.MockTransport(
                lambda request: sse_response(body(seen, fail_at))
            )
        ),
    )


def async_observed_client(
    seen: list[trace.SpanContext],
    fail_at: int | None = None,
    body: Any = AsyncObservedSSE,
) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda request: sse_response(body(seen, fail_at))
            )
        ),
    )


def assert_reads_under_chat(
    span_exporter: Any, caller: trace.Span, seen: list[trace.SpanContext]
) -> Any:
    """Return the ``chat`` span: a child of ``caller`` that every read ran under."""
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    assert chat.parent is not None
    assert chat.parent.span_id == caller.get_span_context().span_id
    assert seen
    assert all(
        span_context == chat.get_span_context() for span_context in seen
    )
    return chat


def assert_no_detach_errors(caplog: Any) -> None:
    assert not [
        r
        for r in caplog.records
        if r.name == "opentelemetry.context" and r.levelno >= 40
    ]
