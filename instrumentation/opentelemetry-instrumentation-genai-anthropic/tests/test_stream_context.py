# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Streams must not keep the chat span current while they are unconsumed."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import Anthropic, AsyncAnthropic, NotFoundError
from anthropic.types import (
    Message,
    RawMessageStartEvent,
    Usage,
)

from opentelemetry import context, trace
from opentelemetry.instrumentation.genai.anthropic import (
    AnthropicInstrumentor,
)
from opentelemetry.instrumentation.genai.anthropic.wrappers import (
    AsyncMessagesStreamWrapper,
    MessagesStreamWrapper,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.types import ContentCapturingMode

_MODEL = "claude-sonnet-4-20250514"
_MESSAGES = [{"role": "user", "content": "Say hello in one word."}]


def _start_event() -> RawMessageStartEvent:
    return RawMessageStartEvent(
        type="message_start",
        message=Message(
            id="msg_1",
            type="message",
            role="assistant",
            model=_MODEL,
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage=Usage(input_tokens=1, output_tokens=0),
        ),
    )


def _assert_no_detach_errors(caplog) -> None:
    assert not [
        r
        for r in caplog.records
        if r.name == "opentelemetry.context" and r.levelno >= 40
    ]


def _assert_caller_parents_both(span_exporter, caller_span_id: int) -> None:
    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    chat = next(s for n, s in spans.items() if n.startswith("chat"))
    middle = spans["middle"]
    assert chat.parent is not None
    assert chat.parent.span_id == caller_span_id
    assert middle.parent is not None
    assert middle.parent.span_id == caller_span_id


def _is_current(caller: trace.Span) -> bool:
    return trace.get_current_span() is caller


# --- real SDK paths, replayed from cassettes ---------------------------------


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming")
def test_sync_create_stream_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    anthropic_client,
    instrument_no_content,
    caplog,
):
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        stream = anthropic_client.messages.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        )
        assert _is_current(caller)
        with tracer.start_as_current_span("middle"):
            pass
        assert _is_current(caller)
        for _ in stream:
            assert _is_current(caller)
        assert _is_current(caller)
    _assert_caller_parents_both(
        span_exporter, caller.get_span_context().span_id
    )
    _assert_no_detach_errors(caplog)


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_raw_response_stream_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    anthropic_client,
    instrument_no_content,
    caplog,
):
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        raw_response = anthropic_client.messages.with_raw_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        )
        assert _is_current(caller)
        with tracer.start_as_current_span("middle"):
            pass
        stream = raw_response.parse()
        assert _is_current(caller)
        for _ in stream:
            assert _is_current(caller)
        assert _is_current(caller)
    _assert_caller_parents_both(
        span_exporter, caller.get_span_context().span_id
    )
    _assert_no_detach_errors(caplog)


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_streaming")
async def test_async_create_stream_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    caplog,
):
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        stream = await async_anthropic_client.messages.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        )
        assert _is_current(caller)
        with tracer.start_as_current_span("middle"):
            pass

        async def drain() -> None:
            async for _ in stream:
                pass

        await asyncio.create_task(drain())
        assert _is_current(caller)
    _assert_caller_parents_both(
        span_exporter, caller.get_span_context().span_id
    )
    _assert_no_detach_errors(caplog)


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
async def test_async_raw_response_stream_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    caplog,
):
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        raw_response = (
            await async_anthropic_client.messages.with_raw_response.create(
                model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
            )
        )
        assert _is_current(caller)
        with tracer.start_as_current_span("middle"):
            pass
        # Older SDKs return the stream from a synchronous parse().
        stream = raw_response.parse()
        if inspect.isawaitable(stream):
            stream = await stream

        async def drain() -> None:
            async for _ in stream:
                pass

        await asyncio.create_task(drain())
        assert _is_current(caller)
    _assert_caller_parents_both(
        span_exporter, caller.get_span_context().span_id
    )
    _assert_no_detach_errors(caplog)


_HELPERS = ["until_done", "get_final_message", "get_final_text"]


def _assert_chat_under_caller(
    span_exporter, caller: Any, caplog, request_model: str = _MODEL
) -> Any:
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    assert chat.parent is not None
    assert chat.parent.span_id == caller.get_span_context().span_id
    assert (
        chat.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == request_model
    )
    _assert_no_detach_errors(caplog)
    return chat


# --- a public stream over a mock transport, observed per chunk ---------------


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


_SSE_TEXT = "Hi"
_SSE_CHUNKS = [
    _sse(
        "message_start",
        {
            "type": "message_start",
            "message": _start_event().message.model_dump(),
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
            "delta": {"type": "text_delta", "text": _SSE_TEXT},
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
# Fail after ``message_start``, so the SDK snapshot already holds the message.
_FAIL_AFTER = 1
# Fail after the text delta, so the snapshot also holds the partial text.
_FAIL_AFTER_TEXT = 3


class _ObservedSSE(_http_lib.SyncByteStream):
    """Serves the SSE body, recording the current span at every chunk read."""

    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None
    ) -> None:
        self._seen = seen
        self._fail_at = fail_at

    def __iter__(self) -> Iterator[bytes]:
        for index, chunk in enumerate(_SSE_CHUNKS):
            self._seen.append(trace.get_current_span().get_span_context())
            if index == self._fail_at:
                raise ConnectionError("connection dropped")
            yield chunk


class _AsyncObservedSSE(_http_lib.AsyncByteStream):
    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None
    ) -> None:
        self._seen = seen
        self._fail_at = fail_at

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(_SSE_CHUNKS):
            await asyncio.sleep(0)
            self._seen.append(trace.get_current_span().get_span_context())
            if index == self._fail_at:
                raise ConnectionError("connection dropped")
            yield chunk


def _sse_response(stream: Any) -> Any:
    return _http_lib.Response(
        200, headers={"content-type": "text/event-stream"}, stream=stream
    )


def _observed_client(
    seen: list[trace.SpanContext],
    fail_at: int | None = None,
    body: Any = _ObservedSSE,
) -> Anthropic:
    return Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.Client(
            transport=_http_lib.MockTransport(
                lambda request: _sse_response(body(seen, fail_at))
            )
        ),
    )


def _async_observed_client(
    seen: list[trace.SpanContext],
    fail_at: int | None = None,
    body: Any = _AsyncObservedSSE,
) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda request: _sse_response(body(seen, fail_at))
            )
        ),
    )


def _drain_text(stream: Any) -> None:
    for _ in stream.text_stream:
        pass


async def _adrain_text(stream: Any) -> None:
    async for _ in stream.text_stream:
        pass


_SYNC_CONSUMERS = {
    **{
        name: (lambda stream, name=name: getattr(stream, name)())
        for name in _HELPERS
    },
    "text_stream": _drain_text,
}
_ASYNC_CONSUMERS = {
    **{
        name: (lambda stream, name=name: getattr(stream, name)())
        for name in _HELPERS
    },
    "text_stream": _adrain_text,
}


def _assert_reads_under_chat(
    span_exporter, caller: Any, seen: list[trace.SpanContext]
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
    return chat


def _assert_dropped_connection(chat: Any) -> None:
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert chat.attributes["error.type"] == "ConnectionError"
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == _MODEL
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_1"


def _chat_span(span_exporter) -> Any:
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    return chat


# --- the raw body read through a public client -------------------------------


class _FailingCloseSSE(_ObservedSSE):
    """Serves the SSE body, then fails when the transport closes it."""

    def close(self) -> None:
        raise RuntimeError("stream close failed")


class _AsyncFailingCloseSSE(_AsyncObservedSSE):
    async def aclose(self) -> None:
        raise RuntimeError("stream close failed")


class _ClosingSSE(_ObservedSSE):
    """Serves the SSE body in one read, recording the span it ran under."""

    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None = None
    ) -> None:
        super().__init__(seen, fail_at)
        self._closed = False

    def close(self) -> None:
        # The read path closes the response itself; record that once.
        if self._closed:
            return
        self._closed = True
        self._seen.append(trace.get_current_span().get_span_context())


class _AsyncClosingSSE(_AsyncObservedSSE):
    def __init__(
        self, seen: list[trace.SpanContext], fail_at: int | None = None
    ) -> None:
        super().__init__(seen, fail_at)
        self._closed = False

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.sleep(0)
        self._seen.append(trace.get_current_span().get_span_context())


@pytest.mark.parametrize("method", ["read", "close"])
def test_sync_messages_raw_body_read_and_close_run_under_the_chat_span(
    tracer_provider, span_exporter, instrument_no_content, caplog, method
) -> None:
    """Reading or closing the raw body without parsing runs under ``chat``."""
    seen: list[trace.SpanContext] = []
    client = _observed_client(seen, body=_ClosingSSE)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:
            getattr(raw_response.http_response, method)()
            assert _is_current(caller)
        assert _is_current(caller)
    client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR
    _assert_no_detach_errors(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["aread", "aclose"])
async def test_async_messages_raw_body_read_and_close_run_under_the_chat_span(
    tracer_provider, span_exporter, instrument_no_content, caplog, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _async_observed_client(seen, body=_AsyncClosingSSE)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        async with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:
            await asyncio.create_task(
                getattr(raw_response.http_response, method)()
            )
            assert _is_current(caller)
        assert _is_current(caller)
    await client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR
    _assert_no_detach_errors(caplog)


@pytest.mark.parametrize("method", ["iter_raw", "iter_bytes"])
def test_sync_messages_raw_body_iteration_reads_under_the_chat_span(
    tracer_provider, span_exporter, instrument_no_content, method
) -> None:
    """Every chunk of the raw body is read under ``chat``."""
    seen: list[trace.SpanContext] = []
    client = _observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:
            body = getattr(raw_response.http_response, method)()
            assert _is_current(caller)
            for _ in body:
                assert _is_current(caller)
            assert _is_current(caller)
    client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR


@pytest.mark.parametrize("method", ["iter_raw", "iter_bytes"])
def test_sync_messages_raw_body_iterator_closed_early_keeps_caller_span_current(
    tracer_provider, span_exporter, instrument_no_content, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:
            body = getattr(raw_response.http_response, method)()
            next(body)
            assert _is_current(caller)
            body.close()
            assert _is_current(caller)
    client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["aiter_raw", "aiter_bytes", "aiter_text", "aiter_lines"]
)
async def test_async_messages_raw_body_iteration_reads_under_the_chat_span(
    tracer_provider, span_exporter, instrument_no_content, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _async_observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        async with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:

            async def drain() -> None:
                async for _ in getattr(raw_response.http_response, method)():
                    assert _is_current(caller)

            assert _is_current(caller)
            await asyncio.create_task(drain())
            assert _is_current(caller)
    await client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["aiter_raw", "aiter_bytes", "aiter_text", "aiter_lines"]
)
async def test_async_messages_raw_body_iterator_closed_early_keeps_caller_span_current(
    tracer_provider, span_exporter, instrument_no_content, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _async_observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        async with client.messages.with_streaming_response.create(
            model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
        ) as raw_response:
            body = getattr(raw_response.http_response, method)()
            await asyncio.create_task(anext(body))
            assert _is_current(caller)
            await body.aclose()
            assert _is_current(caller)
    await client.close()

    chat = _assert_reads_under_chat(span_exporter, caller, seen)
    assert chat.status.status_code is not trace.StatusCode.ERROR


@pytest.mark.parametrize("method", ["iter_raw", "iter_bytes"])
def test_sync_messages_raw_body_iteration_error_keeps_caller_span_current(
    tracer_provider, span_exporter, instrument_no_content, caplog, method
) -> None:
    """A transport error mid-body re-raises unchanged; reads stay under ``chat``."""
    seen: list[trace.SpanContext] = []
    client = _observed_client(seen, _FAIL_AFTER)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ConnectionError, match="connection dropped"):
            with client.messages.with_streaming_response.create(
                model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
            ) as raw_response:
                for _ in getattr(raw_response.http_response, method)():
                    assert _is_current(caller)
        assert _is_current(caller)
    client.close()

    _assert_reads_under_chat(span_exporter, caller, seen)
    _assert_no_detach_errors(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["aiter_raw", "aiter_bytes", "aiter_text", "aiter_lines"]
)
async def test_async_messages_raw_body_iteration_error_keeps_caller_span_current(
    tracer_provider, span_exporter, instrument_no_content, caplog, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _async_observed_client(seen, _FAIL_AFTER)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(ConnectionError, match="connection dropped"):
            async with client.messages.with_streaming_response.create(
                model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
            ) as raw_response:
                async for _ in getattr(raw_response.http_response, method)():
                    assert _is_current(caller)
        assert _is_current(caller)
    await client.close()

    _assert_reads_under_chat(span_exporter, caller, seen)
    _assert_no_detach_errors(caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["aiter_raw", "aiter_bytes", "aiter_text", "aiter_lines"]
)
async def test_async_messages_raw_body_iteration_cancelled_keeps_caller_span_current(
    tracer_provider, span_exporter, instrument_no_content, caplog, method
) -> None:
    seen: list[trace.SpanContext] = []
    client = _async_observed_client(seen)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(asyncio.CancelledError):
            async with client.messages.with_streaming_response.create(
                model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
            ) as raw_response:
                started = asyncio.Event()

                async def drain() -> None:
                    async for _ in getattr(
                        raw_response.http_response, method
                    )():
                        started.set()
                        await asyncio.Event().wait()

                task = asyncio.create_task(drain())
                await started.wait()
                task.cancel()
                await task
        assert _is_current(caller)
    await client.close()

    _assert_reads_under_chat(span_exporter, caller, seen)
    _assert_no_detach_errors(caplog)


def test_sync_messages_raw_body_iter_raw_rejects_bad_arguments_on_call(
    span_exporter, instrument_no_content
) -> None:
    client = _observed_client([])
    with client.messages.with_streaming_response.create(
        model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
    ) as raw_response:
        with pytest.raises(TypeError, match="bogus"):
            raw_response.http_response.iter_raw(bogus=1)
    client.close()


@pytest.mark.asyncio
async def test_async_messages_raw_body_aiter_raw_rejects_bad_arguments_on_call(
    span_exporter, instrument_no_content
) -> None:
    client = _async_observed_client([])
    async with client.messages.with_streaming_response.create(
        model=_MODEL, max_tokens=100, messages=_MESSAGES, stream=True
    ) as raw_response:
        with pytest.raises(TypeError, match="bogus"):
            raw_response.http_response.aiter_raw(bogus=1)
    await client.close()


def test_sync_messages_stream_close_error_propagates(
    tracer_provider, span_exporter, instrument_no_content
) -> None:
    """A stream whose transport fails to close fails the span and re-raises."""
    client = _observed_client([], body=_FailingCloseSSE)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(RuntimeError, match="stream close failed"):
            with client.messages.stream(
                model=_MODEL, max_tokens=100, messages=_MESSAGES
            ) as stream:
                assert next(stream.text_stream) == _SSE_TEXT
                assert _is_current(caller)
        assert _is_current(caller)
    client.close()

    chat = _chat_span(span_exporter)
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert chat.attributes["error.type"] == "RuntimeError"
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_1"


@pytest.mark.asyncio
async def test_async_messages_stream_close_error_propagates(
    tracer_provider, span_exporter, instrument_no_content
) -> None:
    client = _async_observed_client([], body=_AsyncFailingCloseSSE)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(RuntimeError, match="stream close failed"):
            async with client.messages.stream(
                model=_MODEL, max_tokens=100, messages=_MESSAGES
            ) as stream:
                assert await anext(stream.text_stream) == _SSE_TEXT
                assert _is_current(caller)
        assert _is_current(caller)
    await client.close()

    chat = _chat_span(span_exporter)
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert chat.attributes["error.type"] == "RuntimeError"
    assert chat.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_1"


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


def _assert_partial_output(chat: Any, mode: ContentCapturingMode) -> None:
    assert chat.attributes is not None
    if mode is ContentCapturingMode.SPAN_ONLY:
        (message,) = get_content_attribute(
            chat.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        )
        assert message["role"] == "assistant"
        assert message["parts"] == [{"type": "text", "content": _SSE_TEXT}]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in chat.attributes


@pytest.mark.parametrize("consumer", list(_SYNC_CONSUMERS))
def test_sync_messages_stream_helper_failure_after_text_keeps_partial_output(
    span_exporter, instrument_content_capture, consumer
) -> None:
    client = _observed_client([], _FAIL_AFTER_TEXT)
    with client.messages.stream(
        model=_MODEL, max_tokens=100, messages=_MESSAGES
    ) as stream:
        with pytest.raises(ConnectionError, match="dropped"):
            _SYNC_CONSUMERS[consumer](stream)
    client.close()

    (chat,) = span_exporter.get_finished_spans()
    _assert_dropped_connection(chat)
    _assert_partial_output(chat, instrument_content_capture)


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", list(_ASYNC_CONSUMERS))
async def test_async_messages_stream_helper_failure_after_text_keeps_partial_output(
    span_exporter, instrument_content_capture, consumer
) -> None:
    client = _async_observed_client([], _FAIL_AFTER_TEXT)
    async with client.messages.stream(
        model=_MODEL, max_tokens=100, messages=_MESSAGES
    ) as stream:
        with pytest.raises(ConnectionError, match="dropped"):
            await _ASYNC_CONSUMERS[consumer](stream)
    await client.close()

    (chat,) = span_exporter.get_finished_spans()
    _assert_dropped_connection(chat)
    _assert_partial_output(chat, instrument_content_capture)


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream_api_error")
def test_sync_messages_stream_open_error_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    anthropic_client,
    instrument_no_content,
    caplog,
):
    """An SDK error opening the stream fails the span under the caller's span."""
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(NotFoundError):
            with anthropic_client.messages.stream(
                model="invalid-model-name",
                max_tokens=100,
                messages=_MESSAGES,
            ) as stream:
                list(stream)
        assert _is_current(caller)
    chat = _assert_chat_under_caller(
        span_exporter, caller, caplog, request_model="invalid-model-name"
    )
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert "NotFoundError" in chat.attributes["error.type"]


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream_api_error")
async def test_async_messages_stream_open_error_keeps_caller_span_current(
    tracer_provider,
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    caplog,
):
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(NotFoundError):
            async with async_anthropic_client.messages.stream(
                model="invalid-model-name",
                max_tokens=100,
                messages=_MESSAGES,
            ) as stream:
                async for _ in stream:
                    pass
        assert _is_current(caller)
    chat = _assert_chat_under_caller(
        span_exporter, caller, caplog, request_model="invalid-model-name"
    )
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert "NotFoundError" in chat.attributes["error.type"]


# --- final-message helpers on a successful response --------------------------

_TOOL_USE_SSE = b"".join(
    [
        _SSE_CHUNKS[0],
        _sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {},
                },
            },
        ),
        _sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": "{}"},
            },
        ),
        _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 1},
            },
        ),
        _sse("message_stop", {"type": "message_stop"}),
    ]
)


def _tool_use_response(request: Any) -> Any:
    return _http_lib.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_TOOL_USE_SSE,
    )


def _assert_tool_use_span_succeeded(span_exporter) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is not trace.StatusCode.ERROR
    assert span.attributes is not None
    assert "error.type" not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )


def test_sync_get_final_text_without_text_block_keeps_the_span_ok(
    span_exporter, instrument_no_content
) -> None:
    """The SDK's usage error on a drained, successful stream is the caller's."""
    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.Client(
            transport=_http_lib.MockTransport(_tool_use_response)
        ),
    )
    with client.messages.stream(
        model=_MODEL, max_tokens=100, messages=_MESSAGES
    ) as stream:
        with pytest.raises(RuntimeError, match="text`? (content )?block"):
            stream.get_final_text()
    client.close()

    _assert_tool_use_span_succeeded(span_exporter)


@pytest.mark.asyncio
async def test_async_get_final_text_without_text_block_keeps_the_span_ok(
    span_exporter, instrument_no_content
) -> None:
    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(_tool_use_response)
        ),
    )
    async with client.messages.stream(
        model=_MODEL, max_tokens=100, messages=_MESSAGES
    ) as stream:
        with pytest.raises(RuntimeError, match="text`? (content )?block"):
            await stream.get_final_text()
    await client.close()

    _assert_tool_use_span_succeeded(span_exporter)


# --- raw response, public error paths ----------------------------------------


class _ContextRecordingHook:
    """Completion hook that records the span finalization runs under."""

    def __init__(self) -> None:
        self.contexts: list[trace.SpanContext] = []

    def on_completion(self, **kwargs: Any) -> None:
        self.contexts.append(trace.get_current_span().get_span_context())


@pytest.fixture
def instrument_with_hook(
    tracer_provider, logger_provider, meter_provider
) -> Any:
    """Instrument with a completion hook that records its span."""
    hook = _ContextRecordingHook()
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
        completion_hook=hook,
    ):
        yield hook


def _assert_hook_ran_under(hook: _ContextRecordingHook, span: Any) -> None:
    assert hook.contexts
    assert all(
        span_context == span.get_span_context()
        for span_context in hook.contexts
    )


def _assert_raw_response_caller_error(
    span_exporter, caller: Any, hook: _ContextRecordingHook
) -> None:
    (chat,) = [
        s for s in span_exporter.get_finished_spans() if s.name != "caller"
    ]
    assert chat.status.status_code is trace.StatusCode.ERROR
    assert chat.attributes is not None
    assert chat.attributes["error.type"] == "RuntimeError"
    assert chat.parent is not None
    assert chat.parent.span_id == caller.get_span_context().span_id
    _assert_hook_ran_under(hook, chat)


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_streaming_response_error_before_parse_fails_the_span(
    tracer_provider, span_exporter, anthropic_client, instrument_with_hook
) -> None:
    """A caller error inside the response block fails the span."""
    before = context.get_current()
    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError, match="caller failed"):
        with tracer.start_as_current_span("caller") as caller:
            with anthropic_client.messages.with_streaming_response.create(
                model=_MODEL,
                max_tokens=100,
                messages=_MESSAGES,
                stream=True,
            ):
                assert _is_current(caller)
                raise RuntimeError("caller failed")
    assert context.get_current() is before
    _assert_raw_response_caller_error(
        span_exporter, caller, instrument_with_hook
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_streaming_response_error_after_parse_fails_the_span(
    tracer_provider, span_exporter, anthropic_client, instrument_with_hook
) -> None:
    """A caller error after ``parse()`` fails the stream's span."""
    before = context.get_current()
    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError, match="caller failed"):
        with tracer.start_as_current_span("caller") as caller:
            with anthropic_client.messages.with_streaming_response.create(
                model=_MODEL,
                max_tokens=100,
                messages=_MESSAGES,
                stream=True,
            ) as raw_response:
                assert isinstance(raw_response.parse(), MessagesStreamWrapper)
                assert _is_current(caller)
                raise RuntimeError("caller failed")
    assert context.get_current() is before
    _assert_raw_response_caller_error(
        span_exporter, caller, instrument_with_hook
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
async def test_async_streaming_response_error_before_parse_fails_the_span(
    tracer_provider,
    span_exporter,
    async_anthropic_client,
    instrument_with_hook,
) -> None:
    before = context.get_current()
    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError, match="caller failed"):
        with tracer.start_as_current_span("caller") as caller:
            async with (
                async_anthropic_client.messages.with_streaming_response.create(
                    model=_MODEL,
                    max_tokens=100,
                    messages=_MESSAGES,
                    stream=True,
                )
            ):
                assert _is_current(caller)
                raise RuntimeError("caller failed")
    assert context.get_current() is before
    _assert_raw_response_caller_error(
        span_exporter, caller, instrument_with_hook
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
async def test_async_streaming_response_error_after_parse_fails_the_span(
    tracer_provider,
    span_exporter,
    async_anthropic_client,
    instrument_with_hook,
) -> None:
    before = context.get_current()
    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError, match="caller failed"):
        with tracer.start_as_current_span("caller") as caller:
            async with (
                async_anthropic_client.messages.with_streaming_response.create(
                    model=_MODEL,
                    max_tokens=100,
                    messages=_MESSAGES,
                    stream=True,
                )
            ) as raw_response:
                stream = raw_response.parse()
                if inspect.isawaitable(stream):
                    stream = await stream
                assert isinstance(stream, AsyncMessagesStreamWrapper)
                assert _is_current(caller)
                raise RuntimeError("caller failed")
    assert context.get_current() is before
    _assert_raw_response_caller_error(
        span_exporter, caller, instrument_with_hook
    )
