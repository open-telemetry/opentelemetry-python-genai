# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Transport tests for google-genai raw and streaming responses."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

try:
    import httpx
except ImportError:
    import httpx2 as httpx
import pytest
from google.genai import Client
from google.genai.types import HttpOptions

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import error_attributes as ErrorAttributes
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode

if not _HAS_INTERACTIONS:
    pytest.skip("This SDK has no Interactions API", allow_module_level=True)


def _sse_body(
    interaction_id: str = "int_stream_1",
    *,
    partial_only: bool = False,
) -> bytes:
    events: list[dict[str, Any]] = [
        {
            "event_type": "interaction.created",
            "interaction": {
                "id": interaction_id,
                "object": "interaction",
                "model": "gemini-2.5-flash",
                "status": "in_progress",
            },
        },
        {
            "event_type": "step.start",
            "index": 0,
            "step": {"type": "model_output"},
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Hello stream"},
        },
        {
            "event_type": "step.stop",
            "index": 0,
        },
    ]
    if not partial_only:
        events.append(
            {
                "event_type": "interaction.completed",
                "interaction": {
                    "id": interaction_id,
                    "object": "interaction",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "usage": {
                        "total_input_tokens": 6,
                        "total_output_tokens": 4,
                    },
                },
            }
        )
    sse = "".join(
        f"event: {ev['event_type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
    )
    if not partial_only:
        sse += "event: done\ndata: [DONE]\n\n"
    return sse.encode()


class _ChunkedByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(
        self,
        payload: bytes,
        *,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._payload = payload
        self._error = error
        self._delay_seconds = delay_seconds

    def __iter__(self) -> Iterator[bytes]:
        if self._payload:
            yield self._payload
        if self._error is not None:
            raise self._error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._delay_seconds:
            await asyncio.sleep(self._delay_seconds)
        if self._payload:
            yield self._payload
        if self._error is not None:
            raise self._error


class _FakeTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    def __init__(
        self,
        *,
        stream_error: BaseException | None = None,
        read_error: BaseException | None = None,
        malformed_json: bool = False,
        delay_seconds: float = 0.0,
    ) -> None:
        self._stream_error = stream_error
        self._read_error = read_error
        self._malformed_json = malformed_json
        self._delay_seconds = delay_seconds

    def _stream_response(self, interaction_id: str) -> httpx.Response:
        payload = _sse_body(
            interaction_id, partial_only=self._stream_error is not None
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkedByteStream(
                payload,
                error=self._stream_error,
                delay_seconds=self._delay_seconds,
            ),
        )

    def _buffered_response(self, payload: bytes) -> httpx.Response:
        if self._read_error is not None or self._delay_seconds:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=_ChunkedByteStream(
                    payload if self._read_error is None else b"",
                    error=self._read_error,
                    delay_seconds=self._delay_seconds,
                ),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=_ChunkedByteStream(payload),
        )

    def _respond(self, request: httpx.Request) -> httpx.Response:
        if (
            request.url.path.endswith("/interactions")
            and request.method == "POST"
        ):
            body = json.loads(request.content or b"{}")
            if body.get("stream"):
                return self._stream_response("int_stream_1")
            if self._malformed_json:
                return self._buffered_response(b"{not-valid-json")
            payload = json.dumps(
                {
                    "id": "int_sync_1",
                    "object": "interaction",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "outputs": [{"type": "text", "text": "Hello sync"}],
                    "usage": {
                        "total_input_tokens": 7,
                        "total_output_tokens": 3,
                    },
                }
            ).encode()
            return self._buffered_response(payload)

        if request.url.path.endswith("/interactions/int_get_1"):
            if "stream=true" in str(request.url.query):
                return self._stream_response("int_get_1")
            if self._malformed_json:
                return self._buffered_response(b"{not-valid-json")
            payload = json.dumps(
                {
                    "id": "int_get_1",
                    "object": "interaction",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "outputs": [{"type": "text", "text": "Fetched output"}],
                }
            ).encode()
            return self._buffered_response(payload)
        return httpx.Response(404)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._respond(request)

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        return self._respond(request)


@pytest.fixture
def instrumented(
    content_capture: ContentCapturingMode,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> Iterator[ContentCapturingMode]:
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        yield content_capture


@pytest.fixture
def instrumented_no_content(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> Iterator[None]:
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ):
        yield


def _sync_client(transport: _FakeTransport) -> Client:
    return Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_client=httpx.Client(transport=transport)
        ),
    )


def _async_client(transport: _FakeTransport) -> Client:
    return Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=transport)
        ),
    )


def _assert_streamed_content(
    attrs: Any,
    content_mode: ContentCapturingMode,
    expected_text: str,
) -> None:
    if content_mode == ContentCapturingMode.NO_CONTENT:
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in attrs
        return

    output = get_content_attribute(attrs, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    text = "".join(
        part["content"]
        for message in output
        for part in message["parts"]
        if part["type"] == "text"
    )
    assert text == expected_text


def _expected_error_type(exc: BaseException) -> str:
    if isinstance(status_code := getattr(exc, "status_code", None), int):
        return str(status_code)
    cls = type(exc)
    if cls.__module__ == "builtins":
        return cls.__name__
    return f"{cls.__module__}.{cls.__qualname__}"


@pytest.mark.parametrize("accessor", ["raw", "streaming"])
def test_sync_create_streaming_raw_response_captures_telemetry(
    instrumented: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    accessor: str,
) -> None:
    with _sync_client(_FakeTransport()) as client:
        if accessor == "raw":
            raw = client.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            assert len(span_exporter.get_finished_spans()) == 0
            stream = raw.parse()
            assert raw.parse() is stream
            events = list(stream)
        else:
            with client.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            ) as raw:
                assert len(span_exporter.get_finished_spans()) == 0
                events = list(raw.parse())

    assert len(events) == 5
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_stream_1"
    assert "gen_ai.response.time_to_first_chunk" in attrs
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    _assert_streamed_content(attrs, instrumented, "Hello stream")


@pytest.mark.asyncio
@pytest.mark.parametrize("accessor", ["raw", "streaming"])
async def test_async_create_streaming_raw_response_captures_telemetry(
    instrumented: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    accessor: str,
) -> None:
    with _async_client(_FakeTransport()) as client:
        if accessor == "raw":
            raw = await client.aio.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            assert len(span_exporter.get_finished_spans()) == 0
            stream = await raw.parse()
            assert await raw.parse() is stream
            events = [ev async for ev in stream]
        else:
            async with client.aio.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            ) as raw:
                assert len(span_exporter.get_finished_spans()) == 0
                stream = await raw.parse()
                events = [ev async for ev in stream]

    assert len(events) == 5
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_stream_1"
    assert "gen_ai.response.time_to_first_chunk" in attrs
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    _assert_streamed_content(attrs, instrumented, "Hello stream")


@pytest.mark.parametrize("accessor", ["raw", "streaming"])
def test_sync_get_streaming_raw_response_captures_telemetry(
    instrumented: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    accessor: str,
) -> None:
    with _sync_client(_FakeTransport()) as client:
        if accessor == "raw":
            raw = client.interactions.with_raw_response.get(
                "int_get_1", stream=True
            )
            assert len(span_exporter.get_finished_spans()) == 0
            events = list(raw.parse())
        else:
            with client.interactions.with_streaming_response.get(
                "int_get_1", stream=True
            ) as raw:
                assert len(span_exporter.get_finished_spans()) == 0
                events = list(raw.parse())

    assert len(events) == 5
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"
    assert attrs["gen_ai.response.status"] == "completed"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    _assert_streamed_content(attrs, instrumented, "Hello stream")


@pytest.mark.asyncio
@pytest.mark.parametrize("accessor", ["raw", "streaming"])
async def test_async_get_streaming_raw_response_captures_telemetry(
    instrumented: ContentCapturingMode,
    span_exporter: InMemorySpanExporter,
    accessor: str,
) -> None:
    with _async_client(_FakeTransport()) as client:
        if accessor == "raw":
            raw = await client.aio.interactions.with_raw_response.get(
                "int_get_1", stream=True
            )
            assert len(span_exporter.get_finished_spans()) == 0
            stream = await raw.parse()
            events = [ev async for ev in stream]
        else:
            async with client.aio.interactions.with_streaming_response.get(
                "int_get_1", stream=True
            ) as raw:
                assert len(span_exporter.get_finished_spans()) == 0
                stream = await raw.parse()
                events = [ev async for ev in stream]

    assert len(events) == 5
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"
    assert attrs["gen_ai.response.status"] == "completed"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    _assert_streamed_content(attrs, instrumented, "Hello stream")


def test_sync_streaming_raw_response_abandoned_without_draining_closes_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
) -> None:
    with _sync_client(_FakeTransport()) as client:
        with client.interactions.with_streaming_response.create(
            model="gemini-2.5-flash", input="hi", stream=True
        ) as raw:
            stream = raw.parse()
            first = next(iter(stream))
            assert first.event_type == "interaction.created"
            assert len(span_exporter.get_finished_spans()) == 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert "gen_ai.response.time_to_first_chunk" in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "get"])
async def test_async_streaming_raw_response_closed_early_closes_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    operation: str,
) -> None:
    with _async_client(_FakeTransport()) as client:
        if operation == "create":
            async with client.aio.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            ) as raw:
                stream = await raw.parse()
                first = await anext(aiter(stream))
                assert first.event_type == "interaction.created"
                assert len(span_exporter.get_finished_spans()) == 0
        else:
            raw = await client.aio.interactions.with_raw_response.get(
                "int_get_1", stream=True
            )
            stream = await raw.parse()
            first = await anext(aiter(stream))
            assert first.event_type == "interaction.created"
            assert len(span_exporter.get_finished_spans()) == 0
            await raw.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    if operation == "create":
        assert "gen_ai.response.time_to_first_chunk" in attrs
    else:
        assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.parametrize("operation", ["create", "get"])
def test_sync_streaming_raw_response_mid_stream_error_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    operation: str,
) -> None:
    transport = _FakeTransport(
        stream_error=httpx.RemoteProtocolError("mid-stream disconnect")
    )
    with _sync_client(transport) as client:
        with pytest.raises(Exception, match="mid-stream disconnect") as exc_info:
            with (
                client.interactions.with_streaming_response.create(
                    model="gemini-2.5-flash", input="hi", stream=True
                )
                if operation == "create"
                else client.interactions.with_streaming_response.get(
                    "int_get_1", stream=True
                )
            ) as raw:
                for _ in raw.parse():
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == _expected_error_type(
        exc_info.value
    )
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    if operation == "get":
        assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "get"])
async def test_async_streaming_raw_response_mid_stream_error_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    operation: str,
) -> None:
    transport = _FakeTransport(
        stream_error=httpx.RemoteProtocolError("mid-stream disconnect")
    )
    with _async_client(transport) as client:
        with pytest.raises(Exception, match="mid-stream disconnect") as exc_info:
            async with (
                client.aio.interactions.with_streaming_response.create(
                    model="gemini-2.5-flash", input="hi", stream=True
                )
                if operation == "create"
                else client.aio.interactions.with_streaming_response.get(
                    "int_get_1", stream=True
                )
            ) as raw:
                stream = await raw.parse()
                async for _ in stream:
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == _expected_error_type(
        exc_info.value
    )
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    if operation == "get":
        assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.parametrize("operation", ["create", "get"])
@pytest.mark.parametrize("after_parse", [False, True])
def test_sync_streaming_raw_response_caller_error_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    operation: str,
    after_parse: bool,
) -> None:
    with _sync_client(_FakeTransport()) as client:
        with pytest.raises(RuntimeError, match="caller boom"):
            with (
                client.interactions.with_streaming_response.create(
                    model="gemini-2.5-flash", input="hi", stream=True
                )
                if operation == "create"
                else client.interactions.with_streaming_response.get(
                    "int_get_1", stream=True
                )
            ) as raw:
                if after_parse:
                    stream = raw.parse()
                    next(iter(stream))
                raise RuntimeError("caller boom")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    if operation == "get":
        assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "get"])
@pytest.mark.parametrize("after_parse", [False, True])
async def test_async_streaming_raw_response_caller_error_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    operation: str,
    after_parse: bool,
) -> None:
    with _async_client(_FakeTransport()) as client:
        with pytest.raises(RuntimeError, match="caller boom"):
            async with (
                client.aio.interactions.with_streaming_response.create(
                    model="gemini-2.5-flash", input="hi", stream=True
                )
                if operation == "create"
                else client.aio.interactions.with_streaming_response.get(
                    "int_get_1", stream=True
                )
            ) as raw:
                if after_parse:
                    stream = await raw.parse()
                    await anext(aiter(stream))
                raise RuntimeError("caller boom")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    if operation == "get":
        assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_direct_http_read_finalizes_span_with_response_attributes(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    if asynchronous:
        with _async_client(_FakeTransport()) as client:
            async with client.aio.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi"
            ) as raw:
                await raw.http_response.aread()
                assert len(span_exporter.get_finished_spans()) == 1
                parsed = await raw.parse()
                assert parsed.id == "int_sync_1"
    else:
        with _sync_client(_FakeTransport()) as client:
            with client.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi"
            ) as raw:
                raw.http_response.read()
                assert len(span_exporter.get_finished_spans()) == 1
                parsed = raw.parse()
                assert parsed.id == "int_sync_1"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_sync_1"
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("via_parse", [False, True])
async def test_read_error_fails_span_once(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
    via_parse: bool,
) -> None:
    transport = _FakeTransport(
        read_error=httpx.RemoteProtocolError("body read failed")
    )
    if asynchronous:
        with _async_client(transport) as client:
            with pytest.raises(
                Exception, match="body read failed"
            ) as exc_info:
                async with client.aio.interactions.with_streaming_response.get(
                    "int_get_1"
                ) as raw:
                    if via_parse:
                        await raw.parse()
                    else:
                        await raw.http_response.aread()
    else:
        with _sync_client(transport) as client:
            with pytest.raises(
                Exception, match="body read failed"
            ) as exc_info:
                with client.interactions.with_streaming_response.get(
                    "int_get_1"
                ) as raw:
                    if via_parse:
                        raw.parse()
                    else:
                        raw.http_response.read()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    expected = (
        exc_info.value.__cause__
        if via_parse and exc_info.value.__cause__ is not None
        else exc_info.value
    )
    assert attrs[ErrorAttributes.ERROR_TYPE] == _expected_error_type(expected)
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_get_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_parse_error_on_malformed_body_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    transport = _FakeTransport(malformed_json=True)
    if asynchronous:
        with _async_client(transport) as client:
            with pytest.raises(Exception) as exc_info:
                async with (
                    client.aio.interactions.with_streaming_response.create(
                        model="gemini-2.5-flash", input="hi"
                    )
                ) as raw:
                    await raw.parse()
    else:
        with _sync_client(transport) as client:
            with pytest.raises(Exception) as exc_info:
                with client.interactions.with_streaming_response.create(
                    model="gemini-2.5-flash", input="hi"
                ) as raw:
                    raw.parse()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == _expected_error_type(
        exc_info.value
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["parse", "aread"])
async def test_async_cancellation_during_parse_or_read_fails_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    method: str,
) -> None:
    transport = _FakeTransport(delay_seconds=5.0)
    with _async_client(transport) as client:
        async with client.aio.interactions.with_streaming_response.create(
            model="gemini-2.5-flash", input="hi"
        ) as raw:
            task = asyncio.create_task(
                raw.parse() if method == "parse" else raw.http_response.aread()
            )
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert (
        attrs[ErrorAttributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_parse_cast_validation_error_does_not_leak_span(
    instrumented_no_content: None,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    if asynchronous:
        with _async_client(_FakeTransport()) as client:
            raw = await client.aio.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            with pytest.raises(TypeError):
                await raw.parse(to=int)
    else:
        with _sync_client(_FakeTransport()) as client:
            raw = client.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            with pytest.raises(TypeError):
                raw.parse(to=int)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes
    assert attrs is not None
    assert attrs[ErrorAttributes.ERROR_TYPE] == "TypeError"
