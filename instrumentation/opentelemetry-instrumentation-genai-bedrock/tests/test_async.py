# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import contextlib
import gc
import io
import json
import os
import struct
import zlib
from typing import Any

import aiobotocore
import aiobotocore.session
import pytest
import pytest_asyncio
from aiobotocore.awsrequest import AioAWSResponse
from aiobotocore.eventstream import AioEventStream
from aiobotocore.response import StreamingBody as AioStreamingBody
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from opentelemetry import context, trace
from opentelemetry.instrumentation.genai.bedrock.patch import (
    patch_bedrock,
    unpatch_bedrock,
)
from opentelemetry.instrumentation.genai.bedrock.stream import (
    AsyncBedrockConverseStreamWrapper,
    AsyncBedrockInvokeModelStreamWrapper,
    AsyncBedrockStreamingBodyWrapper,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler

from .bedrock_bodies import (
    ANTHROPIC_MODEL_ID,
    ANTHROPIC_REQUEST,
    LLAMA_MODEL_ID,
    LLAMA_REQUEST,
    TITAN_MODEL_ID,
    TITAN_REQUEST,
)

MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"
NOVA_MODEL_ID = "amazon.nova-micro-v1:0"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v1"


def _anthropic_body(text: str = "Hi", inp: int = 15, out: int = 7) -> bytes:
    return json.dumps(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": inp, "output_tokens": out},
        }
    ).encode("utf-8")


class _FakeHTTPContent:
    """Stands in for the aiohttp payload behind a real streaming body."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    async def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def at_eof(self) -> bool:
        return self._pos >= len(self._data)


class _RecordingHTTPContent(_FakeHTTPContent):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.seen: list[int] = []

    async def read(self, n: int = -1) -> bytes:
        self.seen.append(trace.get_current_span().get_span_context().span_id)
        return await super().read(n)


class _FakeHTTPResponse:
    """Transport-level stand-in so tests exercise the SDK's real body class.

    Only the socket is faked: the object handed to the instrumentation is a
    genuine aiobotocore streaming body, so its read/iteration contract is the
    one under test.
    """

    def __init__(
        self, data: bytes, observed_close: list[Any] | None = None
    ) -> None:
        self.content = _FakeHTTPContent(data)
        self.url = "https://bedrock-runtime.us-east-1.amazonaws.com/"
        self.closed = False
        self._observed_close = observed_close

    def at_eof(self) -> bool:
        return self.content.at_eof()

    def close(self) -> None:
        if self._observed_close is not None:
            self._observed_close.append(trace.get_current_span())
        self.closed = True

    async def __aenter__(self) -> _FakeHTTPResponse:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        self.close()


def _streaming_body(data: bytes | None = None) -> AioStreamingBody:
    payload = _anthropic_body() if data is None else data
    return AioStreamingBody(_FakeHTTPResponse(payload), len(payload))


class _MockAsyncEventStream:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> _MockAsyncEventStream:
        self._iter = iter(self._events)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class _RawAsyncEventStreamContent:
    def __init__(self, frames: list[bytes], observed: list[int]) -> None:
        self._frames = frames
        self._observed = observed

    async def iter_chunks(self):
        for frame in self._frames:
            self._observed.append(
                trace.get_current_span().get_span_context().span_id
            )
            yield frame, True


class _RawAsyncEventStreamBody:
    """Raw response body backing a real aiobotocore AioEventStream."""

    def __init__(
        self,
        frames: list[bytes],
        observed: list[int],
        close_observed: list[int],
    ) -> None:
        self.content = _RawAsyncEventStreamContent(frames, observed)
        self.closed = False
        self._close_observed = close_observed

    def close(self) -> None:
        self._close_observed.append(
            trace.get_current_span().get_span_context().span_id
        )
        self.closed = True


def _encode_async_eventstream_event(
    event_type: str, payload: dict[str, Any]
) -> bytes:
    def encode_bytes(value: Any) -> str:
        if isinstance(value, bytes):
            return base64.b64encode(value).decode("ascii")
        raise TypeError(
            f"unsupported eventstream payload value: {type(value)}"
        )

    def header(name: str, value: str) -> bytes:
        name_bytes = name.encode("utf-8")
        value_bytes = value.encode("utf-8")
        return (
            struct.pack("!B", len(name_bytes))
            + name_bytes
            + struct.pack("!BH", 7, len(value_bytes))
            + value_bytes
        )

    headers = (
        header(":event-type", event_type)
        + header(":content-type", "application/json")
        + header(":message-type", "event")
    )
    body = json.dumps(payload, default=encode_bytes).encode("utf-8")
    total_length = 12 + len(headers) + len(body) + 4
    prelude = struct.pack("!II", total_length, len(headers))
    message = prelude + struct.pack("!I", zlib.crc32(prelude) & 0xFFFFFFFF)
    message += headers + body
    return message + struct.pack("!I", zlib.crc32(message) & 0xFFFFFFFF)


@contextlib.contextmanager
def _stub_raw_async_eventstream(
    client: Any,
    operation: str,
    events: list[tuple[str, dict[str, Any]]],
    observed: list[int],
    close_observed: list[int],
):
    raw_body = _RawAsyncEventStreamBody(
        [
            _encode_async_eventstream_event(event_type, payload)
            for event_type, payload in events
        ],
        observed,
        close_observed,
    )

    def respond(request: Any, **_kwargs: Any) -> AioAWSResponse:
        return AioAWSResponse(
            request.url,
            200,
            {"content-type": "application/vnd.amazon.eventstream"},
            raw_body,
        )

    event_name = f"before-send.bedrock-runtime.{operation}"
    client.meta.events.register(event_name, respond)
    try:
        yield raw_body
    finally:
        client.meta.events.unregister(event_name, respond)


class _FailingAsyncEventStream:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> _FailingAsyncEventStream:
        self._iter = iter(self._events)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            val = next(self._iter)
            if "fail" in val:
                raise RuntimeError("Stream read failure")
            return val
        except StopIteration:
            raise StopAsyncIteration


@pytest_asyncio.fixture
async def async_bedrock_client():
    """A real aiobotocore Bedrock runtime client."""
    session = aiobotocore.session.AioSession()
    async with session.create_client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    ) as client:
        yield client


def _stub(
    client: Any, operation: str, response: Any, **params: Any
) -> Stubber:
    stubber = Stubber(client)
    # Event streams and streaming bodies are not describable by the output
    # shape, so Stubber's response validation cannot accept them.
    stubber._validate_response = lambda *args, **kwargs: None
    stubber.add_response(
        operation, service_response=response, expected_params=params
    )
    return stubber


CONVERSE_RESPONSE = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [{"text": "Hello, async world!"}],
        }
    },
    "stopReason": "end_turn",
    "usage": {"inputTokens": 12, "outputTokens": 8},
}


@pytest.mark.asyncio
async def test_async_converse_success(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    with _stub(
        async_bedrock_client,
        "converse",
        CONVERSE_RESPONSE,
        modelId=NOVA_MODEL_ID,
        messages=messages,
    ):
        response = await async_bedrock_client.converse(
            modelId=NOVA_MODEL_ID, messages=messages
        )

    assert (
        response["output"]["message"]["content"][0]["text"]
        == "Hello, async world!"
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"chat {NOVA_MODEL_ID}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_enabled", [True, False])
async def test_async_converse_prompt_variables(
    capture_enabled: bool,
    async_bedrock_client,
    span_exporter,
    request: pytest.FixtureRequest,
) -> None:
    request.getfixturevalue(
        "instrument_with_content"
        if capture_enabled
        else "instrument_no_content"
    )
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    prompt_variables = {
        "user_name": {"text": "Alice"},
        "language": {"text": "French"},
    }
    with _stub(
        async_bedrock_client,
        "converse",
        CONVERSE_RESPONSE,
        modelId=NOVA_MODEL_ID,
        messages=messages,
        promptVariables=prompt_variables,
    ):
        await async_bedrock_client.converse(
            modelId=NOVA_MODEL_ID,
            messages=messages,
            promptVariables=prompt_variables,
        )

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert not any(k.startswith("gen_ai.prompt.variable.") for k in attrs)
    if capture_enabled:
        assert attrs["gen_ai.prompt.variables"] == {
            "user_name": "Alice",
            "language": "French",
        }
    else:
        assert "gen_ai.prompt.variables" not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_enabled", [True, False])
async def test_async_converse_stream_prompt_variables(
    capture_enabled: bool,
    async_bedrock_client,
    span_exporter,
    request: pytest.FixtureRequest,
) -> None:
    request.getfixturevalue(
        "instrument_with_content"
        if capture_enabled
        else "instrument_no_content"
    )
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    prompt_variables = {
        "user_name": {"text": "Alice"},
        "language": {"text": "French"},
    }
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": _MockAsyncEventStream(CONVERSE_STREAM_EVENTS)},
        modelId=NOVA_MODEL_ID,
        messages=messages,
        promptVariables=prompt_variables,
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID,
            messages=messages,
            promptVariables=prompt_variables,
        )
        chunks = [chunk async for chunk in response["stream"]]
        assert len(chunks) == len(CONVERSE_STREAM_EVENTS)

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert not any(k.startswith("gen_ai.prompt.variable.") for k in attrs)
    if capture_enabled:
        assert attrs["gen_ai.prompt.variables"] == {
            "user_name": "Alice",
            "language": "French",
        }
    else:
        assert "gen_ai.prompt.variables" not in attrs


@pytest.mark.asyncio
async def test_async_converse_client_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_bedrock_client)
    stubber.add_client_error(
        "converse",
        service_error_code="ValidationException",
        service_message="Invalid input",
        expected_params={"modelId": NOVA_MODEL_ID, "messages": []},
    )

    with stubber, pytest.raises(Exception):
        await async_bedrock_client.converse(modelId=NOVA_MODEL_ID, messages=[])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )


@pytest.mark.asyncio
async def test_async_converse_records_cancelled_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    async def _cancel(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError()

    async_bedrock_client._endpoint.make_request = _cancel

    with pytest.raises(asyncio.CancelledError):
        await async_bedrock_client.converse(modelId=NOVA_MODEL_ID, messages=[])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[ErrorAttributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )


class _Pending:
    def __await__(self):
        yield


@pytest.mark.asyncio
async def test_async_converse_closed_while_request_is_pending_fails_the_span(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    async def _pending(*_args: Any, **_kwargs: Any) -> Any:
        await _Pending()

    async_bedrock_client._endpoint.make_request = _pending

    coro = async_bedrock_client.converse(modelId=NOVA_MODEL_ID, messages=[])
    coro.send(None)
    coro.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == trace.StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "GeneratorExit"


CONVERSE_STREAM_EVENTS = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
    {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {"text": "Async "},
        }
    },
    {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {"text": "stream!"},
        }
    },
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {"messageStop": {"stopReason": "end_turn"}},
    {
        "metadata": {
            "usage": {
                "inputTokens": 10,
                "outputTokens": 5,
                "cacheReadInputTokens": 2,
                "cacheWriteInputTokens": 1,
            }
        }
    },
]


@pytest.mark.asyncio
async def test_async_converse_stream_success(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": _MockAsyncEventStream(CONVERSE_STREAM_EVENTS)},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )

        assert isinstance(
            response["stream"], AsyncBedrockConverseStreamWrapper
        )
        chunks = [chunk async for chunk in response["stream"]]
        assert len(chunks) == len(CONVERSE_STREAM_EVENTS)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # inputTokens (10) excludes the cached tokens: 10 + 2 read + 1 written
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]
        == 2
    )
    assert span.attributes["gen_ai.usage.cache_write.input_tokens"] == 1
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
async def test_async_converse_stream_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """A stream-side failure raised by the SDK mid-iteration."""
    events = [{"messageStart": {"role": "assistant"}}, {"fail": True}]
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": _FailingAsyncEventStream(events)},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        with pytest.raises(RuntimeError, match="Stream read failure"):
            async for _ in response["stream"]:
                pass

        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_async_converse_stream_caller_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": _MockAsyncEventStream(CONVERSE_STREAM_EVENTS)},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        with pytest.raises(ValueError, match="caller error"):
            with contextlib.closing(response["stream"]) as stream:
                async for _ in stream:
                    assert trace.get_current_span() is trace.INVALID_SPAN
                    raise ValueError("caller error")

        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
async def test_async_converse_stream_dropped_without_close(
    caller_raises: bool,
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": _MockAsyncEventStream(CONVERSE_STREAM_EVENTS)},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        stream = (
            await async_bedrock_client.converse_stream(
                modelId=NOVA_MODEL_ID, messages=[]
            )
        )["stream"]
        with (
            pytest.raises(ValueError, match="caller error")
            if caller_raises
            else contextlib.nullcontext()
        ):
            async for _ in stream:
                if caller_raises:
                    raise ValueError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    assert not trace.get_current_span().get_span_context().is_valid
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "_OTHER"


@pytest.mark.asyncio
async def test_async_converse_stream_closing_success(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    mock_stream = _MockAsyncEventStream(CONVERSE_STREAM_EVENTS)
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": mock_stream},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        with contextlib.closing(response["stream"]) as stream:
            chunks = []
            async for chunk in stream:
                assert trace.get_current_span() is trace.INVALID_SPAN
                chunks.append(chunk)
            assert len(chunks) == len(CONVERSE_STREAM_EVENTS)

    assert trace.get_current_span() is trace.INVALID_SPAN
    assert mock_stream.closed
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13


@pytest.mark.asyncio
async def test_async_invoke_model_records_cancelled_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    async def _cancel(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError()

    async_bedrock_client._endpoint.make_request = _cancel

    with pytest.raises(asyncio.CancelledError):
        await async_bedrock_client.invoke_model(modelId=MODEL_ID, body="{}")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[ErrorAttributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )


@pytest.mark.asyncio
async def test_async_invoke_model_lazy_read(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Async invoke response")
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        # The span stays open until the caller drains the body.
        assert len(span_exporter.get_finished_spans()) == 0
        assert isinstance(response["body"], AsyncBedrockStreamingBodyWrapper)

        assert await response["body"].read() == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
async def test_async_invoke_model_read_in_task_restores_context(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
    tracer_provider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A read consumed in another asyncio task restores that task's context."""
    body_content = _anthropic_body("Async invoke response")
    raw_response = _FakeHTTPResponse(body_content)
    content = _RecordingHTTPContent(body_content)
    raw_response.content = content

    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": AioStreamingBody(raw_response, len(body_content)),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        tracer = tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("caller") as caller_span:

            async def consume() -> bytes:
                before = context.get_current()
                assert context.get_current() is before
                data = await response["body"].read()
                # asyncio.create_task() copies the context, so an assertion in
                # the parent cannot observe an invocation left current inside
                # this task. Check the restoration where the read happened.
                assert context.get_current() is before
                return data

            assert await asyncio.create_task(consume()) == body_content
            assert trace.get_current_span() is caller_span

    assert "Failed to detach context" not in caplog.text
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    chat_spans = [s for s in spans if s.name == f"chat {MODEL_ID}"]
    assert len(chat_spans) == 1
    (chat_span,) = chat_spans
    assert {s.name for s in spans} == {"caller", f"chat {MODEL_ID}"}
    assert content.seen
    assert set(content.seen) == {chat_span.context.span_id}


@pytest.mark.asyncio
async def test_async_invoke_model_read_keeps_caller_span_for_suppressed_invocation(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
    tracer_provider,
) -> None:
    """A suppressed invocation must not be reactivated around a later read.

    An inner ``invoke_model`` started inside another inference is suppressed
    (it never attached itself). The outer invocation is stopped before the
    caller drains the body, so activating the inner invocation would
    reinstate the ended outer span instead of the caller's current one.
    """
    body_content = _anthropic_body("Async invoke response")
    raw_response = _FakeHTTPResponse(body_content)
    content = _RecordingHTTPContent(body_content)
    raw_response.content = content

    outer_handler = TelemetryHandler(tracer_provider=tracer_provider)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": AioStreamingBody(raw_response, len(body_content)),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        with outer_handler.inference(
            provider="aws.bedrock", request_model="outer-model"
        ):
            response = await async_bedrock_client.invoke_model(
                modelId=MODEL_ID, body="{}"
            )
            assert isinstance(
                response["body"], AsyncBedrockStreamingBodyWrapper
            )

        tracer = tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("caller") as caller_span:
            assert await response["body"].read() == body_content
            assert trace.get_current_span() is caller_span

    assert content.seen
    assert set(content.seen) == {caller_span.get_span_context().span_id}
    assert sorted(s.name for s in span_exporter.get_finished_spans()) == [
        "caller",
        "chat outer-model",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_close", [True, False])
async def test_async_invoke_model_close_activates_invocation_span(
    async_close: bool,
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
    tracer_provider,
) -> None:
    """Transport cleanup runs under the chat span, then restores caller."""
    body_content = _anthropic_body("Async invoke response")
    observed_close: list[Any] = []
    raw_response = _FakeHTTPResponse(body_content, observed_close)

    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": AioStreamingBody(raw_response, len(body_content)),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        tracer = tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("caller") as caller_span:
            if async_close:
                await response["body"].aclose()
            else:
                response["body"].close()
            assert trace.get_current_span() is caller_span

    assert raw_response.closed
    chat_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == f"chat {MODEL_ID}"
    )
    assert observed_close
    assert all(
        span.get_span_context().span_id == chat_span.get_span_context().span_id
        for span in observed_close
    )
    assert (
        chat_span.get_span_context().span_id
        != caller_span.get_span_context().span_id
    )


@pytest.mark.asyncio
async def test_async_invoke_model_body_forwards_attributes(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """Non-instrumented attributes must reach the wrapped body unchanged."""
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        body = response["body"]

        assert body.tell() == 0
        assert await body.read() == body_content
        assert body.tell() == len(body_content)


@pytest.mark.asyncio
async def test_async_invoke_model_body_is_transparent_proxy(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """isinstance must still resolve to the SDK's own body type."""
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {"contentType": "application/json", "body": _streaming_body()},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        body = response["body"]

        assert isinstance(body, AioStreamingBody)
        await body.read()


@pytest.mark.asyncio
async def test_async_invoke_model_chunked_read(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Chunked", inp=5, out=3)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        chunks = []
        while True:
            chunk = await response["body"].read(20)
            if not chunk:
                break
            chunks.append(chunk)

        assert b"".join(chunks) == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5


@pytest.mark.asyncio
async def test_async_invoke_model_chunked_then_drain_read(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Chunked then drain", inp=18, out=4)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        first_chunk = await response["body"].read(20)
        assert len(first_chunk) == 20
        remainder = await response["body"].read()
        assert first_chunk + remainder == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 18
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4


@pytest.mark.asyncio
async def test_async_invoke_model_read_negative_amt(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Negative amt", inp=8, out=3)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        data = await response["body"].read(-1)
        assert data == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 8


@pytest.mark.asyncio
async def test_async_invoke_model_read_zero_amt(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Zero amt", inp=6, out=2)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        empty = await response["body"].read(0)
        assert empty == b""
        assert len(span_exporter.get_finished_spans()) == 0

        data = await response["body"].read()
        assert data == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6


@pytest.mark.asyncio
async def test_async_invoke_model_read_larger_than_content(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Larger", inp=12, out=5)
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        data = await response["body"].read(len(body_content) + 500)
        assert data == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12


@pytest.mark.asyncio
async def test_async_invoke_model_extract_error_does_not_fail_read(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    malformed_body = b"not valid json at all"
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(malformed_body),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        data = await response["body"].read()
        assert data == malformed_body

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1


@pytest.mark.asyncio
async def test_async_invoke_model_context_manager(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """`async with body as b` must bind the instrumented body, not the raw one."""
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        async with response["body"] as body:
            assert body is response["body"]
            assert trace.get_current_span() is trace.INVALID_SPAN
            assert await body.read() == body_content

        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
async def test_async_invoke_model_async_iteration(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        assert trace.get_current_span() is trace.INVALID_SPAN
        chunks = []
        async for chunk in response["body"]:
            assert trace.get_current_span() is trace.INVALID_SPAN
            chunks.append(chunk)
        assert b"".join(chunks) == body_content
        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15


@pytest.mark.asyncio
async def test_async_invoke_model_iter_chunks(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        chunks = [chunk async for chunk in response["body"].iter_chunks(16)]
        assert b"".join(chunks) == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15


@pytest.mark.asyncio
async def test_async_invoke_model_iter_lines(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        lines = [line async for line in response["body"].iter_lines()]
        assert b"".join(lines) == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15


@pytest.mark.asyncio
async def test_async_invoke_model_readinto(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body()
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )

        collected = bytearray()
        buffer = bytearray(32)
        while True:
            read = await response["body"].readinto(buffer)
            if read == 0:
                break
            collected.extend(buffer[:read])

        assert bytes(collected) == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15


INVOKE_MODEL_STREAM_EVENTS = [
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "message_start",
                    "message": {
                        "role": "assistant",
                        "usage": {
                            "input_tokens": 20,
                            "cache_read_input_tokens": 5,
                        },
                    },
                }
            ).encode()
        }
    },
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            ).encode()
        }
    },
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "text_delta",
                        "text": "Async streaming invoke",
                    },
                }
            ).encode()
        }
    },
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 8},
                }
            ).encode()
        }
    },
]


@pytest.mark.asyncio
async def test_async_invoke_model_stream_success(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub(
        async_bedrock_client,
        "invoke_model_with_response_stream",
        {"body": _MockAsyncEventStream(INVOKE_MODEL_STREAM_EVENTS)},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )
        assert trace.get_current_span() is trace.INVALID_SPAN

        assert isinstance(
            response["body"], AsyncBedrockInvokeModelStreamWrapper
        )
        chunks = []
        async for chunk in response["body"]:
            assert trace.get_current_span() is trace.INVALID_SPAN
            chunks.append(chunk)
        assert len(chunks) == len(INVOKE_MODEL_STREAM_EVENTS)
        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 25
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]
        == 5
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


NOVA_INVOKE_MODEL_STREAM_EVENTS = [
    {"chunk": {"bytes": json.dumps(chunk).encode()}}
    for chunk in [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockDelta": {
                "delta": {"text": "Checking "},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockDelta": {
                "delta": {"text": "the weather."},
                "contentBlockIndex": 1,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {
            "contentBlockStart": {
                "start": {
                    "toolUse": {"toolUseId": "tool-1", "name": "get_weather"}
                },
                "contentBlockIndex": 2,
            }
        },
        {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": '{"city": "Seoul"}'}},
                "contentBlockIndex": 2,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 2}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {"usage": {"inputTokens": 7, "outputTokens": 9}},
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 7,
                "outputTokenCount": 9,
            },
        },
    ]
]


async def _drain_nova_invoke_model_stream(client: Any) -> None:
    with _stub(
        client,
        "invoke_model_with_response_stream",
        {"body": _MockAsyncEventStream(NOVA_INVOKE_MODEL_STREAM_EVENTS)},
        modelId=NOVA_MODEL_ID,
        body="{}",
    ):
        response = await client.invoke_model_with_response_stream(
            modelId=NOVA_MODEL_ID, body="{}"
        )

        assert isinstance(
            response["body"], AsyncBedrockInvokeModelStreamWrapper
        )
        chunks = [chunk async for chunk in response["body"]]
        assert len(chunks) == len(NOVA_INVOKE_MODEL_STREAM_EVENTS)


@pytest.mark.asyncio
async def test_async_invoke_model_stream_nova_text_and_tool_call(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    await _drain_nova_invoke_model_stream(async_bedrock_client)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 9
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_msgs == (
        {
            "role": "assistant",
            "parts": (
                {"type": "text", "content": "Checking the weather."},
                {
                    "type": "tool_call",
                    "id": "tool-1",
                    "name": "get_weather",
                    "arguments": {"city": "Seoul"},
                },
            ),
            "finish_reason": "tool_call",
        },
    )


@pytest.mark.asyncio
async def test_async_invoke_model_stream_nova_no_content(
    async_bedrock_client,
    instrument_no_content,
    span_exporter,
    log_exporter,
) -> None:
    await _drain_nova_invoke_model_stream(async_bedrock_client)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 9
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    recorded = [str(value) for value in span.attributes.values()] + [
        str(log.log_record.body) for log in log_exporter.get_finished_logs()
    ]
    for value in recorded:
        assert "Checking" not in value
        assert "Seoul" not in value


@pytest.mark.asyncio
async def test_async_invoke_model_stream_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """A stream-side failure raised by the SDK mid-iteration."""
    events = [
        {"chunk": {"bytes": b'{"type":"message_start"}'}},
        {"fail": True},
    ]
    with _stub(
        async_bedrock_client,
        "invoke_model_with_response_stream",
        {"body": _FailingAsyncEventStream(events)},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        with pytest.raises(RuntimeError, match="Stream read failure"):
            async for _ in response["body"]:
                pass

        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_async_invoke_model_stream_caller_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    reads: list[int] = []
    closes: list[int] = []
    events = [
        ("chunk", event["chunk"]) for event in INVOKE_MODEL_STREAM_EVENTS
    ]
    with _stub_raw_async_eventstream(
        async_bedrock_client,
        "InvokeModelWithResponseStream",
        events,
        reads,
        closes,
    ) as raw_body:
        response = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )
        assert isinstance(response["body"].__wrapped__, AioEventStream)

        assert trace.get_current_span() is trace.INVALID_SPAN

        with pytest.raises(ValueError, match="caller error"):
            with contextlib.closing(response["body"]) as stream:
                async for _ in stream:
                    assert trace.get_current_span() is trace.INVALID_SPAN
                    raise ValueError("caller error")

        assert trace.get_current_span() is trace.INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes
    assert raw_body.closed
    assert reads == [spans[0].context.span_id]
    assert closes == [spans[0].context.span_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
async def test_async_invoke_model_stream_dropped_without_close(
    caller_raises: bool,
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub(
        async_bedrock_client,
        "invoke_model_with_response_stream",
        {"body": _MockAsyncEventStream(INVOKE_MODEL_STREAM_EVENTS)},
        modelId=MODEL_ID,
        body="{}",
    ):
        stream = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )["body"]
        with (
            pytest.raises(ValueError, match="caller error")
            if caller_raises
            else contextlib.nullcontext()
        ):
            async for _ in stream:
                if caller_raises:
                    raise ValueError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    assert not trace.get_current_span().get_span_context().is_valid
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "_OTHER"


@pytest.mark.asyncio
async def test_async_invoke_model_stream_closing_success(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    mock_stream = _MockAsyncEventStream(INVOKE_MODEL_STREAM_EVENTS)
    with _stub(
        async_bedrock_client,
        "invoke_model_with_response_stream",
        {"body": mock_stream},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )

        assert trace.get_current_span() is trace.INVALID_SPAN

        with contextlib.closing(response["body"]) as stream:
            chunks = []
            async for chunk in stream:
                assert trace.get_current_span() is trace.INVALID_SPAN
                chunks.append(chunk)
            assert len(chunks) == len(INVOKE_MODEL_STREAM_EVENTS)

    assert trace.get_current_span() is trace.INVALID_SPAN
    assert mock_stream.closed
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1


@pytest.mark.asyncio
async def test_async_invoke_model_stream_sync_close(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    mock_stream = _RecordingAsyncEventStream(INVOKE_MODEL_STREAM_EVENTS)
    with _stub(
        async_bedrock_client,
        "invoke_model_with_response_stream",
        {"body": mock_stream},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = (
            await async_bedrock_client.invoke_model_with_response_stream(
                modelId=MODEL_ID, body="{}"
            )
        )
        assert trace.get_current_span() is trace.INVALID_SPAN
        response["body"].close()
        assert trace.get_current_span() is trace.INVALID_SPAN

    assert mock_stream.closed
    (span,) = span_exporter.get_finished_spans()
    assert mock_stream.close_seen == [span.context.span_id]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1


@pytest.mark.asyncio
async def test_async_invoke_model_partial_socket_reads_do_not_prematurely_finalize(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = _anthropic_body("Partial socket reads", inp=19, out=6)
    fake_resp = _FakeHTTPResponse(body_content)
    orig_read = fake_resp.content.read

    async def _trickle_read(n: int = -1) -> bytes:
        # Simulate a socket returning at most 16 bytes per read call even when
        # the caller asks for a larger buffer (e.g. read(1024)).
        return await orig_read(16 if n is not None and n > 16 else n)

    fake_resp.content.read = _trickle_read
    body = AioStreamingBody(fake_resp, len(body_content))

    with _stub(
        async_bedrock_client,
        "invoke_model",
        {"contentType": "application/json", "body": body},
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        first_chunk = await response["body"].read(1024)
        assert len(first_chunk) == 16
        assert len(span_exporter.get_finished_spans()) == 0

        chunks = [first_chunk]
        while True:
            chunk = await response["body"].read(1024)
            if not chunk:
                break
            chunks.append(chunk)

        assert b"".join(chunks) == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 19
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6


@pytest.mark.asyncio
async def test_async_non_bedrock_service_is_not_instrumented(
    instrument_with_content,
    span_exporter,
) -> None:
    session = aiobotocore.session.AioSession()
    async with session.create_client(
        "s3", region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    ) as s3_client:
        stubber = Stubber(s3_client)
        stubber.add_response("list_buckets", service_response={"Buckets": []})
        with stubber:
            await s3_client.list_buckets()

    assert span_exporter.get_finished_spans() == ()


def test_patch_and_unpatch_bedrock(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    patch_bedrock(handler)
    unpatch_bedrock()


@pytest.mark.asyncio
async def test_async_invoke_model_titan_embeddings(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = b'{"embedding":[0.1,0.2,0.3,0.4],"inputTextTokenCount":7}'
    request_body = '{"inputText":"This is the text to embed."}'
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
            "ResponseMetadata": {
                "HTTPHeaders": {
                    "x-amzn-bedrock-input-token-count": "7",
                }
            },
        },
        modelId=EMBEDDING_MODEL_ID,
        body=request_body,
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=EMBEDDING_MODEL_ID, body=request_body
        )

        # The span stays open until the caller drains the body.
        assert len(span_exporter.get_finished_spans()) == 0
        assert isinstance(response["body"], AsyncBedrockStreamingBodyWrapper)

        assert await response["body"].read() == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"embeddings {EMBEDDING_MODEL_ID}"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.EMBEDDINGS.value
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == EMBEDDING_MODEL_ID
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT] == 4
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7


@pytest.mark.asyncio
async def test_async_invoke_model_titan_embeddings_chunked(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    body_content = b'{"embedding":[0.5,0.6,0.7],"inputTextTokenCount":5}'
    request_body = '{"inputText":"Test chunked embedding"}'
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=EMBEDDING_MODEL_ID,
        body=request_body,
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=EMBEDDING_MODEL_ID, body=request_body
        )

        chunk1 = await response["body"].read(10)
        assert len(span_exporter.get_finished_spans()) == 0
        chunk2 = await response["body"].read(None)
        assert chunk1 + chunk2 == body_content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"embeddings {EMBEDDING_MODEL_ID}"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT] == 3
    )
    # No token-count header on this response, so the count comes from the body.
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5


@pytest.mark.asyncio
async def test_async_invoke_model_embedding_error(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    async def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("Embedding failure")

    async_bedrock_client._endpoint.make_request = _raise

    with pytest.raises(RuntimeError, match="Embedding failure"):
        await async_bedrock_client.invoke_model(
            modelId=EMBEDDING_MODEL_ID,
            body='{"inputText":"Test failure"}',
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"embeddings {EMBEDDING_MODEL_ID}"
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_async_invoke_model_embedding_abandoned_body(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    import gc

    from opentelemetry.trace import StatusCode

    request_body = '{"inputText":"Test abandon"}'
    body_content = b'{"embedding":[0.1,0.2],"inputTextTokenCount":3}'

    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": _streaming_body(body_content),
        },
        modelId=EMBEDDING_MODEL_ID,
        body=request_body,
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=EMBEDDING_MODEL_ID,
            body=request_body,
        )
        body = response.pop("body")
        del response
        del body
        gc.collect()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"embeddings {EMBEDDING_MODEL_ID}"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "abandoned stream"
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "_OTHER"


def _current_span_id() -> int:
    return trace.get_current_span().get_span_context().span_id


def _record_current_span_on_call(client: Any, operation: str) -> list[int]:
    seen: list[int] = []

    def hook(**_kwargs: Any) -> None:
        seen.append(_current_span_id())

    # Stubber short-circuits before-call, so hook an earlier per-call event.
    client.meta.events.register(
        f"before-parameter-build.bedrock-runtime.{operation}", hook
    )
    return seen


class _RecordingAsyncEventStream(_MockAsyncEventStream):
    def __init__(self, events: list[dict[str, Any]]) -> None:
        super().__init__(events)
        self.seen: list[int] = []
        self.close_seen: list[int] = []

    def close(self) -> None:
        self.close_seen.append(_current_span_id())
        super().close()

    async def __anext__(self) -> dict[str, Any]:
        self.seen.append(_current_span_id())
        return await super().__anext__()


@pytest.mark.asyncio
async def test_async_converse_stream_in_task_activates_reads_and_close(
    async_bedrock_client,
    instrument_no_content,
    span_exporter,
    tracer_provider,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Event-stream reads and cleanup in another task activate chat span and restore task context."""
    reads: list[int] = []
    closes: list[int] = []
    events = [
        (event_type, payload)
        for event in CONVERSE_STREAM_EVENTS
        for event_type, payload in event.items()
    ]
    with _stub_raw_async_eventstream(
        async_bedrock_client,
        "ConverseStream",
        events,
        reads,
        closes,
    ) as raw_body:
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )
        assert isinstance(response["stream"].__wrapped__, AioEventStream)

        tracer = tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("caller") as caller_span:

            async def consume_first_and_close() -> None:
                before = context.get_current()
                assert context.get_current() is before
                with contextlib.closing(response["stream"]) as event_stream:
                    assert context.get_current() is before
                    async for _ in event_stream:
                        assert context.get_current() is before
                        break
                assert context.get_current() is before

            await asyncio.create_task(consume_first_and_close())
            assert trace.get_current_span() is caller_span

    assert "Failed to detach context" not in caplog.text
    chat_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == f"chat {NOVA_MODEL_ID}"
    )
    assert raw_body.closed
    assert reads == [chat_span.context.span_id]
    assert closes == [chat_span.context.span_id]


@pytest.mark.asyncio
async def test_async_converse_stream_span_is_not_current_between_reads(
    async_bedrock_client,
    instrument_no_content,
    span_exporter,
) -> None:
    seen = _record_current_span_on_call(async_bedrock_client, "ConverseStream")
    stream = _RecordingAsyncEventStream(CONVERSE_STREAM_EVENTS)
    with _stub(
        async_bedrock_client,
        "converse_stream",
        {"stream": stream},
        modelId=NOVA_MODEL_ID,
        messages=[],
    ):
        response = await async_bedrock_client.converse_stream(
            modelId=NOVA_MODEL_ID, messages=[]
        )
        assert not trace.get_current_span().get_span_context().is_valid
        async for _ in response["stream"]:
            assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]
    assert set(stream.seen) == {span.context.span_id}


@pytest.mark.asyncio
async def test_async_invoke_model_body_read_runs_under_the_span(
    async_bedrock_client,
    instrument_no_content,
    span_exporter,
    tracer_provider,
) -> None:
    seen = _record_current_span_on_call(async_bedrock_client, "InvokeModel")
    payload = _anthropic_body()
    http_response = _FakeHTTPResponse(payload)
    content = _RecordingHTTPContent(payload)
    http_response.content = content
    with _stub(
        async_bedrock_client,
        "invoke_model",
        {
            "contentType": "application/json",
            "body": AioStreamingBody(http_response, len(payload)),
        },
        modelId=MODEL_ID,
        body="{}",
    ):
        response = await async_bedrock_client.invoke_model(
            modelId=MODEL_ID, body="{}"
        )
        assert not trace.get_current_span().get_span_context().is_valid
        tracer = tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("caller") as caller_span:
            assert trace.get_current_span() is caller_span
            assert await response["body"].read() == payload
            assert trace.get_current_span() is caller_span
        assert not trace.get_current_span().get_span_context().is_valid

    spans = span_exporter.get_finished_spans()
    assert (
        len(spans) == 2
    )  # One caller span and exactly one Bedrock chat span.
    chat_span = next(s for s in spans if s.name == f"chat {MODEL_ID}")
    assert chat_span.context.span_id != caller_span.get_span_context().span_id
    assert seen == [chat_span.context.span_id]
    assert content.seen
    assert set(content.seen) == {chat_span.context.span_id}


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette("test_file_like_body_attributes_are_recorded")
async def test_async_invoke_model_records_the_file_like_body(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """Request attributes come from the body the async client's SDK read."""
    response = await async_bedrock_client.invoke_model(
        modelId=ANTHROPIC_MODEL_ID,
        body=io.BytesIO(ANTHROPIC_REQUEST),
    )
    await response["body"].read()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    input_messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert input_messages[0]["parts"][0]["content"] == "hello"


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette("test_file_like_body_attributes_are_recorded_stream")
async def test_async_invoke_model_stream_records_the_file_like_body(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """The async streaming API records the request attributes too."""
    response = await async_bedrock_client.invoke_model_with_response_stream(
        modelId=LLAMA_MODEL_ID,
        body=io.BytesIO(LLAMA_REQUEST),
    )
    async for _ in response["body"]:
        pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 10
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.8
    input_messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert input_messages[0]["parts"][0]["content"] == "Say this is a test"


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette("test_embedding_request_body_is_recorded")
async def test_async_embedding_request_body_is_recorded(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """The async client reads the embedding body the same way."""
    response = await async_bedrock_client.invoke_model(
        modelId=TITAN_MODEL_ID,
        body=io.BytesIO(TITAN_REQUEST),
    )
    await response["body"].read()

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT]
        == 512
    )


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette(
    "test_a_failed_call_keeps_the_provider_error_and_the_body"
)
async def test_async_invoke_model_keeps_the_provider_error_and_the_body(
    async_bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    """A failed call keeps the provider's error and still extracts."""
    with pytest.raises(ClientError) as raised:
        await async_bedrock_client.invoke_model(
            modelId=ANTHROPIC_MODEL_ID,
            body=io.BytesIO(ANTHROPIC_REQUEST),
        )

    assert raised.value.response["ResponseMetadata"]["HTTPStatusCode"] == 403
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is trace.StatusCode.ERROR
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
