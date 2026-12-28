# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for async Messages.create instrumentation."""

import asyncio
import inspect
import json

import pytest

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import (
    NOT_GIVEN,
    APIConnectionError,
    AsyncAnthropic,
    DefaultAsyncHttpxClient,
    NotFoundError,
)
from anthropic._response import AsyncAPIResponse, AsyncResponseContextManager

try:
    from anthropic._legacy_response import LegacyAPIResponse
except ImportError:
    from anthropic._response import AsyncAPIResponse as LegacyAPIResponse
from anthropic._streaming import AsyncStream as AnthropicAsyncStream
from anthropic.resources.messages import AsyncMessages as _AsyncMessages
from anthropic.types import Message, Usage

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.instrumentation.genai.anthropic import (
    AnthropicInstrumentor,
    _raw_response,
)
from opentelemetry.instrumentation.genai.anthropic._raw_response import (
    RawResponseProxy,
)
from opentelemetry.instrumentation.genai.anthropic.wrappers import (
    AsyncMessagesStreamWrapper,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.trace import StatusCode

from .conftest import (
    UNSET_SENTINELS,
    assert_multimodal_input,
    assert_unset_sampling_attributes_omitted,
    incomplete_text_stream_sse_body,
    incomplete_thinking_text_stream_sse_body,
    local_anthropic_sse_server,
    multimodal_input_message,
    partial_tool_use_stream_sse_body,
    unset_sampling_kwargs,
)

_create_params = set(inspect.signature(_AsyncMessages.create).parameters)
_has_tools_param = "tools" in _create_params
_has_thinking_param = "thinking" in _create_params
# Pydantic 2 exposes model fields via model_fields; Pydantic 1 uses __fields__.
_usage_fields = getattr(Usage, "model_fields", None)
if _usage_fields is None:
    _usage_fields = getattr(Usage, "__fields__", {})
_has_output_tokens_details = "output_tokens_details" in _usage_fields


async def _parse_raw_response(raw_response, **kwargs):
    result = raw_response.parse(**kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def normalize_stop_reason(stop_reason):
    """Map Anthropic stop reasons to GenAI semconv values."""
    return {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_call",
    }.get(stop_reason, stop_reason)


def expected_input_tokens(usage):
    """Compute semconv input tokens from Anthropic usage."""
    base = getattr(usage, "input_tokens", 0) or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    return base + cache_creation + cache_read


def _load_span_messages(span, attribute):
    from opentelemetry.test_util_genai.content import get_content_attribute

    return get_content_attribute(span.attributes, attribute)


_WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get weather by city",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


def _assert_weather_tool_definitions(span):
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
    ) == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather by city",
            "parameters": _WEATHER_TOOL["input_schema"],
        }
    ]


class _AsyncErrorInjectingStreamDelegate:
    def __init__(self, inner, fail_after=1, error_type=ConnectionError):
        self._inner = inner
        self._count = 0
        self._fail_after = fail_after
        self.error = error_type("connection reset during stream")

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._count >= self._fail_after:
            raise self.error
        self._count += 1
        return await self._inner.__anext__()

    async def close(self):
        return await self._inner.close()

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_basic(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test basic async message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_with_raw_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Async ``with_raw_response.create`` must not crash and record a span.

    Regression test mirroring the sync case: the raw-response object the SDK
    returns from ``with_raw_response`` has no ``model`` attribute, so extraction
    raised ``AttributeError`` into the caller after the API call succeeded.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=messages,
        )
    )

    assert hasattr(raw_response, "headers")
    message = await _parse_raw_response(raw_response)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == message.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == message.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(message.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == message.usage.output_tokens
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_captures_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test content capture on async non-streaming create."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )

    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["type"] == "text"


@pytest.mark.asyncio
async def test_async_messages_create_captures_multimodal_content(
    span_exporter,
    async_anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_messages_create_captures_multimodal_content.yaml"
    ):
        await async_anthropic_client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[multimodal_input_message()],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_multimodal_input(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_with_all_params(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test async message creation with all optional parameters."""
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello."}]

    kwargs = {
        "model": model,
        "max_tokens": 50,
        "messages": messages,
        "stop_sequences": ["STOP"],
    }
    sampling_params = {"temperature": 0.7, "top_k": 40}
    if "temperature" in _create_params:
        kwargs.update(sampling_params)
    else:
        kwargs["extra_body"] = sampling_params

    await async_anthropic_client.messages.create(**kwargs)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_K] == 40
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == (
        "STOP",
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_token_usage(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that async token usage is captured correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Count to 5."}]

    response = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in span.attributes
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_stop_reason(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that async stop reason is captured as finish_reasons array."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hi."}]

    response = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )


@pytest.mark.asyncio
async def test_async_messages_create_connection_error(
    span_exporter, instrument_no_content
):
    """Test that async connection errors are handled correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Hello"}]

    client = AsyncAnthropic(base_url="http://localhost:9999")

    try:
        with pytest.raises(APIConnectionError):
            await client.messages.create(
                model=model,
                max_tokens=100,
                messages=messages,
                timeout=0.1,
            )
    finally:
        await client.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test async create(stream=True) returns a wrapped stream and records a span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response_id = None
    response_model = None
    stop_reason = None
    input_tokens = None
    output_tokens = None

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )
    assert isinstance(stream, AsyncMessagesStreamWrapper)

    async with stream:
        async for chunk in stream:
            if chunk.type == "message_start":
                response_id = chunk.message.id
                response_model = chunk.message.model
                input_tokens = chunk.message.usage.input_tokens
            elif chunk.type == "message_delta":
                stop_reason = chunk.delta.stop_reason
                output_tokens = chunk.usage.output_tokens

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response_id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response_model
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(stop_reason),
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_captures_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test content capture on async create(stream=True)."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )
    async with stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"]


@pytest.mark.asyncio
async def test_async_messages_create_streaming_captures_multimodal_content(
    span_exporter,
    async_anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_messages_create_streaming_captures_multimodal_content.yaml"
    ):
        stream = await async_anthropic_client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[multimodal_input_message()],
            stream=True,
        )
        async with stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_multimodal_input(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_iteration(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test async streaming with direct iteration."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hi."}]

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    chunks = []
    async with stream:
        async for chunk in stream:
            chunks.append(chunk)
    assert len(chunks) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert GenAIAttributes.GEN_AI_RESPONSE_ID in span.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_delegates_response_attribute(
    async_anthropic_client, instrument_no_content
):
    """Async stream wrapper should expose attributes from the wrapped stream."""
    stream = await async_anthropic_client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hi."}],
        stream=True,
    )

    assert stream.response is not None
    assert stream.response.status_code == 200
    assert stream.response.headers.get("request-id") is not None
    await stream.close()


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
async def test_async_messages_stream_records_tool_definitions(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """``stream`` builds its invocation lazily -- it must still see ``tools``.

    Replays the plain ``test_async_messages_stream`` cassette: tool definitions
    come from the request, so the recorded response does not matter.
    """
    async with async_anthropic_client.messages.stream(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_weather_tool_definitions(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_stream(  # pylint: disable=too-many-locals
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test AsyncMessages.stream produces correct span."""
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response_id = None
    response_model = None
    stop_reason = None
    input_tokens = None
    output_tokens = None

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        async for chunk in stream:
            if chunk.type == "message_start":
                response_id = chunk.message.id
                response_model = chunk.message.model
                input_tokens = chunk.message.usage.input_tokens
            elif chunk.type == "message_delta":
                stop_reason = chunk.delta.stop_reason
                output_tokens = chunk.usage.output_tokens

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response_id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response_model
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(stop_reason),
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_stream_captures_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test content capture on AsyncMessages.stream."""
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"]


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_stream_delegates_response_attribute(
    async_anthropic_client, instrument_no_content
):
    """AsyncMessages.stream wrapper should expose wrapped response attributes."""
    async with async_anthropic_client.messages.stream(
        model="claude-haiku-4-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hi."}],
    ) as stream:
        assert stream.response is not None
        assert stream.response.status_code == 200
        assert stream.response.headers.get("request-id") is not None


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_stream_api_error(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that API errors from AsyncMessages.stream are propagated."""
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        async with async_anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream_interrupted_mid_iteration")
@pytest.mark.parametrize("capture_content", [True, False])
@pytest.mark.parametrize("fail_after", [0, 1, 3, 4])
@pytest.mark.parametrize(
    "error_type", [ConnectionError, asyncio.CancelledError]
)
async def test_async_messages_stream_interrupted_mid_iteration(
    request,
    span_exporter,
    async_anthropic_client,
    capture_content,
    fail_after,
    error_type,
    monkeypatch,
):
    """Mid-stream errors from AsyncMessages.stream propagate and record error."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]
    snapshot = None
    before_error = None

    with pytest.raises(
        error_type, match="connection reset during stream"
    ) as raised:
        async with async_anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            delegate = _AsyncErrorInjectingStreamDelegate(
                stream.stream, fail_after=fail_after, error_type=error_type
            )
            monkeypatch.setattr(stream, "stream", delegate)
            async for _ in stream:
                if not capture_content:
                    assert not stream._self_block_states
                snapshot = stream.current_message_snapshot
                before_error = snapshot.model_dump()
                assert snapshot.stop_reason is None
                assert span_exporter.get_finished_spans() == ()

    assert raised.value is delegate.error
    if snapshot is not None:
        assert snapshot.model_dump() == before_error
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    expected_error = (
        "asyncio.exceptions.CancelledError"
        if error_type is asyncio.CancelledError
        else "ConnectionError"
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == expected_error
    assert span.status.status_code == StatusCode.ERROR
    if fail_after:
        # A snapshot was adopted before the error, so the response counts as
        # an incomplete failed exit.
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("error",)
    else:
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    if fail_after:
        assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
        assert isinstance(
            span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], int
        )
    else:
        assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    has_output = capture_content and fail_after >= 3
    if has_output:
        assert _load_span_messages(
            span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": "Hello."}],
            }
        ]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream_closed_early_by_caller")
@pytest.mark.parametrize(
    "capture_fixture", ["instrument_no_content", "instrument_with_content"]
)
@pytest.mark.parametrize("stop_at", ["message_start", "text", "message_delta"])
async def test_async_messages_stream_closed_early_by_caller(
    request, span_exporter, async_anthropic_client, capture_fixture, stop_at
):
    """Closing preserves SDK data and records the latest reported usage."""
    request.getfixturevalue(capture_fixture)
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]
    output_tokens = 5 if stop_at == "message_delta" else 2
    finish_reason = "stop" if stop_at == "message_delta" else "interrupted"

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        async for event in stream:
            if capture_fixture == "instrument_no_content":
                assert not stream._self_block_states
            if event.type == stop_at:
                break
        snapshot = stream.current_message_snapshot
        before_close = snapshot.model_dump()
        assert snapshot.usage.output_tokens == output_tokens
        assert span_exporter.get_finished_spans() == ()
        await stream.close()

    assert snapshot.model_dump() == before_close
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        finish_reason,
    )
    if (
        capture_fixture == "instrument_with_content"
        and stop_at != "message_start"
    ):
        expected_message: dict[str, object] = {
            "role": "assistant",
            "parts": [{"type": "text", "content": "Hello."}],
        }
        if stop_at == "message_delta":
            expected_message["finish_reason"] = finish_reason
        assert _load_span_messages(
            span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [expected_message]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_stream_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that user raised exceptions from AsyncMessages.stream propagate."""
    model = "claude-haiku-4-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        async with async_anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            async for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_streaming")
@pytest.mark.parametrize("consume_start", [False, True])
async def test_async_messages_create_streaming_early_exit_preserves_usage(
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    consume_start,
):
    async with await async_anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as stream:
        if consume_start:
            event = await anext(stream)
            assert event.type == "message_start"
            assert event.message.usage.output_tokens == 6

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    if consume_start:
        assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    else:
        assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attrs
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )


@pytest.mark.asyncio
async def test_async_messages_create_streaming_connection_error(
    span_exporter, instrument_no_content
):
    """Test that async connection errors during streaming are handled correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Hello"}]

    client = AsyncAnthropic(base_url="http://localhost:9999")

    try:
        with pytest.raises(APIConnectionError):
            await client.messages.create(
                model=model,
                max_tokens=100,
                messages=messages,
                stream=True,
                timeout=0.1,
            )
    finally:
        await client.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
async def test_async_messages_create_captures_tool_use_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test that async tool_use blocks are captured as tool_call parts."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "What is the weather in SF?"}]

    await async_anthropic_client.messages.create(
        model=model,
        max_tokens=256,
        messages=messages,
        tools=[_WEATHER_TOOL],
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )

    assert any(
        part.get("type") == "tool_call"
        for message in output_messages
        for part in message.get("parts", [])
    )
    _assert_weather_tool_definitions(span)


@pytest.mark.asyncio
async def test_async_messages_create_tools_generator_reaches_the_sdk(
    span_exporter, instrument_with_content
):
    """Async counterpart: a one-shot ``tools`` iterator must reach the SDK.

    Served by a mock transport rather than a cassette, because the assertion is
    about the request body the SDK sends.
    """
    seen = {}

    def respond(request):
        seen["body"] = json.loads(request.content)
        return _http_lib.Response(
            200,
            json={
                "id": "msg_generator",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(respond)
        ),
    )
    try:
        await client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=256,
            messages=[
                {"role": "user", "content": "What is the weather in SF?"}
            ],
            tools=(tool for tool in [_WEATHER_TOOL]),
        )
    finally:
        await client.close()

    assert seen["body"]["tools"] == [_WEATHER_TOOL]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_weather_tool_definitions(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_captures_tool_use_content")
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
async def test_async_messages_create_omits_tool_definitions_without_content(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Tool definitions are content: they stay off when capture is off."""
    await async_anthropic_client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in span.attributes


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
async def test_async_messages_stream_early_exit_marks_incomplete_tool_use(
    span_exporter, instrument_with_content
):
    def respond(_request):
        return _http_lib.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=partial_tool_use_stream_sse_body(),
        )

    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(respond)
        ),
    )

    received = ""
    try:
        async with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[
                {"role": "user", "content": "What is the weather in SF?"}
            ],
            tools=[_WEATHER_TOOL],
        ) as stream:
            async for event in stream:
                if getattr(event, "type", None) != "input_json":
                    continue
                received += event.partial_json
                if len(received) >= 15:
                    break
    finally:
        await client.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert received == '{"city": "Chica'
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "arguments": '{"city": "Chica',
                    "name": "get_weather",
                    "id": "toolu_A",
                    "type": "tool_call",
                }
            ],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
async def test_async_messages_stream_without_content_does_not_buffer_blocks(
    span_exporter, async_anthropic_client, instrument_no_content
):
    async with async_anthropic_client.messages.stream(
        model="claude-haiku-4-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        async for _ in stream:
            assert not stream._self_block_states
        assert stream.current_message_snapshot.content[0].text == "Hello."

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_thinking_param,
    reason="anthropic SDK too old to support 'thinking' parameter",
)
async def test_async_messages_create_captures_thinking_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test that async thinking blocks are captured as reasoning parts."""
    model = "claude-sonnet-5-5"
    messages = [
        {
            "role": "user",
            "content": "Solve 347 * 892 + 519 * 743 step by step. Think carefully first.",
        }
    ]

    response = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=16000,
        messages=messages,
        thinking={"type": "adaptive"},
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )

    assert any(
        part.get("type") == "reasoning"
        for message in output_messages
        for part in message.get("parts", [])
    )
    if _has_output_tokens_details:
        assert response.usage.output_tokens_details is not None
        thinking_tokens = response.usage.output_tokens_details.thinking_tokens
        assert thinking_tokens > 0
        assert (
            span.attributes[
                GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
            ]
            == thinking_tokens
        )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_stream_wrapper_finalize_idempotent(
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
):
    """Fully consumed async stream plus explicit close should still yield one span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    response_id = None
    response_model = None
    stop_reason = None
    input_tokens = None
    output_tokens = None

    async for chunk in stream:
        if chunk.type == "message_start":
            response_id = chunk.message.id
            response_model = chunk.message.model
            input_tokens = expected_input_tokens(chunk.message.usage)
        elif chunk.type == "message_delta":
            stop_reason = chunk.delta.stop_reason
            output_tokens = chunk.usage.output_tokens
            input_tokens = expected_input_tokens(chunk.usage)

    await stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response_id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response_model
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(stop_reason),
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_aggregates_cache_tokens(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Async non-streaming response with cache tokens aggregates correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    cache_creation = getattr(response.usage, "cache_creation_input_tokens", 0)
    cache_read = getattr(response.usage, "cache_read_input_tokens", 0)
    if cache_creation:
        assert (
            span.attributes["gen_ai.usage.cache_write.input_tokens"]
            == cache_creation
        )
    else:
        assert "gen_ai.usage.cache_write.input_tokens" not in span.attributes
    assert "gen_ai.usage.cache_creation.input_tokens" not in span.attributes
    if cache_read:
        assert (
            span.attributes[
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
            ]
            == cache_read
        )
    else:
        assert (
            GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
            not in span.attributes
        )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_aggregates_cache_tokens(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Async streaming response with cache tokens aggregates correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    input_tokens = None
    output_tokens = None
    cache_creation = None
    cache_read = None

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )
    async with stream:
        async for chunk in stream:
            if chunk.type == "message_delta":
                input_tokens = expected_input_tokens(chunk.usage)
                output_tokens = chunk.usage.output_tokens
                cache_creation = getattr(
                    chunk.usage, "cache_creation_input_tokens", None
                )
                cache_read = getattr(
                    chunk.usage, "cache_read_input_tokens", None
                )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == output_tokens
    )
    if cache_creation:
        assert (
            span.attributes["gen_ai.usage.cache_write.input_tokens"]
            == cache_creation
        )
    else:
        assert "gen_ai.usage.cache_write.input_tokens" not in span.attributes
    assert "gen_ai.usage.cache_creation.input_tokens" not in span.attributes
    if cache_read:
        assert (
            span.attributes[
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
            ]
            == cache_read
        )
    else:
        assert (
            GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
            not in span.attributes
        )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_create_stream_propagation_error")
@pytest.mark.parametrize("capture_content", [True, False])
async def test_async_messages_create_stream_propagation_error(
    request,
    span_exporter,
    async_anthropic_client,
    capture_content,
    monkeypatch,
):
    """Mid-stream async errors must propagate and record error on span."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    delegate = _AsyncErrorInjectingStreamDelegate(stream.stream, fail_after=3)
    monkeypatch.setattr(stream, "stream", delegate)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ) as raised:
        async with stream:
            async for _ in stream:
                pass

    assert raised.value is delegate.error
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], int
    )
    # A snapshot was adopted before the error, so the response counts as an
    # incomplete failed exit.
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    if capture_content:
        assert _load_span_messages(
            span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": "Hello!"}],
            }
        ]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that user raised exceptions are propagated from async streams."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        stream = await async_anthropic_client.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        )
        async with stream:
            async for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_api_error(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test async API errors are recorded and re-raised unchanged."""
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        await async_anthropic_client.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_event_only_no_content_in_span(
    span_exporter,
    log_exporter,
    async_anthropic_client,
    instrument_event_only,
):
    """Test EVENT_ONLY mode emits async create content as a log event only."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    await async_anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in span.attributes

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    log_record = logs[0].log_record
    assert log_record.event_name == "gen_ai.client.inference.operation.details"
    assert (
        log_record.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == "anthropic"
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_with_raw_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Async streaming ``with_raw_response.create`` defers parse() and records a full span.

    Regression test mirroring the sync case: the async raw response is not an
    ``AsyncStream``, so it fell past the stream check and the span was ended
    immediately with no response attributes. The proxy must defer finalization
    until the parsed async stream is drained and then populate the span.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        )
    )

    # Raw-response metadata still resolves natively off the proxy.
    assert hasattr(raw_response, "headers")
    assert raw_response.headers is not None

    # Deferred: the span must not be finalized before the caller parses/drains.
    assert span_exporter.get_finished_spans() == ()

    stream = await _parse_raw_response(raw_response)
    response_text = ""
    async for chunk in stream:
        if chunk.type == "content_block_delta":
            delta = getattr(chunk, "delta", None)
            if delta and hasattr(delta, "text"):
                response_text += delta.text
    assert response_text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # The span is no longer a premature empty one: it carries response
    # attributes accumulated from the drained stream.
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_create_streaming_with_raw_response_never_parsed(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A never-parsed async streaming raw response is finalized once when closed.

    When the caller reads only metadata and never calls ``parse()``, the span
    must still be finalized exactly once when the underlying body is closed,
    since ``stop()`` is not idempotent.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        )
    )

    # Deferred: nothing finalized while the caller has not parsed or closed.
    assert span_exporter.get_finished_spans() == ()

    # Caller drains/closes the body without ever parsing it.
    await raw_response.http_response.aclose()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("interrupted",)

    # A second close must not finalize the span again.
    await raw_response.http_response.aclose()
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_read_without_close(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Reading an async streaming raw response's body finalizes the span.

    Async half of the leak fix: ``with_raw_response.create(stream=True)`` has no
    context manager to close the body a second time, so finalization has to
    happen when the read completes.
    """
    model = "claude-sonnet-5-5"
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        )
    )
    assert span_exporter.get_finished_spans() == ()

    await raw_response.http_response.aread()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    # An SSE body is not a Message, so only request attributes are recorded.
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_read_without_parse(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Reading a non-SSE body without parsing still records response attributes."""
    model = "claude-sonnet-5-5"
    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        await raw_response.read()
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
        )

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_nonstreaming(
    span_exporter, metric_reader, async_anthropic_client, instrument_no_content
):
    """Non-streaming async ``with_streaming_response.create`` records response attrs.

    Regression test for the async half of the routing bug: the SDK sets
    ``x-stainless-raw-response: stream`` on every ``with_streaming_response``
    call, and ``AsyncAPIResponse.parse()`` is a coroutine, so this non-streaming
    call was handed back uninstrumented and got a request-only span. Routing on
    the awaited ``parse()`` result extracts the message and records the response
    model, usage, and finish reason.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as raw_response:
        assert hasattr(raw_response, "headers")
        # AsyncAPIResponse.parse() is a coroutine; the proxy hands back one too.
        message = await raw_response.parse()

    assert isinstance(message, Message)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == message.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == message.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(message.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == message.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(message.stop_reason),
    )

    metrics = {
        metric.name: metric
        for rm in metric_reader.get_metrics_data().resource_metrics
        for scope in rm.scope_metrics
        for metric in scope.metrics
    }
    assert "gen_ai.client.inference.usage.input_tokens" in metrics
    assert "gen_ai.client.inference.usage.output_tokens" in metrics


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.vcr()
@pytest.mark.asyncio
async def test_async_messages_with_streaming_response_parse_twice(
    span_exporter, async_anthropic_client, instrument_no_content
):

    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        first = await raw_response.parse()
        second = await raw_response.parse()
    assert isinstance(first, Message)
    # The SDK caches per cast target, so both calls are the very same object.
    assert first is second


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.vcr()
@pytest.mark.asyncio
async def test_async_messages_raw_response_parse_after_read_is_the_sdk_parse(
    span_exporter, async_anthropic_client, instrument_no_content, monkeypatch
):
    """After a direct read, ``parse()`` must still run the SDK's own parse.

    Async half of the substitution fix: the read fallback used to memoize the
    Message telemetry built for itself and replay it through a fresh awaitable,
    so the caller never got the SDK's own parsed object.
    """
    parse_calls = []
    original_parse = AsyncAPIResponse.parse

    def counting_parse(self, *args, **kwargs):
        parse_calls.append(1)
        return original_parse(self, *args, **kwargs)

    monkeypatch.setattr(AsyncAPIResponse, "parse", counting_parse)

    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        await raw_response.read()
        assert not parse_calls

        message = await raw_response.parse()
        assert parse_calls
        assert message is await raw_response.parse()


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.vcr()
@pytest.mark.asyncio
async def test_async_messages_with_streaming_response_parse_never_awaited(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A never-awaited async ``parse()`` coroutine must not leak the span.

    ``parse()`` returns a coroutine that reads the body only when awaited. If
    the caller abandons it (``coro.close()``, early return, cancelled task), the
    close-fallback suppression flag must never have been set, so ``__aexit__``'s
    ``aclose`` still finalizes the span exactly once.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as raw_response:
        coro = raw_response.parse()
        coro.close()

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_streaming(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Streaming async ``with_streaming_response.create`` defers and records a full span.

    The awaited ``parse()`` yields an ``AsyncStream``; draining it finalizes the
    span with the response model, token usage, and finish reason.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as raw_response:
        assert hasattr(raw_response, "headers")
        # Deferred: the span is not finalized before the stream is drained.
        assert span_exporter.get_finished_spans() == ()

        stream = await raw_response.parse()
        response_text = ""
        async for chunk in stream:
            if chunk.type == "content_block_delta":
                delta = getattr(chunk, "delta", None)
                if delta and hasattr(delta, "text"):
                    response_text += delta.text
    assert response_text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_streaming_raw_response_abandoned(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Abandoning a parsed async stream still finalizes the span."""
    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        async for _ in await raw_response.parse():
            break

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_read_before_parse(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Reading the body before ``parse()`` still records response telemetry."""
    model = "claude-sonnet-5-5"
    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        await raw_response.read()
        message = await raw_response.parse()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == message.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == message.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(message.usage)


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_parse_stream_twice(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Re-parsing an async stream returns the same instrumented wrapper.

    The memoized wrapper has to be replayed through a fresh awaitable, since
    the async client awaits ``parse()``.
    """
    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        first = await raw_response.parse()
        assert await raw_response.parse() is first
        async for _ in first:
            pass

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_parse_to_honors_cast_target(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """``parse(to=...)`` returns the requested type, as the SDK does."""
    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        await raw_response.parse()
        as_httpx = await raw_response.parse(to=_http_lib.Response)

    assert isinstance(as_httpx, _http_lib.Response)


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_parse_after_exit(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A parse after the block still awaits, and the span is already complete.

    Reading the body defers finalization to ``__aexit__``, which memoizes the
    message it deserialized. The async client awaits ``parse()``, so the replay
    has to hand back an awaitable rather than the message itself.
    """
    model = "claude-sonnet-5-5"
    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        await raw_response.read()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert span_exporter.get_finished_spans()[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_MODEL
    ]

    message = await raw_response.parse()
    assert message.model == model


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller error inside the ``with_streaming_response`` block fails the span.

    Mirrors ``test_async_messages_create_streaming_user_exception``: an
    exception raised by the caller before the stream is drained must propagate
    unchanged and finalize the span with the matching ``error.type``.
    """
    model = "claude-sonnet-5-5"

    with pytest.raises(ValueError, match="User raised exception"):
        async with (
            async_anthropic_client.messages.with_streaming_response.create(
                model=model,
                max_tokens=100,
                messages=[
                    {"role": "user", "content": "Say hello in one word."}
                ],
                stream=True,
            )
        ) as raw_response:
            async for _ in await raw_response.parse():
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_user_exception_before_parse(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller error before parsing still fails the raw-response span once."""
    with pytest.raises(ValueError, match="User raised exception"):
        async with (
            async_anthropic_client.messages.with_streaming_response.create(
                model="claude-sonnet-5-5",
                max_tokens=100,
                messages=[
                    {"role": "user", "content": "Say hello in one word."}
                ],
                stream=True,
            )
        ):
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_user_exception_after_drain(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller error after draining does not finalize the span twice."""
    with pytest.raises(ValueError, match="User raised exception"):
        async with (
            async_anthropic_client.messages.with_streaming_response.create(
                model="claude-sonnet-5-5",
                max_tokens=100,
                messages=[
                    {"role": "user", "content": "Say hello in one word."}
                ],
                stream=True,
            )
        ) as raw_response:
            async for _ in await raw_response.parse():
                pass
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_nonstreaming_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller error in a non-streaming async response context fails the span."""
    model = "claude-sonnet-5-5"

    with pytest.raises(ValueError, match="User raised exception"):
        async with (
            async_anthropic_client.messages.with_streaming_response.create(
                model=model,
                max_tokens=100,
                messages=[
                    {"role": "user", "content": "Say hello in one word."}
                ],
            )
        ):
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_raw_response_caller_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller error while handling a raw response is separate from the call."""
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
    )

    with pytest.raises(ValueError, match="User raised exception"):
        raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes
    assert raw_response.headers is not None


@pytest.mark.cassette("test_async_messages_create_api_error")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_raw_response_api_error(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """An API error raised through ``with_raw_response`` still fails the span."""
    model = "invalid-model-name"

    with pytest.raises(NotFoundError):
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio
async def test_async_streaming_response_type_survives_instrumentation_round_trip(
    tracer_provider, logger_provider, meter_provider
):
    """Async instrumentation round-trips keep the SDK manager type intact."""
    instrumentor = AnthropicInstrumentor()
    client = AsyncAnthropic()

    def create_context_manager():
        context_manager = client.messages.with_streaming_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )
        request = getattr(context_manager, "_api_request", None)
        if inspect.iscoroutine(request):
            request.close()
        return context_manager

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        assert (
            create_context_manager().__class__ is AsyncResponseContextManager
        )
        instrumentor.uninstrument()
        assert (
            create_context_manager().__class__ is AsyncResponseContextManager
        )
        instrumentor.instrument(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        )
        assert (
            create_context_manager().__class__ is AsyncResponseContextManager
        )
    finally:
        instrumentor.uninstrument()
        await client.close()


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_is_transparent(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """The proxy must be indistinguishable from the SDK's raw response."""
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
    )

    assert isinstance(raw_response, LegacyAPIResponse)
    assert raw_response.__class__ is LegacyAPIResponse


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_streaming_response_is_transparent(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """The streaming proxy must also keep the SDK's type and its parsed stream."""
    context_manager = (
        async_anthropic_client.messages.with_streaming_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        )
    )
    assert isinstance(context_manager, AsyncResponseContextManager)
    assert context_manager.__class__ is AsyncResponseContextManager
    async with context_manager as raw_response:
        assert isinstance(raw_response, AsyncAPIResponse)
        assert raw_response.__class__ is AsyncAPIResponse
        stream = await raw_response.parse()
        # ``AsyncStream``'s metaclass overrides ``__instancecheck__`` to reject
        # anything but an ``AsyncMessageStream``, so transparency is asserted on
        # ``__class__``, which the proxy forwards.
        assert stream.__class__ is AnthropicAsyncStream
        async for _ in stream:
            pass


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_raw_response_never_parsed(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A caller that only reads metadata still gets exactly one span."""
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
    )

    assert raw_response.headers is not None
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_raw_response_does_not_parse_early(
    span_exporter, async_anthropic_client, instrument_no_content, monkeypatch
):
    """Telemetry must not run the caller's deferred ``parse()``.

    ``parse()`` applies the caller's cast target and post-parser and populates
    the SDK's parse cache, so instrumentation reads the response body directly
    instead of calling it.
    """
    parse_calls = []
    original_parse = LegacyAPIResponse.parse

    def counting_parse(self, *args, **kwargs):
        parse_calls.append(1)
        return original_parse(self, *args, **kwargs)

    monkeypatch.setattr(LegacyAPIResponse, "parse", counting_parse)

    model = "claude-sonnet-5-5"
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert not parse_calls

    assert (await _parse_raw_response(raw_response)).model == model
    assert len(parse_calls) == 1


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_stream_wrap_failure_not_raised(
    span_exporter, async_anthropic_client, instrument_no_content, monkeypatch
):
    """A stream-wrapper failure must not break the caller's ``parse()``."""

    def boom(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(_raw_response, "_wrap_parsed_stream", boom)

    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        stream = await raw_response.parse()
        chunks = [chunk async for chunk in stream]

    assert chunks
    # The stream is uninstrumented, but the span is still finalized once.
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_raw_response_captures_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Content capture must work through the raw-response path too."""
    raw_response = (
        await async_anthropic_client.messages.with_raw_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        )
    )
    message = await _parse_raw_response(raw_response)

    span = span_exporter.get_finished_spans()[0]
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["parts"][0]["content"] == "Say hello in one word."
    assert output_messages[0]["parts"][0]["content"] == message.content[0].text


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_with_streaming_response_captures_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Content capture must work through the streamed raw-response path too."""
    async with async_anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        async for _ in await raw_response.parse():
            pass

    span = span_exporter.get_finished_spans()[0]
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["parts"][0]["content"] == "Say hello in one word."
    assert output_messages[0]["parts"][0]["content"] == "Hello!"


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_stream_propagation_error(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A mid-iteration stream error re-raises unchanged and fails the span."""
    model = "claude-sonnet-5-5"

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        async with (
            async_anthropic_client.messages.with_streaming_response.create(
                model=model,
                max_tokens=100,
                messages=[
                    {"role": "user", "content": "Say hello in one word."}
                ],
                stream=True,
            )
        ) as raw_response:
            stream = await raw_response.parse()
            sdk_stream = stream.stream
            sdk_stream._iterator = _AsyncErrorInjectingStreamDelegate(
                sdk_stream._iterator
            )
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.cassette("test_async_messages_create_streaming_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_streaming_raw_response_sync_close_defers_to_aclose(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """A sync close of an async response must not finalize the span itself.

    httpx rejects the sync close, and nothing on that path can await the stream
    wrapper, so ``aclose`` -- which the context manager runs on exit -- is left
    to finalize the abandoned stream with everything it accumulated.
    """
    model = "claude-sonnet-5-5"

    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        async for _ in await raw_response.parse():
            break
        with pytest.raises(RuntimeError):
            raw_response.http_response.close()
        assert span_exporter.get_finished_spans() == ()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model


@pytest.mark.cassette("test_async_messages_create_with_raw_response")
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_messages_raw_response_only_parse_to_records_telemetry(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Async half: an awaited cast parse still records the response."""
    model = "claude-sonnet-5-5"

    async with async_anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        message = await raw_response.parse(to=Message)

    assert isinstance(message, Message)
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == message.usage.output_tokens
    )


@pytest.mark.asyncio
async def test_async_raw_response_proxy_hooks_stack_over_one_response():
    """Two proxies over one async response each finalize their own invocation.

    Async half: the proxy replaces the response's ``aread``/``aclose``, so a
    second proxy must chain to the hooks the first installed.
    """
    first_stops = []
    second_stops = []

    class _FakeAsyncHTTPResponse:
        def __init__(self):
            self.close_calls = 0

        async def aclose(self):
            self.close_calls += 1

    class _FakeInvocation:
        def __init__(self, stops):
            self._stops = stops

        def stop(self):
            self._stops.append(True)

        context = Context()

    http_response = _FakeAsyncHTTPResponse()

    class _Raw:
        def __init__(self):
            self.http_response = http_response

    raw = _Raw()
    first = RawResponseProxy(raw, _FakeInvocation(first_stops), False)
    RawResponseProxy(raw, _FakeInvocation(second_stops), False)

    await first.http_response.aclose()

    assert first_stops == [True]
    assert second_stops == [True]
    assert http_response.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
@pytest.mark.parametrize("read_events_first", [False, True])
async def test_async_messages_text_stream_early_exit_captures_partial_text(
    span_exporter,
    async_anthropic_client,
    instrument_with_content,
    read_events_first,
):
    async with async_anthropic_client.messages.stream(
        model="claude-haiku-4-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        if read_events_first:
            async for event in stream:
                if event.type == "content_block_start":
                    break
        async for text in stream.text_stream:
            break
        assert text == "Hello."
        snapshot = stream.current_message_snapshot
        before_close = snapshot.model_dump()
        assert snapshot.stop_reason is None
        assert snapshot.usage.output_tokens == 2

    assert snapshot.model_dump() == before_close
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 2
    assert _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "Hello."}],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _has_thinking_param,
    reason="anthropic SDK too old to support 'thinking' parameter",
)
@pytest.mark.parametrize("use_beta", [False, True])
async def test_async_messages_text_stream_early_exit_preserves_thinking(
    span_exporter: InMemorySpanExporter,
    instrument_with_content: AnthropicInstrumentor,
    use_beta: bool,
) -> None:
    if use_beta and not _beta_supported:
        pytest.skip("anthropic SDK does not support beta.messages")
    thinking = "Reasoning before the answer."
    text = "The answer."
    body = incomplete_thinking_text_stream_sse_body(
        thinking=thinking, text=text
    )
    with local_anthropic_sse_server(body) as base_url:
        client = AsyncAnthropic(
            api_key="test_anthropic_api_key", base_url=base_url
        )
        try:
            messages = client.beta.messages if use_beta else client.messages
            async with messages.stream(
                model="claude-sonnet-4-20250514",
                max_tokens=100,
                thinking={"type": "enabled", "budget_tokens": 16},
                messages=[{"role": "user", "content": "Calculate 2 + 2."}],
            ) as stream:
                async for received_text in stream.text_stream:
                    break
                snapshot: Message = stream.current_message_snapshot
                before_close = snapshot.model_dump()
                assert snapshot.stop_reason is None
                assert snapshot.usage.output_tokens == 0
                assert [
                    block.thinking
                    for block in snapshot.content
                    if block.type == "thinking"
                ] == [thinking]
                assert received_text == text
        finally:
            await client.close()

    assert snapshot.model_dump() == before_close
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "content": thinking},
                {"type": "text", "content": text},
            ],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
async def test_async_messages_stream_text_stream_records_response(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """``stream.text_stream`` records the response the same as event iteration."""
    model = "claude-haiku-4-5"

    text = ""
    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        async for chunk in stream.text_stream:
            text += chunk

    assert text == "Hello."

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_01N2EGWxw2zHUcjTjToMivN6"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "claude-haiku-4-5-20251001"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "Hello."}
    ]


@pytest.mark.asyncio
async def test_async_messages_text_stream_early_exit_preserves_snapshot_and_content(
    span_exporter, instrument_with_content
):
    text = "partial response"
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = AsyncAnthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        async with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            async for received in stream.text_stream:
                break
            snapshot = stream.current_message_snapshot
            output_tokens = snapshot.usage.output_tokens
        await client.close()

    assert received == text

    assert snapshot.usage.output_tokens == output_tokens == 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": text}],
        }
    ]


@pytest.mark.asyncio
async def test_async_messages_stream_accessor_transition_preserves_text(
    span_exporter, instrument_with_content
):
    text = "partial response"
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = AsyncAnthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        async with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            await stream.__anext__()
            await stream.__anext__()
            async for received in stream.text_stream:
                break
            snapshot = stream.current_message_snapshot
            output_tokens = snapshot.usage.output_tokens
        await client.close()

    assert received == text

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": text}],
        }
    ]
    assert snapshot.usage.output_tokens == output_tokens == 0


@pytest.mark.asyncio
async def test_async_messages_stream_without_content_capture_does_not_accumulate_text(
    span_exporter, instrument_no_content
):
    text = "x" * 100_000
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = AsyncAnthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        async with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            await stream.__anext__()
            await stream.__anext__()
            await stream.__anext__()
            assert stream._self_block_states == {}
        await client.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
async def test_async_messages_stream_get_final_message_records_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """``get_final_message()`` drains the SDK's iterator and still records."""
    model = "claude-haiku-4-5"

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        message = await stream.get_final_message()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == message.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == message.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(message.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == message.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(message.stop_reason),
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
async def test_async_messages_stream_get_final_text_records_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """``get_final_text()`` drains the SDK's iterator and still records."""
    model = "claude-haiku-4-5"

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        text = await stream.get_final_text()

    assert text == "Hello."

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_01N2EGWxw2zHUcjTjToMivN6"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "claude-haiku-4-5-20251001"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
async def test_async_messages_stream_until_done_records_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """``until_done()`` drains the SDK's iterator and still records."""
    model = "claude-haiku-4-5"

    async with async_anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        await stream.until_done()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_01N2EGWxw2zHUcjTjToMivN6"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "claude-haiku-4-5-20251001"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio
@pytest.mark.vcr()
@pytest.mark.cassette("test_async_messages_stream")
@pytest.mark.parametrize("capture_content", [True, False])
async def test_async_messages_stream_text_stream_user_exception(
    request, span_exporter, async_anthropic_client, capture_content
):
    """A caller error while reading ``text_stream`` propagates and is recorded."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-haiku-4-5"
    error = ValueError("caller failed")

    with pytest.raises(ValueError, match="caller failed") as raised:
        async with async_anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        ) as stream:
            async for _ in stream.text_stream:
                raise error

    assert raised.value is error
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], int
    )
    # A snapshot was adopted before the error, so the response counts as an
    # incomplete failed exit.
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    if capture_content:
        assert _load_span_messages(
            span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": "Hello."}],
            }
        ]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


try:
    from anthropic.resources.beta.messages import (
        AsyncMessages as _AsyncBetaMessages,
    )

    _beta_supported = hasattr(_AsyncBetaMessages, "create")
except (ImportError, AttributeError):
    _beta_supported = False


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_beta_messages_create_basic(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test basic async beta message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_beta_messages_create_with_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test async beta message creation captures input and output content."""
    model = "claude-sonnet-5-5"
    prompt = "Say hello in one word."
    messages = [{"role": "user", "content": prompt}]

    response = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert input_messages[0]["parts"][0]["content"] == prompt

    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": response.content[0].text}
    ]


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_beta_messages_create_api_error(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that API errors in async beta message creation are recorded."""
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        await async_anthropic_client.beta.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_beta_messages_create_streaming(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test streaming async beta message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )
    assert isinstance(stream, AsyncMessagesStreamWrapper)

    async with stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_011CgwhcGRt4amPNqnjtM59d"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


# Anthropic 0.51 omitted ?beta=true on async stream requests, while newer versions
# include it; omit query from matching so the cassette matches both.
@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
async def test_async_beta_messages_stream(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test streaming async beta message stream produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_011CgwhcMrJNhcgTSwtBvaUE"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_beta_messages_with_raw_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that with_raw_response.create on async beta messages produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = (
        await async_anthropic_client.beta.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=messages,
        )
    )
    response = await _parse_raw_response(raw_response)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == response.model
    )
    assert span.attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ] == expected_input_tokens(response.usage)
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_create_streaming")
async def test_async_beta_messages_with_streaming_response(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test async beta message creation with streaming response produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with (
        async_anthropic_client.beta.messages.with_streaming_response.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        ) as raw_response
    ):
        stream = await raw_response.parse()
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"chat {model}"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_011CgwhcGRt4amPNqnjtM59d"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS] == "api.anthropic.com"
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_stream")
async def test_async_beta_messages_stream_interrupted_mid_iteration(
    monkeypatch, span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that mid-stream network failures in async beta stream propagate and record error.type."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._count == 1:
                raise ConnectionError("connection reset during stream")
            self._count += 1
            return await self._inner.__anext__()

        async def close(self):
            return await self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    async with async_anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        monkeypatch.setattr(
            stream, "stream", ErrorInjectingStreamDelegate(stream.stream)
        )
        with pytest.raises(
            ConnectionError, match="connection reset during stream"
        ):
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_stream")
async def test_async_beta_messages_stream_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that user raised exceptions from async beta.messages.stream are propagated."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        async with async_anthropic_client.beta.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            async for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_create_streaming")
async def test_async_beta_messages_create_streaming_with_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test content capture on async beta create(stream=True)."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    async with stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "Hello!"}
    ]


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_stream")
async def test_async_beta_messages_stream_with_content(
    span_exporter, async_anthropic_client, instrument_with_content
):
    """Test content capture on async beta.messages.stream()."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        async for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "Hello!"}
    ]


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_create_streaming")
async def test_async_beta_messages_create_streaming_interrupted_mid_iteration(
    monkeypatch, span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that mid-stream network failures in async beta create(stream=True) propagate and record error.type."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._count == 1:
                raise ConnectionError("connection reset during stream")
            self._count += 1
            return await self._inner.__anext__()

        async def close(self):
            return await self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    stream = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )
    monkeypatch.setattr(
        stream, "stream", ErrorInjectingStreamDelegate(stream.stream)
    )

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        async with stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_create_streaming")
async def test_async_beta_messages_create_streaming_user_exception(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Test that user raised exceptions in async beta create(stream=True) are propagated."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = await async_anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    with pytest.raises(ValueError, match="User raised exception"):
        async with stream:
            async for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_async_beta_messages_stream")
async def test_async_beta_messages_stream_closed_early_by_caller(
    span_exporter, async_anthropic_client, instrument_no_content
):
    """Caller-closing AsyncBetaMessages.stream early finalizes without error."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    async with async_anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        await anext(stream)
        await stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )


_stream_params = set(inspect.signature(_AsyncMessages.stream).parameters)

_UNSET_BASE_KWARGS = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Say hello in one word."}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("unset", UNSET_SENTINELS)
async def test_async_messages_create_omits_unset_sentinel_params(
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    vcr,
    caplog,
    unset,
):
    with vcr.use_cassette("test_async_messages_create_basic.yaml"):
        await async_anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            **unset_sampling_kwargs(unset, _create_params),
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("unset", UNSET_SENTINELS)
async def test_async_messages_create_streaming_omits_unset_sentinel_params(
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    vcr,
    caplog,
    unset,
):
    with vcr.use_cassette("test_async_messages_create_streaming.yaml"):
        stream = await async_anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            stream=True,
            **unset_sampling_kwargs(unset, _create_params),
        )
        async with stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.asyncio
@pytest.mark.parametrize("unset", UNSET_SENTINELS)
async def test_async_messages_stream_omits_unset_sentinel_params(
    span_exporter,
    async_anthropic_client,
    instrument_no_content,
    vcr,
    caplog,
    unset,
):
    with vcr.use_cassette("test_async_messages_stream.yaml"):
        async with async_anthropic_client.messages.stream(
            **_UNSET_BASE_KWARGS,
            **unset_sampling_kwargs(unset, _stream_params),
        ) as stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.asyncio
@pytest.mark.skipif(
    "temperature" not in _create_params,
    reason="installed anthropic has no `temperature` parameter",
)
async def test_async_messages_create_unset_sentinel_keeps_extra_body_fallback(
    span_exporter, async_anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_async_messages_create_basic.yaml"):
        await async_anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            temperature=NOT_GIVEN,
            extra_body={"temperature": 0.5},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.5
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    "temperature" not in _create_params,
    reason="installed anthropic has no `temperature` parameter",
)
async def test_async_messages_create_records_whole_number_sampling_params_as_doubles(
    span_exporter, async_anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_async_messages_create_basic.yaml"):
        await async_anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS, temperature=0, top_p=1
        )

    (span,) = span_exporter.get_finished_spans()
    temperature = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE]
    top_p = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P]
    assert temperature == 0.0
    assert isinstance(temperature, float)
    assert top_p == 1.0
    assert isinstance(top_p, float)


def _client_recording_current_span() -> tuple[AsyncAnthropic, list[int]]:
    seen: list[int] = []

    async def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    client = AsyncAnthropic(
        http_client=DefaultAsyncHttpxClient(event_hooks={"request": [hook]})
    )
    return client, seen


@pytest.mark.asyncio
async def test_async_messages_create_span_is_current_only_during_the_request(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_async_messages_create_basic.yaml"):
        await client.messages.create(**_UNSET_BASE_KWARGS)
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


@pytest.mark.asyncio
async def test_async_messages_create_streaming_span_is_not_current_between_reads(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_async_messages_create_streaming.yaml"):
        stream = await client.messages.create(
            **_UNSET_BASE_KWARGS, stream=True
        )
        assert not trace.get_current_span().get_span_context().is_valid
        async with stream:
            async for _ in stream:
                assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


@pytest.mark.asyncio
async def test_async_messages_stream_span_is_not_current_between_reads(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_async_messages_stream.yaml"):
        async with client.messages.stream(**_UNSET_BASE_KWARGS) as stream:
            assert not trace.get_current_span().get_span_context().is_valid
            async for _ in stream:
                assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


class _Pending:
    def __await__(self):
        yield


def test_async_messages_create_closed_while_request_is_pending_fails_the_span(
    span_exporter, instrument_no_content, monkeypatch
):
    monkeypatch.setattr(AsyncAnthropic, "post", lambda *_a, **_kw: _Pending())
    coro = AsyncAnthropic().messages.create(**_UNSET_BASE_KWARGS)
    coro.send(None)
    coro.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "GeneratorExit"


_RAW_MESSAGE = {
    "id": "msg_raw",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-20250514",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.mark.asyncio
async def test_async_raw_response_close_after_parse_runs_in_caller_context(
    span_exporter, instrument_no_content, monkeypatch
):
    closes: list[int] = []
    aclose = _http_lib.Response.aclose

    async def recording_aclose(self: _http_lib.Response) -> None:
        closes.append(trace.get_current_span().get_span_context().span_id)
        await aclose(self)

    async def body():
        yield json.dumps(_RAW_MESSAGE).encode()

    monkeypatch.setattr(_http_lib.Response, "aclose", recording_aclose)
    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda _request: _http_lib.Response(
                    200,
                    headers={"content-type": "application/json"},
                    content=body(),
                )
            )
        ),
    )
    async with client.messages.with_streaming_response.create(
        **_UNSET_BASE_KWARGS
    ) as response:
        await response.parse()
        assert len(span_exporter.get_finished_spans()) == 1
        closes.clear()

    assert closes
    assert set(closes) == {trace.INVALID_SPAN_ID}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("streaming_response", "stream", "read_mode", "expect_interrupted"),
    [
        pytest.param(False, True, "unread", True, id="raw-stream-unread"),
        pytest.param(
            True, True, "unread", True, id="streaming-response-stream-unread"
        ),
        pytest.param(
            True,
            True,
            "full_raw",
            False,
            id="streaming-response-stream-full-raw",
        ),
        pytest.param(
            True, True, "read", False, id="streaming-response-stream-read"
        ),
        pytest.param(
            True,
            False,
            "unread",
            False,
            id="streaming-response-nonstream-unread",
        ),
    ],
)
async def test_async_raw_response_unparsed_close_finish_reasons(
    span_exporter,
    instrument_no_content,
    streaming_response,
    stream,
    read_mode,
    expect_interrupted,
):
    body = (
        incomplete_text_stream_sse_body("hi")
        if stream
        else json.dumps(_RAW_MESSAGE).encode()
    )
    content_type = "text/event-stream" if stream else "application/json"

    class _AsyncBody(_http_lib.AsyncByteStream):
        async def __aiter__(self):
            yield body

    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda _request: _http_lib.Response(
                    200,
                    headers={"content-type": content_type},
                    stream=_AsyncBody(),
                )
            )
        ),
    )
    kwargs = {**_UNSET_BASE_KWARGS, **({"stream": True} if stream else {})}

    async def _consume(raw):
        if read_mode == "full_raw":
            assert b"".join(
                [chunk async for chunk in raw.http_response.aiter_raw()]
            )
        elif read_mode == "read":
            assert await raw.http_response.aread()

    if streaming_response:
        async with client.messages.with_streaming_response.create(
            **kwargs
        ) as raw:
            await _consume(raw)
    else:
        raw = await client.messages.with_raw_response.create(**kwargs)
        await _consume(raw)
        await raw.http_response.aclose()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    if expect_interrupted:
        assert not raw.http_response.is_stream_consumed
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("interrupted",)
    else:
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )


@pytest.mark.asyncio
async def test_async_messages_stream_response_aclose_during_pending_read_preserves_terminal_event(
    span_exporter, instrument_no_content
):
    """Closing ``stream.response`` during a read defers to the read's event."""
    terminal_events = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}\n\n'
        b"event: message_stop\n"
        b'data: {"type":"message_stop"}\n\n'
    )
    first_part = incomplete_text_stream_sse_body("hi")

    class _CloseDuringReadStream(_http_lib.AsyncByteStream):
        def __init__(self) -> None:
            self.stream_wrapper = None

        async def __aiter__(self):
            yield first_part
            assert self.stream_wrapper is not None
            await self.stream_wrapper.response.aclose()
            assert not span_exporter.get_finished_spans()
            yield terminal_events

    byte_stream = _CloseDuringReadStream()
    client = AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(
                lambda _request: _http_lib.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=byte_stream,
                )
            )
        ),
    )
    stream = await client.messages.create(**_UNSET_BASE_KWARGS, stream=True)
    byte_stream.stream_wrapper = stream
    events = [event async for event in stream]

    assert any(getattr(e, "type", None) == "message_delta" for e in events)
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
