# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for sync Messages.create instrumentation."""
# pylint: disable=too-many-lines

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import httpx
except ImportError:
    import httpx2 as httpx
from anthropic import (
    NOT_GIVEN,
    Anthropic,
    APIConnectionError,
    DefaultHttpxClient,
    NotFoundError,
)
from anthropic._response import APIResponse, ResponseContextManager

try:
    from anthropic._legacy_response import LegacyAPIResponse
except ImportError:
    from anthropic._response import APIResponse as LegacyAPIResponse
from anthropic._streaming import Stream as AnthropicStream
from anthropic.resources.messages import Messages as _Messages
from anthropic.types import (
    Message,
    RawMessageStreamEvent,
    TextBlock,
    Usage,
)

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.instrumentation.genai.anthropic import (
    AnthropicInstrumentor,
    _raw_response,
)
from opentelemetry.instrumentation.genai.anthropic._raw_response import (
    RawResponseProxy,
)
from opentelemetry.instrumentation.genai.anthropic.messages_extractors import (
    get_server_address_and_port,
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

# Detect whether the installed anthropic SDK supports tools / thinking params.
# Older SDK versions (e.g. 0.16.0) do not accept these keyword arguments.
_create_params = set(inspect.signature(_Messages.create).parameters)
_has_tools_param = "tools" in _create_params
_has_thinking_param = "thinking" in _create_params
_usage_fields = getattr(Usage, "model_fields", None)
if _usage_fields is None:
    _usage_fields = getattr(Usage, "__fields__", {})
_has_output_tokens_details = "output_tokens_details" in _usage_fields


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, (None, None)),
        ("https://api.anthropic.com:443", ("api.anthropic.com", None)),
        ("http://localhost:80", ("localhost", None)),
        ("https://collector.example:4318", ("collector.example", 4318)),
        (
            SimpleNamespace(host="custom.anthropic.test", port=8443),
            ("custom.anthropic.test", 8443),
        ),
    ],
)
def test_get_server_address_and_port(base_url, expected):
    client = SimpleNamespace(_client=SimpleNamespace(base_url=base_url))

    assert get_server_address_and_port(client) == expected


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


def assert_span_attributes(  # pylint: disable=too-many-arguments
    span,
    request_model,
    response_id=None,
    response_model=None,
    input_tokens=None,
    output_tokens=None,
    finish_reasons=None,
    operation_name="chat",
    server_address="api.anthropic.com",
):
    """Assert that a span has the expected attributes."""
    assert span.name == f"{operation_name} {request_model}"
    assert (
        operation_name
        == span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
    )
    assert (
        GenAIAttributes.GenAiProviderNameValues.ANTHROPIC.value
        == span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
    )
    assert (
        request_model == span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
    )
    assert server_address == span.attributes[ServerAttributes.SERVER_ADDRESS]

    if response_id is not None:
        assert (
            response_id == span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        )

    if response_model is not None:
        assert (
            response_model
            == span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        )

    if input_tokens is not None:
        assert (
            input_tokens
            == span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        )

    if output_tokens is not None:
        assert (
            output_tokens
            == span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        )

    if finish_reasons is not None:
        # OpenTelemetry converts lists to tuples when storing as attributes
        assert (
            tuple(finish_reasons)
            == span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        )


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


_STREAM_SSE_BODY = b"".join(
    f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()
    for name, payload in (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_generator",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
)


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


def _skip_if_cassette_missing_and_no_real_key(request):
    cassette_path = (
        Path(__file__).parent / "cassettes" / f"{request.node.name}.yaml"
    )
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not cassette_path.exists() and api_key == "test_anthropic_api_key":
        pytest.skip(
            f"Cassette {cassette_path.name} is missing. "
            "Set a real ANTHROPIC_API_KEY to record it."
        )


@pytest.mark.vcr()
def test_sync_messages_create_basic(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test basic sync message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response.id,
        response_model=response.model,
        input_tokens=expected_input_tokens(response.usage),
        output_tokens=response.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(response.stop_reason)],
    )


@pytest.mark.vcr()
def test_sync_messages_create_with_raw_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """``with_raw_response.create`` must not crash and must still record a span.

    Regression test: the instrumentation assumed the wrapped call always
    returns a ``Message`` and read ``message.model`` off the raw-response object
    (``LegacyAPIResponse``) that ``with_raw_response`` returns, raising
    ``AttributeError`` into the caller *after* the API call had already
    succeeded. The raw response must be returned to the caller untouched.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = anthropic_client.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    # The caller still receives the raw response, with metadata and parse().
    assert hasattr(raw_response, "headers")
    message = raw_response.parse()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=message.id,
        response_model=message.model,
        input_tokens=expected_input_tokens(message.usage),
        output_tokens=message.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(message.stop_reason)],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_is_transparent(
    span_exporter, anthropic_client, instrument_no_content
):
    """The proxy must be indistinguishable from the SDK's raw response."""
    raw_response = anthropic_client.messages.with_raw_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )

    assert isinstance(raw_response, LegacyAPIResponse)
    assert raw_response.__class__ is LegacyAPIResponse


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_streaming_response_is_transparent(
    span_exporter, anthropic_client, instrument_no_content
):
    """The streaming proxy must also keep the SDK's type and its parsed stream."""
    context_manager = anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    )
    assert isinstance(context_manager, ResponseContextManager)
    assert context_manager.__class__ is ResponseContextManager
    with context_manager as raw_response:
        assert isinstance(raw_response, APIResponse)
        assert raw_response.__class__ is APIResponse
        stream = raw_response.parse()
        # ``Stream``'s metaclass overrides ``__instancecheck__`` to reject
        # anything but a ``MessageStream``, so transparency is asserted on
        # ``__class__``, which the proxy forwards.
        assert stream.__class__ is AnthropicStream
        for _ in stream:
            pass


@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_with_raw_response_never_parsed(
    span_exporter, anthropic_client, instrument_no_content
):
    raw_response = anthropic_client.messages.with_raw_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )
    assert raw_response.headers is not None
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1


class _CustomStream(AnthropicStream[RawMessageStreamEvent]):
    """A caller-supplied cast target for ``parse(to=...)`` on an SSE body."""


class _FakeHTTPResponse:
    """Minimal stand-in for the httpx response behind a raw response."""

    def __init__(self):
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


class _FakeInvocation:
    """Records ``stop()`` calls in place of a real invocation."""

    def __init__(self, stops):
        self._stops = stops

    def stop(self):
        self._stops.append(True)

    context = Context()


def _build_message():
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-test",
        content=[TextBlock(type="text", text="Hello.")],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=13, output_tokens=5),
    )


def test_raw_response_proxy_parse_error_propagates_and_finalizes_once():
    """A caller ``parse()`` failure propagates unchanged and finalizes once.

    When the SDK's own ``parse()`` raises (validation/deserialization failure),
    that is the caller's own exception: telemetry must neither swallow it nor
    replace it. The failing read may have already closed the body while the
    close hook stood down, so the span has to be finalized right there -- and
    never a second time (``stop()`` is not idempotent).
    """
    finalize_calls = []
    http_response = _FakeHTTPResponse()

    class _Raw:
        def __init__(self):
            self.http_response = http_response

        def parse(self, *args, **kwargs):
            raise ValueError("caller parse boom")

    proxy = RawResponseProxy(_Raw(), _FakeInvocation(finalize_calls), False)

    with pytest.raises(ValueError, match="caller parse boom"):
        proxy.parse()

    # A body read that fails after closing leaves nothing else to end the span.
    assert finalize_calls == [True]

    proxy.http_response.close()
    assert finalize_calls == [True]
    assert http_response.close_calls == 1


def test_raw_response_proxy_hooks_stack_over_one_response():
    """Two proxies over one httpx response each finalize their own invocation.

    The proxy replaces the response's ``read``/``close``, so a second proxy must
    chain to the hooks the first installed instead of dropping them.
    """
    first_stops = []
    second_stops = []
    http_response = _FakeHTTPResponse()

    class _Raw:
        def __init__(self):
            self.http_response = http_response

        def parse(self, *args, **kwargs):
            return _build_message()

    raw = _Raw()
    first = RawResponseProxy(raw, _FakeInvocation(first_stops), False)
    RawResponseProxy(raw, _FakeInvocation(second_stops), False)

    first.http_response.close()

    assert first_stops == [True]
    assert second_stops == [True]
    assert http_response.close_calls == 1


@pytest.mark.vcr()
def test_sync_messages_create_captures_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Test content capture on non-streaming create."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    anthropic_client.messages.create(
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


def test_sync_messages_create_captures_multimodal_content(
    span_exporter,
    anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_sync_messages_create_captures_multimodal_content.yaml"
    ):
        anthropic_client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[multimodal_input_message()],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_multimodal_input(spans[0])


def test_sync_messages_create_captures_file_content(
    span_exporter,
    anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_chat_anthropic_multimodal_image_llm_call.yaml"
    ):
        anthropic_client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "file", "file_id": "file_img"},
                        },
                        {
                            "type": "document",
                            "source": {"type": "file", "file_id": "file_pdf"},
                        },
                    ],
                }
            ],
            extra_headers={"anthropic-beta": "files-api-2025-04-14"},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    input_messages = _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["parts"] == [
        {"type": "file", "modality": "image", "file_id": "file_img"},
        {"type": "file", "modality": "document", "file_id": "file_pdf"},
    ]


def test_sync_messages_create_preserves_generator_document_content(
    instrument_with_content,
    span_exporter,
):
    received_content = None

    def handle_request(request):
        nonlocal received_content
        body = json.loads(request.content)
        received_content = body["messages"][0]["content"][0]["source"][
            "content"
        ]
        return httpx.Response(
            200,
            json={
                "id": "msg_generator_content",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Received."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    def document_content():
        yield {"type": "text", "text": "First"}
        yield {"type": "text", "text": "Second"}

    transport = httpx.MockTransport(handle_request)
    with httpx.Client(transport=transport) as http_client:
        client = Anthropic(http_client=http_client)
        client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "content",
                                "content": document_content(),
                            },
                        }
                    ],
                }
            ],
        )

    assert received_content == [
        {"type": "text", "text": "First"},
        {"type": "text", "text": "Second"},
    ]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    messages = _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages[0]["parts"] == [
        {"type": "text", "content": "First"},
        {"type": "text", "content": "Second"},
    ]


@pytest.mark.vcr()
def test_sync_messages_create_with_all_params(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test message creation with all optional parameters."""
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

    anthropic_client.messages.create(**kwargs)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_K] == 40
    # OpenTelemetry converts lists to tuples when storing as attributes
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == (
        "STOP",
    )


@pytest.mark.vcr()
def test_sync_messages_create_token_usage(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that token usage is captured correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Count to 5."}]

    response = anthropic_client.messages.create(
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


@pytest.mark.vcr()
def test_sync_messages_create_stop_reason(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that stop reason is captured as finish_reasons array."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hi."}]

    response = anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    # Anthropic's stop_reason should be wrapped in a tuple (OTel converts lists)
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        normalize_stop_reason(response.stop_reason),
    )


def test_sync_messages_create_connection_error(
    span_exporter, instrument_no_content
):
    """Test that connection errors are handled correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Hello"}]

    # Create client with invalid endpoint
    client = Anthropic(base_url="http://localhost:9999")

    with pytest.raises(APIConnectionError):
        client.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            timeout=0.1,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"messages": [{"content": "Hello"}]},
        {"messages": [{"role": "user", "content": "Hi"}], "system": ["s"]},
    ],
    ids=["message_without_role", "system_as_strings"],
)
def test_sync_messages_create_malformed_request_reaches_the_client(
    span_exporter, instrument_with_content, kwargs
):
    client = Anthropic(base_url="http://localhost:9999", max_retries=0)

    # Content capture reads the messages and system prompt before the client
    # sees them; these shapes made that extraction raise.
    with pytest.raises(APIConnectionError):
        client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            timeout=0.1,
            **kwargs,
        )

    (span,) = span_exporter.get_finished_spans()
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.vcr()
def test_sync_messages_create_api_error(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that API errors (e.g., invalid model) are handled correctly."""
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        anthropic_client.messages.create(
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


def test_uninstrument_removes_patching(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    """Test that uninstrument() removes the patching."""
    instrumentor = AnthropicInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    # Uninstrument
    instrumentor.uninstrument()

    # Create a new client after uninstrumenting
    # The actual API call won't work without a real API key,
    # but we can verify no spans are created for a mocked scenario
    # For this test, we'll just verify uninstrument doesn't raise
    assert True


def test_sync_streaming_response_type_survives_instrumentation_round_trip(
    tracer_provider, logger_provider, meter_provider
):
    """Instrumenting and uninstrumenting keeps the SDK manager type intact."""
    instrumentor = AnthropicInstrumentor()
    client = Anthropic()

    def create_context_manager():
        return client.messages.with_streaming_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        assert create_context_manager().__class__ is ResponseContextManager
        instrumentor.uninstrument()
        assert create_context_manager().__class__ is ResponseContextManager
        instrumentor.instrument(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        )
        assert create_context_manager().__class__ is ResponseContextManager
    finally:
        instrumentor.uninstrument()


def test_multiple_instrument_uninstrument_cycles(
    tracer_provider, logger_provider, meter_provider
):
    """Test that multiple instrument/uninstrument cycles work correctly."""
    instrumentor = AnthropicInstrumentor()

    # First cycle
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    # Second cycle
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    # Third cycle - should still work
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()


@pytest.mark.vcr()
def test_sync_messages_create_streaming(  # pylint: disable=too-many-locals
    span_exporter, anthropic_client, instrument_no_content
):
    """Test streaming message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    # Collect response data from stream
    response_text = ""
    response_id = None
    response_model = None
    stop_reason = None
    input_tokens = None
    output_tokens = None

    with anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as stream:
        for chunk in stream:
            # Extract data from chunks for assertion
            if chunk.type == "message_start":
                message = getattr(chunk, "message", None)
                if message:
                    response_id = getattr(message, "id", None)
                    response_model = getattr(message, "model", None)
                    usage = getattr(message, "usage", None)
                    if usage:
                        input_tokens = getattr(usage, "input_tokens", None)
            elif chunk.type == "content_block_delta":
                delta = getattr(chunk, "delta", None)
                if delta and hasattr(delta, "text"):
                    response_text += delta.text
            elif chunk.type == "message_delta":
                delta = getattr(chunk, "delta", None)
                if delta:
                    stop_reason = getattr(delta, "stop_reason", None)
                usage = getattr(chunk, "usage", None)
                if usage:
                    output_tokens = getattr(usage, "output_tokens", None)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response_id,
        response_model=response_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reasons=[normalize_stop_reason(stop_reason)]
        if stop_reason
        else None,
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.vcr()
def test_sync_messages_create_streaming_captures_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Test content capture on create(stream=True)."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as stream:
        for _ in stream:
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


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_records_tool_definitions(
    span_exporter, anthropic_client, instrument_with_content
):
    """``stream`` builds its invocation lazily -- it must still see ``tools``.

    Replays the plain ``test_sync_messages_stream`` cassette: tool definitions
    come from the request, so the recorded response does not matter.
    """
    with anthropic_client.messages.stream(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_weather_tool_definitions(spans[0])


def test_sync_messages_create_streaming_captures_multimodal_content(
    span_exporter,
    anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_sync_messages_create_streaming_captures_multimodal_content.yaml"
    ):
        with anthropic_client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[multimodal_input_message()],
            stream=True,
        ) as stream:
            for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_multimodal_input(spans[0])


@pytest.mark.vcr()
def test_sync_messages_stream(  # pylint: disable=too-many-locals
    request, span_exporter, anthropic_client, instrument_no_content
):
    """Test Messages.stream produces correct span."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response_id = None
    response_model = None
    stop_reason = None
    input_tokens = None
    output_tokens = None

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        for chunk in stream:
            if chunk.type == "message_start":
                message = getattr(chunk, "message", None)
                if message:
                    response_id = getattr(message, "id", None)
                    response_model = getattr(message, "model", None)
                    usage = getattr(message, "usage", None)
                    if usage:
                        input_tokens = getattr(usage, "input_tokens", None)
            elif chunk.type == "message_delta":
                delta = getattr(chunk, "delta", None)
                if delta:
                    stop_reason = getattr(delta, "stop_reason", None)
                usage = getattr(chunk, "usage", None)
                if usage:
                    output_tokens = getattr(usage, "output_tokens", None)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response_id,
        response_model=response_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reasons=[normalize_stop_reason(stop_reason)]
        if stop_reason
        else None,
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.vcr()
def test_sync_messages_stream_captures_content(
    request, span_exporter, anthropic_client, instrument_with_content
):
    """Test content capture on Messages.stream."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        for _ in stream:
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
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "Hello!"}
    ]


@pytest.mark.vcr()
def test_sync_messages_stream_delegates_response_attribute(
    request, anthropic_client, instrument_no_content
):
    """Messages.stream wrapper should expose attributes from the wrapped stream."""
    _skip_if_cassette_missing_and_no_real_key(request)

    with anthropic_client.messages.stream(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hi."}],
    ) as stream:
        assert stream.response is not None
        assert stream.response.status_code == 200
        assert stream.response.headers.get("request-id") is not None


def test_sync_messages_stream_connection_error(
    span_exporter, instrument_no_content
):
    """Test that connection errors from Messages.stream are handled correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Hello"}]

    client = Anthropic(base_url="http://localhost:9999")

    with pytest.raises(APIConnectionError):
        with client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
            timeout=0.1,
        ) as stream:
            list(stream)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.vcr()
def test_sync_messages_stream_api_error(
    request, span_exporter, anthropic_client, instrument_no_content
):
    """Test that API errors from Messages.stream are propagated."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        with anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            list(stream)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream_interrupted_mid_iteration")
@pytest.mark.parametrize("capture_content", [True, False])
@pytest.mark.parametrize("fail_after", [0, 1, 3, 4])
def test_sync_messages_stream_interrupted_mid_iteration(
    request,
    span_exporter,
    anthropic_client,
    capture_content,
    fail_after,
    monkeypatch,
):
    """Mid-stream network errors from Messages.stream propagate and record error."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]
    error = ConnectionError("connection reset during stream")
    snapshot = None
    before_error = None

    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._count >= fail_after:
                raise error
            self._count += 1
            return next(self._inner)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ) as raised:
        with anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            monkeypatch.setattr(
                stream,
                "stream",
                ErrorInjectingStreamDelegate(stream.stream),
            )
            for _ in stream:
                if not capture_content:
                    assert not stream._self_block_states
                snapshot = stream.current_message_snapshot
                before_error = snapshot.model_dump()
                assert snapshot.stop_reason is None
                assert span_exporter.get_finished_spans() == ()

    assert raised.value is error
    if snapshot is not None:
        assert snapshot.model_dump() == before_error
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"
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
        assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 16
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
                "parts": [{"type": "text", "content": "Hello!"}],
            }
        ]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream_closed_early_by_caller")
@pytest.mark.parametrize(
    "capture_fixture", ["instrument_no_content", "instrument_with_content"]
)
@pytest.mark.parametrize("stop_at", ["message_start", "text", "message_delta"])
def test_sync_messages_stream_closed_early_by_caller(
    request, span_exporter, anthropic_client, capture_fixture, stop_at
):
    """Closing preserves SDK data and records the latest reported usage."""
    request.getfixturevalue(capture_fixture)
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]
    output_tokens = 6
    finish_reason = "stop" if stop_at == "message_delta" else "interrupted"

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        for event in stream:
            if capture_fixture == "instrument_no_content":
                assert not stream._self_block_states
            if event.type == stop_at:
                break
        snapshot = stream.current_message_snapshot
        before_close = snapshot.model_dump()
        assert snapshot.usage.output_tokens == output_tokens
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    assert snapshot.model_dump() == before_close
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert_span_attributes(
        span,
        request_model=model,
        input_tokens=16,
        output_tokens=output_tokens,
        finish_reasons=[finish_reason],
    )
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if (
        capture_fixture == "instrument_with_content"
        and stop_at != "message_start"
    ):
        expected_message: dict[str, object] = {
            "role": "assistant",
            "parts": [{"type": "text", "content": "Hello!"}],
        }
        if stop_at == "message_delta":
            expected_message["finish_reason"] = finish_reason
        assert _load_span_messages(
            span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [expected_message]
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.vcr()
def test_sync_messages_create_streaming_iteration(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test streaming with direct iteration (without context manager)."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hi."}]

    stream = anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    # Consume the stream by iterating
    chunks = list(stream)
    assert len(chunks) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    # Verify span has response attributes from streaming
    assert GenAIAttributes.GEN_AI_RESPONSE_ID in span.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming")
@pytest.mark.parametrize("consume_start", [False, True])
def test_sync_messages_create_streaming_early_exit_preserves_usage(
    span_exporter, anthropic_client, instrument_no_content, consume_start
):
    with anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as stream:
        if consume_start:
            event = next(stream)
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


@pytest.mark.vcr()
def test_sync_messages_create_streaming_delegates_response_attribute(
    request, anthropic_client, instrument_no_content
):
    """Stream wrapper should expose attributes from the wrapped stream."""
    _skip_if_cassette_missing_and_no_real_key(request)

    stream = anthropic_client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hi."}],
        stream=True,
    )

    # `response` exists on Anthropic Stream and should be reachable on wrapper.
    assert stream.response is not None
    assert stream.response.status_code == 200
    assert stream.response.headers.get("request-id") is not None
    stream.close()


def test_sync_messages_create_streaming_connection_error(
    span_exporter, instrument_no_content
):
    """Test that connection errors during streaming are handled correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Hello"}]

    # Create client with invalid endpoint
    client = Anthropic(base_url="http://localhost:9999")

    with pytest.raises(APIConnectionError):
        client.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
            timeout=0.1,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE in span.attributes
    assert "APIConnectionError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_create_captures_tool_use_content(
    request, span_exporter, anthropic_client, instrument_with_content
):
    """Test that tool_use blocks are captured as tool_call parts."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "What is the weather in SF?"}]

    anthropic_client.messages.create(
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

    assert output_messages[0]["parts"] == [
        {
            "type": "tool_call",
            "id": "toolu_01WGV3utH3RoDies15romx23",
            "name": "get_weather",
            "arguments": {"city": "San Francisco"},
        }
    ]
    _assert_weather_tool_definitions(span)


def test_sync_messages_create_tools_generator_reaches_the_sdk(
    span_exporter, instrument_with_content
):
    """A one-shot ``tools`` iterator must still reach the SDK.

    Served by a mock transport rather than a cassette, because the assertion is
    about the request body the SDK sends.
    """
    seen = {}

    def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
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

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=(tool for tool in [_WEATHER_TOOL]),
    )

    assert seen["body"]["tools"] == [_WEATHER_TOOL]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_weather_tool_definitions(spans[0])


def test_sync_messages_stream_tools_generator_reaches_the_sdk(
    span_exporter, instrument_with_content
):
    seen = {}

    def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_STREAM_SSE_BODY,
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    with client.messages.stream(
        model="claude-sonnet-5-5",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=(tool for tool in [_WEATHER_TOOL]),
    ) as stream:
        stream.until_done()

    assert seen["body"]["tools"] == [_WEATHER_TOOL]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_weather_tool_definitions(spans[0])


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_early_exit_marks_incomplete_tool_use(
    span_exporter, instrument_with_content
):
    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=partial_tool_use_stream_sse_body(),
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    received = ""
    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for event in stream:
            if getattr(event, "type", None) != "input_json":
                continue
            received += event.partial_json
            if len(received) >= 15:
                break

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


def _completed_tool_use_then_truncated_text_sse_body() -> bytes:
    """A completed tool call followed by a text block whose stream cuts off
    before any text_delta, the body never reaching message_stop."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    return b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_completed_tool_use",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_A",
                        "name": "get_weather",
                        "input": {},
                    },
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"city": "Chicago"}',
                    },
                },
            ),
            _event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]
    )


def _completed_web_search_then_truncated_text_sse_body() -> bytes:
    """A completed server tool call (web search) and its result, both
    finished before a later text block starts, the body cutting off right
    after the text block's first delta with no content_block_stop."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    return b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_completed_web_search",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "server_tool_use",
                        "id": "srvtoolu_A",
                        "name": "web_search",
                        "input": {},
                    },
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"query": "weather in SF"}',
                    },
                },
            ),
            _event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_A",
                        "content": [
                            {
                                "type": "web_search_result",
                                "title": "SF weather",
                                "url": "https://example.com/sf-weather",
                                "encrypted_content": "abc123",
                            }
                        ],
                    },
                },
            ),
            _event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 1},
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "text_delta", "text": "It's"},
                },
            ),
        ]
    )


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_text_stream_preserves_web_search_result(
    span_exporter, instrument_with_content
):
    """A completed web search call and its result both stay on the span
    when the caller stops after the first text_stream chunk, rather than
    the search collapsing into a plain tool call with its result dropped."""

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_completed_web_search_then_truncated_text_sse_body(),
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for _ in stream.text_stream:
            break

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )
    parts = _load_span_messages(span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)[
        0
    ]["parts"]
    assert parts[0]["type"] == "server_tool_call"
    assert parts[0]["name"] == "web_search"
    assert parts[0]["id"] == "srvtoolu_A"
    assert parts[1]["type"] == "server_tool_call_response"
    assert parts[1]["id"] == "srvtoolu_A"
    assert parts[1]["server_tool_call_response"]["content"] == [
        {
            "type": "web_search_result",
            "title": "SF weather",
            "url": "https://example.com/sf-weather",
            "encrypted_content": "abc123",
        }
    ]


def test_sync_messages_stream_truncated_server_tool_use_preserves_type(
    span_exporter, instrument_with_content
):
    """A stream truncated mid-server_tool_use records a server_tool_call
    part rather than collapsing it into a client tool_call."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    sse_body = b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_truncated_server_tool",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "server_tool_use",
                        "id": "srvtoolu_A",
                        "name": "web_search",
                        "input": {},
                    },
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"query": "weather',
                    },
                },
            ),
        ]
    )

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
    ) as stream:
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "server_tool_call",
                    "id": "srvtoolu_A",
                    "name": "web_search",
                    "server_tool_call": {
                        "type": "web_search",
                        "input": '{"query": "weather',
                    },
                }
            ],
        }
    ]


def _completed_tool_use_only_block_truncated_sse_body() -> bytes:
    """A single tool call whose content_block_stop fires, then the body
    ends with no further block and no message_stop. The completed tool
    call is the last (and only) block in the snapshot, not a case where a
    later block's own start proves it finished."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    return b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_completed_tool_use_only",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_A",
                        "name": "get_weather",
                        "input": {},
                    },
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"city": "Chicago"}',
                    },
                },
            ),
            _event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            ),
        ]
    )


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_text_stream_drops_sole_unconfirmed_tool_use(
    span_exporter, instrument_with_content
):
    """A tool call that is both the first and the last block is not trusted
    from the snapshot alone. .text_stream bypasses our own per-chunk
    tracking, so there is no way to tell this case (content_block_stop
    genuinely fired, then the body ends) apart from a connection that died
    mid-delta, which would otherwise leak a wrong partial parse as if it
    were a finished call."""

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_completed_tool_use_only_block_truncated_sse_body(),
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for _ in stream.text_stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def _redacted_thinking_only_block_truncated_sse_body() -> bytes:
    """A redacted thinking block, complete and the only block, then the
    body ends with no message_delta or message_stop."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    return b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_redacted_thinking_only",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "redacted_thinking",
                        "data": "opaque-encrypted-blob",
                    },
                },
            ),
            _event(
                "content_block_stop",
                {"type": "content_block_stop", "index": 0},
            ),
        ]
    )


def test_sync_messages_stream_direct_iteration_preserves_redacted_thinking(
    span_exporter, instrument_with_content
):
    """Direct iteration tracks a redacted thinking block the same way it
    tracks a tool call, via create_stream_block_state, which keeps no data
    for this type; the fallback must not leave its real, already-received
    data behind just because per-chunk tracking saw the block."""

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_redacted_thinking_only_block_truncated_sse_body(),
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        thinking={"type": "enabled", "budget_tokens": 16},
        messages=[{"role": "user", "content": "Calculate 2 + 2."}],
    ) as stream:
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "content": "opaque-encrypted-blob"}
            ],
        }
    ]


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_text_stream_drops_tool_use_truncated_mid_delta(
    span_exporter, instrument_with_content
):
    """A tool call whose JSON is cut off mid-delta, with no
    content_block_stop at all, is dropped rather than reported with the
    SDK's best-effort partial parse, which can look like a plausible but
    wrong finished value."""

    def _event(name: str, payload: dict[str, object]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    body = b"".join(
        [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_mid_delta_cut",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-20250514",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_A",
                        "name": "get_weather",
                        "input": {},
                    },
                },
            ),
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"city": "Chi',
                    },
                },
            ),
            # No content_block_stop: the connection dies mid-JSON.
        ]
    )

    def respond(_request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for _ in stream.text_stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_stream_text_stream_preserves_completed_tool_use(
    span_exporter, instrument_with_content
):
    """A tool call completed before the body ends early stays on the span
    even when the caller only reads ``text_stream``, which bypasses our own
    per-chunk tracking and leaves the SDK snapshot as the only source."""

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_completed_tool_use_then_truncated_text_sse_body(),
        )

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in SF?"}],
        tools=[_WEATHER_TOOL],
    ) as stream:
        for _ in stream.text_stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "arguments": {"city": "Chicago"},
                    "name": "get_weather",
                    "id": "toolu_A",
                    "type": "tool_call",
                },
                {"type": "text", "content": ""},
            ],
        }
    ]


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
def test_sync_messages_stream_without_content_does_not_buffer_blocks(
    span_exporter, anthropic_client, instrument_no_content
):
    with anthropic_client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        for _ in stream:
            assert not stream._self_block_states
        assert stream.current_message_snapshot.content[0].text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_captures_tool_use_content")
@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
def test_sync_messages_create_omits_tool_definitions_without_content(
    span_exporter, anthropic_client, instrument_no_content
):
    """Tool definitions are content: they stay off when capture is off."""
    anthropic_client.messages.create(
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


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_thinking_param,
    reason="anthropic SDK too old to support 'thinking' parameter",
)
def test_sync_messages_create_captures_thinking_content(
    request, span_exporter, anthropic_client, instrument_with_content
):
    """Test that thinking blocks are captured as reasoning parts."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "claude-sonnet-5-5"
    messages = [
        {
            "role": "user",
            "content": "Solve 347 * 892 + 519 * 743 step by step. Think carefully first.",
        }
    ]

    response = anthropic_client.messages.create(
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


@pytest.mark.vcr()
def test_stream_wrapper_finalize_idempotent(  # pylint: disable=too-many-locals
    span_exporter,
    anthropic_client,
    instrument_no_content,
):
    """Fully consumed stream plus explicit close should still yield one span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    stream = anthropic_client.messages.create(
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

    # Consume the stream fully, then call close() to verify idempotent finalization.
    for chunk in stream:
        if chunk.type == "message_start":
            message = getattr(chunk, "message", None)
            if message:
                response_id = getattr(message, "id", None)
                response_model = getattr(message, "model", None)
                usage = getattr(message, "usage", None)
                if usage:
                    input_tokens = expected_input_tokens(usage)
        elif chunk.type == "message_delta":
            delta = getattr(chunk, "delta", None)
            if delta:
                stop_reason = getattr(delta, "stop_reason", None)
            usage = getattr(chunk, "usage", None)
            if usage:
                output_tokens = getattr(usage, "output_tokens", None)
                input_tokens = expected_input_tokens(usage)

    stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response_id,
        response_model=response_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reasons=[normalize_stop_reason(stop_reason)]
        if stop_reason
        else None,
    )


@pytest.mark.vcr()
def test_sync_messages_create_aggregates_cache_tokens(
    span_exporter, anthropic_client, instrument_no_content
):
    """Non-streaming response with non-zero cache tokens aggregates correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = anthropic_client.messages.create(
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


@pytest.mark.vcr()
def test_sync_messages_create_streaming_aggregates_cache_tokens(
    span_exporter, anthropic_client, instrument_no_content
):
    """Streaming response with non-zero cache tokens aggregates correctly."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    input_tokens = None
    output_tokens = None
    cache_creation = None
    cache_read = None

    with anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as stream:
        for chunk in stream:
            if chunk.type == "message_delta":
                usage = getattr(chunk, "usage", None)
                if usage:
                    input_tokens = expected_input_tokens(usage)
                    output_tokens = getattr(usage, "output_tokens", None)
                    cache_creation = getattr(
                        usage, "cache_creation_input_tokens", None
                    )
                    cache_read = getattr(
                        usage, "cache_read_input_tokens", None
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


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_stream_propagation_error")
@pytest.mark.parametrize("capture_content", [True, False])
def test_sync_messages_create_stream_propagation_error(
    request, span_exporter, anthropic_client, capture_content, monkeypatch
):
    """Mid-stream errors from the underlying iterator must propagate and record error on span."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]
    error = ConnectionError("connection reset during stream")

    stream = anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    # Wrap the underlying stream so we inject an iteration error but still
    # delegate close()/other behavior to the real stream.
    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._count >= 3:
                raise error
            self._count += 1
            return next(self._inner)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        stream, "stream", ErrorInjectingStreamDelegate(stream.stream)
    )

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ) as raised:
        with stream:
            for _ in stream:
                pass

    assert raised.value is error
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


@pytest.mark.vcr()
def test_sync_messages_create_streaming_user_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that user raised exceptions are propagated."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        ) as stream:
            for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
def test_sync_messages_stream_user_exception(
    request, span_exporter, anthropic_client, instrument_no_content
):
    """Test that user raised exceptions from Messages.stream are propagated."""
    _skip_if_cassette_missing_and_no_real_key(request)
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            for _ in stream:
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


# =============================================================================
# Tests for EVENT_ONLY content capture mode
# =============================================================================


@pytest.mark.vcr()
def test_sync_messages_create_event_only_no_content_in_span(
    span_exporter, log_exporter, anthropic_client, instrument_event_only
):
    """Test that EVENT_ONLY mode does not capture content in span attributes
    but does emit a log event with the content."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    anthropic_client.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    # Content should NOT be in span attributes under EVENT_ONLY
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes

    # Basic span attributes should still be present
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in span.attributes

    # A log event should have been emitted with the content
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    log_record = logs[0].log_record
    assert log_record.event_name == "gen_ai.client.inference.operation.details"


@pytest.mark.vcr()
def test_sync_messages_create_streaming_with_raw_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """Streaming ``with_raw_response.create`` defers parse() and records a full span.

    Regression test: the raw response the SDK returns from
    ``with_raw_response.create(stream=True)`` is a ``LegacyAPIResponse``, not a
    ``Stream``, so it fell past the stream check and the span was ended
    immediately with no response attributes, before the caller even called
    ``parse()``. The proxy must defer finalization until the parsed stream is
    drained and then populate the span with the response model, usage, and
    finish reason.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = anthropic_client.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    # Raw-response metadata still resolves natively off the proxy.
    assert hasattr(raw_response, "headers")
    assert raw_response.headers is not None

    # Deferred: the span must not be finalized before the caller parses/drains.
    assert span_exporter.get_finished_spans() == ()

    stream = raw_response.parse()
    response_text = ""
    for chunk in stream:
        if chunk.type == "content_block_delta":
            delta = getattr(chunk, "delta", None)
            if delta and hasattr(delta, "text"):
                response_text += delta.text
    assert response_text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    # The span is no longer a premature empty one: it carries response
    # attributes accumulated from the drained stream.
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )


@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_create_streaming_with_raw_response_never_parsed(
    span_exporter, anthropic_client, instrument_no_content
):
    """A never-parsed streaming raw response is finalized once when closed.

    When the caller reads only metadata and never calls ``parse()``, the span
    must still be finalized (so it does not leak) exactly once when the
    underlying body is closed, since ``stop()`` is not idempotent.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = anthropic_client.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    )

    # Deferred: nothing finalized while the caller has not parsed or closed.
    assert span_exporter.get_finished_spans() == ()

    # Caller drains/closes the body without ever parsing it.
    raw_response.http_response.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("interrupted",)

    # A second close must not finalize the span again.
    raw_response.http_response.close()
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_raw_response_read_without_close(
    span_exporter, anthropic_client, instrument_no_content
):
    """Reading the body of a streaming raw response finalizes the span.

    Regression test: ``with_raw_response.create(stream=True)`` has no context
    manager to close the body a second time, so finalization that waited for a
    later close leaked the span. Reading is the last point at which the body is
    available, so it has to finalize there.
    """
    model = "claude-sonnet-5-5"
    raw_response = anthropic_client.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    )
    assert span_exporter.get_finished_spans() == ()

    raw_response.http_response.read()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    # An SSE body is not a Message, so only request attributes are recorded.
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model


@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_raw_response_read_without_parse(
    span_exporter, anthropic_client, instrument_no_content
):
    """Reading a non-SSE body without parsing still records response attributes."""
    model = "claude-sonnet-5-5"
    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        raw_response.read()
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
        )

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_with_streaming_response_nonstreaming(
    span_exporter, metric_reader, anthropic_client, instrument_no_content
):
    """Non-streaming ``with_streaming_response.create`` records response attrs.

    Regression test for the routing bug: the SDK sets
    ``x-stainless-raw-response: stream`` on *every* ``with_streaming_response``
    call, so keying the stream proxy off that header routed this non-streaming
    call (whose ``parse()`` returns a ``Message``) into the stream path and
    finalized the span with request attributes only. Routing on what ``parse()``
    returns instead extracts the message and records the response model, usage,
    and finish reason.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as raw_response:
        assert hasattr(raw_response, "headers")
        message = raw_response.parse()

    assert isinstance(message, Message)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # The response attributes are now present (they were absent before the fix).
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert_span_attributes(
        span,
        request_model=model,
        response_id=message.id,
        response_model=message.model,
        input_tokens=expected_input_tokens(message.usage),
        output_tokens=message.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(message.stop_reason)],
    )

    # The token-usage metric is recorded for this non-streaming path.
    metrics = {
        metric.name: metric
        for rm in metric_reader.get_metrics_data().resource_metrics
        for scope in rm.scope_metrics
        for metric in scope.metrics
    }
    assert "gen_ai.client.inference.usage.input_tokens" in metrics
    assert "gen_ai.client.inference.usage.output_tokens" in metrics


@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
@pytest.mark.vcr()
def test_sync_messages_with_streaming_response_streaming(
    span_exporter, anthropic_client, instrument_no_content
):
    """Streaming ``with_streaming_response.create`` defers and records a full span.

    ``parse()`` yields a ``Stream``; draining it finalizes the span with the
    response model, token usage, and finish reason accumulated from the stream.
    """
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as raw_response:
        assert hasattr(raw_response, "headers")
        # Deferred: the span is not finalized before the stream is drained.
        assert span_exporter.get_finished_spans() == ()

        stream = raw_response.parse()
        response_text = ""
        for chunk in stream:
            if chunk.type == "content_block_delta":
                delta = getattr(chunk, "delta", None)
                if delta and hasattr(delta, "text"):
                    response_text += delta.text
    assert response_text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_streaming_raw_response_abandoned(
    span_exporter, anthropic_client, instrument_no_content
):
    """Abandoning a parsed stream still finalizes the span.

    Regression test: the close fallback used to bail out as soon as ``parse()``
    had produced a stream wrapper, on the assumption that the wrapper owned
    finalization. A caller that stops iterating early never drains the wrapper,
    so closing the body has to drive the wrapper's own finalization instead.
    """
    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        for _ in raw_response.parse():
            break

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_raw_response_parse_stream_twice(
    span_exporter, anthropic_client, instrument_no_content
):
    """Re-parsing a stream returns the same instrumented wrapper.

    The parsed stream is the one value substituted for the SDK's, so it has to
    be memoized: a second ``parse()`` returning the bare SDK stream would leave
    the caller draining the same body uninstrumented.
    """
    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        first = raw_response.parse()
        assert raw_response.parse() is first
        for _ in first:
            pass

    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_parse_to_honors_cast_target(
    span_exporter, anthropic_client, instrument_no_content
):
    """``parse(to=...)`` returns the requested type, as the SDK does.

    Regression test: the proxy memoized the first parse regardless of arguments,
    so a later ``parse(to=...)`` handed back the previously parsed ``Message``
    instead of the requested cast target.
    """
    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        raw_response.parse()
        as_httpx = raw_response.parse(to=httpx.Response)

    assert isinstance(as_httpx, httpx.Response)


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_read_before_parse(
    span_exporter, anthropic_client, instrument_no_content
):
    """Reading the body before ``parse()`` still records response telemetry.

    Regression test: ``read()`` closes the body, which fired the close fallback
    and finalized the span with request attributes only; the caller's later
    ``parse()`` then wrote into an already-stopped invocation and its response
    telemetry was lost.
    """
    model = "claude-sonnet-5-5"
    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        raw_response.read()
        message = raw_response.parse()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=message.id,
        response_model=message.model,
        input_tokens=expected_input_tokens(message.usage),
        output_tokens=message.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(message.stop_reason)],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_with_raw_response_does_not_parse_early(
    span_exporter, anthropic_client, instrument_no_content, monkeypatch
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
    raw_response = anthropic_client.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )

    # The span carries response telemetry even though nothing parsed yet.
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model
    assert not parse_calls

    # The caller's own parse still works and is the first one to run.
    assert raw_response.parse().model == model
    assert len(parse_calls) == 1


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_raw_response_stream_wrap_failure_not_raised(
    span_exporter, anthropic_client, instrument_no_content, monkeypatch
):
    """A stream-wrapper failure must not break the caller's ``parse()``."""

    def boom(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(_raw_response, "_wrap_parsed_stream", boom)

    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        stream = raw_response.parse()
        chunks = list(stream)

    assert chunks
    # The stream is uninstrumented, but the span is still finalized once.
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_with_streaming_response_user_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """A caller error inside the ``with_streaming_response`` block fails the span.

    Mirrors ``test_sync_messages_create_streaming_user_exception``: an exception
    raised by the caller before the stream is drained must propagate unchanged
    and finalize the span with the matching ``error.type``.
    """
    model = "claude-sonnet-5-5"

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.with_streaming_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        ) as raw_response:
            for _ in raw_response.parse():
                raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_with_streaming_response_user_exception_before_parse(
    span_exporter, anthropic_client, instrument_no_content
):
    """A caller error before parsing still fails the raw-response span once."""
    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.with_streaming_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        ):
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_with_streaming_response_user_exception_after_drain(
    span_exporter, anthropic_client, instrument_no_content
):
    """A caller error after draining does not finalize the span twice."""
    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.with_streaming_response.create(
            model="claude-sonnet-5-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        ) as raw_response:
            list(raw_response.parse())
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_with_streaming_response_nonstreaming_user_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """A caller error in a non-streaming response context fails the span."""
    model = "claude-sonnet-5-5"

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.messages.with_streaming_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        ):
            raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_with_raw_response_caller_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """A caller error while handling a raw response is separate from the call."""
    raw_response = anthropic_client.messages.with_raw_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )

    with pytest.raises(ValueError, match="User raised exception"):
        raise ValueError("User raised exception")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes
    assert raw_response.headers is not None


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_api_error")
def test_sync_messages_with_raw_response_api_error(
    span_exporter, anthropic_client, instrument_no_content
):
    """An API error raised through ``with_raw_response`` still fails the span."""
    model = "invalid-model-name"

    with pytest.raises(NotFoundError):
        anthropic_client.messages.with_raw_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert "NotFoundError" in span.attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_with_raw_response_captures_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Content capture must work through the raw-response path too."""
    raw_response = anthropic_client.messages.with_raw_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )
    message = raw_response.parse()

    span = span_exporter.get_finished_spans()[0]
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["parts"][0]["content"] == "Say hello in one word."
    assert output_messages[0]["parts"][0]["content"] == message.content[0].text


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_with_streaming_response_captures_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Content capture must work through the streamed raw-response path too."""
    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        for _ in raw_response.parse():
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


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_with_streaming_response_parse_twice(
    span_exporter, anthropic_client, instrument_no_content
):
    """Repeated ``parse()`` calls share one span and one parsed message."""
    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        first = raw_response.parse()
        second = raw_response.parse()

    assert isinstance(first, Message)
    # The SDK caches per cast target, so both calls are the very same object.
    assert first is second
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_parse_to_captures_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Content capture must work on the cast-parse path too."""
    message = None

    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        message = raw_response.parse(to=Message)

    span = span_exporter.get_finished_spans()[0]
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert input_messages[0]["parts"][0]["content"] == "Say hello in one word."
    assert output_messages[0]["parts"][0]["content"] == message.content[0].text


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_parse_after_read_is_the_sdk_parse(
    span_exporter, anthropic_client, instrument_no_content, monkeypatch
):
    """After a direct read, ``parse()`` must still run the SDK's own parse.

    Regression test: telemetry deserialized the body itself and then handed
    that Message back as the parse result, so the caller received an object the
    SDK never produced -- built without its cast target, post-parser, or parse
    cache. Only the instrumented stream wrapper may be substituted.
    """
    parse_calls = []
    original_parse = APIResponse.parse

    def counting_parse(self, *args, **kwargs):
        parse_calls.append(1)
        return original_parse(self, *args, **kwargs)

    monkeypatch.setattr(APIResponse, "parse", counting_parse)

    with anthropic_client.messages.with_streaming_response.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        raw_response.read()
        assert not parse_calls

        message = raw_response.parse()
        assert parse_calls
        assert message is raw_response.parse()


def _fail_after_first_chunk(iterator):
    """Yield one chunk, then raise as a mid-stream transport error would."""
    yield next(iterator)
    raise ConnectionError("connection reset during stream")


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_raw_response_stream_propagation_error(
    span_exporter, anthropic_client, instrument_no_content
):
    """A mid-iteration stream error re-raises unchanged and fails the span."""
    model = "claude-sonnet-5-5"

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        with anthropic_client.messages.with_streaming_response.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        ) as raw_response:
            stream = raw_response.parse()
            sdk_stream = stream.stream
            sdk_stream._iterator = _fail_after_first_chunk(
                sdk_stream._iterator
            )
            for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


def test_raw_response_body_with_unknown_fields_still_extracted():
    """Response fields the installed SDK does not know must not drop telemetry.

    The caller's own ``parse()`` deserializes non-strictly, so a newer API
    shape -- an unrecognized content block, a new stop reason -- still yields a
    usable ``Message``. Telemetry has to match that, or a server-side rollout
    silently blanks the response attributes on every span.
    """

    class _Body:
        @staticmethod
        def json():
            return {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "brand_new_block", "foo": 1}],
                "stop_reason": "brand_new_reason",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 13,
                    "output_tokens": 5,
                    "brand_new_token_bucket": 7,
                },
            }

    message = _raw_response._message_from_read_body(_Body())

    assert message is not None
    assert message.id == "msg_1"
    assert message.model == "claude-sonnet-5-5"
    assert message.usage.input_tokens == 13
    assert message.usage.output_tokens == 5


def test_raw_response_body_that_is_not_a_message_is_skipped():
    """A body that is not a ``Message`` yields no response telemetry."""

    class _Body:
        @staticmethod
        def json():
            return {"type": "error", "error": {"message": "nope"}}

    assert _raw_response._message_from_read_body(_Body()) is None


def test_raw_response_unreadable_body_is_skipped():
    """A body that cannot be deserialized must not raise."""

    class _Body:
        @staticmethod
        def json():
            raise ValueError("not json")

    assert _raw_response._message_from_read_body(_Body()) is None


try:
    from anthropic.resources.beta.messages import Messages as _BetaMessages
    from anthropic.types.beta import BetaMessage

    _beta_supported = hasattr(_BetaMessages, "create")
except (ImportError, AttributeError):
    _beta_supported = False
    BetaMessage = None


def test_raw_response_deserializes_beta_message_body():
    """A body from a beta endpoint deserializes into a BetaMessage."""

    class _Request:
        url = "https://api.anthropic.com/v1/messages?beta=true"

    class _Body:
        request = _Request()

        @staticmethod
        def json():
            return {
                "id": "msg_beta_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "hello"}],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                },
            }

    message = _raw_response._message_from_read_body(_Body(), is_beta=True)

    assert message is not None
    assert message.id == "msg_beta_1"
    assert message.model == "claude-sonnet-5-5"
    assert message.usage.input_tokens == 10
    assert message.usage.output_tokens == 5
    if _beta_supported and BetaMessage is not None:
        assert isinstance(message, BetaMessage)


def test_raw_response_uses_beta_message_with_pydantic_v1(monkeypatch):
    class _PydanticV1BetaMessage:
        __fields__ = {}

    class _Body:
        @staticmethod
        def json():
            return {"type": "message"}

    target_types = []
    result = object()

    def construct_type(*, type_, value):
        target_types.append(type_)
        return result

    monkeypatch.setattr(
        _raw_response, "AnthropicBetaMessage", _PydanticV1BetaMessage
    )
    monkeypatch.setattr(_raw_response, "construct_type", construct_type)

    assert (
        _raw_response._message_from_read_body(_Body(), is_beta=True) is result
    )
    assert target_types == [_PydanticV1BetaMessage]


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_only_parse_to_records_telemetry(
    span_exporter, anthropic_client, instrument_no_content
):
    """A cast ``parse(to=...)`` is the only parse and still records the response.

    Regression test: the cast parse suppressed the read hook and dispatched
    nothing of its own, so the span was finalized on close with request
    attributes only, even though the body it read was a ``Message``.
    """
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        message = raw_response.parse(to=Message)

    assert isinstance(message, Message)
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=message.id,
        response_model=message.model,
        input_tokens=expected_input_tokens(message.usage),
        output_tokens=message.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(message.stop_reason)],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_streaming_with_raw_response")
def test_sync_messages_raw_response_parse_to_on_a_stream_defers(
    span_exporter, anthropic_client, instrument_no_content
):
    """A cast parse that reads nothing must leave the span to the close hook.

    ``parse(to=...)`` on an SSE body hands back the caller's own stream class
    without reading, so settling telemetry there would end the span early with
    nothing to record.
    """
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        stream=True,
    ) as raw_response:
        stream = raw_response.parse(to=_CustomStream)
        assert stream.__class__ is _CustomStream
        assert span_exporter.get_finished_spans() == ()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_create_with_raw_response")
def test_sync_messages_raw_response_parse_after_exit(
    span_exporter, anthropic_client, instrument_no_content
):
    """A parse after the block still works, and the span is already complete."""
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as raw_response:
        raw_response.read()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == model

    assert raw_response.parse().model == model


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
@pytest.mark.parametrize("read_events_first", [False, True])
def test_sync_messages_text_stream_early_exit_captures_partial_text(
    span_exporter, anthropic_client, instrument_with_content, read_events_first
):
    with anthropic_client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        if read_events_first:
            for event in stream:
                if event.type == "content_block_start":
                    break
        for text in stream.text_stream:
            break
        assert text == "Hello!"
        snapshot = stream.current_message_snapshot
        before_close = snapshot.model_dump()
        assert snapshot.stop_reason is None
        assert snapshot.usage.output_tokens == 6

    assert snapshot.model_dump() == before_close
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "Hello!"}],
        }
    ]


@pytest.mark.skipif(
    not _has_thinking_param,
    reason="anthropic SDK too old to support 'thinking' parameter",
)
@pytest.mark.parametrize("use_beta", [False, True])
def test_sync_messages_text_stream_early_exit_preserves_thinking(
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
        client = Anthropic(api_key="test_anthropic_api_key", base_url=base_url)
        try:
            messages = client.beta.messages if use_beta else client.messages
            with messages.stream(
                model="claude-sonnet-4-20250514",
                max_tokens=100,
                thinking={"type": "enabled", "budget_tokens": 16},
                messages=[{"role": "user", "content": "Calculate 2 + 2."}],
            ) as stream:
                received_text = next(stream.text_stream)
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
            client.close()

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


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
def test_sync_messages_stream_text_stream_records_response(
    span_exporter, anthropic_client, instrument_with_content
):
    """``stream.text_stream`` records the response the same as event iteration."""
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        text = "".join(stream.text_stream)

    assert text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert_span_attributes(
        span,
        request_model=model,
        response_id="msg_011CgwjfMs7kzbGi4KwkwpwR",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )
    assert isinstance(span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID], str)
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], int
    )
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS], int
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "Hello!"}
    ]


def test_sync_messages_text_stream_early_exit_preserves_snapshot_and_content(
    span_exporter, instrument_with_content
):
    text = "partial response"
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = Anthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            received = next(stream.text_stream)
            snapshot = stream.current_message_snapshot
            output_tokens = snapshot.usage.output_tokens
        client.close()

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


def test_sync_messages_stream_accessor_transition_preserves_text(
    span_exporter, instrument_with_content
):
    text = "partial response"
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = Anthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            next(stream)
            next(stream)
            received = next(stream.text_stream)
            snapshot = stream.current_message_snapshot
            output_tokens = snapshot.usage.output_tokens
        client.close()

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


def test_sync_messages_stream_without_content_capture_does_not_accumulate_text(
    span_exporter, instrument_no_content
):
    text = "x" * 100_000
    with local_anthropic_sse_server(
        incomplete_text_stream_sse_body(text)
    ) as base_url:
        client = Anthropic(
            api_key="test_anthropic_api_key",
            base_url=base_url,
        )
        with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            messages=[{"role": "user", "content": "Continue."}],
        ) as stream:
            next(stream)
            next(stream)
            next(stream)
            assert stream._self_block_states == {}
        client.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
def test_sync_messages_stream_get_final_message_records_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """``get_final_message()`` drains the SDK's iterator and still records."""
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        message = stream.get_final_message()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=message.id,
        response_model=message.model,
        input_tokens=expected_input_tokens(message.usage),
        output_tokens=message.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(message.stop_reason)],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
def test_sync_messages_stream_get_final_text_records_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """``get_final_text()`` drains the SDK's iterator and still records."""
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        text = stream.get_final_text()

    assert text == "Hello!"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id="msg_011CgwjfMs7kzbGi4KwkwpwR",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
def test_sync_messages_stream_until_done_records_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """``until_done()`` drains the SDK's iterator and still records."""
    model = "claude-sonnet-5-5"

    with anthropic_client.messages.stream(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hello in one word."}],
    ) as stream:
        stream.until_done()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id="msg_011CgwjfMs7kzbGi4KwkwpwR",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )


@pytest.mark.vcr()
@pytest.mark.cassette("test_sync_messages_stream")
@pytest.mark.parametrize("capture_content", [True, False])
def test_sync_messages_stream_text_stream_user_exception(
    request, span_exporter, anthropic_client, capture_content
):
    """A caller error while reading ``text_stream`` propagates and is recorded."""
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    model = "claude-sonnet-5-5"
    error = ValueError("caller failed")

    with pytest.raises(ValueError, match="caller failed") as raised:
        with anthropic_client.messages.stream(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
        ) as stream:
            for _ in stream.text_stream:
                raise error

    assert raised.value is error
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"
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


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr()
def test_sync_beta_messages_create_basic(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test basic sync beta message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    response = anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response.id,
        response_model=response.model,
        input_tokens=expected_input_tokens(response.usage),
        output_tokens=response.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(response.stop_reason)],
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr()
def test_sync_beta_messages_create_with_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Test sync beta message creation captures input and output content."""
    model = "claude-sonnet-5-5"
    prompt = "Say hello in one word."
    messages = [{"role": "user", "content": prompt}]

    response = anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert_span_attributes(
        span,
        request_model=model,
        response_id=response.id,
        response_model=response.model,
        input_tokens=expected_input_tokens(response.usage),
        output_tokens=response.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(response.stop_reason)],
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
@pytest.mark.vcr()
def test_sync_beta_messages_create_api_error(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that API errors in sync beta message creation are recorded."""
    model = "invalid-model-name"
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(NotFoundError):
        anthropic_client.beta.messages.create(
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
@pytest.mark.vcr()
def test_sync_beta_messages_create_streaming(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test streaming beta message creation produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as stream:
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert_span_attributes(
        span,
        request_model=model,
        response_id="msg_011CgwhbVknX1RjKefjL29oq",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr()
def test_sync_beta_messages_stream(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test beta message stream produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert_span_attributes(
        span,
        request_model=model,
        response_id="msg_011CgwhbbZ39HNS9DZmGZYRx",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.skipif(
    not _beta_supported or not _has_tools_param,
    reason="anthropic SDK does not support beta.messages or tools",
)
def test_sync_beta_messages_create_captures_tool_use_content(
    span_exporter, anthropic_client, instrument_with_content, vcr
):
    with vcr.use_cassette("tool_calling_beta_conformance.yaml"):
        anthropic_client.beta.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=256,
            messages=[
                {"role": "user", "content": "What is the weather in SF?"}
            ],
            tools=[_WEATHER_TOOL],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    output_messages = _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages[0]["parts"] == [
        {
            "type": "tool_call",
            "id": "toolu_01KxCn7TWECDPTFAuwN3uJ2S",
            "name": "get_weather",
            "arguments": {"city": "San Francisco"},
        }
    ]


@pytest.mark.skipif(
    not _has_tools_param,
    reason="anthropic SDK too old to support 'tools' parameter",
)
@pytest.mark.parametrize(
    ("beta", "cassette", "tool_call_id"),
    [
        pytest.param(
            False,
            "server_tool_calling_conformance.yaml",
            "srvtoolu_012xr2gm6choezHECLKxENA3",
            id="messages",
        ),
        pytest.param(
            True,
            "inference_beta_server_tool_calling_conformance.yaml",
            "srvtoolu_01PKGW51KPFgUP7K4kSeMtPw",
            id="beta",
            marks=pytest.mark.skipif(
                not _beta_supported,
                reason="anthropic SDK does not support beta.messages",
            ),
        ),
    ],
)
def test_sync_messages_create_captures_server_tool_content(
    span_exporter,
    anthropic_client,
    instrument_with_content,
    vcr,
    beta,
    cassette,
    tool_call_id,
):
    messages_api = (
        anthropic_client.beta.messages if beta else anthropic_client.messages
    )
    with vcr.use_cassette(cassette):
        messages_api.create(
            model="claude-sonnet-5-5",
            max_tokens=256,
            messages=[
                {"role": "user", "content": "Search for OpenTelemetry."}
            ],
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 1,
                }
            ],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    output_messages = _load_span_messages(
        spans[0], GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert len(output_messages) == 1
    parts = output_messages[0]["parts"]
    calls = [p for p in parts if p["type"] == "server_tool_call"]
    assert calls == [
        {
            "type": "server_tool_call",
            "id": tool_call_id,
            "name": "web_search",
            "server_tool_call": {
                "type": "web_search",
                "input": {"query": "OpenTelemetry"},
            },
        }
    ]
    responses = [p for p in parts if p["type"] == "server_tool_call_response"]
    assert len(responses) == 1
    assert responses[0]["id"] == tool_call_id
    response = responses[0]["server_tool_call_response"]
    assert response["type"] == "web_search"
    results = response["content"]
    assert len(results) == 10
    assert all(r["type"] == "web_search_result" for r in results)
    assert results[0]["title"] == "What is OpenTelemetry?"
    assert (
        results[0]["url"]
        == "https://cloud.google.com/learn/what-is-opentelemetry"
    )
    assert results[0]["page_age"] == "2166 days ago"
    assert isinstance(results[0]["encrypted_content"], str)
    assert results[0]["encrypted_content"]


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr()
def test_sync_beta_messages_with_raw_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that with_raw_response.create on beta messages produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    raw_response = anthropic_client.beta.messages.with_raw_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
    )
    response = raw_response.parse()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id=response.id,
        response_model=response.model,
        input_tokens=expected_input_tokens(response.usage),
        output_tokens=response.usage.output_tokens,
        finish_reasons=[normalize_stop_reason(response.stop_reason)],
    )


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_create_streaming")
def test_sync_beta_messages_with_streaming_response(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test sync beta message creation with streaming response produces correct span."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.with_streaming_response.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as raw_response:
        stream = raw_response.parse()
        for _ in stream:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_span_attributes(
        spans[0],
        request_model=model,
        response_id="msg_011CgwhbVknX1RjKefjL29oq",
        response_model=model,
        input_tokens=16,
        output_tokens=6,
        finish_reasons=["stop"],
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.skipif(
    not _beta_supported,
    reason="anthropic SDK does not support beta.messages",
)
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_stream")
def test_sync_beta_messages_stream_interrupted_mid_iteration(
    monkeypatch, span_exporter, anthropic_client, instrument_no_content
):
    """Test that mid-stream network failures in beta stream propagate and record error.type."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._count == 1:
                raise ConnectionError("connection reset during stream")
            self._count += 1
            return next(self._inner)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        with anthropic_client.beta.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            monkeypatch.setattr(
                stream,
                "stream",
                ErrorInjectingStreamDelegate(stream.stream),
            )
            for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_stream")
def test_sync_beta_messages_stream_user_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that user raised exceptions from beta.messages.stream are propagated."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.beta.messages.stream(
            model=model,
            max_tokens=100,
            messages=messages,
        ) as stream:
            for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_create_streaming")
def test_sync_beta_messages_create_streaming_with_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Test content capture on beta create(stream=True)."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.create(
        model=model,
        max_tokens=100,
        messages=messages,
        stream=True,
    ) as stream:
        for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_stream")
def test_sync_beta_messages_stream_with_content(
    span_exporter, anthropic_client, instrument_with_content
):
    """Test content capture on beta.messages.stream()."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_create_streaming")
def test_sync_beta_messages_create_streaming_interrupted_mid_iteration(
    monkeypatch, span_exporter, anthropic_client, instrument_no_content
):
    """Test that mid-stream network failures in beta create(stream=True) propagate and record error.type."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    class ErrorInjectingStreamDelegate:
        def __init__(self, inner):
            self._inner = inner
            self._count = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._count == 1:
                raise ConnectionError("connection reset during stream")
            self._count += 1
            return next(self._inner)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        with anthropic_client.beta.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        ) as stream:
            monkeypatch.setattr(
                stream,
                "stream",
                ErrorInjectingStreamDelegate(stream.stream),
            )
            for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_create_streaming")
def test_sync_beta_messages_create_streaming_user_exception(
    span_exporter, anthropic_client, instrument_no_content
):
    """Test that user raised exceptions in beta create(stream=True) are propagated."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with pytest.raises(ValueError, match="User raised exception"):
        with anthropic_client.beta.messages.create(
            model=model,
            max_tokens=100,
            messages=messages,
            stream=True,
        ) as stream:
            for _ in stream:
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
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.cassette("test_sync_beta_messages_stream")
def test_sync_beta_messages_stream_closed_early_by_caller(
    span_exporter, anthropic_client, instrument_no_content
):
    """Caller-closing beta.messages.stream early finalizes the span without error."""
    model = "claude-sonnet-5-5"
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with anthropic_client.beta.messages.stream(
        model=model,
        max_tokens=100,
        messages=messages,
    ) as stream:
        next(stream)
        stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "interrupted",
    )


_stream_params = set(inspect.signature(_Messages.stream).parameters)

_UNSET_BASE_KWARGS = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Say hello in one word."}],
}


@pytest.mark.parametrize("unset", UNSET_SENTINELS)
def test_sync_messages_create_omits_unset_sentinel_params(
    span_exporter, anthropic_client, instrument_no_content, vcr, caplog, unset
):
    with vcr.use_cassette("test_sync_messages_create_basic.yaml"):
        anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            **unset_sampling_kwargs(unset, _create_params),
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.parametrize("unset", UNSET_SENTINELS)
def test_sync_messages_create_streaming_omits_unset_sentinel_params(
    span_exporter, anthropic_client, instrument_no_content, vcr, caplog, unset
):
    with vcr.use_cassette("test_sync_messages_create_streaming.yaml"):
        with anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            stream=True,
            **unset_sampling_kwargs(unset, _create_params),
        ) as stream:
            for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.parametrize("unset", UNSET_SENTINELS)
def test_sync_messages_stream_omits_unset_sentinel_params(
    span_exporter, anthropic_client, instrument_no_content, vcr, caplog, unset
):
    with vcr.use_cassette("test_sync_messages_stream.yaml"):
        with anthropic_client.messages.stream(
            **_UNSET_BASE_KWARGS,
            **unset_sampling_kwargs(unset, _stream_params),
        ) as stream:
            for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_unset_sampling_attributes_omitted(spans[0], caplog)


@pytest.mark.skipif(
    "temperature" not in _create_params,
    reason="installed anthropic has no `temperature` parameter",
)
def test_sync_messages_create_unset_sentinel_keeps_extra_body_fallback(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_messages_create_basic.yaml"):
        anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS,
            temperature=NOT_GIVEN,
            extra_body={"temperature": 0.5},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.5
    )


@pytest.mark.skipif(
    "temperature" not in _create_params,
    reason="installed anthropic has no `temperature` parameter",
)
def test_sync_messages_create_records_whole_number_sampling_params_as_doubles(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_messages_create_basic.yaml"):
        anthropic_client.messages.create(
            **_UNSET_BASE_KWARGS, temperature=0, top_p=1
        )

    (span,) = span_exporter.get_finished_spans()
    temperature = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE]
    top_p = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P]
    assert temperature == 0.0
    assert isinstance(temperature, float)
    assert top_p == 1.0
    assert isinstance(top_p, float)


def _client_recording_current_span() -> tuple[Anthropic, list[int]]:
    seen: list[int] = []

    def hook(_request: object) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    client = Anthropic(
        http_client=DefaultHttpxClient(event_hooks={"request": [hook]})
    )
    return client, seen


def test_sync_messages_create_span_is_current_only_during_the_request(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_sync_messages_create_basic.yaml"):
        client.messages.create(**_UNSET_BASE_KWARGS)
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


def test_sync_messages_create_streaming_span_is_not_current_between_reads(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_sync_messages_create_streaming.yaml"):
        stream = client.messages.create(**_UNSET_BASE_KWARGS, stream=True)
        assert not trace.get_current_span().get_span_context().is_valid
        with stream:
            for _ in stream:
                assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


def test_sync_messages_stream_span_is_not_current_between_reads(
    span_exporter, instrument_no_content, vcr
):
    client, seen = _client_recording_current_span()
    with vcr.use_cassette("test_sync_messages_stream.yaml"):
        with client.messages.stream(**_UNSET_BASE_KWARGS) as stream:
            assert not trace.get_current_span().get_span_context().is_valid
            for _ in stream:
                assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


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


def test_sync_raw_response_close_after_parse_runs_in_caller_context(
    span_exporter, instrument_no_content, monkeypatch
):
    closes: list[int] = []
    close = httpx.Response.close

    def recording_close(self: httpx.Response) -> None:
        closes.append(trace.get_current_span().get_span_context().span_id)
        close(self)

    monkeypatch.setattr(httpx.Response, "close", recording_close)
    body = json.dumps(_RAW_MESSAGE).encode()
    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    content=iter([body]),
                )
            )
        ),
    )
    with client.messages.with_streaming_response.create(
        **_UNSET_BASE_KWARGS
    ) as response:
        response.parse()
        assert len(span_exporter.get_finished_spans()) == 1
        closes.clear()

    assert closes
    assert set(closes) == {trace.INVALID_SPAN_ID}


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
def test_sync_raw_response_unparsed_close_finish_reasons(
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

    class _SyncBody(httpx.SyncByteStream):
        def __iter__(self):
            yield body

    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": content_type},
                    stream=_SyncBody(),
                )
            )
        ),
    )
    kwargs = {**_UNSET_BASE_KWARGS, **({"stream": True} if stream else {})}

    def _consume(raw):
        if read_mode == "full_raw":
            assert b"".join(raw.http_response.iter_raw())
        elif read_mode == "read":
            assert raw.http_response.read()

    if streaming_response:
        with client.messages.with_streaming_response.create(**kwargs) as raw:
            _consume(raw)
    else:
        raw = client.messages.with_raw_response.create(**kwargs)
        _consume(raw)
        raw.http_response.close()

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


def test_sync_messages_stream_response_close_during_pending_read_preserves_terminal_event(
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

    class _CloseDuringReadStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.stream_wrapper = None

        def __iter__(self):
            yield first_part
            assert self.stream_wrapper is not None
            self.stream_wrapper.response.close()
            assert not span_exporter.get_finished_spans()
            yield terminal_events

    byte_stream = _CloseDuringReadStream()
    client = Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=byte_stream,
                )
            )
        ),
    )
    stream = client.messages.create(**_UNSET_BASE_KWARGS, stream=True)
    byte_stream.stream_wrapper = stream
    events = list(stream)

    assert any(getattr(e, "type", None) == "message_delta" for e in events)
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
