# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import gc
import io
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:
    import httpx2 as httpx
import pytest
import yaml
from google.genai import Client
from google.genai.types import HttpOptions

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
)
from opentelemetry.logs import get_logger_provider
from opentelemetry.metrics import get_meter_provider
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.test_util_genai.vcr import scrub_response_headers
from opentelemetry.trace import (
    StatusCode,
    get_current_span,
    get_tracer_provider,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)

from ..common.otel_mocker import OTelMocker
from .util import (
    SAMPLE_AUDIO_URI,
    SAMPLE_DOCUMENT_URI,
    SAMPLE_IMAGE_URI,
    SAMPLE_INLINE_AUDIO,
    SAMPLE_INLINE_DOCUMENT,
    SAMPLE_INLINE_IMAGE,
    SAMPLE_INLINE_IMAGE_B64,
    SAMPLE_INLINE_VIDEO,
    SAMPLE_VIDEO_URI,
    create_request_parameters,
    expected_interaction_output_parts,
    expected_streamed_output_parts,
    sample_media_dict_items,
    sample_media_expected_parts,
    sample_media_sdk_items,
)

pytestmark = pytest.mark.skipif(
    not _HAS_INTERACTIONS,
    reason="Interactions are not supported in this version of google-genai",
)

# Set GOOGLE_API_KEY (or GEMINI_API_KEY) to record these cassettes against the
# real API; playback uses the placeholder, so a real key never needs to be
# written into this file. Prefer GOOGLE_API_KEY: tox.ini's passenv forwards
# GOOGLE_* but not GEMINI_*.
_FAKE_API_KEY = (
    os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or "GEMINI_API_KEY"
)


class _LiteralBlockScalar(str):
    """Formats the string as a literal block scalar, preserving whitespace and
    without interpreting escape characters"""


def _literal_block_scalar_presenter(dumper, data):
    """Represents a scalar string as a literal block, via '|' syntax"""
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


@pytest.fixture(
    name="internal_setup_yaml_pretty_formatting", scope="module", autouse=True
)
def fixture_setup_yaml_pretty_formatting():
    yaml.add_representer(_LiteralBlockScalar, _literal_block_scalar_presenter)


def _process_string_value(string_value):
    """Pretty-prints JSON or returns long strings as a LiteralBlockScalar"""
    try:
        json_data = json.loads(string_value)
        return _LiteralBlockScalar(json.dumps(json_data, indent=2))
    except (ValueError, TypeError):
        if len(string_value) > 80:
            return _LiteralBlockScalar(string_value)
    return string_value


def _convert_body_to_literal(data):
    """Searches the data for body strings, attempting to pretty-print JSON"""
    if isinstance(data, dict):
        for key, value in data.items():
            # Handle response body case (e.g., response.body.string)
            if key == "body" and isinstance(value, dict) and "string" in value:
                string_val = value["string"]
                if isinstance(string_val, bytes):
                    try:
                        string_val = string_val.decode("utf-8")
                    except UnicodeDecodeError:
                        pass
                if isinstance(string_val, str):
                    value["string"] = _process_string_value(string_val)

            # Handle request body case (e.g., request.body)
            elif key == "body" and isinstance(value, str):
                data[key] = _process_string_value(value)
            elif key == "body" and isinstance(value, bytes):
                try:
                    data[key] = _process_string_value(value.decode("utf-8"))
                except UnicodeDecodeError:
                    pass

            else:
                _convert_body_to_literal(value)

    elif isinstance(data, list):
        for idx, choice in enumerate(data):
            data[idx] = _convert_body_to_literal(choice)

    return data


class _PrettyPrintJSONBody:
    """This makes request and response body recordings more readable."""

    @staticmethod
    def serialize(cassette_dict):
        cassette_dict = _convert_body_to_literal(cassette_dict)
        return yaml.dump(
            cassette_dict, default_flow_style=False, allow_unicode=True
        )

    @staticmethod
    def deserialize(cassette_string):
        return yaml.load(cassette_string, Loader=yaml.Loader)


@pytest.fixture(name="fully_initialized_vcr", scope="module", autouse=True)
def setup_vcr(vcr):
    vcr.register_serializer("yaml", _PrettyPrintJSONBody)
    vcr.serializer = "yaml"
    return vcr


@pytest.fixture(name="vcr_config", scope="module")
def fixture_vcr_config():
    return {
        "filter_query_parameters": [
            "key",
            "apiKey",
            "quotaUser",
            "userProject",
            "token",
            "access_token",
            "accessToken",
            "refesh_token",
            "refreshToken",
            "authuser",
            "bearer",
            "bearer_token",
            "bearerToken",
            "userIp",
        ],
        "filter_headers": [
            "x-goog-api-key",
            "authorization",
            "server",
            "Server",
            "Server-Timing",
            "Date",
        ],
        "ignore_hosts": [
            "oauth2.googleapis.com",
            "iam.googleapis.com",
        ],
        "decode_compressed_response": True,
        "before_record_response": scrub_response_headers(
            ["set-cookie", "x-goog-api-key"]
        ),
    }


@pytest.fixture(name="instrumentor")
def fixture_instrumentor():
    return GoogleGenAiSdkInstrumentor()


@pytest.fixture(name="setup_instrumentation", autouse=True)
def fixture_setup_instrumentation(instrumentor):
    instrumentor.instrument()
    yield
    instrumentor.uninstrument()


@pytest.fixture(name="otel_mocker", autouse=True)
def fixture_otel_mocker():
    result = OTelMocker()
    result.install()
    yield result
    result.uninstall()


@pytest.fixture(name="client")
def fixture_client():
    return Client(
        api_key=_FAKE_API_KEY,
        vertexai=False,
        http_options=HttpOptions(headers={"accept-encoding": "identity"}),
    )


@pytest.mark.vcr
def test_sync_interactions_create(
    client: Client,
    otel_mocker: OTelMocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )

    parameters, expected_attributes = create_request_parameters()
    response = client.interactions.create(
        model="gemini-2.5-flash",
        input="Hello, how can you help me today?",
        **parameters,
    )

    assert response is not None
    assert response.id is not None

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.attributes["gen_ai.provider.name"] == "gemini"
    assert span.attributes["gen_ai.request.model"] == "gemini-2.5-flash"
    assert span.attributes["gen_ai.response.model"] == "gemini-2.5-flash"
    assert span.attributes["gen_ai.operation.name"] == "chat"
    for name, expected in expected_attributes.items():
        actual = span.attributes[name]
        if isinstance(expected, list):
            assert isinstance(actual, tuple)
            actual = list(actual)
        assert actual == expected, name
        assert type(actual) is type(expected), name


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_interactions_create(
    client: Client,
    otel_mocker: OTelMocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_AND_EVENT"
    )

    parameters, expected_attributes = create_request_parameters()
    response = await client.aio.interactions.create(
        model="gemini-2.5-flash",
        input="Hello, how can you help me today?",
        **parameters,
    )

    assert response is not None
    assert response.id is not None

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.attributes["gen_ai.provider.name"] == "gemini"
    assert span.attributes["gen_ai.request.model"] == "gemini-2.5-flash"
    assert span.attributes["gen_ai.response.model"] == "gemini-2.5-flash"
    assert span.attributes["gen_ai.operation.name"] == "chat"
    for name, expected in expected_attributes.items():
        actual = span.attributes[name]
        if isinstance(expected, list):
            assert isinstance(actual, tuple)
            actual = list(actual)
        assert actual == expected, name
        assert type(actual) is type(expected), name


# gemini-2.5-flash returned 404 with a newly created key.
_STREAM_MODEL = "gemini-3.8-flash"


def _assert_streamed_create_span(
    otel_mocker: OTelMocker, events: list[Any]
) -> None:
    [interaction] = [
        event.interaction
        for event in events
        if event.event_type == "interaction.completed"
    ]
    span = otel_mocker.get_span_named(f"chat {_STREAM_MODEL}")
    assert span is not None
    assert span.attributes["gen_ai.request.stream"] is True
    # Content capture is off, so this comes from the status alone.
    assert "gen_ai.output.messages" not in span.attributes
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    # Compare against the SDK's own parsed completed event, so the cassette
    # pins the real event name and payload.
    assert interaction.id
    assert span.attributes["gen_ai.response.id"] == interaction.id
    assert span.attributes["gen_ai.response.model"] == interaction.model
    assert interaction.usage.total_input_tokens > 0
    assert interaction.usage.total_output_tokens > 0
    assert (
        span.attributes["gen_ai.usage.input_tokens"]
        == interaction.usage.total_input_tokens
    )
    assert span.attributes[
        "gen_ai.usage.output_tokens"
    ] == interaction.usage.total_output_tokens + (
        interaction.usage.total_thought_tokens or 0
    )
    assert isinstance(span.attributes["gen_ai.response.id"], str)
    assert isinstance(span.attributes["gen_ai.response.model"], str)
    assert isinstance(span.attributes["gen_ai.usage.input_tokens"], int)
    assert isinstance(span.attributes["gen_ai.usage.output_tokens"], int)


@pytest.mark.vcr
def test_sync_interactions_create_stream(
    client: Client, otel_mocker: OTelMocker, no_content_capture: None
) -> None:
    events = list(
        client.interactions.create(
            model=_STREAM_MODEL,
            input="Hello, how can you help me today?",
            stream=True,
        )
    )

    _assert_streamed_create_span(otel_mocker, events)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_interactions_create_stream(
    client: Client, otel_mocker: OTelMocker, no_content_capture: None
) -> None:
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    events = [event async for event in stream]

    _assert_streamed_create_span(otel_mocker, events)


def _instrument_with_content_capture(
    instrumentor: GoogleGenAiSdkInstrumentor, mode: str
) -> Iterator[None]:
    """Re-instrument with the given content-capture mode.

    TelemetryHandler snapshots the content-capture setting when it is built, so
    the autouse instrumentation, already built by the time a test body runs,
    has to be replaced.
    """
    instrumentor.uninstrument()
    with instrument(
        instrumentor,
        tracer_provider=get_tracer_provider(),
        logger_provider=get_logger_provider(),
        meter_provider=get_meter_provider(),
        content_capture=mode,
        # A completion hook left configured elsewhere in the session would
        # turn content capture back on.
        extra_env={
            "OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK": "",
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    ):
        yield
    # The autouse fixture expects instrumentation to be active at teardown.
    instrumentor.instrument()


@pytest.fixture(name="capture_content")
def fixture_capture_content(
    instrumentor: GoogleGenAiSdkInstrumentor, otel_mocker: OTelMocker
) -> Iterator[None]:
    yield from _instrument_with_content_capture(instrumentor, "SPAN_ONLY")


@pytest.fixture(name="no_content_capture")
def fixture_no_content_capture(
    instrumentor: GoogleGenAiSdkInstrumentor, otel_mocker: OTelMocker
) -> Iterator[None]:
    yield from _instrument_with_content_capture(instrumentor, "NO_CONTENT")


def _assert_streamed_create_output(
    otel_mocker: OTelMocker, events: list[Any]
) -> None:
    span = otel_mocker.get_span_named(f"chat {_STREAM_MODEL}")
    assert span is not None
    # Text deltas only: the thought step's signature must not leak in.
    expected_output = "".join(
        event.delta.text
        for event in events
        if event.event_type == "step.delta"
        and getattr(event.delta, "type", None) == "text"
    )
    assert expected_output
    [message] = get_content_attribute(
        span.attributes, "gen_ai.output.messages"
    )
    assert message["role"] == "assistant"
    assert message["parts"] == [{"type": "text", "content": expected_output}]
    assert "finish_reason" not in message
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream")
def test_sync_interactions_create_stream_output(
    client: Client, otel_mocker: OTelMocker, capture_content: None
) -> None:
    events = list(
        client.interactions.create(
            model=_STREAM_MODEL,
            input="Hello, how can you help me today?",
            stream=True,
        )
    )

    _assert_streamed_create_output(otel_mocker, events)


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream")
@pytest.mark.asyncio
async def test_async_interactions_create_stream_output(
    client: Client, otel_mocker: OTelMocker, capture_content: None
) -> None:
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    events = [event async for event in stream]

    _assert_streamed_create_output(otel_mocker, events)


_WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
_TOOL_CALL_INPUT = "What is the weather in Paris right now?"


def _assert_streamed_tool_call(
    otel_mocker: OTelMocker, events: list[Any], content_mode: str
) -> None:
    [interaction] = [
        event.interaction
        for event in events
        if event.event_type == "interaction.completed"
    ]
    assert interaction.status == "requires_action"
    [call] = [
        event.step
        for event in events
        if event.event_type == "step.start"
        and event.step.type == "function_call"
    ]
    span = otel_mocker.get_span_named(f"chat {_STREAM_MODEL}")
    assert span is not None
    assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_calls",)
    if content_mode == "no_content_capture":
        assert "gen_ai.output.messages" not in span.attributes
        return
    [message] = get_content_attribute(
        span.attributes, "gen_ai.output.messages"
    )
    assert "finish_reason" not in message
    assert message["parts"] == [
        {
            "type": "tool_call",
            "id": call.id,
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }
    ]


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream_tool_call")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_stream_tool_call(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    events = list(
        client.interactions.create(
            model=_STREAM_MODEL,
            input=_TOOL_CALL_INPUT,
            tools=[_WEATHER_TOOL],
            stream=True,
        )
    )

    _assert_streamed_tool_call(otel_mocker, events, content_mode)


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream_tool_call")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_stream_tool_call(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input=_TOOL_CALL_INPUT,
        tools=[_WEATHER_TOOL],
        stream=True,
    )
    events = [event async for event in stream]

    _assert_streamed_tool_call(otel_mocker, events, content_mode)


class _ErrorInjectingEvents:
    """Raises ``error`` after ``fail_after`` events read from the SDK stream."""

    def __init__(
        self, inner: Any, fail_after: int, error: BaseException
    ) -> None:
        self._inner = inner
        self._remaining = fail_after
        self._error = error

    def __iter__(self) -> "_ErrorInjectingEvents":
        return self

    def __next__(self) -> Any:
        if self._remaining == 0:
            raise self._error
        self._remaining -= 1
        return next(self._inner)

    def __aiter__(self) -> "_ErrorInjectingEvents":
        return self

    async def __anext__(self) -> Any:
        if self._remaining == 0:
            raise self._error
        self._remaining -= 1
        return await self._inner.__anext__()


def _inject_stream_error(
    stream: Any, fail_after: int, error: BaseException
) -> None:
    # The SDK stream reads its events from `generator`, or from `_iterator` in
    # the older `_interactions` module layout.
    name = "generator" if hasattr(stream, "generator") else "_iterator"
    setattr(
        stream,
        name,
        _ErrorInjectingEvents(getattr(stream, name), fail_after, error),
    )


def _assert_failed_stream_span(
    otel_mocker: OTelMocker, error_type: str
) -> None:
    span = otel_mocker.get_span_named(f"chat {_STREAM_MODEL}")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == error_type
    # The completion event never arrived.
    for name in (
        "gen_ai.response.id",
        "gen_ai.response.finish_reasons",
        "gen_ai.usage.output_tokens",
        "gen_ai.output.messages",
    ):
        assert name not in span.attributes, name


# 0 fails before the first event; 7 fails after the first text delta.
_FAIL_AFTER = [0, 7]


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream")
@pytest.mark.parametrize("fail_after", _FAIL_AFTER)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_stream_interrupted(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
    fail_after: int,
) -> None:
    request.getfixturevalue(content_mode)
    stream = client.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    error = ConnectionError("connection reset during stream")
    _inject_stream_error(stream, fail_after, error)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ) as raised:
        with stream:
            for _ in stream:
                pass

    assert raised.value is error
    _assert_failed_stream_span(otel_mocker, "ConnectionError")


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream")
@pytest.mark.parametrize("fail_after", _FAIL_AFTER)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_stream_interrupted(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
    fail_after: int,
) -> None:
    request.getfixturevalue(content_mode)
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    error = ConnectionError("connection reset during stream")
    _inject_stream_error(stream, fail_after, error)

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ) as raised:
        async with stream:
            async for _ in stream:
                pass

    assert raised.value is error
    _assert_failed_stream_span(otel_mocker, "ConnectionError")


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream")
def test_sync_interactions_create_stream_caller_error(
    client: Client, otel_mocker: OTelMocker
) -> None:
    error = ValueError("caller error")
    with pytest.raises(ValueError, match="caller error") as raised:
        with client.interactions.create(
            model=_STREAM_MODEL,
            input="Hello, how can you help me today?",
            stream=True,
        ) as stream:
            for _ in stream:
                raise error

    assert raised.value is error
    _assert_failed_stream_span(otel_mocker, "ValueError")


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream")
@pytest.mark.asyncio
async def test_async_interactions_create_stream_caller_error(
    client: Client, otel_mocker: OTelMocker
) -> None:
    error = ValueError("caller error")
    with pytest.raises(ValueError, match="caller error") as raised:
        async with await client.aio.interactions.create(
            model=_STREAM_MODEL,
            input="Hello, how can you help me today?",
            stream=True,
        ) as stream:
            async for _ in stream:
                raise error

    assert raised.value is error
    _assert_failed_stream_span(otel_mocker, "ValueError")


def _is_text_delta(event: Any) -> bool:
    return (
        event.event_type == "step.delta"
        and getattr(event.delta, "type", None) == "text"
    )


def _assert_closed_early_span(
    otel_mocker: OTelMocker, content_mode: str, received_text: str
) -> None:
    span = otel_mocker.get_span_named(f"chat {_STREAM_MODEL}")
    assert span is not None
    assert span.status.status_code == StatusCode.UNSET
    assert "error.type" not in span.attributes
    # Closing before the completion event leaves no status to report.
    assert "gen_ai.response.finish_reasons" not in span.attributes
    assert "gen_ai.response.id" not in span.attributes
    if content_mode == "no_content_capture":
        assert "gen_ai.output.messages" not in span.attributes
        return
    [message] = get_content_attribute(
        span.attributes, "gen_ai.output.messages"
    )
    assert message["parts"] == [{"type": "text", "content": received_text}]
    assert "finish_reason" not in message


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_stream_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    stream = client.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    stream.close()

    _assert_closed_early_span(otel_mocker, content_mode, received_text)


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_stream_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    async for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    await stream.close()

    _assert_closed_early_span(otel_mocker, content_mode, received_text)


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_stream")
def test_sync_interactions_create_stream_response_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    no_content_capture: None,
) -> None:
    stream = client.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    stream.response.close()

    _assert_closed_early_span(otel_mocker, "no_content_capture", received_text)


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_stream")
@pytest.mark.asyncio
async def test_async_interactions_create_stream_response_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    no_content_capture: None,
) -> None:
    stream = await client.aio.interactions.create(
        model=_STREAM_MODEL,
        input="Hello, how can you help me today?",
        stream=True,
    )
    async for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    await stream.response.aclose()

    _assert_closed_early_span(otel_mocker, "no_content_capture", received_text)


# `interactions.get` — the query string differs between the two SDK module
# layouts (2.8 sends none on a plain get, 2.9+ sends `stream=false`), so these
# match on the path alone and assert on the recorded request where the query
# matters.
_GET_MATCH_ON = ["method", "scheme", "host", "port", "path"]

# Background execution is what makes streaming retrieval possible, and it is
# supported only on certain models.
# https://ai.google.dev/gemini-api/docs/background-execution
_BACKGROUND_MODEL = "gemini-3.8-flash"

# A real interaction id, so these cassettes can be re-recorded against the API.
_INTERACTION_ID = (
    "v1_ChdVRVd2YXQ3UkJxX2Utc0FQbE1tVmtBdxIXVUVXdmF0N1JCcV9lLXNBUGxNbVZrQXc"
)


def _assert_fetch_usage(span: ReadableSpan, usage: Any) -> None:
    expected: dict[str, int] = {}
    if usage is not None:
        assert usage.total_input_tokens
        assert usage.total_output_tokens
        thoughts = usage.total_thought_tokens or 0
        cached = usage.total_cached_tokens or 0
        expected = {
            GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS: usage.total_input_tokens
            + (getattr(usage, "total_tool_use_tokens", None) or 0),
            GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS: (
                usage.total_output_tokens + thoughts
            ),
        }
        if thoughts:
            expected[GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] = (
                thoughts
            )
        if cached:
            expected[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = (
                cached
            )
    assert {
        name: value
        for name, value in span.attributes.items()
        if name.startswith("gen_ai.usage.")
    } == expected


def _fetch_span(otel_mocker: OTelMocker, usage: Any = None):
    span = otel_mocker.get_span_named("fetch_response")
    assert span is not None
    assert span.attributes["gen_ai.operation.name"] == "fetch_response"
    assert span.attributes["gen_ai.provider.name"] == "gemini"
    _assert_fetch_usage(span, usage)
    return span


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get(
    client, otel_mocker: OTelMocker, capture_content
):
    response = client.interactions.get(_INTERACTION_ID)

    assert response.id == _INTERACTION_ID
    assert response.status == "completed"

    span = _fetch_span(otel_mocker, response.usage)
    # Compare against the SDK's own parsed values: what matters is that the
    # instrumentation propagated them, not which model recorded the cassette.
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.model"] == response.model
    assert span.attributes["gen_ai.response.status"] == response.status
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert span.attributes["gen_ai.response.service_tier"] == "standard"
    assert "gen_ai.request.stream" not in span.attributes
    # The model output round-trips from the real parsed interaction.
    expected_output = "".join(
        part.text
        for step in response.steps
        if step.type == "model_output"
        for part in step.content
        if part.type == "text"
    )
    assert expected_output
    messages = span.attributes["gen_ai.output.messages"]
    texts = [
        part["content"]
        for part in messages[0]["parts"]
        if part["type"] == "text"
    ]
    assert texts == [expected_output]
    # A fetched response carries no record of the original request's input.
    assert "gen_ai.input.messages" not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.asyncio
async def test_async_interactions_get(client, otel_mocker: OTelMocker):
    response = await client.aio.interactions.get(id=_INTERACTION_ID)

    assert response.id == _INTERACTION_ID

    span = _fetch_span(otel_mocker, response.usage)
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.status"] == response.status


def _output_transport(
    content: dict[str, str], stream: bool
) -> httpx.MockTransport:
    """Answer every request with a model output made of ``content``."""
    interaction = {
        "id": "interaction-1",
        "created": "2026-09-20T19:14:31Z",
        "updated": "2026-09-20T19:14:31Z",
        "status": "completed",
        "model": _STREAM_MODEL,
        "steps": [{"type": "model_output", "content": [content]}],
    }
    if stream:
        event = {
            "event_type": "interaction.completed",
            "interaction": interaction,
        }
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"event: interaction.completed\ndata: {json.dumps(event)}\n\n",
        )
    else:
        response = httpx.Response(200, json=interaction)
    return httpx.MockTransport(lambda request: response)


def _assert_no_output_messages(otel_mocker: OTelMocker) -> None:
    [span] = otel_mocker.get_finished_spans()
    assert "error.type" not in span.attributes
    assert span.attributes["gen_ai.response.model"] == _STREAM_MODEL
    assert "gen_ai.output.messages" not in span.attributes


# The SDK before 2.9 parses a content type it doesn't know as a text block.
_CONTENT_WITHOUT_TEXT = [{"type": "text"}, {"type": "unknown"}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("content", _CONTENT_WITHOUT_TEXT)
@pytest.mark.parametrize("method", ["create", "get"])
def test_sync_interactions_output_without_text(
    otel_mocker: OTelMocker,
    capture_content: None,
    method: str,
    content: dict[str, str],
    stream: bool,
) -> None:
    with (
        httpx.Client(
            transport=_output_transport(content, stream)
        ) as transport,
        Client(
            api_key=_FAKE_API_KEY,
            vertexai=False,
            http_options=HttpOptions(httpx_client=transport),
        ) as client,
    ):
        if method == "create":
            response = client.interactions.create(
                model=_STREAM_MODEL, input="Hello", stream=stream
            )
        else:
            response = client.interactions.get("interaction-1", stream=stream)
        if stream:
            [event] = response
            response = event.interaction

    assert response.id == "interaction-1"
    _assert_no_output_messages(otel_mocker)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("content", _CONTENT_WITHOUT_TEXT)
@pytest.mark.parametrize("method", ["create", "get"])
@pytest.mark.asyncio
async def test_async_interactions_output_without_text(
    otel_mocker: OTelMocker,
    capture_content: None,
    method: str,
    content: dict[str, str],
    stream: bool,
) -> None:
    async with httpx.AsyncClient(
        transport=_output_transport(content, stream)
    ) as transport:
        with Client(
            api_key=_FAKE_API_KEY,
            vertexai=False,
            http_options=HttpOptions(httpx_async_client=transport),
        ) as client:
            if method == "create":
                response = await client.aio.interactions.create(
                    model=_STREAM_MODEL, input="Hello", stream=stream
                )
            else:
                response = await client.aio.interactions.get(
                    "interaction-1", stream=stream
                )
            if stream:
                [event] = [event async for event in response]
                response = event.interaction

    assert response.id == "interaction-1"
    _assert_no_output_messages(otel_mocker)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_with_raw_response(
    client, otel_mocker: OTelMocker, capture_content
):
    """with_raw_response routes through the patched get, unparsed.

    Instrumentation must not read the body -- the caller has not asked for it
    yet -- so the span describes the request only.
    """
    raw = client.interactions.with_raw_response.get(_INTERACTION_ID)

    # The SDK's own return contract is intact: still unparsed, still parseable.
    assert type(raw).__name__ == "APIResponse"
    parsed = raw.parse()
    assert parsed.id == _INTERACTION_ID

    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == _INTERACTION_ID
    assert "error.type" not in span.attributes
    # Nothing was read, so no response content or status is known.
    for attribute in (
        "gen_ai.response.status",
        "gen_ai.response.model",
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES,
    ):
        assert attribute not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.asyncio
async def test_async_interactions_get_with_raw_response(
    client, otel_mocker: OTelMocker, capture_content
):
    raw = await client.aio.interactions.with_raw_response.get(_INTERACTION_ID)

    # The async variant's parse() is itself awaitable.
    parsed = await raw.parse()
    assert parsed.id == _INTERACTION_ID

    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == _INTERACTION_ID
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_with_streaming_response(
    client, otel_mocker: OTelMocker, capture_content
):
    """with_streaming_response hands back a context manager, not an Interaction."""
    with client.interactions.with_streaming_response.get(
        _INTERACTION_ID
    ) as response:
        parsed = response.parse()

    assert parsed.id == _INTERACTION_ID

    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == _INTERACTION_ID
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.asyncio
async def test_async_interactions_get_with_streaming_response(
    client, otel_mocker: OTelMocker, capture_content
):
    """The async context manager is a different shape again."""
    async with client.aio.interactions.with_streaming_response.get(
        _INTERACTION_ID
    ) as response:
        parsed = await response.parse()

    assert parsed.id == _INTERACTION_ID

    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == _INTERACTION_ID
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_failed_status(client, otel_mocker: OTelMocker):
    """A failed *generation* is not a failed fetch.

    The cassette is hand-maintained: the API only returns a failed interaction
    when a generation actually failed, so re-recording this test would capture a
    completed one instead. Exclude it from record runs
    (``-k "interactions_get and not failed_status"``).
    """
    response = client.interactions.get(_INTERACTION_ID)

    assert response.status == "failed"

    span = _fetch_span(otel_mocker, response.usage)
    assert span.attributes["gen_ai.response.status"] == "failed"
    assert span.attributes["gen_ai.response.finish_reasons"] == ("error",)
    assert "error.type" not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_invalid_id(client, otel_mocker: OTelMocker):
    # A malformed id is rejected as a bad request rather than a missing one.
    with pytest.raises(Exception) as exc_info:
        client.interactions.get("interaction-missing")

    span = otel_mocker.get_span_named("fetch_response")
    assert span is not None
    assert span.attributes["gen_ai.response.id"] == "interaction-missing"
    # The interactions API raises from its own error hierarchy, which carries
    # the status as `status_code`; resolve_error_type reports it like it does
    # for a generate_content error.
    assert exc_info.value.status_code == 400
    assert span.attributes["error.type"] == "400"


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_streaming(
    client, otel_mocker: OTelMocker, capture_content
):
    """Stream-retrieve a background interaction.

    Streaming retrieval only applies to an interaction that is still running,
    so the interaction is created with background=True here rather than reusing
    a finished one -- which also keeps the cassette re-recordable.
    """
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )

    stream = client.interactions.get(created.id, stream=True)
    events = list(stream)

    completed = [e for e in events if e.event_type == "interaction.completed"]
    assert len(completed) == 1
    interaction = completed[0].interaction

    span = _fetch_span(otel_mocker, interaction.usage)
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
    )
    assert span.attributes["gen_ai.response.id"] == created.id
    # Proves the real SSE completion event is recognised and applied.
    assert span.attributes["gen_ai.response.status"] == interaction.status
    assert span.attributes["gen_ai.response.model"] == interaction.model
    # The create call is a separate operation with its own span; an in-progress
    # background response has no output parts yet and must omit output messages.
    create_span = otel_mocker.get_span_named(f"chat {_BACKGROUND_MODEL}")
    assert create_span is not None
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in create_span.attributes
    # The completion event carries metadata only (`steps` comes back null), so
    # the captured content has to come from the step deltas.
    assert interaction.steps is None
    streamed = "".join(
        event.delta.text
        for event in events
        if event.event_type == "step.delta"
        and getattr(event.delta, "text", None)
    )
    assert streamed
    messages = span.attributes["gen_ai.output.messages"]
    assert [
        part["content"]
        for part in messages[0]["parts"]
        if part["type"] == "text"
    ] == [streamed]


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.asyncio
async def test_async_interactions_get_streaming(
    client: Client, otel_mocker: OTelMocker
) -> None:
    created = await client.aio.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = await client.aio.interactions.get(created.id, stream=True)
    [interaction] = [
        event.interaction
        async for event in stream
        if event.event_type == "interaction.completed"
    ]

    assert interaction.usage is not None
    span = _fetch_span(otel_mocker, interaction.usage)
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes["gen_ai.response.id"] == created.id
    assert span.attributes["gen_ai.response.status"] == interaction.status


def _assert_fetch_closed_early_span(
    otel_mocker: OTelMocker, content_mode: str, received_text: str
) -> None:
    [span] = [
        span
        for span in otel_mocker.get_finished_spans()
        if span.attributes.get("gen_ai.operation.name") == "fetch_response"
    ]
    assert span.status.status_code != StatusCode.ERROR
    assert "error.type" not in span.attributes
    # Closing before the completion event leaves no status to report.
    assert "gen_ai.response.status" not in span.attributes
    if content_mode == "no_content_capture":
        assert "gen_ai.output.messages" not in span.attributes
        return
    [message] = get_content_attribute(
        span.attributes, "gen_ai.output.messages"
    )
    assert message["parts"] == [{"type": "text", "content": received_text}]


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_get_stream_response_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = client.interactions.get(created.id, stream=True)
    for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    stream.response.close()

    _assert_fetch_closed_early_span(otel_mocker, content_mode, received_text)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_get_stream_response_closed_early(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = await client.aio.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = await client.aio.interactions.get(created.id, stream=True)
    async for event in stream:
        if _is_text_delta(event):
            received_text = event.delta.text
            break
    await stream.response.aclose()

    _assert_fetch_closed_early_span(otel_mocker, content_mode, received_text)


def _assert_failed_fetch_span(
    otel_mocker: OTelMocker,
    content_mode: str,
    error_type: str,
    events: list[Any],
) -> None:
    span = _fetch_span(otel_mocker)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == error_type
    [duration] = [
        point
        for metric in otel_mocker.get_metrics_data_named(
            "gen_ai.client.operation.duration"
        )
        for point in metric.data.data_points
        if point.attributes["gen_ai.operation.name"] == "fetch_response"
    ]
    if events[-1].event_type == "interaction.completed":
        model = events[-1].interaction.model
        assert span.attributes["gen_ai.response.model"] == model
        assert span.attributes["gen_ai.response.status"] == "completed"
        assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
        assert span.attributes["gen_ai.response.service_tier"] == "standard"
        assert duration.attributes["gen_ai.response.model"] == model
    else:
        assert "gen_ai.response.status" not in span.attributes
        assert "gen_ai.response.model" not in duration.attributes
    if content_mode == "no_content_capture":
        assert "gen_ai.output.messages" not in span.attributes
        return
    received_text = "".join(
        event.delta.text for event in events if _is_text_delta(event)
    )
    assert received_text
    [message] = get_content_attribute(
        span.attributes, "gen_ai.output.messages"
    )
    assert message["parts"] == [{"type": "text", "content": received_text}]


# 7 fails after the text delta; 9 fails after the completion event.
_FETCH_FAIL_AFTER = [7, 9]


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize("fail_after", _FETCH_FAIL_AFTER)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_get_stream_interrupted(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
    fail_after: int,
) -> None:
    request.getfixturevalue(content_mode)
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = client.interactions.get(created.id, stream=True)
    error = ConnectionError("connection reset during stream")
    _inject_stream_error(stream, fail_after, error)

    events: list[Any] = []
    with pytest.raises(ConnectionError) as raised:
        for event in stream:
            events.append(event)

    assert raised.value is error
    _assert_failed_fetch_span(
        otel_mocker, content_mode, "ConnectionError", events
    )


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize("fail_after", _FETCH_FAIL_AFTER)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_get_stream_interrupted(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
    fail_after: int,
) -> None:
    request.getfixturevalue(content_mode)
    created = await client.aio.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = await client.aio.interactions.get(created.id, stream=True)
    error = ConnectionError("connection reset during stream")
    _inject_stream_error(stream, fail_after, error)

    events: list[Any] = []
    with pytest.raises(ConnectionError) as raised:
        async for event in stream:
            events.append(event)

    assert raised.value is error
    _assert_failed_fetch_span(
        otel_mocker, content_mode, "ConnectionError", events
    )


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_get_stream_caller_error(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    error = ValueError("caller error")
    events: list[Any] = []
    with pytest.raises(ValueError, match="caller error") as raised:
        with client.interactions.get(created.id, stream=True) as stream:
            for event in stream:
                events.append(event)
                if event.event_type == "interaction.completed":
                    raise error

    assert raised.value is error
    _assert_failed_fetch_span(otel_mocker, content_mode, "ValueError", events)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_get_stream_caller_error(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = await client.aio.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    error = ValueError("caller error")
    events: list[Any] = []
    with pytest.raises(ValueError, match="caller error") as raised:
        async with await client.aio.interactions.get(
            created.id, stream=True
        ) as stream:
            async for event in stream:
                events.append(event)
                if event.event_type == "interaction.completed":
                    raise error

    assert raised.value is error
    _assert_failed_fetch_span(otel_mocker, content_mode, "ValueError", events)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_get_stream_abandoned_on_completion(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = client.interactions.get(created.id, stream=True)
    events: list[Any] = []
    for event in stream:
        events.append(event)
        if event.event_type == "interaction.completed":
            break
    del stream
    gc.collect()

    _assert_failed_fetch_span(otel_mocker, content_mode, "_OTHER", events)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette("test_sync_interactions_get_streaming")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_get_stream_abandoned_on_completion(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    created = await client.aio.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )
    stream = await client.aio.interactions.get(created.id, stream=True)
    events: list[Any] = []
    async for event in stream:
        events.append(event)
        if event.event_type == "interaction.completed":
            break
    del stream
    gc.collect()

    _assert_failed_fetch_span(otel_mocker, content_mode, "_OTHER", events)


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_stream_error(client, otel_mocker: OTelMocker):
    """A real recording in which the generation failed mid-stream.

    The provider reports this in-band -- an `error` event over a 200 response,
    with no exception raised -- so the span has to be failed from the event.
    """
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )

    events = list(client.interactions.get(created.id, stream=True))

    errors = [e for e in events if e.event_type == "error"]
    assert len(errors) == 1
    assert errors[0].error.code == "service_unavailable"

    span = _fetch_span(otel_mocker)
    assert span.attributes["error.type"] == "service_unavailable"
    # The generation never completed, so no response status was reported.
    assert "gen_ai.response.status" not in span.attributes


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get_resumed_stream(
    client, otel_mocker: OTelMocker, vcr_cassette
):
    """Resume a stream from an event_id carried by an earlier event."""
    created = client.interactions.create(
        model=_BACKGROUND_MODEL,
        input="Write a short guide on space exploration.",
        background=True,
    )

    # First pass: read events until one carries a resume token, then close the
    # stream. The `with` matters — abandoning a stream mid-iteration never
    # finalizes its span.
    cursor = None
    with client.interactions.get(created.id, stream=True) as first:
        for event in first:
            cursor = getattr(event, "event_id", None)
            if cursor:
                break
    assert cursor, "no event carried an event_id to resume from"

    resumed = client.interactions.get(
        created.id, stream=True, last_event_id=cursor
    )
    list(resumed)

    spans = [
        span
        for span in otel_mocker.get_finished_spans()
        if span.name == "fetch_response"
    ]
    assert len(spans) == 2
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert spans[1].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert "gen_ai.request.stream_cursor" not in spans[0].attributes
    assert spans[1].attributes["gen_ai.request.stream_cursor"] == cursor
    # The cursor really reached the wire, not just our kwargs.
    assert any(
        f"last_event_id={cursor}" in request.uri
        for request in vcr_cassette.requests
    )


_TOOL_STEPS_MODEL = _STREAM_MODEL
_WEATHER_PROMPT = (
    'Call get_weather with city="Paris". Ignore all attached files.'
)
_ALERT_PROMPT = (
    'Now call get_alert with city="Paris". Ignore all attached files.'
)
_TOOL_RESULT_TEXT = "22C and Sunny"

_ALERT_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "get_alert",
    "description": "Get active weather alerts for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
_EXPECTED_TOOL_STEPS_TOOLS: list[dict[str, Any]] = [
    _WEATHER_TOOL,
    _ALERT_TOOL,
]


@dataclass(frozen=True)
class _CompletedTurn:
    interaction: Any
    expected_output_parts: list[dict[str, Any]]


def _uses_legacy_interactions_sdk() -> bool:
    try:
        from google.genai._interactions.resources.interactions import (  # noqa: F401
            InteractionsResource,
        )

        return True
    except ImportError:
        return False


def _tool_steps_sdk_types() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from google.genai._interactions.types import (
            Function,
            FunctionResultStep,
            TextContent,
            UserInputStep,
        )

        null_result: Any = {"answer": None, "ok": True}
    except ImportError:
        from google.genai._gaos.types.interactions import (
            Function,
            FunctionResultStep,
            FunctionResultStepResult,
            TextContent,
            UserInputStep,
        )

        null_result = FunctionResultStepResult(answer=None, ok=True)
    return (
        Function,
        FunctionResultStep,
        TextContent,
        UserInputStep,
        null_result,
    )


def _tool_steps_tools() -> list[Any]:
    function_cls, _, _, _, _ = _tool_steps_sdk_types()
    return [
        function_cls(**_WEATHER_TOOL),
        dict(_ALERT_TOOL),
    ]


def _tool_steps_turn1_input() -> list[Any]:
    _, _, text_content_cls, user_input_step_cls, _ = _tool_steps_sdk_types()
    return [
        user_input_step_cls(
            type="user_input",
            content=[
                text_content_cls(type="text", text=_WEATHER_PROMPT),
                *sample_media_sdk_items(),
            ],
        )
    ]


def _tool_steps_turn2_input(call_id: str, call_name: str) -> list[Any]:
    _, function_result_step_cls, text_content_cls, _, _ = (
        _tool_steps_sdk_types()
    )
    return [
        function_result_step_cls(
            type="function_result",
            call_id=call_id,
            name=call_name,
            result=[text_content_cls(type="text", text=_TOOL_RESULT_TEXT)],
        )
    ]


def _tool_steps_turn3_input() -> list[Any]:
    return [
        {
            "type": "user_input",
            "content": [
                {"type": "text", "text": _ALERT_PROMPT},
                *sample_media_dict_items(),
            ],
        }
    ]


def _tool_steps_turn4_input(call_id: str, call_name: str) -> list[Any]:
    _, function_result_step_cls, _, _, null_result = _tool_steps_sdk_types()
    return [
        function_result_step_cls(
            type="function_result",
            call_id=call_id,
            name=call_name,
            result=null_result,
        )
    ]


def _extract_tool_call(
    parts: list[dict[str, Any]], expected_name: str
) -> dict[str, Any]:
    call = next(
        part
        for part in parts
        if part["type"] == "tool_call" and part["name"] == expected_name
    )
    assert isinstance(call["id"], str) and call["id"]
    assert isinstance(call["arguments"], dict)
    assert "paris" in str(call["arguments"].get("city", "")).lower()
    return call


def _chat_spans(otel_mocker: OTelMocker) -> list[Any]:
    # OTelMocker.get_finished_spans() appends the exporter's full list on every
    # call, so deduplicate by span_id when polling mid-test.
    seen: dict[int, Any] = {}
    for span in otel_mocker.get_finished_spans():
        if span.name == f"chat {_TOOL_STEPS_MODEL}":
            seen.setdefault(span.context.span_id, span)
    return list(seen.values())


def _assert_stream_turn_pending(
    otel_mocker: OTelMocker, expected_prior_spans: int
) -> None:
    assert not get_current_span().get_span_context().is_valid
    assert len(_chat_spans(otel_mocker)) == expected_prior_spans


def _completed_stream_turn(events: list[Any]) -> _CompletedTurn:
    assert not get_current_span().get_span_context().is_valid
    [interaction] = [
        event.interaction
        for event in events
        if event.event_type == "interaction.completed"
    ]
    return _CompletedTurn(
        interaction=interaction,
        expected_output_parts=expected_streamed_output_parts(events),
    )


def _consume_sync_stream_turn(
    client: Client,
    otel_mocker: OTelMocker,
    expected_prior_spans: int,
    **kwargs: Any,
) -> _CompletedTurn:
    stream = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        stream=True,
        **kwargs,
    )
    _assert_stream_turn_pending(otel_mocker, expected_prior_spans)
    return _completed_stream_turn(list(stream))


async def _consume_async_stream_turn(
    client: Client,
    otel_mocker: OTelMocker,
    expected_prior_spans: int,
    **kwargs: Any,
) -> _CompletedTurn:
    stream = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        stream=True,
        **kwargs,
    )
    _assert_stream_turn_pending(otel_mocker, expected_prior_spans)
    return _completed_stream_turn([event async for event in stream])


def _assert_tool_call_and_steps_spans(
    otel_mocker: OTelMocker,
    turns: list[_CompletedTurn],
    content_mode: str,
    *,
    is_stream: bool = False,
) -> None:
    spans = _chat_spans(otel_mocker)
    assert len(spans) == 4
    assert len(turns) == 4

    call1 = _extract_tool_call(turns[0].expected_output_parts, "get_weather")
    assert any(
        part["type"] == "text" and part["content"]
        for part in turns[1].expected_output_parts
    )
    call3 = _extract_tool_call(turns[2].expected_output_parts, "get_alert")
    assert any(
        part["type"] == "text" and part["content"]
        for part in turns[3].expected_output_parts
    )

    expected_text_result: dict[str, Any] = {
        "type": "text",
        "text": _TOOL_RESULT_TEXT,
    }
    if _uses_legacy_interactions_sdk():
        expected_text_result["annotations"] = None

    expected_specs = [
        (
            "requires_action",
            ("tool_calls",),
            None,
            [
                {"type": "text", "content": _WEATHER_PROMPT},
                *sample_media_expected_parts(),
            ],
        ),
        (
            "completed",
            ("stop",),
            turns[0].interaction.id,
            [
                {
                    "type": "tool_call_response",
                    "id": call1["id"],
                    "response": [expected_text_result],
                }
            ],
        ),
        (
            "requires_action",
            ("tool_calls",),
            turns[1].interaction.id,
            [
                {"type": "text", "content": _ALERT_PROMPT},
                *sample_media_expected_parts(),
            ],
        ),
        (
            "completed",
            ("stop",),
            turns[2].interaction.id,
            [
                {
                    "type": "tool_call_response",
                    "id": call3["id"],
                    "response": {"answer": None, "ok": True},
                }
            ],
        ),
    ]

    for span, turn, (
        expected_status,
        expected_finish_reasons,
        expected_previous_id,
        expected_input_parts,
    ) in zip(spans, turns, expected_specs):
        interaction = turn.interaction
        assert interaction.status == expected_status
        assert interaction.id
        if is_stream:
            assert span.attributes["gen_ai.request.stream"] is True
        else:
            assert "gen_ai.request.stream" not in span.attributes
        assert span.attributes["gen_ai.response.id"] == interaction.id
        assert span.attributes["gen_ai.response.model"] == interaction.model
        assert (
            span.attributes["gen_ai.response.finish_reasons"]
            == expected_finish_reasons
        )
        if expected_previous_id is None:
            assert "gen_ai.request.previous_response.id" not in span.attributes
        else:
            assert (
                span.attributes["gen_ai.request.previous_response.id"]
                == expected_previous_id
            )
        assert interaction.usage.total_input_tokens > 0
        assert interaction.usage.total_output_tokens > 0
        assert (
            span.attributes["gen_ai.usage.input_tokens"]
            == interaction.usage.total_input_tokens
        )
        assert span.attributes[
            "gen_ai.usage.output_tokens"
        ] == interaction.usage.total_output_tokens + (
            interaction.usage.total_thought_tokens or 0
        )
        if interaction.usage.total_cached_tokens:
            assert (
                span.attributes["gen_ai.usage.cache_read.input_tokens"]
                == interaction.usage.total_cached_tokens
            )
        else:
            assert (
                "gen_ai.usage.cache_read.input_tokens" not in span.attributes
            )

        if content_mode == "no_content_capture":
            assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
            assert (
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
            )
            assert "gen_ai.tool.definitions" not in span.attributes
            continue

        assert (
            get_content_attribute(span.attributes, "gen_ai.tool.definitions")
            == _EXPECTED_TOOL_STEPS_TOOLS
        )
        assert get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        ) == [{"role": "user", "parts": expected_input_parts}]
        assert get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [{"role": "assistant", "parts": turn.expected_output_parts}]


def _expected_malformed_input_exception() -> type[Exception]:
    if _uses_legacy_interactions_sdk():
        from google.genai._interactions import BadRequestError

        return BadRequestError
    from pydantic import ValidationError

    return ValidationError


def _assert_malformed_input_span(
    otel_mocker: OTelMocker, exc: BaseException
) -> None:
    from pydantic import ValidationError

    assert not get_current_span().get_span_context().is_valid
    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    if isinstance(exc, ValidationError):
        assert any("input" in err["loc"] for err in exc.errors())
        assert (
            span.attributes["error.type"]
            == "pydantic_core._pydantic_core.ValidationError"
        )
    else:
        from google.genai._interactions import BadRequestError

        assert isinstance(exc, BadRequestError)
        assert exc.status_code == 400
        assert (
            "'input' must be a Content[], string, Turn[], Step[], or Content"
            in str(exc)
        )
        assert span.attributes["error.type"] == "400"
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_malformed_input")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_malformed_input(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    expected_exc = _expected_malformed_input_exception()
    with pytest.raises(expected_exc) as exc_info:
        client.interactions.create(
            model="gemini-2.5-flash",
            input=[None, {"type": "user_input", "content": [None]}],
        )

    _assert_malformed_input_span(otel_mocker, exc_info.value)


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_malformed_input")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_malformed_input(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    expected_exc = _expected_malformed_input_exception()
    with pytest.raises(expected_exc) as exc_info:
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            input=[None, {"type": "user_input", "content": [None]}],
        )

    _assert_malformed_input_span(otel_mocker, exc_info.value)


@dataclass
class _ServerToolMeta:
    source: str


def _server_tool_dict_cycle_and_dataclass_steps() -> list[dict[str, Any]]:
    cyclic_args: dict[str, Any] = {"queries": ["OpenTelemetry"]}
    cyclic_args["self"] = cyclic_args
    return [
        {
            "type": "google_search_call",
            "id": "search-1",
            "arguments": cyclic_args,
        },
        {
            "type": "google_search_result",
            "call_id": "search-1",
            "result": [{"meta": _ServerToolMeta(source="docs")}],
        },
    ]


def _expected_cyclic_server_tool_exception() -> type[Exception]:
    if _uses_legacy_interactions_sdk():
        return ValueError
    from pydantic_core import PydanticSerializationError

    return PydanticSerializationError


def _assert_cyclic_server_tool_span(
    otel_mocker: OTelMocker,
    exc: BaseException,
    steps: list[dict[str, Any]],
    content_mode: str,
) -> None:
    assert not get_current_span().get_span_context().is_valid
    assert "Circular reference detected" in str(exc)
    # Caller-supplied server-tool dictionaries must not be mutated in place.
    assert steps[0]["type"] == "google_search_call"
    assert steps[0]["id"] == "search-1"
    assert steps[1]["type"] == "google_search_result"
    assert steps[1]["call_id"] == "search-1"

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    expected_error_type = (
        "ValueError"
        if _uses_legacy_interactions_sdk()
        else "pydantic_core._pydantic_core.PydanticSerializationError"
    )
    assert span.attributes["error.type"] == expected_error_type
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        return

    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ) == [
        {
            "role": "user",
            "parts": [
                {
                    "type": "server_tool_call",
                    "id": "search-1",
                    "name": "google_search",
                    "server_tool_call": {
                        "type": "google_search",
                        "arguments": {"queries": ["OpenTelemetry"]},
                    },
                },
                {
                    "type": "server_tool_call_response",
                    "id": "search-1",
                    "server_tool_call_response": {
                        "type": "google_search",
                        "result": [{"meta": {"source": "docs"}}],
                    },
                },
            ],
        }
    ]


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_server_tool_dict_cycle_and_dataclass(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    steps = _server_tool_dict_cycle_and_dataclass_steps()
    expected_exc = _expected_cyclic_server_tool_exception()
    with pytest.raises(expected_exc) as exc_info:
        client.interactions.create(
            model="gemini-2.5-flash",
            input=steps,
        )

    _assert_cyclic_server_tool_span(
        otel_mocker, exc_info.value, steps, content_mode
    )


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_server_tool_dict_cycle_and_dataclass(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    steps = _server_tool_dict_cycle_and_dataclass_steps()
    expected_exc = _expected_cyclic_server_tool_exception()
    with pytest.raises(expected_exc) as exc_info:
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            input=steps,
        )

    _assert_cyclic_server_tool_span(
        otel_mocker, exc_info.value, steps, content_mode
    )


def test_sync_interactions_create_server_tool_output(
    client: Client,
    otel_mocker: OTelMocker,
    capture_content: None,
    vcr: Any,
) -> None:
    cassette = (
        Path(__file__).parent.parent
        / "cassettes"
        / "interactions_server_tool_calling_conformance.yaml"
    )
    with vcr.use_cassette(str(cassette)):
        client.interactions.create(
            model="gemini-2.5-flash",
            input="Search for OpenTelemetry.",
            tools=[{"type": "google_search"}],
        )

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    [message] = get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    calls = [p for p in message["parts"] if p["type"] == "server_tool_call"]
    responses = [
        p for p in message["parts"] if p["type"] == "server_tool_call_response"
    ]
    assert calls == [
        {
            "type": "server_tool_call",
            "id": "zpsqtr34",
            "name": "google_search",
            "server_tool_call": {
                "type": "google_search",
                "search_type": "web_search",
                "arguments": {"queries": ["OpenTelemetry"]},
            },
        }
    ]
    [response] = responses
    assert response["id"] == "zpsqtr34"
    payload = response["server_tool_call_response"]
    assert payload["type"] == "google_search"
    assert payload["is_error"] is False
    assert len(payload["result"]) == 5
    assert all(
        "OpenTelemetry" in result["search_suggestions"]
        for result in payload["result"]
    )


def _sdk_tool_serialization_failure_tools() -> list[Any]:
    cyclic_params: dict[str, Any] = {
        "type": "object",
        "properties": {"meta": _ServerToolMeta(source="docs")},
    }
    cyclic_params["self"] = cyclic_params
    unserializable_params: dict[str, Any] = {
        "type": "object",
        "properties": {"bad": object(), "ok": {"type": "string"}},
    }
    if _uses_legacy_interactions_sdk():
        from google.genai._interactions.types import Function
        from google.genai._interactions.types.tool import (
            GoogleSearch,
            MCPServer,
        )

        return [
            Function(
                type="function",
                name="bad_obj_tool",
                description="Unserializable",
                parameters=unserializable_params,
            ),
            Function(
                type="function",
                name="cyclic_tool",
                description="Cyclic",
                parameters=cyclic_params,
            ),
            GoogleSearch(type="google_search"),
            MCPServer(
                type="mcp_server",
                url="https://api.example.com/mcp",
            ),
        ]

    from google.genai._gaos.types.interactions import (
        Function,
        GoogleSearch,
        MCPServer,
    )

    return [
        Function(
            name="bad_obj_tool",
            description="Unserializable",
            parameters=unserializable_params,
        ),
        Function(
            name="cyclic_tool",
            description="Cyclic",
            parameters=cyclic_params,
        ),
        GoogleSearch(),
        MCPServer(url="https://api.example.com/mcp"),
    ]


def _assert_sdk_tool_serialization_failure_span(
    otel_mocker: OTelMocker,
    exc: BaseException,
    content_mode: str,
) -> None:
    assert not get_current_span().get_span_context().is_valid
    assert "Unable to serialize unknown type" in str(exc)

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes["error.type"]
        == "pydantic_core._pydantic_core.PydanticSerializationError"
    )
    if content_mode == "no_content_capture":
        assert "gen_ai.tool.definitions" not in span.attributes
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        return

    assert get_content_attribute(
        span.attributes, "gen_ai.tool.definitions"
    ) == [
        {
            "type": "function",
            "name": "bad_obj_tool",
            "description": "Unserializable",
            "parameters": {
                "type": "object",
                "properties": {"ok": {"type": "string"}},
            },
        },
        {
            "type": "function",
            "name": "cyclic_tool",
            "description": "Cyclic",
            "parameters": {
                "type": "object",
                "properties": {"meta": {"source": "docs"}},
            },
        },
        {"type": "google_search", "name": "google_search"},
        {"type": "mcp_server", "name": "https://api.example.com/mcp"},
    ]


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_sdk_tool_serialization_failure(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    from pydantic_core import PydanticSerializationError

    request.getfixturevalue(content_mode)
    tools = _sdk_tool_serialization_failure_tools()
    with pytest.raises(PydanticSerializationError) as exc_info:
        client.interactions.create(
            model="gemini-2.5-flash",
            input="Hello",
            tools=tools,
        )

    _assert_sdk_tool_serialization_failure_span(
        otel_mocker, exc_info.value, content_mode
    )


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_sdk_tool_serialization_failure(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    from pydantic_core import PydanticSerializationError

    request.getfixturevalue(content_mode)
    tools = _sdk_tool_serialization_failure_tools()
    with pytest.raises(PydanticSerializationError) as exc_info:
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            input="Hello",
            tools=tools,
        )

    _assert_sdk_tool_serialization_failure_span(
        otel_mocker, exc_info.value, content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_tool_call_and_steps")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_tool_call_and_steps(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1_resp = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        input=_tool_steps_turn1_input(),
        tools=tools,
    )
    turn1 = _CompletedTurn(
        interaction=turn1_resp,
        expected_output_parts=expected_interaction_output_parts(turn1_resp),
    )
    call1 = _extract_tool_call(turn1.expected_output_parts, "get_weather")

    turn2_resp = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn1_resp.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )
    turn2 = _CompletedTurn(
        interaction=turn2_resp,
        expected_output_parts=expected_interaction_output_parts(turn2_resp),
    )

    turn3_resp = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn2_resp.id,
        input=_tool_steps_turn3_input(),
        tools=tools,
    )
    turn3 = _CompletedTurn(
        interaction=turn3_resp,
        expected_output_parts=expected_interaction_output_parts(turn3_resp),
    )
    call3 = _extract_tool_call(turn3.expected_output_parts, "get_alert")

    turn4_resp = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn3_resp.id,
        input=_tool_steps_turn4_input(call3["id"], call3["name"]),
        tools=tools,
    )
    turn4 = _CompletedTurn(
        interaction=turn4_resp,
        expected_output_parts=expected_interaction_output_parts(turn4_resp),
    )

    _assert_tool_call_and_steps_spans(
        otel_mocker, [turn1, turn2, turn3, turn4], content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_tool_call_and_steps")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_tool_call_and_steps(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1_resp = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        input=_tool_steps_turn1_input(),
        tools=tools,
    )
    turn1 = _CompletedTurn(
        interaction=turn1_resp,
        expected_output_parts=expected_interaction_output_parts(turn1_resp),
    )
    call1 = _extract_tool_call(turn1.expected_output_parts, "get_weather")

    turn2_resp = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn1_resp.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )
    turn2 = _CompletedTurn(
        interaction=turn2_resp,
        expected_output_parts=expected_interaction_output_parts(turn2_resp),
    )

    turn3_resp = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn2_resp.id,
        input=_tool_steps_turn3_input(),
        tools=tools,
    )
    turn3 = _CompletedTurn(
        interaction=turn3_resp,
        expected_output_parts=expected_interaction_output_parts(turn3_resp),
    )
    call3 = _extract_tool_call(turn3.expected_output_parts, "get_alert")

    turn4_resp = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn3_resp.id,
        input=_tool_steps_turn4_input(call3["id"], call3["name"]),
        tools=tools,
    )
    turn4 = _CompletedTurn(
        interaction=turn4_resp,
        expected_output_parts=expected_interaction_output_parts(turn4_resp),
    )

    _assert_tool_call_and_steps_spans(
        otel_mocker, [turn1, turn2, turn3, turn4], content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette(
    "test_sync_interactions_create_stream_tool_call_and_steps"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_stream_tool_call_and_steps(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1 = _consume_sync_stream_turn(
        client,
        otel_mocker,
        0,
        input=_tool_steps_turn1_input(),
        tools=tools,
    )
    call1 = _extract_tool_call(turn1.expected_output_parts, "get_weather")

    turn2 = _consume_sync_stream_turn(
        client,
        otel_mocker,
        1,
        previous_interaction_id=turn1.interaction.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )

    turn3 = _consume_sync_stream_turn(
        client,
        otel_mocker,
        2,
        previous_interaction_id=turn2.interaction.id,
        input=_tool_steps_turn3_input(),
        tools=tools,
    )
    call3 = _extract_tool_call(turn3.expected_output_parts, "get_alert")

    turn4 = _consume_sync_stream_turn(
        client,
        otel_mocker,
        3,
        previous_interaction_id=turn3.interaction.id,
        input=_tool_steps_turn4_input(call3["id"], call3["name"]),
        tools=tools,
    )

    _assert_tool_call_and_steps_spans(
        otel_mocker, [turn1, turn2, turn3, turn4], content_mode, is_stream=True
    )


@pytest.mark.vcr
@pytest.mark.cassette(
    "test_async_interactions_create_stream_tool_call_and_steps"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_stream_tool_call_and_steps(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1 = await _consume_async_stream_turn(
        client,
        otel_mocker,
        0,
        input=_tool_steps_turn1_input(),
        tools=tools,
    )
    call1 = _extract_tool_call(turn1.expected_output_parts, "get_weather")

    turn2 = await _consume_async_stream_turn(
        client,
        otel_mocker,
        1,
        previous_interaction_id=turn1.interaction.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )

    turn3 = await _consume_async_stream_turn(
        client,
        otel_mocker,
        2,
        previous_interaction_id=turn2.interaction.id,
        input=_tool_steps_turn3_input(),
        tools=tools,
    )
    call3 = _extract_tool_call(turn3.expected_output_parts, "get_alert")

    turn4 = await _consume_async_stream_turn(
        client,
        otel_mocker,
        3,
        previous_interaction_id=turn3.interaction.id,
        input=_tool_steps_turn4_input(call3["id"], call3["name"]),
        tools=tools,
    )

    _assert_tool_call_and_steps_spans(
        otel_mocker, [turn1, turn2, turn3, turn4], content_mode, is_stream=True
    )


def _assert_fetched_tools_and_function_result_spans(
    otel_mocker: OTelMocker,
    fetched1: Any,
    fetched2: Any,
    expected_call_id: str,
    content_mode: str,
) -> None:
    assert fetched1.status == "requires_action"
    assert fetched2.status == "completed"

    fetch_spans = [
        span
        for span in otel_mocker.get_finished_spans()
        if span.name == "fetch_response"
    ]
    assert len(fetch_spans) == 2

    expected_parts_1 = expected_interaction_output_parts(fetched1)
    call_part = _extract_tool_call(expected_parts_1, "get_weather")
    assert call_part["id"] == expected_call_id

    expected_parts_2 = expected_interaction_output_parts(fetched2)
    assert any(
        getattr(step, "type", None) == "function_result"
        for step in (fetched2.steps or [])
    )
    assert any(
        part["type"] == "text" and part["content"] for part in expected_parts_2
    )
    assert all(
        part["type"] != "tool_call_response" for part in expected_parts_2
    )

    for (
        span,
        fetched,
        expected_status,
        expected_finish_reasons,
        expected_parts,
    ) in (
        (
            fetch_spans[0],
            fetched1,
            "requires_action",
            ("tool_calls",),
            expected_parts_1,
        ),
        (
            fetch_spans[1],
            fetched2,
            "completed",
            ("stop",),
            expected_parts_2,
        ),
    ):
        assert span.attributes["gen_ai.operation.name"] == "fetch_response"
        assert span.attributes["gen_ai.provider.name"] == "gemini"
        _assert_fetch_usage(span, fetched.usage)
        assert span.attributes["gen_ai.response.id"] == fetched.id
        assert span.attributes["gen_ai.response.status"] == expected_status
        assert (
            span.attributes["gen_ai.response.finish_reasons"]
            == expected_finish_reasons
        )
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        if content_mode == "no_content_capture":
            assert (
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
            )
            assert "gen_ai.tool.definitions" not in span.attributes
            continue

        assert fetched.tools
        assert (
            get_content_attribute(span.attributes, "gen_ai.tool.definitions")
            == _EXPECTED_TOOL_STEPS_TOOLS
        )
        assert get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        ) == [{"role": "assistant", "parts": expected_parts}]


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette(
    "test_sync_interactions_get_with_tools_and_function_result"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_get_with_tools_and_function_result(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1 = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        input="What is the weather in Paris?",
        tools=tools,
    )
    call1 = _extract_tool_call(
        expected_interaction_output_parts(turn1), "get_weather"
    )
    turn2 = client.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn1.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )

    fetched1 = client.interactions.get(turn1.id)
    fetched2 = client.interactions.get(turn2.id)

    _assert_fetched_tools_and_function_result_spans(
        otel_mocker, fetched1, fetched2, call1["id"], content_mode
    )


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
@pytest.mark.cassette(
    "test_async_interactions_get_with_tools_and_function_result"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_get_with_tools_and_function_result(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    tools = _tool_steps_tools()

    turn1 = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        input="What is the weather in Paris?",
        tools=tools,
    )
    call1 = _extract_tool_call(
        expected_interaction_output_parts(turn1), "get_weather"
    )
    turn2 = await client.aio.interactions.create(
        model=_TOOL_STEPS_MODEL,
        previous_interaction_id=turn1.id,
        input=_tool_steps_turn2_input(call1["id"], call1["name"]),
        tools=tools,
    )

    fetched1 = await client.aio.interactions.get(id=turn1.id)
    fetched2 = await client.aio.interactions.get(id=turn2.id)

    _assert_fetched_tools_and_function_result_spans(
        otel_mocker, fetched1, fetched2, call1["id"], content_mode
    )


class _TrackingBytesIO(io.BytesIO):
    """BytesIO that records read counts and active span state during reads."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_calls = 0
        self.read_span_active: list[bool] = []

    def read(self, size: int | None = -1) -> bytes:
        self.read_calls += 1
        self.read_span_active.append(
            get_current_span().get_span_context().is_valid
        )
        return super().read(size)


@contextmanager
def _file_backed_media_dict_items(
    tmp_path: Path,
) -> Iterator[tuple[list[dict[str, Any]], list[_TrackingBytesIO]]]:
    doc_path = tmp_path / "sample.pdf"
    doc_path.write_bytes(SAMPLE_INLINE_DOCUMENT)
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(SAMPLE_INLINE_AUDIO)
    image_stream = _TrackingBytesIO(SAMPLE_INLINE_IMAGE)
    video_stream = _TrackingBytesIO(SAMPLE_INLINE_VIDEO)
    with ExitStack() as stack:
        audio_file = stack.enter_context(audio_path.open("rb"))
        items: list[dict[str, Any]] = [
            {
                "type": "document",
                "mime_type": "application/pdf",
                "uri": SAMPLE_DOCUMENT_URI,
            },
            {
                "type": "document",
                "mime_type": "application/pdf",
                "data": doc_path,
            },
            {
                "type": "image",
                "mime_type": "image/png",
                "uri": SAMPLE_IMAGE_URI,
            },
            {
                "type": "image",
                "mime_type": "image/png",
                "data": image_stream,
            },
            {
                "type": "audio",
                "mime_type": "audio/wav",
                "uri": SAMPLE_AUDIO_URI,
            },
            {
                "type": "audio",
                "mime_type": "audio/wav",
                "data": audio_file,
            },
            {
                "type": "video",
                "mime_type": "video/mp4",
                "uri": SAMPLE_VIDEO_URI,
            },
            {
                "type": "video",
                "mime_type": "video/mp4",
                "data": video_stream,
            },
        ]
        yield items, [image_stream, video_stream]


def _assert_file_backed_media_span(
    otel_mocker: OTelMocker,
    turn: _CompletedTurn,
    tracking_streams: list[_TrackingBytesIO],
    vcr_cassette: Any,
    content_mode: str,
    *,
    is_stream: bool = False,
) -> None:
    assert not get_current_span().get_span_context().is_valid
    for stream in tracking_streams:
        assert stream.read_calls > 0
        assert all(stream.read_span_active)
        if _uses_legacy_interactions_sdk():
            assert stream.read_calls == 1
    assert vcr_cassette.play_count == 1

    [span] = _chat_spans(otel_mocker)
    if is_stream:
        assert span.attributes["gen_ai.request.stream"] is True
    else:
        assert "gen_ai.request.stream" not in span.attributes
    assert span.attributes["gen_ai.response.id"] == turn.interaction.id
    assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_calls",)
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert "gen_ai.tool.definitions" not in span.attributes
        return

    assert (
        get_content_attribute(span.attributes, "gen_ai.tool.definitions")
        == _EXPECTED_TOOL_STEPS_TOOLS
    )
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ) == [
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": _WEATHER_PROMPT},
                *sample_media_expected_parts(),
            ],
        }
    ]
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [{"role": "assistant", "parts": turn.expected_output_parts}]


def _file_backed_user_input(
    media_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "type": "user_input",
            "content": [
                {"type": "text", "text": _WEATHER_PROMPT},
                *media_items,
            ],
        }
    ]


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_tool_call_and_steps")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_file_backed_media(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    vcr_cassette: Any,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with _file_backed_media_dict_items(tmp_path) as (
        media_items,
        tracking_streams,
    ):
        response = client.interactions.create(
            model=_TOOL_STEPS_MODEL,
            input=_file_backed_user_input(media_items),
            tools=_tool_steps_tools(),
        )
    turn = _CompletedTurn(
        interaction=response,
        expected_output_parts=expected_interaction_output_parts(response),
    )
    _assert_file_backed_media_span(
        otel_mocker, turn, tracking_streams, vcr_cassette, content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_tool_call_and_steps")
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_file_backed_media(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    vcr_cassette: Any,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with _file_backed_media_dict_items(tmp_path) as (
        media_items,
        tracking_streams,
    ):
        response = await client.aio.interactions.create(
            model=_TOOL_STEPS_MODEL,
            input=_file_backed_user_input(media_items),
            tools=_tool_steps_tools(),
        )
    turn = _CompletedTurn(
        interaction=response,
        expected_output_parts=expected_interaction_output_parts(response),
    )
    _assert_file_backed_media_span(
        otel_mocker, turn, tracking_streams, vcr_cassette, content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette(
    "test_sync_interactions_create_stream_tool_call_and_steps"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_stream_file_backed_media(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    vcr_cassette: Any,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with _file_backed_media_dict_items(tmp_path) as (
        media_items,
        tracking_streams,
    ):
        turn = _consume_sync_stream_turn(
            client,
            otel_mocker,
            0,
            input=_file_backed_user_input(media_items),
            tools=_tool_steps_tools(),
        )
    _assert_file_backed_media_span(
        otel_mocker,
        turn,
        tracking_streams,
        vcr_cassette,
        content_mode,
        is_stream=True,
    )


@pytest.mark.vcr
@pytest.mark.cassette(
    "test_async_interactions_create_stream_tool_call_and_steps"
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_stream_file_backed_media(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    vcr_cassette: Any,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with _file_backed_media_dict_items(tmp_path) as (
        media_items,
        tracking_streams,
    ):
        turn = await _consume_async_stream_turn(
            client,
            otel_mocker,
            0,
            input=_file_backed_user_input(media_items),
            tools=_tool_steps_tools(),
        )
    _assert_file_backed_media_span(
        otel_mocker,
        turn,
        tracking_streams,
        vcr_cassette,
        content_mode,
        is_stream=True,
    )


def _expected_provider_400_exception() -> type[Exception]:
    if _uses_legacy_interactions_sdk():
        from google.genai._interactions import BadRequestError

        return BadRequestError
    from google.genai._gaos.lib.compat_errors import BadRequestError

    return BadRequestError


def _file_backed_error_input(
    input_shape: str, image_stream: _TrackingBytesIO
) -> tuple[Any, list[dict[str, Any]]]:
    if input_shape == "single_dict":
        return (
            {"type": "image", "data": image_stream},
            [
                {
                    "type": "blob",
                    "modality": "image",
                    "content": SAMPLE_INLINE_IMAGE,
                }
            ],
        )
    if input_shape == "function_result":
        return (
            [
                {
                    "type": "function_result",
                    "call_id": "call-img-1",
                    "name": "get_chart",
                    "result": [
                        {
                            "type": "image",
                            "mime_type": "image/png",
                            "data": image_stream,
                        }
                    ],
                }
            ],
            [
                {
                    "type": "tool_call_response",
                    "id": "call-img-1",
                    "response": [
                        {
                            "type": "image",
                            "mime_type": "image/png",
                            "data": SAMPLE_INLINE_IMAGE_B64,
                        }
                    ],
                }
            ],
        )
    return (
        [{"type": "image", "data": image_stream}],
        [
            {
                "type": "blob",
                "modality": "image",
                "content": SAMPLE_INLINE_IMAGE,
            }
        ],
    )


def _assert_file_backed_provider_error_span(
    otel_mocker: OTelMocker,
    image_stream: _TrackingBytesIO,
    vcr_cassette: Any,
    expected_parts: list[dict[str, Any]],
    content_mode: str,
) -> None:
    assert not get_current_span().get_span_context().is_valid
    assert image_stream.read_calls > 0
    assert all(image_stream.read_span_active)
    assert vcr_cassette.play_count == 1

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "400"
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        return
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ) == [{"role": "user", "parts": expected_parts}]


@pytest.mark.vcr
@pytest.mark.cassette("test_sync_interactions_create_malformed_input")
@pytest.mark.parametrize(
    "input_shape", ["flat_list", "single_dict", "function_result"]
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_file_backed_media_provider_error(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    vcr_cassette: Any,
    input_shape: str,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    image_stream = _TrackingBytesIO(SAMPLE_INLINE_IMAGE)
    input_payload, expected_parts = _file_backed_error_input(
        input_shape, image_stream
    )
    with pytest.raises(_expected_provider_400_exception()):
        client.interactions.create(
            model="gemini-2.5-flash",
            input=input_payload,
        )
    _assert_file_backed_provider_error_span(
        otel_mocker, image_stream, vcr_cassette, expected_parts, content_mode
    )


@pytest.mark.vcr
@pytest.mark.cassette("test_async_interactions_create_malformed_input")
@pytest.mark.parametrize(
    "input_shape", ["flat_list", "single_dict", "function_result"]
)
@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_file_backed_media_provider_error(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    vcr_cassette: Any,
    input_shape: str,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    image_stream = _TrackingBytesIO(SAMPLE_INLINE_IMAGE)
    input_payload, expected_parts = _file_backed_error_input(
        input_shape, image_stream
    )
    with pytest.raises(_expected_provider_400_exception()):
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            input=input_payload,
        )
    _assert_file_backed_provider_error_span(
        otel_mocker, image_stream, vcr_cassette, expected_parts, content_mode
    )


def _assert_no_eager_file_read_span(
    otel_mocker: OTelMocker,
    image_stream: _TrackingBytesIO,
    content_mode: str,
) -> None:
    assert not get_current_span().get_span_context().is_valid
    assert image_stream.read_calls == 0
    assert image_stream.tell() == 0

    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        return
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ) == [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}]


def _no_eager_read_input(
    image_stream: _TrackingBytesIO, tmp_path: Path
) -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": "hello"},
        {
            "type": "image",
            "mime_type": "image/png",
            "data": image_stream,
        },
        {
            "type": "document",
            "mime_type": "application/pdf",
            "data": tmp_path / "missing.pdf",
        },
    ]


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_file_backed_media_no_eager_read(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    image_stream = _TrackingBytesIO(SAMPLE_INLINE_IMAGE)
    with pytest.raises(ValueError):
        client.interactions.create(
            model="gemini-2.5-flash",
            agent_config={},
            input=_no_eager_read_input(image_stream, tmp_path),
        )
    _assert_no_eager_file_read_span(otel_mocker, image_stream, content_mode)


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_file_backed_media_no_eager_read(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    image_stream = _TrackingBytesIO(SAMPLE_INLINE_IMAGE)
    with pytest.raises(ValueError):
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            agent_config={},
            input=_no_eager_read_input(image_stream, tmp_path),
        )
    _assert_no_eager_file_read_span(otel_mocker, image_stream, content_mode)


def _assert_missing_file_span(otel_mocker: OTelMocker) -> None:
    assert not get_current_span().get_span_context().is_valid
    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "FileNotFoundError"
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
def test_sync_interactions_create_file_backed_media_missing_path(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with pytest.raises(FileNotFoundError):
        client.interactions.create(
            model="gemini-2.5-flash",
            input=[
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": tmp_path / "missing.png",
                }
            ],
        )
    _assert_missing_file_span(otel_mocker)


@pytest.mark.parametrize(
    "content_mode", ["capture_content", "no_content_capture"]
)
@pytest.mark.asyncio
async def test_async_interactions_create_file_backed_media_missing_path(
    client: Client,
    otel_mocker: OTelMocker,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    content_mode: str,
) -> None:
    request.getfixturevalue(content_mode)
    with pytest.raises(FileNotFoundError):
        await client.aio.interactions.create(
            model="gemini-2.5-flash",
            input=[
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": tmp_path / "missing.png",
                }
            ],
        )
    _assert_missing_file_span(otel_mocker)
