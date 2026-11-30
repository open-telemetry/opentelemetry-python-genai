# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest
import yaml
from google.genai import Client
from google.genai.types import HttpOptions

from opentelemetry._logs import get_logger_provider
from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
)
from opentelemetry.metrics import get_meter_provider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import (
    StatusCode,
    get_current_span,
    get_tracer_provider,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)

from ..common.otel_mocker import OTelMocker
from .util import create_request_parameters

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
    assert (
        span.attributes["gen_ai.usage.output_tokens"]
        == interaction.usage.total_output_tokens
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
        extra_env={"OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": ""},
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


def _fetch_span(otel_mocker: OTelMocker):
    span = otel_mocker.get_span_named("fetch_response")
    assert span is not None
    assert span.attributes["gen_ai.operation.name"] == "fetch_response"
    assert span.attributes["gen_ai.provider.name"] == "gemini"
    # A fetch performs no inference, so the fetched interaction's token counts
    # must not be reported.
    assert not [
        name for name in span.attributes if name.startswith("gen_ai.usage.")
    ]
    return span


@pytest.mark.vcr(match_on=_GET_MATCH_ON)
def test_sync_interactions_get(
    client, otel_mocker: OTelMocker, capture_content
):
    response = client.interactions.get(_INTERACTION_ID)

    assert response.id == _INTERACTION_ID
    assert response.status == "completed"

    span = _fetch_span(otel_mocker)
    # Compare against the SDK's own parsed values: what matters is that the
    # instrumentation propagated them, not which model recorded the cassette.
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.model"] == response.model
    assert span.attributes["gen_ai.response.status"] == response.status
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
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

    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.status"] == response.status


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

    span = _fetch_span(otel_mocker)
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

    span = _fetch_span(otel_mocker)
    assert "gen_ai.request.stream" not in span.attributes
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
    assert "gen_ai.request.stream_cursor" not in spans[0].attributes
    assert spans[1].attributes["gen_ai.request.stream_cursor"] == cursor
    # The cursor really reached the wire, not just our kwargs.
    assert any(
        f"last_event_id={cursor}" in request.uri
        for request in vcr_cassette.requests
    )


_INLINE_DOCUMENT_BYTES = b"%PDF-1.4\ninline document"
_INLINE_DOCUMENT_B64 = base64.b64encode(_INLINE_DOCUMENT_BYTES).decode("ascii")
_INLINE_IMAGE_BYTES = b"\x89PNG\r\n\x1a\ninline image"
_INLINE_IMAGE_B64 = base64.b64encode(_INLINE_IMAGE_BYTES).decode("ascii")
_INLINE_AUDIO_BYTES = b"RIFFinline audio"
_INLINE_AUDIO_B64 = base64.b64encode(_INLINE_AUDIO_BYTES).decode("ascii")
_INLINE_VIDEO_BYTES = b"\x00\x00\x00\x18ftypinline video"
_INLINE_VIDEO_B64 = base64.b64encode(_INLINE_VIDEO_BYTES).decode("ascii")


def _uses_legacy_interactions_sdk() -> bool:
    try:
        from google.genai._interactions.resources.interactions import (  # noqa: F401
            InteractionsResource,
        )

        return True
    except ImportError:
        return False


def _create_tool_call_and_steps_args() -> tuple[list[Any], list[Any]]:
    try:
        from google.genai._interactions.types import (
            AudioContent,
            DocumentContent,
            Function,
            FunctionResultStep,
            ImageContent,
            TextContent,
            UserInputStep,
            VideoContent,
        )
        from google.genai._interactions.types.tool import GoogleSearch

        null_result: Any = {"answer": None, "ok": True}
    except ImportError:
        from google.genai._gaos.types.interactions import (
            AudioContent,
            DocumentContent,
            Function,
            FunctionResultStep,
            FunctionResultStepResult,
            GoogleSearch,
            ImageContent,
            TextContent,
            UserInputStep,
            VideoContent,
        )

        null_result = FunctionResultStepResult(answer=None, ok=True)

    steps: list[Any] = [
        UserInputStep(
            type="user_input",
            content=[
                TextContent(type="text", text="What is the weather in Paris?"),
                DocumentContent(
                    type="document",
                    mime_type="application/pdf",
                    uri="https://example.com/doc.pdf",
                ),
                DocumentContent(
                    type="document",
                    mime_type="application/pdf",
                    data=_INLINE_DOCUMENT_B64,
                ),
                ImageContent(
                    type="image",
                    mime_type="image/png",
                    uri="https://example.com/paris.png",
                ),
                ImageContent(
                    type="image",
                    mime_type="image/png",
                    data=_INLINE_IMAGE_B64,
                ),
                AudioContent(
                    type="audio",
                    mime_type="audio/wav",
                    uri="https://example.com/paris.wav",
                ),
                AudioContent(
                    type="audio",
                    mime_type="audio/wav",
                    data=_INLINE_AUDIO_B64,
                ),
                VideoContent(
                    type="video",
                    mime_type="video/mp4",
                    uri="https://example.com/paris.mp4",
                ),
                VideoContent(
                    type="video",
                    mime_type="video/mp4",
                    data=_INLINE_VIDEO_B64,
                ),
            ],
        ),
        {
            "type": "user_input",
            "content": [
                {"type": "text", "text": "And in London?"},
                {
                    "type": "document",
                    "mime_type": "application/pdf",
                    "uri": "https://example.com/london.pdf",
                },
                {
                    "type": "document",
                    "mime_type": "application/pdf",
                    "data": _INLINE_DOCUMENT_B64,
                },
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "uri": "https://example.com/london.png",
                },
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": _INLINE_IMAGE_B64,
                },
                {
                    "type": "audio",
                    "mime_type": "audio/wav",
                    "uri": "https://example.com/london.wav",
                },
                {
                    "type": "audio",
                    "mime_type": "audio/wav",
                    "data": _INLINE_AUDIO_B64,
                },
                {
                    "type": "video",
                    "mime_type": "video/mp4",
                    "uri": "https://example.com/london.mp4",
                },
                {
                    "type": "video",
                    "mime_type": "video/mp4",
                    "data": _INLINE_VIDEO_B64,
                },
            ],
        },
        FunctionResultStep(
            type="function_result",
            call_id="call-123",
            name="get_weather",
            result=[TextContent(type="text", text="22C and Sunny")],
        ),
        FunctionResultStep(
            type="function_result",
            call_id="call-456",
            name="get_alert",
            result=null_result,
        ),
    ]
    tools: list[Any] = [
        Function(
            type="function",
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
        GoogleSearch(type="google_search"),
        {
            "type": "function",
            "name": "get_forecast",
            "description": "Get forecast.",
            "parameters": {
                "type": "object",
                "properties": {"days": {"type": "integer"}},
            },
        },
    ]
    return steps, tools


def _assert_create_tool_call_and_steps_span(
    otel_mocker: OTelMocker,
    response: Any,
    content_mode: str,
    *,
    is_stream: bool = False,
) -> None:
    assert response.status == "requires_action"
    span = otel_mocker.get_span_named("chat gemini-2.5-flash")
    assert span is not None
    if is_stream:
        assert span.attributes["gen_ai.request.stream"] is True
    else:
        assert "gen_ai.request.stream" not in span.attributes
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.model"] == "gemini-2.5-flash"
    assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_calls",)
    assert span.attributes["gen_ai.usage.input_tokens"] == 42
    assert span.attributes["gen_ai.usage.output_tokens"] == 15
    assert span.attributes["gen_ai.usage.cache_read.input_tokens"] == 5
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert "gen_ai.tool.definitions" not in span.attributes
        return

    assert get_content_attribute(
        span.attributes, "gen_ai.tool.definitions"
    ) == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {"type": "google_search", "name": "google_search"},
        {
            "type": "function",
            "name": "get_forecast",
            "description": "Get forecast.",
            "parameters": {
                "type": "object",
                "properties": {"days": {"type": "integer"}},
            },
        },
    ]
    expected_text_result: dict[str, Any] = {
        "type": "text",
        "text": "22C and Sunny",
    }
    if _uses_legacy_interactions_sdk():
        expected_text_result["annotations"] = None

    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ) == [
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "What is the weather in Paris?"},
                {
                    "type": "uri",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "uri": "https://example.com/doc.pdf",
                },
                {
                    "type": "blob",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "content": _INLINE_DOCUMENT_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "image",
                    "mime_type": "image/png",
                    "uri": "https://example.com/paris.png",
                },
                {
                    "type": "blob",
                    "modality": "image",
                    "mime_type": "image/png",
                    "content": _INLINE_IMAGE_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                    "uri": "https://example.com/paris.wav",
                },
                {
                    "type": "blob",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                    "content": _INLINE_AUDIO_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "video",
                    "mime_type": "video/mp4",
                    "uri": "https://example.com/paris.mp4",
                },
                {
                    "type": "blob",
                    "modality": "video",
                    "mime_type": "video/mp4",
                    "content": _INLINE_VIDEO_BYTES,
                },
                {"type": "text", "content": "And in London?"},
                {
                    "type": "uri",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "uri": "https://example.com/london.pdf",
                },
                {
                    "type": "blob",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "content": _INLINE_DOCUMENT_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "image",
                    "mime_type": "image/png",
                    "uri": "https://example.com/london.png",
                },
                {
                    "type": "blob",
                    "modality": "image",
                    "mime_type": "image/png",
                    "content": _INLINE_IMAGE_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                    "uri": "https://example.com/london.wav",
                },
                {
                    "type": "blob",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                    "content": _INLINE_AUDIO_BYTES,
                },
                {
                    "type": "uri",
                    "modality": "video",
                    "mime_type": "video/mp4",
                    "uri": "https://example.com/london.mp4",
                },
                {
                    "type": "blob",
                    "modality": "video",
                    "mime_type": "video/mp4",
                    "content": _INLINE_VIDEO_BYTES,
                },
                {
                    "type": "tool_call_response",
                    "id": "call-123",
                    "response": [expected_text_result],
                },
                {
                    "type": "tool_call_response",
                    "id": "call-456",
                    "response": {"answer": None, "ok": True},
                },
            ],
        }
    ]
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "tool_call",
                    "id": "call-2",
                    "name": "get_forecast",
                    "arguments": {
                        "location": {"city": "London"},
                        "days": 3,
                    },
                }
            ],
        }
    ]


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
    steps, tools = _create_tool_call_and_steps_args()
    response = client.interactions.create(
        model="gemini-2.5-flash",
        input=steps,
        tools=tools,
    )

    _assert_create_tool_call_and_steps_span(
        otel_mocker, response, content_mode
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
    steps, tools = _create_tool_call_and_steps_args()
    response = await client.aio.interactions.create(
        model="gemini-2.5-flash",
        input=steps,
        tools=tools,
    )

    _assert_create_tool_call_and_steps_span(
        otel_mocker, response, content_mode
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
    steps, tools = _create_tool_call_and_steps_args()
    stream = client.interactions.create(
        model="gemini-2.5-flash",
        input=steps,
        tools=tools,
        stream=True,
    )
    assert not get_current_span().get_span_context().is_valid
    assert otel_mocker.get_span_named("chat gemini-2.5-flash") is None

    events = list(stream)
    assert not get_current_span().get_span_context().is_valid
    [interaction] = [
        event.interaction
        for event in events
        if event.event_type == "interaction.completed"
    ]
    _assert_create_tool_call_and_steps_span(
        otel_mocker, interaction, content_mode, is_stream=True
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
    steps, tools = _create_tool_call_and_steps_args()
    stream = await client.aio.interactions.create(
        model="gemini-2.5-flash",
        input=steps,
        tools=tools,
        stream=True,
    )
    assert not get_current_span().get_span_context().is_valid
    assert otel_mocker.get_span_named("chat gemini-2.5-flash") is None

    events = [event async for event in stream]
    assert not get_current_span().get_span_context().is_valid
    [interaction] = [
        event.interaction
        for event in events
        if event.event_type == "interaction.completed"
    ]
    _assert_create_tool_call_and_steps_span(
        otel_mocker, interaction, content_mode, is_stream=True
    )


def _assert_fetched_tools_and_function_result_span(
    otel_mocker: OTelMocker, response: Any, content_mode: str
) -> None:
    assert response.id == _INTERACTION_ID
    assert response.status == "completed"
    span = _fetch_span(otel_mocker)
    assert span.attributes["gen_ai.response.id"] == response.id
    assert span.attributes["gen_ai.response.status"] == "completed"
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    if content_mode == "no_content_capture":
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert "gen_ai.tool.definitions" not in span.attributes
        return

    assert get_content_attribute(
        span.attributes, "gen_ai.tool.definitions"
    ) == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {"type": "google_search", "name": "google_search"},
    ]
    assert get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    ) == [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "tool_call",
                    "id": "call-1",
                    "name": "get_weather",
                    "arguments": {"location": {"city": "Paris"}},
                },
                {
                    "type": "text",
                    "content": "It is 22C and Sunny in Paris.",
                },
            ],
        }
    ]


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
    response = client.interactions.get(_INTERACTION_ID)

    _assert_fetched_tools_and_function_result_span(
        otel_mocker, response, content_mode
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
    response = await client.aio.interactions.get(id=_INTERACTION_ID)

    _assert_fetched_tools_and_function_result_span(
        otel_mocker, response, content_mode
    )
