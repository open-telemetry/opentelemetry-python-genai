# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for gen_ai.output.type extraction from output_config / output_format."""

import inspect
import json
import logging
import typing
from typing import NewType

import anthropic
import pytest
from anthropic import NOT_GIVEN, Anthropic, AsyncAnthropic
from anthropic.resources.beta.messages import Messages as BetaMessages
from anthropic.resources.messages import AsyncMessages, Messages
from pydantic import BaseModel

try:
    _TypeAliasType = typing.TypeAliasType
except AttributeError:
    from typing_extensions import TypeAliasType as _TypeAliasType

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from ._sse_transport import MESSAGE_START, _http_lib, sse, sse_response
from .conftest import UNSET_SENTINELS

MODEL = "claude-sonnet-5-5"
MESSAGES = [{"role": "user", "content": "Say hello in one word."}]
JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"greeting": {"type": "string"}},
        "required": ["greeting"],
        "additionalProperties": False,
    },
}
JSON_OUTPUT_CONFIG = {"format": JSON_SCHEMA_FORMAT}

_HAS_OUTPUT_CONFIG = (
    "output_config" in inspect.signature(Messages.create).parameters
)
_HAS_BETA_OUTPUT_CONFIG = (
    "output_config" in inspect.signature(BetaMessages.create).parameters
)
_HAS_STREAM_OUTPUT_CONFIG = (
    "output_config" in inspect.signature(Messages.stream).parameters
)
_HAS_STREAM_OUTPUT_FORMAT = (
    "output_format" in inspect.signature(Messages.stream).parameters
)
_HAS_PARSE = hasattr(Messages, "parse") and hasattr(AsyncMessages, "parse")


class Greeting(BaseModel):
    greeting: str


GreetingNewType = NewType("GreetingNewType", Greeting)
GreetingTypeAlias = _TypeAliasType("GreetingTypeAlias", Greeting)

OUTPUT_CONFIG_CLEAR_OVERRIDES = [
    pytest.param({"output_config": {"effort": "low"}}, id="effort_only"),
    pytest.param({"output_config": {"format": None}}, id="format_none"),
    pytest.param({"output_config": None}, id="config_none"),
    pytest.param(
        {"output_config": getattr(anthropic, "omit", None)},
        id="config_omit",
        marks=pytest.mark.skipif(
            not hasattr(anthropic, "omit"),
            reason="installed anthropic has no `omit`",
        ),
    ),
]


def _json_message_response(payload: str):
    return _http_lib.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": payload}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 5},
        },
    )


def _json_sse_chunks(payload: str) -> list[bytes]:
    return [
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
                "delta": {
                    "type": "text_delta",
                    "text": payload,
                },
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]


class _SyncJsonStream(_http_lib.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self):
        yield from self._chunks


class _AsyncJsonStream(_http_lib.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _mock_sync_client(handler) -> Anthropic:
    return Anthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.Client(
            transport=_http_lib.MockTransport(handler)
        ),
    )


def _mock_async_client(handler) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test_anthropic_api_key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=_http_lib.AsyncClient(
            transport=_http_lib.MockTransport(handler)
        ),
    )


def _assert_wire_has_no_output_config_format(body: dict) -> None:
    output_config = body.get("output_config")
    assert not (
        isinstance(output_config, dict)
        and isinstance(output_config.get("format"), dict)
    )


@pytest.mark.skipif(
    not _HAS_OUTPUT_CONFIG,
    reason="installed anthropic does not accept output_config",
)
def test_sync_messages_create_records_output_type_from_output_config(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config=JSON_OUTPUT_CONFIG,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_OUTPUT_CONFIG,
    reason="installed anthropic does not accept output_config",
)
@pytest.mark.asyncio
async def test_async_messages_create_records_output_type_from_output_config(
    span_exporter, async_anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        await async_anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config=JSON_OUTPUT_CONFIG,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_BETA_OUTPUT_CONFIG,
    reason="installed anthropic does not accept beta output_config",
)
def test_sync_beta_messages_create_records_output_type_from_output_config(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_beta_conformance.yaml"):
        anthropic_client.beta.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config=JSON_OUTPUT_CONFIG,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_OUTPUT_CONFIG,
    reason="installed anthropic does not accept output_config",
)
def test_output_config_without_format_omits_output_type(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config={"effort": "low"},
        )

    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


@pytest.mark.skipif(
    not _HAS_OUTPUT_CONFIG,
    reason="installed anthropic does not accept output_config",
)
@pytest.mark.parametrize("unset", UNSET_SENTINELS)
def test_unset_output_config_omits_output_type(
    unset, span_exporter, anthropic_client, instrument_no_content, vcr, caplog
):
    with caplog.at_level(logging.WARNING):
        with vcr.use_cassette("inference_conformance.yaml"):
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=100,
                messages=MESSAGES,
                output_config=unset,
            )

    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes
    assert not [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and "Invalid type" in record.getMessage()
    ]


@pytest.mark.parametrize(
    "extra_body",
    [
        pytest.param(
            {"output_config": JSON_OUTPUT_CONFIG}, id="output_config"
        ),
        pytest.param(
            {"output_format": JSON_SCHEMA_FORMAT}, id="output_format"
        ),
    ],
)
def test_sync_messages_create_records_output_type_from_extra_body(
    extra_body, span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            extra_body=extra_body,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.parametrize(
    "extra_body",
    [
        pytest.param(
            {"output_config": JSON_OUTPUT_CONFIG}, id="output_config"
        ),
        pytest.param(
            {"output_format": JSON_SCHEMA_FORMAT}, id="output_format"
        ),
    ],
)
def test_sync_beta_messages_create_records_output_type_from_extra_body(
    extra_body, span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_beta_conformance.yaml"):
        anthropic_client.beta.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            extra_body=extra_body,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_OUTPUT_CONFIG,
    reason="installed anthropic does not accept output_config",
)
@pytest.mark.parametrize("extra_body", OUTPUT_CONFIG_CLEAR_OVERRIDES)
def test_extra_body_output_config_override_clears_output_type(
    extra_body, span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config=JSON_OUTPUT_CONFIG,
            extra_body=extra_body,
        )

    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


@pytest.mark.asyncio
async def test_async_messages_create_records_output_type_from_extra_body(
    span_exporter, async_anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("inference_conformance.yaml"):
        await async_anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            extra_body={"output_config": JSON_OUTPUT_CONFIG},
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_STREAM_OUTPUT_CONFIG,
    reason="installed anthropic does not accept stream output_config",
)
def test_sync_messages_stream_records_output_type(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_messages_stream.yaml"):
        with anthropic_client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_config=JSON_OUTPUT_CONFIG,
        ) as stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_PARSE,
    reason="installed anthropic does not support messages.parse",
)
@pytest.mark.parametrize(
    ("output_format", "payload", "expected"),
    [
        pytest.param(
            GreetingNewType,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="new_type",
        ),
        pytest.param(
            GreetingTypeAlias,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="type_alias",
        ),
    ],
)
def test_sync_messages_parse_records_output_type_from_aliases(
    output_format, payload, expected, span_exporter, instrument_no_content
):
    client = _mock_sync_client(lambda _req: _json_message_response(payload))
    try:
        response = client.messages.parse(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=output_format,
        )
    finally:
        client.close()

    assert response.parsed_output == expected
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_PARSE,
    reason="installed anthropic does not support messages.parse",
)
@pytest.mark.parametrize(
    ("output_format", "payload", "expected"),
    [
        pytest.param(
            GreetingNewType,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="new_type",
        ),
        pytest.param(
            GreetingTypeAlias,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="type_alias",
        ),
    ],
)
@pytest.mark.asyncio
async def test_async_messages_parse_records_output_type_from_aliases(
    output_format, payload, expected, span_exporter, instrument_no_content
):
    client = _mock_async_client(lambda _req: _json_message_response(payload))
    try:
        response = await client.messages.parse(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=output_format,
        )
    finally:
        await client.close()

    assert response.parsed_output == expected
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_PARSE,
    reason="installed anthropic does not support messages.parse",
)
@pytest.mark.parametrize("extra_body", OUTPUT_CONFIG_CLEAR_OVERRIDES)
def test_sync_messages_parse_extra_body_override_clears_output_type(
    extra_body, span_exporter, instrument_no_content
):
    sent_bodies: list[dict] = []

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return _json_message_response('{"greeting": "hello"}')

    client = _mock_sync_client(handler)
    try:
        client.messages.parse(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=Greeting,
            extra_body=extra_body,
        )
    finally:
        client.close()

    _assert_wire_has_no_output_config_format(sent_bodies[0])
    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


@pytest.mark.skipif(
    not _HAS_PARSE,
    reason="installed anthropic does not support messages.parse",
)
@pytest.mark.parametrize("extra_body", OUTPUT_CONFIG_CLEAR_OVERRIDES)
@pytest.mark.asyncio
async def test_async_messages_parse_extra_body_override_clears_output_type(
    extra_body, span_exporter, instrument_no_content
):
    sent_bodies: list[dict] = []

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return _json_message_response('{"greeting": "hello"}')

    client = _mock_async_client(handler)
    try:
        await client.messages.parse(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=Greeting,
            extra_body=extra_body,
        )
    finally:
        await client.close()

    _assert_wire_has_no_output_config_format(sent_bodies[0])
    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


@pytest.mark.skipif(
    not _HAS_PARSE,
    reason="installed anthropic does not support messages.parse",
)
@pytest.mark.parametrize(
    "extra_body",
    [
        pytest.param({"output_format": None}, id="unused_output_format_none"),
        pytest.param(
            {"output_config": NOT_GIVEN}, id="output_config_not_given"
        ),
    ],
)
def test_sync_messages_parse_preserves_output_type_for_non_overriding_extra_body(
    extra_body, span_exporter, instrument_no_content
):
    sent_bodies: list[dict] = []

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return _json_message_response('{"greeting": "hello"}')

    client = _mock_sync_client(handler)
    try:
        response = client.messages.parse(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=Greeting,
            extra_body=extra_body,
        )
    finally:
        client.close()

    assert response.parsed_output == Greeting(greeting="hello")
    assert sent_bodies[0]["output_config"]["format"]["type"] == "json_schema"
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_STREAM_OUTPUT_FORMAT,
    reason="installed anthropic does not accept stream output_format",
)
@pytest.mark.parametrize(
    ("output_format", "payload", "expected"),
    [
        pytest.param(
            Greeting,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="model_class",
        ),
        pytest.param(
            list[Greeting],
            '[{"greeting": "hello"}]',
            [Greeting(greeting="hello")],
            id="generic_type",
        ),
        pytest.param(
            GreetingNewType,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="new_type",
        ),
        pytest.param(
            GreetingTypeAlias,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="type_alias",
        ),
    ],
)
def test_sync_messages_stream_records_output_type_from_output_format(
    output_format, payload, expected, span_exporter, instrument_no_content
):
    chunks = _json_sse_chunks(payload)
    client = _mock_sync_client(
        lambda _request: sse_response(_SyncJsonStream(chunks))
    )
    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=output_format,
        ) as stream:
            final_message = stream.get_final_message()
    finally:
        client.close()

    assert final_message.parsed_output == expected
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_STREAM_OUTPUT_FORMAT,
    reason="installed anthropic does not accept stream output_format",
)
@pytest.mark.parametrize(
    ("output_format", "payload", "expected"),
    [
        pytest.param(
            Greeting,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="model_class",
        ),
        pytest.param(
            list[Greeting],
            '[{"greeting": "hello"}]',
            [Greeting(greeting="hello")],
            id="generic_type",
        ),
        pytest.param(
            GreetingNewType,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="new_type",
        ),
        pytest.param(
            GreetingTypeAlias,
            '{"greeting": "hello"}',
            Greeting(greeting="hello"),
            id="type_alias",
        ),
    ],
)
@pytest.mark.asyncio
async def test_async_messages_stream_records_output_type_from_output_format(
    output_format, payload, expected, span_exporter, instrument_no_content
):
    chunks = _json_sse_chunks(payload)
    client = _mock_async_client(
        lambda _request: sse_response(_AsyncJsonStream(chunks))
    )
    try:
        async with client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=output_format,
        ) as stream:
            final_message = await stream.get_final_message()
    finally:
        await client.close()

    assert final_message.parsed_output == expected
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE]
        == GenAIAttributes.GenAiOutputTypeValues.JSON.value
    )


@pytest.mark.skipif(
    not _HAS_STREAM_OUTPUT_FORMAT,
    reason="installed anthropic does not accept stream output_format",
)
@pytest.mark.parametrize("extra_body", OUTPUT_CONFIG_CLEAR_OVERRIDES)
def test_sync_messages_stream_extra_body_override_clears_output_type(
    extra_body, span_exporter, instrument_no_content
):
    sent_bodies: list[dict] = []
    chunks = _json_sse_chunks('{"greeting": "hello"}')

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return sse_response(_SyncJsonStream(chunks))

    client = _mock_sync_client(handler)
    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=Greeting,
            extra_body=extra_body,
        ) as stream:
            stream.get_final_message()
    finally:
        client.close()

    _assert_wire_has_no_output_config_format(sent_bodies[0])
    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


@pytest.mark.skipif(
    not _HAS_STREAM_OUTPUT_FORMAT,
    reason="installed anthropic does not accept stream output_format",
)
@pytest.mark.parametrize("extra_body", OUTPUT_CONFIG_CLEAR_OVERRIDES)
@pytest.mark.asyncio
async def test_async_messages_stream_extra_body_override_clears_output_type(
    extra_body, span_exporter, instrument_no_content
):
    sent_bodies: list[dict] = []
    chunks = _json_sse_chunks('{"greeting": "hello"}')

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return sse_response(_AsyncJsonStream(chunks))

    client = _mock_async_client(handler)
    try:
        async with client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            output_format=Greeting,
            extra_body=extra_body,
        ) as stream:
            await stream.get_final_message()
    finally:
        await client.close()

    _assert_wire_has_no_output_config_format(sent_bodies[0])
    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes
