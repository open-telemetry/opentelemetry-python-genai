# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
import json

import openai
import openai._base_client as base_client
import pytest
from openai.resources.chat.completions import Completions
from pydantic import BaseModel

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument

try:
    from openai.resources.responses.responses import Responses
except ImportError:
    Responses = None

# Newer openai releases vendor httpx as httpx2.
httpx = getattr(base_client, "httpx2", None) or base_client.httpx

_TEXT = '{"greeting": "hi"}'
_ANSWER = {
    "id": "c",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": _TEXT},
        }
    ],
}
_MESSAGES = [{"role": "user", "content": "hi"}]
_CHUNK = {
    "id": "c",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "delta": {"role": "assistant", "content": _TEXT},
        }
    ],
}
_COMPLETION = {
    "id": "c",
    "object": "text_completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "text": "hi", "logprobs": None}
    ],
}
_EMBEDDINGS = {
    "object": "list",
    "model": "m",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}
_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "m",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": _TEXT, "annotations": []}
            ],
        }
    ],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}
_RESPONSE_EVENTS = [
    {
        "type": "response.created",
        "sequence_number": 0,
        "response": {**_RESPONSE, "status": "in_progress", "output": []},
    },
    {
        "type": "response.completed",
        "sequence_number": 1,
        "response": _RESPONSE,
    },
]


def _sse(events):
    body = b"".join(
        f"data: {json.dumps(event)}\n\n".encode() for event in events
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body + b"data: [DONE]\n\n",
    )


def _respond(request):
    path = request.url.path
    stream = bool(request.content) and json.loads(request.content).get(
        "stream"
    )
    if path.endswith("/chat/completions"):
        return _sse([_CHUNK]) if stream else httpx.Response(200, json=_ANSWER)
    if path.endswith("/completions"):
        if stream:
            return _sse([_COMPLETION])
        return httpx.Response(200, json=_COMPLETION)
    if path.endswith("/embeddings"):
        return httpx.Response(200, json=_EMBEDDINGS)
    if stream:
        return _sse(_RESPONSE_EVENTS)
    return httpx.Response(200, json=_RESPONSE)


def _transport():
    return httpx.MockTransport(_respond)


def _client():
    return openai.OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.Client(transport=_transport()),
    )


def _async_client():
    return openai.AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_transport()),
    )


def test_uninstrument_stops_tracing_cached_with_raw_response(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    client = _client()
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        # The SDK caches with_raw_response, along with the wrapped create.
        client.chat.completions.with_raw_response.create(
            model="m", messages=_MESSAGES
        ).parse()
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    client.chat.completions.with_raw_response.create(
        model="m", messages=_MESSAGES
    ).parse()
    assert len(span_exporter.get_finished_spans()) == 0


def test_uninstrument_stops_tracing_cached_async_with_raw_response(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    async def create(client):
        raw = await client.chat.completions.with_raw_response.create(
            model="m", messages=_MESSAGES
        )
        # LegacyAPIResponse.parse() is synchronous even for the async client.
        parsed = raw.parse()
        return await parsed if inspect.isawaitable(parsed) else parsed

    client = _async_client()
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        asyncio.run(create(client))
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    asyncio.run(create(client))
    assert len(span_exporter.get_finished_spans()) == 0


class Greeting(BaseModel):
    greeting: str


_CHAT = {"model": "m", "messages": _MESSAGES}
_RESPONSES = {"model": "m", "input": "hi"}
_HAS_RESPONSES = Responses is not None


def _case(name, supported=True):
    return pytest.param(
        name,
        id=name,
        marks=pytest.mark.skipif(
            not supported, reason="openai SDK has no such method"
        ),
    )


_CASES = [
    _case("chat"),
    _case("chat-stream"),
    _case("chat-streaming-response"),
    _case("chat-streaming-response-stream"),
    _case("chat-parse", hasattr(Completions, "parse")),
    _case("completions"),
    _case("completions-stream"),
    _case("embeddings"),
    _case("responses", _HAS_RESPONSES),
    _case("responses-stream", _HAS_RESPONSES),
    _case("responses-streaming-response", _HAS_RESPONSES),
    _case("responses-streaming-response-stream", _HAS_RESPONSES),
    _case("responses-stream-helper", _HAS_RESPONSES),
    _case("responses-retrieve", _HAS_RESPONSES),
    _case("responses-streaming-response-retrieve", _HAS_RESPONSES),
    _case("responses-parse", _HAS_RESPONSES and hasattr(Responses, "parse")),
]


def _raw(method, **kwargs):
    parsed = method(**kwargs).parse()
    if kwargs.get("stream"):
        list(parsed)


def _streaming(method, **kwargs):
    with method(**kwargs) as response:
        parsed = response.parse()
        if kwargs.get("stream"):
            list(parsed)


def _sync_calls(client):
    """Calls through accessors the SDK caches, and a held stream() method."""
    chat = client.chat.completions

    responses_stream = client.responses.stream if _HAS_RESPONSES else None

    def responses_stream_helper():
        with responses_stream(**_RESPONSES) as stream:
            stream.get_final_response()

    return {
        "chat": lambda: _raw(chat.with_raw_response.create, **_CHAT),
        "chat-stream": lambda: _raw(
            chat.with_raw_response.create, **_CHAT, stream=True
        ),
        "chat-streaming-response": lambda: _streaming(
            chat.with_streaming_response.create, **_CHAT
        ),
        "chat-streaming-response-stream": lambda: _streaming(
            chat.with_streaming_response.create, **_CHAT, stream=True
        ),
        "chat-parse": lambda: _raw(
            chat.with_raw_response.parse, **_CHAT, response_format=Greeting
        ),
        "completions": lambda: _raw(
            client.completions.with_raw_response.create, model="m", prompt="hi"
        ),
        "completions-stream": lambda: _raw(
            client.completions.with_raw_response.create,
            model="m",
            prompt="hi",
            stream=True,
        ),
        "embeddings": lambda: _raw(
            client.embeddings.with_raw_response.create, model="m", input="hi"
        ),
        "responses": lambda: _raw(
            client.responses.with_raw_response.create, **_RESPONSES
        ),
        "responses-stream": lambda: _raw(
            client.responses.with_raw_response.create,
            **_RESPONSES,
            stream=True,
        ),
        "responses-streaming-response": lambda: _streaming(
            client.responses.with_streaming_response.create, **_RESPONSES
        ),
        "responses-streaming-response-stream": lambda: _streaming(
            client.responses.with_streaming_response.create,
            **_RESPONSES,
            stream=True,
        ),
        "responses-stream-helper": responses_stream_helper,
        "responses-retrieve": lambda: _raw(
            client.responses.with_raw_response.retrieve, response_id="resp_1"
        ),
        "responses-streaming-response-retrieve": lambda: _streaming(
            client.responses.with_streaming_response.retrieve,
            response_id="resp_1",
        ),
        "responses-parse": lambda: _raw(
            client.responses.with_raw_response.parse,
            **_RESPONSES,
            text_format=Greeting,
        ),
    }


async def _async_raw(method, **kwargs):
    raw = await method(**kwargs)
    # LegacyAPIResponse.parse() is synchronous even for the async client.
    parsed = raw.parse()
    if inspect.isawaitable(parsed):
        parsed = await parsed
    if kwargs.get("stream"):
        async for _ in parsed:
            pass


async def _async_streaming(method, **kwargs):
    async with method(**kwargs) as response:
        parsed = await response.parse()
        if kwargs.get("stream"):
            async for _ in parsed:
                pass


def _async_calls(client):
    """Async counterparts of ``_sync_calls``."""
    chat = client.chat.completions

    responses_stream = client.responses.stream if _HAS_RESPONSES else None

    async def responses_stream_helper():
        async with responses_stream(**_RESPONSES) as stream:
            await stream.get_final_response()

    return {
        "chat": lambda: _async_raw(chat.with_raw_response.create, **_CHAT),
        "chat-stream": lambda: _async_raw(
            chat.with_raw_response.create, **_CHAT, stream=True
        ),
        "chat-streaming-response": lambda: _async_streaming(
            chat.with_streaming_response.create, **_CHAT
        ),
        "chat-streaming-response-stream": lambda: _async_streaming(
            chat.with_streaming_response.create, **_CHAT, stream=True
        ),
        "chat-parse": lambda: _async_raw(
            chat.with_raw_response.parse, **_CHAT, response_format=Greeting
        ),
        "completions": lambda: _async_raw(
            client.completions.with_raw_response.create, model="m", prompt="hi"
        ),
        "completions-stream": lambda: _async_raw(
            client.completions.with_raw_response.create,
            model="m",
            prompt="hi",
            stream=True,
        ),
        "embeddings": lambda: _async_raw(
            client.embeddings.with_raw_response.create, model="m", input="hi"
        ),
        "responses": lambda: _async_raw(
            client.responses.with_raw_response.create, **_RESPONSES
        ),
        "responses-stream": lambda: _async_raw(
            client.responses.with_raw_response.create,
            **_RESPONSES,
            stream=True,
        ),
        "responses-streaming-response": lambda: _async_streaming(
            client.responses.with_streaming_response.create, **_RESPONSES
        ),
        "responses-streaming-response-stream": lambda: _async_streaming(
            client.responses.with_streaming_response.create,
            **_RESPONSES,
            stream=True,
        ),
        "responses-stream-helper": responses_stream_helper,
        "responses-retrieve": lambda: _async_raw(
            client.responses.with_raw_response.retrieve, response_id="resp_1"
        ),
        "responses-streaming-response-retrieve": lambda: _async_streaming(
            client.responses.with_streaming_response.retrieve,
            response_id="resp_1",
        ),
        "responses-parse": lambda: _async_raw(
            client.responses.with_raw_response.parse,
            **_RESPONSES,
            text_format=Greeting,
        ),
    }


@pytest.fixture
def new_tracing():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider, exporter
    provider.shutdown()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("case", _CASES)
def test_reinstrument_routes_cached_calls_to_new_provider(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    new_tracing,
    case,
    asynchronous,
):
    new_provider, new_exporter = new_tracing
    providers = {
        "logger_provider": logger_provider,
        "meter_provider": meter_provider,
    }
    client = _async_client() if asynchronous else _client()

    with instrument(
        OpenAIInstrumentor(), tracer_provider=tracer_provider, **providers
    ):
        calls = _async_calls(client) if asynchronous else _sync_calls(client)

        def call():
            if asynchronous:
                asyncio.run(calls[case]())
            else:
                calls[case]()

        call()
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    call()
    assert len(span_exporter.get_finished_spans()) == 0

    with instrument(
        OpenAIInstrumentor(), tracer_provider=new_provider, **providers
    ):
        call()

    assert len(span_exporter.get_finished_spans()) == 0
    assert len(new_exporter.get_finished_spans()) == 1
