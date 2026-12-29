# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
import json

import anthropic
import pytest
from anthropic.resources.beta.messages import Messages as BetaMessages
from anthropic.resources.messages import Messages
from pydantic import BaseModel

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument

from ._sse_transport import CHUNKS

try:
    import httpx2 as httpx
except ImportError:
    import httpx

_ANSWER = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": '{"greeting": "hi"}'}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_KW = {
    "model": "claude-x",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}],
}


def _respond(request):
    if json.loads(request.content).get("stream"):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(CHUNKS),
        )
    return httpx.Response(200, json=_ANSWER)


def _transport():
    return httpx.MockTransport(_respond)


def _messages(client, beta):
    return client.beta.messages if beta else client.messages


def _call(client, accessor, beta, stream):
    messages = _messages(client, beta)
    kwargs = {**_KW, "stream": True} if stream else _KW
    if accessor == "with_raw_response":
        parsed = messages.with_raw_response.create(**kwargs).parse()
        if stream:
            list(parsed)
    else:
        with messages.with_streaming_response.create(**kwargs) as response:
            parsed = response.parse()
            if stream:
                list(parsed)


async def _async_call(client, accessor, beta, stream):
    messages = _messages(client, beta)
    kwargs = {**_KW, "stream": True} if stream else _KW
    if accessor == "with_raw_response":
        raw = await messages.with_raw_response.create(**kwargs)
        # parse() is synchronous in older SDKs and a coroutine in newer ones.
        parsed = raw.parse()
        if inspect.isawaitable(parsed):
            parsed = await parsed
        if stream:
            async for _ in parsed:
                pass
    else:
        async with messages.with_streaming_response.create(
            **kwargs
        ) as response:
            parsed = await response.parse()
            if stream:
                async for _ in parsed:
                    pass


_CASES = [
    (accessor, beta, stream)
    for accessor in ("with_raw_response", "with_streaming_response")
    for beta in (False, True)
    for stream in (False, True)
]


@pytest.mark.parametrize("accessor, beta, stream", _CASES)
def test_uninstrument_stops_tracing_cached_accessors(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    accessor,
    beta,
    stream,
):
    client = anthropic.Anthropic(
        api_key="x",
        max_retries=0,
        http_client=httpx.Client(transport=_transport()),
    )
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        # The SDK caches the accessor, along with the wrapped create.
        _call(client, accessor, beta, stream)
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    _call(client, accessor, beta, stream)
    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.parametrize("accessor, beta, stream", _CASES)
def test_uninstrument_stops_tracing_cached_async_accessors(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    accessor,
    beta,
    stream,
):
    client = anthropic.AsyncAnthropic(
        api_key="x",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_transport()),
    )
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        asyncio.run(_async_call(client, accessor, beta, stream))
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    asyncio.run(_async_call(client, accessor, beta, stream))
    assert len(span_exporter.get_finished_spans()) == 0


def _client(asynchronous):
    if asynchronous:
        return anthropic.AsyncAnthropic(
            api_key="x",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=_transport()),
        )
    return anthropic.Anthropic(
        api_key="x",
        max_retries=0,
        http_client=httpx.Client(transport=_transport()),
    )


def _assert_reinstrument_uses_new_provider(
    first_call, call, span_exporter, tracer_provider, **providers
):
    with instrument(
        AnthropicInstrumentor(), tracer_provider=tracer_provider, **providers
    ):
        first_call()
    span_exporter.clear()

    new_exporter = InMemorySpanExporter()
    new_provider = TracerProvider()
    new_provider.add_span_processor(SimpleSpanProcessor(new_exporter))
    with instrument(
        AnthropicInstrumentor(), tracer_provider=new_provider, **providers
    ):
        call()

    assert len(span_exporter.get_finished_spans()) == 0
    assert len(new_exporter.get_finished_spans()) == 1
    new_provider.shutdown()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("accessor, beta, stream", _CASES)
def test_reinstrument_routes_cached_accessors_to_new_provider(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    accessor,
    beta,
    stream,
    asynchronous,
):
    client = _client(asynchronous)

    def call():
        if asynchronous:
            asyncio.run(_async_call(client, accessor, beta, stream))
        else:
            _call(client, accessor, beta, stream)

    _assert_reinstrument_uses_new_provider(
        call,
        call,
        span_exporter,
        tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )


class Greeting(BaseModel):
    greeting: str


def _parse(beta, supported):
    return pytest.param(
        "parse",
        beta,
        marks=pytest.mark.skipif(
            not supported, reason="anthropic SDK has no parse()"
        ),
    )


_METHODS = [
    ("stream", False),
    ("stream", True),
    _parse(False, hasattr(Messages, "parse")),
    _parse(True, hasattr(BetaMessages, "parse")),
]


def _call_retained(method, name):
    if name == "parse":
        method(**_KW, output_format=Greeting)
    else:
        with method(**_KW) as stream:
            stream.get_final_message()


async def _async_call_retained(method, name):
    if name == "parse":
        await method(**_KW, output_format=Greeting)
    else:
        async with method(**_KW) as stream:
            await stream.get_final_message()


@pytest.mark.parametrize("name, beta", _METHODS)
def test_uninstrument_stops_tracing_retained_methods(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    name,
    beta,
):
    client = anthropic.Anthropic(
        api_key="x",
        max_retries=0,
        http_client=httpx.Client(transport=_transport()),
    )
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        method = getattr(_messages(client, beta), name)
        _call_retained(method, name)
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    _call_retained(method, name)
    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.parametrize("name, beta", _METHODS)
def test_uninstrument_stops_tracing_retained_async_methods(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    name,
    beta,
):
    client = anthropic.AsyncAnthropic(
        api_key="x",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_transport()),
    )
    with instrument(
        AnthropicInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        method = getattr(_messages(client, beta), name)
        asyncio.run(_async_call_retained(method, name))
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    asyncio.run(_async_call_retained(method, name))
    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("name, beta", _METHODS)
def test_reinstrument_routes_retained_methods_to_new_provider(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    name,
    beta,
    asynchronous,
):
    client = _client(asynchronous)
    retained = {}

    def call():
        if asynchronous:
            asyncio.run(_async_call_retained(retained["method"], name))
        else:
            _call_retained(retained["method"], name)

    def first_call():
        retained["method"] = getattr(_messages(client, beta), name)
        call()

    _assert_reinstrument_uses_new_provider(
        first_call,
        call,
        span_exporter,
        tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
