# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect

import anthropic
import pytest

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.test_util_genai.instrumentor import instrument

try:
    import httpx2 as httpx
except ImportError:
    import httpx

_ANSWER = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_KW = {
    "model": "claude-x",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}],
}


def _transport():
    return httpx.MockTransport(
        lambda request: httpx.Response(200, json=_ANSWER)
    )


def _messages(client, beta):
    return client.beta.messages if beta else client.messages


def _call(client, accessor, beta):
    messages = _messages(client, beta)
    if accessor == "with_raw_response":
        messages.with_raw_response.create(**_KW).parse()
    else:
        with messages.with_streaming_response.create(**_KW) as response:
            response.parse()


async def _async_call(client, accessor, beta):
    messages = _messages(client, beta)
    if accessor == "with_raw_response":
        raw = await messages.with_raw_response.create(**_KW)
        # parse() is synchronous in older SDKs and a coroutine in newer ones.
        parsed = raw.parse()
        if inspect.isawaitable(parsed):
            await parsed
    else:
        async with messages.with_streaming_response.create(**_KW) as response:
            await response.parse()


_CASES = [
    ("with_raw_response", False),
    ("with_streaming_response", False),
    ("with_raw_response", True),
]


@pytest.mark.parametrize("accessor, beta", _CASES)
def test_uninstrument_stops_tracing_cached_accessors(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    accessor,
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
        # The SDK caches the accessor, along with the wrapped create.
        _call(client, accessor, beta)
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    _call(client, accessor, beta)
    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.parametrize("accessor, beta", _CASES)
def test_uninstrument_stops_tracing_cached_async_accessors(
    span_exporter,
    tracer_provider,
    logger_provider,
    meter_provider,
    accessor,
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
        asyncio.run(_async_call(client, accessor, beta))
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    asyncio.run(_async_call(client, accessor, beta))
    assert len(span_exporter.get_finished_spans()) == 0
