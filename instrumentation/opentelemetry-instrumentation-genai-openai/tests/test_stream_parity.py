# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Instrumented OpenAI streams behave like uninstrumented ones."""

import asyncio
import json

import openai
import openai._base_client as base_client
import pytest

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.test_util_genai.stream_parity import (
    assert_same_stream_behavior,
    record_async_stream_behavior,
    record_stream_behavior,
)

try:
    from openai.resources.responses.responses import Responses
except ImportError:
    Responses = None

# Newer openai releases vendor httpx as httpx2.
httpx = getattr(base_client, "httpx2", None) or base_client.httpx


def _chat_chunk(delta, finish_reason=None):
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }


def _completion_chunk(text, finish_reason=None):
    return {
        "id": "c",
        "object": "text_completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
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
                {"type": "output_text", "text": "hi", "annotations": []}
            ],
        }
    ],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}

_CHAT = [
    _chat_chunk({"role": "assistant", "content": "Hello"}),
    _chat_chunk({"content": " world"}, "stop"),
]
_STREAM_ERROR = {"error": {"message": "overloaded", "type": "server_error"}}
_EVENTS = {
    "chat": _CHAT,
    "chat-error": [_CHAT[0], _STREAM_ERROR],
    "completions": [
        _completion_chunk("Hello"),
        _completion_chunk(" world", "stop"),
    ],
    "responses": [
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
    ],
}

_CASES = [
    pytest.param("chat", id="chat"),
    pytest.param("chat-error", id="chat-stream-error"),
    pytest.param("completions", id="completions"),
    pytest.param(
        "responses",
        id="responses",
        marks=pytest.mark.skipif(
            Responses is None, reason="openai SDK has no Responses API"
        ),
    ),
]


class _Body(httpx.SyncByteStream, httpx.AsyncByteStream):
    """SSE body sent one event per chunk that stops once closed.

    A body passed as ``content=`` is read up front and keeps serving events
    after the response is closed, which would hide a missing close.
    """

    def __init__(self, events):
        self._chunks = [
            f"data: {json.dumps(event)}\n\n".encode() for event in events
        ] + [b"data: [DONE]\n\n"]
        self.closed = False

    def __iter__(self):
        for chunk in self._chunks:
            if self.closed:
                return
            yield chunk

    async def __aiter__(self):
        for chunk in self._chunks:
            if self.closed:
                return
            yield chunk

    def close(self):
        self.closed = True

    async def aclose(self):
        self.closed = True


def _transport(case, bodies):
    def respond(_request):
        bodies.append(_Body(_EVENTS[case]))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=bodies[-1],
        )

    return httpx.MockTransport(respond)


def _open_stream(client, case):
    if case.startswith("chat"):
        return lambda: client.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    if case == "completions":
        return lambda: client.completions.create(
            model="m", prompt="hi", stream=True
        )
    return lambda: client.responses.create(model="m", input="hi", stream=True)


@pytest.mark.parametrize("case", _CASES)
def test_stream_behaves_like_uninstrumented(
    case, span_exporter, tracer_provider, logger_provider, meter_provider
):
    bodies = []
    client = openai.OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.Client(transport=_transport(case, bodies)),
    )
    open_stream = _open_stream(client, case)

    def closed():
        return bodies[-1].closed

    raw = record_stream_behavior(open_stream, closed=closed)
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        instrumented = record_stream_behavior(open_stream, closed=closed)

    assert span_exporter.get_finished_spans()
    assert_same_stream_behavior(raw, instrumented)


@pytest.mark.parametrize("case", _CASES)
def test_async_stream_behaves_like_uninstrumented(
    case, span_exporter, tracer_provider, logger_provider, meter_provider
):
    bodies = []
    client = openai.AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_transport(case, bodies)),
    )
    open_stream = _open_stream(client, case)

    def closed():
        return bodies[-1].closed

    raw = asyncio.run(record_async_stream_behavior(open_stream, closed=closed))
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        instrumented = asyncio.run(
            record_async_stream_behavior(open_stream, closed=closed)
        )

    assert span_exporter.get_finished_spans()
    assert_same_stream_behavior(raw, instrumented)
