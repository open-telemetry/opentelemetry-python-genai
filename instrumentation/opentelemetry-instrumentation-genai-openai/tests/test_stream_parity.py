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


def _transport(case):
    body = b"".join(
        f"data: {json.dumps(event)}\n\n".encode() for event in _EVENTS[case]
    )

    def respond(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body + b"data: [DONE]\n\n",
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
    client = openai.OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.Client(transport=_transport(case)),
    )
    open_stream = _open_stream(client, case)

    raw = record_stream_behavior(open_stream)
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        instrumented = record_stream_behavior(open_stream)

    assert span_exporter.get_finished_spans()
    assert_same_stream_behavior(raw, instrumented)


@pytest.mark.parametrize("case", _CASES)
def test_async_stream_behaves_like_uninstrumented(
    case, span_exporter, tracer_provider, logger_provider, meter_provider
):
    client = openai.AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_transport(case)),
    )
    open_stream = _open_stream(client, case)

    raw = asyncio.run(record_async_stream_behavior(open_stream))
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        instrumented = asyncio.run(record_async_stream_behavior(open_stream))

    assert span_exporter.get_finished_spans()
    assert_same_stream_behavior(raw, instrumented)
