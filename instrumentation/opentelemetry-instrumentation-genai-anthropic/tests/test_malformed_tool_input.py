# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""A model can stream invalid JSON as tool input; only that input is lost."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from tests._sse_transport import (
    CHUNKS,
    MESSAGE_START,
    TEXT,
    AsyncObservedSSE,
    ObservedSSE,
    async_observed_client,
    observed_client,
    sse,
)

from opentelemetry.instrumentation.genai.anthropic import wrappers
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)

REQUEST: dict[str, Any] = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Save a note"}],
    "stream": True,
}


def _tool_input(partial_json: str) -> bytes:
    return sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": partial_json,
            },
        },
    )


MALFORMED_CHUNKS = [
    MESSAGE_START,
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "save_note",
                "input": {},
            },
        },
    ),
    _tool_input('{"note": '),
    _tool_input("oops"),
    _tool_input('"hello"}'),
    sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 7},
        },
    ),
    sse("message_stop", {"type": "message_stop"}),
]


@pytest.fixture(name="bodies", autouse=True)
def fixture_bodies(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Serve a malformed tool input first, then a normal response."""
    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    bodies = [MALFORMED_CHUNKS, CHUNKS]

    def read(self: Any) -> Iterator[bytes]:
        yield from bodies.pop(0)

    async def aread(self: Any) -> Any:
        for chunk in bodies.pop(0):
            yield chunk

    monkeypatch.setattr(ObservedSSE, "__iter__", read)
    monkeypatch.setattr(AsyncObservedSSE, "__aiter__", aread)
    yield bodies


@pytest.fixture(name="with_content", params=[False, True])
def fixture_with_content(request: pytest.FixtureRequest) -> bool:
    request.getfixturevalue(
        "instrument_with_content" if request.param else "instrument_no_content"
    )
    return request.param


def _assert_both_recorded(span_exporter: Any, with_content: bool) -> None:
    malformed, normal = span_exporter.get_finished_spans()
    assert malformed.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
    assert malformed.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert normal.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 1
    assert normal.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 1
    assert normal.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    for span, name_or_text in ((malformed, "save_note"), (normal, TEXT)):
        if with_content:
            messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
            assert name_or_text in str(messages)
        else:
            assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_malformed_tool_input_keeps_recording(
    span_exporter: Any, with_content: bool
) -> None:
    client = observed_client([])
    for expected in (len(MALFORMED_CHUNKS), len(CHUNKS)):
        assert len(list(client.messages.create(**REQUEST))) == expected
    _assert_both_recorded(span_exporter, with_content)


@pytest.mark.asyncio
async def test_async_malformed_tool_input_keeps_recording(
    span_exporter: Any, with_content: bool
) -> None:
    client = async_observed_client([])
    for expected in (len(MALFORMED_CHUNKS), len(CHUNKS)):
        stream = await client.messages.create(**REQUEST)
        assert len([event async for event in stream]) == expected
    _assert_both_recorded(span_exporter, with_content)
