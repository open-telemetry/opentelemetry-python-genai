# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""What happens when the caller stops reading before the run is over.

The SDK pulls prompts from an ``AsyncIterable`` in its own task, and that task
outlives the caller: it is only cancelled when the stream is closed or the
event loop shuts down. These tests pin down the two contracts a caller can
choose between -- dropping the stream, and closing it -- with a producer that
is still waiting for its second prompt when the caller walks away.
"""

from __future__ import annotations

import gc
from typing import Any

import anyio
import anyio.lowlevel
import pytest

from opentelemetry.test_util_genai.content import get_content_attribute

from ._replay import ReplayTransport, _message, assistant, result
from .test_stream_wrapper import agent_spans

EVENT = "abandoned stream"


def _messages() -> list[dict[str, Any]]:
    return [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(usage=(20, 38), stop_reason="end_turn"),
    ]


def _user_prompt(text: str) -> dict[str, Any]:
    return {"type": "user", "message": {"role": "user", "content": text}}


class _CountingTransport(ReplayTransport):
    """Records how many user messages the SDK actually sent."""

    def __init__(self, messages: list[dict[str, Any]]) -> None:
        super().__init__(messages)
        self.user_messages = 0

    async def write(self, data: str) -> None:
        import json

        if json.loads(data).get("type") == "user":
            self.user_messages += 1
        await super().write(data)


class _BlockingProducer:
    """Yields one prompt, then waits until it is released or cancelled."""

    def __init__(self) -> None:
        self.pulled = 0
        self.gate = anyio.Event()
        self.cancelled = False

    def __aiter__(self) -> _BlockingProducer:
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self.pulled:
            try:
                await self.gate.wait()
            except anyio.get_cancelled_exc_class():
                self.cancelled = True
                raise
        self.pulled += 1
        return _user_prompt(f"prompt {self.pulled}")


def _run(*, close: bool) -> tuple[_BlockingProducer, _CountingTransport]:
    import claude_agent_sdk

    producer = _BlockingProducer()
    transport = _CountingTransport(_messages())

    async def _consume() -> None:
        stream = claude_agent_sdk.query(prompt=producer, transport=transport)
        async for _ in stream:
            break
        if close:
            await stream.aclose()
        gc.collect()
        await anyio.lowlevel.checkpoint()

    anyio.run(_consume)
    return producer, transport


def test_a_stream_left_open_is_reported_as_abandoned(span_exporter, capture):
    producer, transport = _run(close=False)

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    # Dropping the stream is not a successful run: the wrapper sees the
    # stream abandoned and finalizes the span as a failure.
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == EVENT
    assert producer.pulled == 1
    assert transport.user_messages == 1
    if capture:
        inputs = get_content_attribute(
            span.attributes, "gen_ai.input.messages"
        )
        assert [
            part["content"] for message in inputs for part in message["parts"]
        ] == ["prompt 1"]
    else:
        assert "gen_ai.input.messages" not in span.attributes


def test_a_closed_stream_ends_the_run_normally(span_exporter, capture):
    producer, transport = _run(close=True)

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code.name != "ERROR"
    assert producer.pulled == 1
    assert transport.user_messages == 1
    if capture:
        inputs = get_content_attribute(
            span.attributes, "gen_ai.input.messages"
        )
        assert [
            part["content"] for message in inputs for part in message["parts"]
        ] == ["prompt 1"]
    else:
        assert "gen_ai.input.messages" not in span.attributes


@pytest.mark.parametrize("close", [False, True])
def test_the_producer_is_stopped_at_the_prompt_the_sdk_used(
    close, span_exporter
):
    """Neither path pulls a prompt the SDK never sent."""
    producer, transport = _run(close=close)

    assert producer.pulled == transport.user_messages == 1
