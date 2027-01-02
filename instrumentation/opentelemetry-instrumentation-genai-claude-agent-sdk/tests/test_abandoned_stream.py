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
_GATE_CHECKPOINTS = 10_000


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


class _GatedTransport(ReplayTransport):
    """Answers only once the SDK has sent its first prompt.

    The SDK pulls prompts from its own task, so a transport that replies as
    soon as it is read leaves the order of writes and responses to the
    scheduler. The gate pins it: nothing is answered before prompt 1 exists.
    """

    def __init__(
        self, messages: list[dict[str, Any]], *, fail: bool = False
    ) -> None:
        super().__init__(messages)
        self.user_messages = 0
        self.first_prompt_sent = anyio.Event()
        self.fail = fail

    async def write(self, data: str) -> None:
        import json

        if json.loads(data).get("type") == "user":
            self.user_messages += 1
            self.first_prompt_sent.set()
        await super().write(data)

    def read_messages(self):
        async def gen():
            for index, message in enumerate(self.messages):
                if index == 0:
                    # The SDK initializes the session before writing a prompt,
                    # and that handshake needs control responses from this very
                    # stream, so the wait keeps servicing them instead of
                    # blocking. Each checkpoint lets the input task run.
                    for _ in range(_GATE_CHECKPOINTS):
                        while self.pending:
                            yield self.pending.popleft()
                        if self.first_prompt_sent.is_set():
                            break
                        await anyio.lowlevel.checkpoint()
                    else:
                        raise AssertionError("the SDK never wrote a prompt")
                    if self.fail:
                        raise RuntimeError("transport broke")
                while self.pending:
                    yield self.pending.popleft()
                yield message
            while self.pending:
                yield self.pending.popleft()

        return gen()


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


def _run(
    *, close: bool, fail: bool = False
) -> tuple[_BlockingProducer, _GatedTransport, list[BaseException]]:
    import claude_agent_sdk

    producer = _BlockingProducer()
    transport = _GatedTransport(_messages(), fail=fail)
    errors: list[BaseException] = []

    async def _consume() -> None:
        stream = claude_agent_sdk.query(prompt=producer, transport=transport)
        try:
            async for _ in stream:
                break
        except BaseException as error:
            # The transport failure surfaces where the caller reads the run.
            errors.append(error)
        if close:
            await stream.aclose()
        gc.collect()
        await anyio.lowlevel.checkpoint()

    anyio.run(_consume)
    return producer, transport, errors


def test_a_stream_left_open_is_reported_as_abandoned(span_exporter, capture):
    producer, transport, _ = _run(close=False)

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    # Dropping the stream is not a successful run: the wrapper sees the
    # stream abandoned and finalizes the span as a failure.
    assert span.status.status_code.name == "ERROR"
    assert span.status.description == EVENT
    assert span.attributes["error.type"] == "_OTHER"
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
    producer, transport, _ = _run(close=True)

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
    close, span_exporter, capture
):
    """Neither path pulls a prompt the SDK never sent."""
    producer, transport, _ = _run(close=close)

    assert producer.pulled == transport.user_messages == 1


def test_a_response_failure_keeps_the_prompts_the_sdk_sent(
    span_exporter, capture
):
    """The transport dies after prompt 1 while the producer still waits."""
    producer, transport, errors = _run(close=False, fail=True)

    assert len(errors) == 1
    # Older SDK versions wrap reader errors, so match on the message instead
    # of the class; the span reports whichever type reached the caller.
    assert str(errors[0]) == "transport broke"

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code.name == "ERROR"
    assert span.attributes["error.type"] == type(errors[0]).__name__
    assert producer.pulled == transport.user_messages == 1
    if capture:
        inputs = get_content_attribute(
            span.attributes, "gen_ai.input.messages"
        )
        assert [
            part["content"] for message in inputs for part in message["parts"]
        ] == ["prompt 1"]
    else:
        assert "gen_ai.input.messages" not in span.attributes
