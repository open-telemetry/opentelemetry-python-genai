# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Streaming-prompt tests: several turns inside one ``query()`` span.

With an ``AsyncIterable`` prompt the SDK runs one turn per prompt, so a single
invocation holds several user messages, several assistant messages and one
result per turn. ``usage`` on a result covers only that turn; ``modelUsage`` is
cumulative across the run, subagents included.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from typing import Any

import anyio
import pytest
from claude_agent_sdk import types as sdk_types
from claude_agent_sdk.types import ClaudeAgentOptions

from opentelemetry.test_util_genai.content import get_content_attribute

from ._replay import ReplayTransport, _message, assistant, result
from .test_stream_wrapper import _result_reports_stop_reason, agent_spans

AGENT_SPAN = "invoke_agent claude-agent-sdk"


def _reports_model_usage() -> bool:
    return (
        "model_usage" in inspect.signature(sdk_types.ResultMessage).parameters
    )


def _reports_conversation_reset() -> bool:
    return hasattr(sdk_types, "ConversationResetMessage")


def prompt(text: str) -> dict[str, Any]:
    return {"type": "user", "message": {"role": "user", "content": text}}


def model_usage(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "claude-sonnet-4-5": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "cacheReadInputTokens": 0,
            "cacheCreationInputTokens": 0,
            "webSearchRequests": 0,
            "costUSD": 0.0,
            "contextWindow": 200000,
            "maxOutputTokens": 8192,
        }
    }


def multi_model_usage() -> dict[str, Any]:
    """One run split across two models, both with cache counters."""
    return {
        "claude-sonnet-4-5": {
            "inputTokens": 200,
            "outputTokens": 40,
            "cacheReadInputTokens": 1000,
            "cacheCreationInputTokens": 300,
        },
        "claude-haiku-4-5": {
            "inputTokens": 50,
            "outputTokens": 10,
            "cacheReadInputTokens": 200,
            "cacheCreationInputTokens": 0,
        },
    }


def two_turns(*, with_model_usage: bool) -> list[dict[str, Any]]:
    first: dict[str, Any] = {}
    second: dict[str, Any] = {}
    if with_model_usage:
        first["model_usage"] = model_usage(120, 20)
        second["model_usage"] = model_usage(350, 62)
    return [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(usage=(20, 38), stop_reason="end_turn", **first),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(usage=(30, 52), stop_reason="max_tokens", **second),
    ]


def run_prompts(
    messages: list[dict[str, Any]],
    prompts: list[dict[str, Any]],
    *,
    options: ClaudeAgentOptions | None = None,
) -> None:
    async def _run() -> None:
        async def _prompts():
            for item in prompts:
                yield item

        async for _ in _query(messages, _prompts(), options):
            pass

    anyio.run(_run)


def _query(
    messages: list[dict[str, Any]],
    prompts: Any,
    options: ClaudeAgentOptions | None = None,
) -> Any:
    # Imported here so ``open_stream`` in the sibling module stays untouched.
    import claude_agent_sdk

    return claude_agent_sdk.query(
        prompt=prompts,
        options=options or ClaudeAgentOptions(),
        transport=ReplayTransport(messages),
    )


class _PromptStream:
    """Provides ``__aiter__`` only, the other shape ``query()`` accepts."""

    def __init__(self, prompts: list[dict[str, Any]]) -> None:
        self._prompts = prompts

    def __aiter__(self):
        async def gen():
            for item in self._prompts:
                yield item

        return gen()


def test_a_prompt_iterable_without_anext_is_recorded(
    span_exporter, capture
) -> None:
    two = [prompt("Read /tmp/a.txt"), prompt("Now summarize it")]
    stream = _PromptStream(two)
    assert not isinstance(stream, AsyncIterator)

    async def _run() -> None:
        async for _ in _query(two_turns(with_model_usage=False), stream):
            pass

    anyio.run(_run)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.input.messages" not in span.attributes
        return
    inputs = get_content_attribute(span.attributes, "gen_ai.input.messages")
    assert [
        part["content"] for message in inputs for part in message["parts"]
    ] == ["Read /tmp/a.txt", "Now summarize it"]


def test_every_streamed_prompt_is_an_input_message(
    span_exporter, capture
) -> None:
    two = [prompt("Read /tmp/a.txt"), prompt("Now summarize it")]
    run_prompts(two_turns(with_model_usage=False), two)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.input.messages" not in span.attributes
        return
    inputs = get_content_attribute(span.attributes, "gen_ai.input.messages")
    assert [
        part["content"] for message in inputs for part in message["parts"]
    ] == [
        "Read /tmp/a.txt",
        "Now summarize it",
    ]
    outputs = get_content_attribute(span.attributes, "gen_ai.output.messages")
    assert [message["parts"][0]["content"] for message in outputs] == [
        "First.",
        "Second.",
    ]


def block_prompt(*texts: str) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": text} for text in texts],
        },
    }


def test_a_prompt_with_text_blocks_is_recorded(span_exporter, capture) -> None:
    two = [block_prompt("Read /tmp/a.txt", "Then stop."), prompt("Now GO")]
    run_prompts(two_turns(with_model_usage=False), two)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.input.messages" not in span.attributes
        return
    inputs = get_content_attribute(span.attributes, "gen_ai.input.messages")
    assert [
        part["content"] for message in inputs for part in message["parts"]
    ] == [
        "Read /tmp/a.txt",
        "Then stop.",
        "Now GO",
    ]


def test_tokens_sum_turns_without_model_usage(span_exporter, capture) -> None:
    run_prompts(
        two_turns(with_model_usage=False),
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == 50
    assert span.attributes["gen_ai.usage.output_tokens"] == 90
    if _result_reports_stop_reason():
        # The run ends on the last turn's stop reason.
        assert span.attributes["gen_ai.response.finish_reasons"] == ("length",)


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
def test_model_usage_is_already_cumulative(span_exporter, capture) -> None:
    run_prompts(
        two_turns(with_model_usage=True),
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
    )

    span = agent_spans(span_exporter)[0]
    # modelUsage is a running total, so the last result holds the whole run.
    assert span.attributes["gen_ai.usage.input_tokens"] == 350
    assert span.attributes["gen_ai.usage.output_tokens"] == 62
    assert span.attributes["gen_ai.response.finish_reasons"] == ("length",)


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
def test_model_usage_aggregates_every_model_and_cache_counter(
    span_exporter, capture
) -> None:
    messages = [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(usage=(20, 38), stop_reason="end_turn"),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(
            usage=(30, 52),
            stop_reason="end_turn",
            model_usage=multi_model_usage(),
        ),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
    )

    span = agent_spans(span_exporter)[0]
    # Both models and both cache counters are part of the run's total.
    assert span.attributes["gen_ai.usage.input_tokens"] == 1750
    assert span.attributes["gen_ai.usage.output_tokens"] == 50


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
def test_result_without_model_usage_falls_back_to_turn_totals(
    span_exporter, capture
) -> None:
    """A later result that omits modelUsage must not leave a stale total."""
    messages = [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(
            usage=(20, 38),
            stop_reason="end_turn",
            model_usage=model_usage(2000, 300),
        ),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(usage=(30, 52), stop_reason="end_turn"),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
    )

    span = agent_spans(span_exporter)[0]
    # The cumulative series ended on the last result, so the per-turn sums win.
    assert span.attributes["gen_ai.usage.input_tokens"] == 50
    assert span.attributes["gen_ai.usage.output_tokens"] == 90


@pytest.mark.skipif(
    not _reports_conversation_reset(),
    reason="this claude-agent-sdk release does not report conversation resets",
)
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param(None, (850, 122), id="new-session"),
        pytest.param(
            ClaudeAgentOptions(resume="session-1"),
            (470, 82),
            id="resumed-session",
        ),
    ],
)
def test_a_conversation_reset_keeps_earlier_usage(
    span_exporter, capture, options, expected
) -> None:
    """A reset zeroes modelUsage; the closed and current totals add up."""
    messages = [
        _message(),
        result(usage=(120, 20), model_usage=model_usage(500, 60)),
        {
            "type": "conversation_reset",
            "new_conversation_id": "conversation-2",
            "uuid": "reset-1",
            "session_id": "session-1",
        },
        result(usage=(100, 12), model_usage=model_usage(150, 22)),
        result(usage=(130, 30), model_usage=model_usage(350, 62)),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
        options=options,
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == expected[0]
    assert span.attributes["gen_ai.usage.output_tokens"] == expected[1]


def test_inputs_are_recorded_as_prompts_are_consumed(span_exporter, capture):
    """A prompt stream that breaks halfway keeps the prompts already sent."""

    async def _run() -> None:
        async def _prompts():
            yield prompt("Read /tmp/a.txt")
            raise RuntimeError("prompt stream broke")

        async for _ in _query(two_turns(with_model_usage=False), _prompts()):
            pass

    anyio.run(_run)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.input.messages" not in span.attributes
        return
    inputs = get_content_attribute(span.attributes, "gen_ai.input.messages")
    assert [
        part["content"] for message in inputs for part in message["parts"]
    ] == [
        "Read /tmp/a.txt",
    ]


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
def test_resumed_run_does_not_inherit_earlier_totals(
    span_exporter, capture
) -> None:
    """A resumed session's modelUsage carries the earlier runs' totals."""
    messages = [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(
            usage=(20, 38),
            stop_reason="end_turn",
            model_usage=model_usage(10000, 800),
        ),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(
            usage=(30, 52),
            stop_reason="end_turn",
            model_usage=model_usage(10300, 890),
        ),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
        options=ClaudeAgentOptions(resume="session-1"),
    )

    span = agent_spans(span_exporter)[0]
    # The earlier runs' totals must not leak into this span.
    assert span.attributes["gen_ai.usage.input_tokens"] == 50
    assert span.attributes["gen_ai.usage.output_tokens"] == 90


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
def test_continued_run_does_not_inherit_earlier_totals(
    span_exporter, capture
) -> None:
    """``continue_conversation`` picks up the previous session's totals too."""
    messages = [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(
            usage=(20, 38),
            stop_reason="end_turn",
            model_usage=model_usage(10000, 800),
        ),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(
            usage=(30, 52),
            stop_reason="end_turn",
            model_usage=model_usage(10300, 890),
        ),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
        options=ClaudeAgentOptions(continue_conversation=True),
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == 50
    assert span.attributes["gen_ai.usage.output_tokens"] == 90


def image_block(
    data: str = "iVBORw0KGgo=", media_type: str = "image/png"
) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def image_prompt(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {"role": "user", "content": list(blocks)},
    }


def test_image_only_prompt(span_exporter, capture) -> None:
    """A prompt without text blocks still records its inline image."""
    run_prompts([_message(), result()], [image_prompt(image_block())])

    attributes = agent_spans(span_exporter)[0].attributes
    if not capture:
        assert "gen_ai.input.messages" not in attributes
        return
    inputs = get_content_attribute(attributes, "gen_ai.input.messages")
    assert inputs[0]["parts"] == [
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": b"\x89PNG\r\n\x1a\n",
        }
    ]


def test_prompt_image_blocks_keep_their_order(span_exporter, capture) -> None:
    """Text, image, bad image, text: order is kept, the bad image is skipped."""
    blocks = [
        {"type": "text", "text": "Before."},
        image_block(),
        image_block(data="not base64!"),
        {"type": "text", "text": "After."},
    ]
    run_prompts([_message(), result()], [image_prompt(*blocks)])

    attributes = agent_spans(span_exporter)[0].attributes
    if not capture:
        assert "gen_ai.input.messages" not in attributes
        return
    inputs = get_content_attribute(attributes, "gen_ai.input.messages")
    assert inputs[0]["parts"] == [
        {"type": "text", "content": "Before."},
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": b"\x89PNG\r\n\x1a\n",
        },
        {"type": "text", "content": "After."},
    ]


@pytest.mark.skipif(
    not _reports_model_usage(),
    reason="this claude-agent-sdk release does not report modelUsage",
)
@pytest.mark.parametrize(
    "extra_args",
    [
        {"resume": "session-1"},
        {"resume": None},
        {"continue": None},
        {"resume=session-1": None},
        {"from-pr": "1"},
    ],
)
def test_resume_flags_in_extra_args_do_not_inherit_totals(
    span_exporter, capture, extra_args
) -> None:
    """A session resumed through extra_args continues earlier totals too."""
    messages = [
        _message(),
        assistant(
            [{"type": "text", "text": "First."}], stop_reason="end_turn"
        ),
        result(
            usage=(20, 38),
            stop_reason="end_turn",
            model_usage=model_usage(10000, 800),
        ),
        assistant(
            [{"type": "text", "text": "Second."}], stop_reason="end_turn"
        ),
        result(
            usage=(30, 52),
            stop_reason="end_turn",
            model_usage=model_usage(10300, 890),
        ),
    ]
    run_prompts(
        messages,
        [prompt("Read /tmp/a.txt"), prompt("Now summarize it")],
        options=ClaudeAgentOptions(extra_args=extra_args),
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == 50
    assert span.attributes["gen_ai.usage.output_tokens"] == 90


def test_second_turn_failure_keeps_first_turn(span_exporter, capture) -> None:
    """A transport error in turn two still reports what turn one produced."""
    import claude_agent_sdk

    async def prompts():
        yield prompt("Read /tmp/a.txt")
        yield prompt("Now summarize it")

    async def run() -> None:
        transport = ReplayTransport(
            two_turns(with_model_usage=False), fail_after=3
        )
        with pytest.raises(Exception, match="transport broke"):
            async for _ in claude_agent_sdk.query(
                prompt=prompts(),
                options=ClaudeAgentOptions(),
                transport=transport,
            ):
                pass

    anyio.run(run)

    span = agent_spans(span_exporter)[0]
    assert span.status.status_code.name == "ERROR"
    assert span.attributes["gen_ai.usage.input_tokens"] == 20
    assert span.attributes["gen_ai.usage.output_tokens"] == 38
    if capture:
        outputs = get_content_attribute(
            span.attributes, "gen_ai.output.messages"
        )
        assert [message["parts"][0]["content"] for message in outputs] == [
            "First."
        ]
    else:
        assert "gen_ai.output.messages" not in span.attributes
