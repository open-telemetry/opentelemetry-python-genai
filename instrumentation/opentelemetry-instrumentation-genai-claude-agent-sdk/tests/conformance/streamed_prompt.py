# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: two prompts, one with images, streamed into one run.

An ``AsyncIterable`` prompt makes the SDK run one turn per prompt inside a
single invocation, so one agent span carries two user messages, two assistant
messages and two results. ``modelUsage`` on a result is a running total for the
whole run, so the last result holds the run's usage rather than that turn's.
"""

from __future__ import annotations

from typing import Any

import anyio
import claude_agent_sdk
from claude_agent_sdk.types import ClaudeAgentOptions

from .._replay import ReplayTransport, _message, assistant, result

PROMPTS: list[str | list[dict[str, Any]]] = [
    "Read /tmp/a.txt",
    [
        {"type": "text", "text": "Now compare it with these images"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "iVBORw0KGgo=",
            },
        },
        {
            "type": "image",
            "source": {"type": "url", "url": "https://example.com/cat.png"},
        },
    ],
]
USAGE = (350, 62)


def _model_usage(input_tokens: int, output_tokens: int) -> dict[str, Any]:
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


STREAM = [
    _message(session_id="conformance", model="claude-sonnet-4-5"),
    assistant(
        [{"type": "text", "text": "First."}],
        usage=(12, 20),
        session_id="conformance",
        stop_reason="end_turn",
    ),
    result(
        usage=(20, 38),
        session_id="conformance",
        stop_reason="end_turn",
        model_usage=_model_usage(120, 20),
    ),
    assistant(
        [{"type": "text", "text": "Second."}],
        usage=(30, 52),
        session_id="conformance",
        stop_reason="max_tokens",
    ),
    result(
        usage=(30, 52),
        session_id="conformance",
        stop_reason="max_tokens",
        model_usage=_model_usage(*USAGE),
    ),
]


async def _run_turn() -> None:
    async def _prompts():
        for content in PROMPTS:
            yield {
                "type": "user",
                "message": {"role": "user", "content": content},
            }

    options = ClaudeAgentOptions(model="claude-sonnet-4-5")
    async for _ in claude_agent_sdk.query(
        prompt=_prompts(),
        options=options,
        transport=ReplayTransport(STREAM),
    ):
        pass


anyio.run(_run_turn)
