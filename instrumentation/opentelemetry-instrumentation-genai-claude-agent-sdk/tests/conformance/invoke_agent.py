# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay an agent turn with client- and server-side tools."""

from __future__ import annotations

import anyio
import claude_agent_sdk
from claude_agent_sdk.types import ClaudeAgentOptions

from .._replay import (
    ReplayTransport,
    _message,
    assistant,
    result,
    tool_result,
    with_message_id,
)

STREAM = [
    _message(session_id="conformance", model="claude-sonnet-4-5"),
    assistant(
        [
            {
                "type": "thinking",
                "thinking": "I should read the file first.",
                "signature": "sig-1",
            },
            {"type": "text", "text": "Reading the file."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "Read",
                "input": {"file_path": "/tmp/a.txt"},
            },
        ],
        usage=(12, 30),
        session_id="conformance",
        stop_reason="tool_use",
    ),
    tool_result("toolu_1", session_id="conformance"),
    assistant(
        [
            {"type": "text", "text": "Checking that with the advisor."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "advisor",
                "input": {"question": "Is it worth summarising?"},
            },
        ],
        usage=(10, 12),
        session_id="conformance",
        stop_reason="tool_use",
    ),
    assistant(
        [
            {
                "type": "advisor_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": {
                    "type": "advisor_result",
                    "text": "Yes, summarise it.",
                },
            }
        ],
        usage=(6, 4),
        session_id="conformance",
        stop_reason="tool_use",
    ),
    assistant(
        [{"type": "text", "text": "Done: hello"}],
        usage=(8, 8),
        session_id="conformance",
        stop_reason="end_turn",
    ),
    result(
        usage=(20, 38),
        session_id="conformance",
        stop_reason="end_turn",
    ),
]


def _replay_stream() -> list[dict[str, object]]:
    ids = iter(("msg-1", "msg-2", "msg-3", "msg-4"))
    return [
        with_message_id(item, next(ids))
        if item.get("type") == "assistant"
        else item
        for item in STREAM
    ]


async def _run_turn() -> None:
    options = ClaudeAgentOptions(model="claude-sonnet-4-5")
    async for _ in claude_agent_sdk.query(
        prompt="Read /tmp/a.txt and summarise it",
        options=options,
        transport=ReplayTransport(_replay_stream()),
    ):
        pass


anyio.run(_run_turn)
