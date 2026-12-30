# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Streams with invalid JSON as tool input, and the assertions on their spans."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from anthropic import Anthropic, AsyncAnthropic
from anthropic.types import beta as beta_types

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.content import get_content_attribute

from ._sse_transport import (
    MESSAGE_ID,
    MESSAGE_START,
    MODEL,
    AsyncObservedSSE,
    ObservedSSE,
    async_observed_client,
    observed_client,
    sse,
)

MALFORMED_TOOL_INPUT_REQUEST: dict[str, Any] = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Save a note"}],
    "stream": True,
}


def _tool_use(
    index: int, name: str, *partial_json: str, **fields: str
) -> list[bytes]:
    return [
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": f"toolu_{name}",
                    "name": name,
                    "input": {},
                    **fields,
                },
            },
        ),
        *(
            sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": part,
                    },
                },
            )
            for part in partial_json
        ),
        sse(
            "content_block_stop",
            {"type": "content_block_stop", "index": index},
        ),
    ]


def _response(output_tokens: int, *blocks: list[bytes]) -> list[bytes]:
    return [
        MESSAGE_START,
        *(event for block in blocks for event in block),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]


# The last part would complete valid JSON if the invalid one were dropped.
MALFORMED_RESPONSE = _response(
    7,
    _tool_use(0, "malformed", '{"note": "a"', ",}", ', "extra": 1}'),
    _tool_use(1, "sibling", '{"note": ', '"b"}'),
)
MALFORMED_THEN_MCP_RESPONSE = _response(
    7,
    _tool_use(0, "malformed", '{"note": "a"', ",}"),
    _tool_use(
        1,
        "mcp",
        '{"note": ',
        '"b"}',
        type="mcp_tool_use",
        server_name="notes",
    ),
)
MALFORMED_SERVER_TOOLS_RESPONSE = _response(
    7,
    _tool_use(
        0,
        "mcp",
        '{"note": "a"',
        ",}",
        type="mcp_tool_use",
        server_name="notes",
    ),
    _tool_use(1, "web_search", '{"query": "a"', ",}", type="server_tool_use"),
)
# Ends inside the second block, before the message has a stop reason.
MALFORMED_THEN_CUT_RESPONSE = [
    MESSAGE_START,
    *_tool_use(0, "malformed", '{"note": "a"', ",}"),
    *_tool_use(1, "cut", '{"note": ')[:-1],
]
NULL_DELTA_RESPONSE = _response(
    7,
    [
        *_tool_use(0, "kept", '{"note": "a"}')[:-1],
        sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": None},
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ],
)
NEXT_RESPONSE = _response(5, _tool_use(0, "next", '{"note": ', '"c"}'))


requires_mcp_blocks = pytest.mark.skipif(
    not hasattr(beta_types, "BetaMCPToolUseBlock"),
    reason="anthropic SDK does not support mcp_tool_use blocks",
)


class _ServedSSE(ObservedSSE):
    def __init__(self, chunks: list[bytes]) -> None:
        super().__init__([])
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks


class _AsyncServedSSE(AsyncObservedSSE):
    def __init__(self, chunks: list[bytes]) -> None:
        super().__init__([])
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def client_serving(*responses: list[bytes]) -> Anthropic:
    """Return a client that gets one of ``responses`` per request, in order."""
    remaining = iter(responses)
    return observed_client([], body=lambda *_: _ServedSSE(next(remaining)))


def async_client_serving(*responses: list[bytes]) -> AsyncAnthropic:
    remaining = iter(responses)
    return async_observed_client(
        [], body=lambda *_: _AsyncServedSSE(next(remaining))
    )


def _assert_recorded(
    span: ReadableSpan,
    with_content: bool,
    output_tokens: int,
    arguments: dict[str, dict[str, str] | str],
) -> None:
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == MESSAGE_ID
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == MODEL
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 1
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == output_tokens
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    if not with_content:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        return
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    assert {
        part["name"]: part["arguments"] for part in message["parts"]
    } == arguments


def assert_malformed_and_next_recorded(
    span_exporter: InMemorySpanExporter, with_content: bool
) -> None:
    malformed, following = span_exporter.get_finished_spans()
    _assert_recorded(
        malformed,
        with_content,
        7,
        {
            "malformed": '{"note": "a",}, "extra": 1}',
            "sibling": {"note": "b"},
        },
    )
    _assert_recorded(following, with_content, 5, {"next": {"note": "c"}})


def assert_mcp_block_recorded(span_exporter: InMemorySpanExporter) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    malformed, mcp = message["parts"]
    assert malformed["arguments"] == '{"note": "a",}'
    assert mcp["name"] == "mcp"
    assert mcp["server_tool_call"] == {
        "type": "mcp_tool_use",
        "server_name": "notes",
        "arguments": {"note": "b"},
    }


def assert_malformed_server_tools_recorded(
    span_exporter: InMemorySpanExporter,
) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    mcp, web_search = message["parts"]
    assert mcp["server_tool_call"] == {
        "type": "mcp_tool_use",
        "server_name": "notes",
        "arguments": '{"note": "a",}',
    }
    assert web_search["server_tool_call"] == {
        "type": "web_search",
        "input": '{"query": "a",}',
    }


def assert_arguments_recorded(
    span_exporter: InMemorySpanExporter,
    arguments: dict[str, dict[str, str] | str],
) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    assert {
        part["name"]: part["arguments"] for part in message["parts"]
    } == arguments
