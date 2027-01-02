# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""The request for streams with invalid JSON as tool input, and the assertions
on their spans."""

from __future__ import annotations

from typing import Any

import pytest
from anthropic.types import beta as beta_types

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.content import get_content_attribute

MODEL = "claude-sonnet-5-5"
MALFORMED_TOOL_INPUT_REQUEST: dict[str, Any] = {
    "model": MODEL,
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Save a note"}],
    "stream": True,
}


requires_mcp_blocks = pytest.mark.skipif(
    not hasattr(beta_types, "BetaMCPToolUseBlock"),
    reason="anthropic SDK does not support mcp_tool_use blocks",
)


def _assert_recorded(
    span: ReadableSpan,
    with_content: bool,
    response_id: str,
    output_tokens: int,
    arguments: dict[str, dict[str, str] | str],
) -> None:
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == response_id
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == MODEL
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 16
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
        "msg_malformed",
        7,
        {
            # The last part would complete valid JSON if the invalid one were
            # dropped.
            "save_note": '{"note": "a",}, "extra": 1}',
            "add_tag": {"tag": "b"},
        },
    )
    _assert_recorded(
        following, with_content, "msg_next", 5, {"save_note": {"note": "c"}}
    )


def assert_mcp_block_recorded(span_exporter: InMemorySpanExporter) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    malformed, mcp = message["parts"]
    assert malformed["arguments"] == '{"note": "a",}'
    assert mcp["name"] == "add_tag"
    assert mcp["server_tool_call"] == {
        "type": "mcp_tool_use",
        "server_name": "notes",
        "arguments": {"tag": "b"},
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
