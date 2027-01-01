# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared finish reason cases and assertions."""

from __future__ import annotations

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

FINISH_REASONS = [
    ("tool_calls", "tool_call"),
    ("TOOL_CALLS", "tool_call"),
    ("function_call", "tool_call"),
    ("STOP", "stop"),
    ("tool_use", "tool_call"),
    ("end_turn", "stop"),
    ("stop_sequence", "stop"),
    ("max_tokens", "length"),
    ("MAX_TOKENS", "length"),
    ("SAFETY", "SAFETY"),
]


def assert_finish_reason(
    span: ReadableSpan, expected: str, content_capture: str | None
) -> None:
    assert span.attributes is not None
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        expected,
    )
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    if content_capture is None:
        assert output_messages is None
    else:
        # Deprecated on output messages; only the span attribute reports it.
        assert output_messages[0].get("finish_reason") is None
