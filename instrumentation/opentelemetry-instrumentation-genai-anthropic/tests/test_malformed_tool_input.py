# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""A model can stream invalid JSON as tool input; only that input is lost."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from anthropic.types import beta as beta_types
from tests._sse_transport import (
    MESSAGE_ID,
    MESSAGE_START,
    MODEL,
    AsyncObservedSSE,
    ObservedSSE,
    async_observed_client,
    observed_client,
    sse,
)

from opentelemetry.instrumentation.genai.anthropic import wrappers
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.content import get_content_attribute

REQUEST: dict[str, Any] = {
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
    _tool_use(0, "malformed", '{"note": "a"', "oops", ', "extra": 1}'),
    _tool_use(1, "sibling", '{"note": ', '"b"}'),
)
MALFORMED_THEN_MCP_RESPONSE = _response(
    7,
    _tool_use(0, "malformed", '{"note": "a"', "oops"),
    _tool_use(
        1,
        "mcp",
        '{"note": ',
        '"b"}',
        type="mcp_tool_use",
        server_name="notes",
    ),
)
NEXT_RESPONSE = _response(5, _tool_use(0, "next", '{"note": ', '"c"}'))


requires_mcp_blocks = pytest.mark.skipif(
    not hasattr(beta_types, "BetaMCPToolUseBlock"),
    reason="anthropic SDK does not support mcp_tool_use blocks",
)


@pytest.fixture(name="bodies", autouse=True)
def fixture_bodies(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Serve a malformed tool input first, then a valid one."""
    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    bodies = [MALFORMED_RESPONSE, NEXT_RESPONSE]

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


def _assert_recorded(
    span: ReadableSpan,
    with_content: bool,
    output_tokens: int,
    arguments: dict[str, dict[str, str]],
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


def _assert_both_recorded(
    span_exporter: InMemorySpanExporter, with_content: bool
) -> None:
    malformed, following = span_exporter.get_finished_spans()
    _assert_recorded(
        malformed,
        with_content,
        7,
        {"malformed": {"note": "a"}, "sibling": {"note": "b"}},
    )
    _assert_recorded(following, with_content, 5, {"next": {"note": "c"}})


@pytest.mark.parametrize("beta", [False, True], ids=["standard", "beta"])
def test_malformed_tool_input_keeps_recording(
    span_exporter: InMemorySpanExporter, with_content: bool, beta: bool
) -> None:
    client = observed_client([])
    malformed_api = client.beta.messages if beta else client.messages
    for api, response in (
        (malformed_api, MALFORMED_RESPONSE),
        (client.messages, NEXT_RESPONSE),
    ):
        assert len(list(api.create(**REQUEST))) == len(response)
    _assert_both_recorded(span_exporter, with_content)


@pytest.mark.asyncio
@pytest.mark.parametrize("beta", [False, True], ids=["standard", "beta"])
async def test_async_malformed_tool_input_keeps_recording(
    span_exporter: InMemorySpanExporter, with_content: bool, beta: bool
) -> None:
    client = async_observed_client([])
    malformed_api = client.beta.messages if beta else client.messages
    for api, response in (
        (malformed_api, MALFORMED_RESPONSE),
        (client.messages, NEXT_RESPONSE),
    ):
        stream = await api.create(**REQUEST)
        assert len([event async for event in stream]) == len(response)
    _assert_both_recorded(span_exporter, with_content)


def _assert_mcp_block_recorded(span_exporter: InMemorySpanExporter) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    (message,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_OUTPUT_MESSAGES
    )
    malformed, mcp = message["parts"]
    assert malformed["arguments"] == {"note": "a"}
    assert mcp["name"] == "mcp"
    assert mcp["server_tool_call"] == {
        "type": "mcp_tool_use",
        "server_name": "notes",
        "arguments": {"note": "b"},
    }


@requires_mcp_blocks
def test_malformed_tool_input_keeps_beta_only_blocks(
    span_exporter: InMemorySpanExporter,
    instrument_with_content: Any,
    bodies: list[Any],
) -> None:
    bodies[:] = [MALFORMED_THEN_MCP_RESPONSE]
    list(observed_client([]).beta.messages.create(**REQUEST))
    _assert_mcp_block_recorded(span_exporter)


@requires_mcp_blocks
@pytest.mark.asyncio
async def test_async_malformed_tool_input_keeps_beta_only_blocks(
    span_exporter: InMemorySpanExporter,
    instrument_with_content: Any,
    bodies: list[Any],
) -> None:
    bodies[:] = [MALFORMED_THEN_MCP_RESPONSE]
    async for _ in await async_observed_client([]).beta.messages.create(
        **REQUEST
    ):
        pass
    _assert_mcp_block_recorded(span_exporter)
