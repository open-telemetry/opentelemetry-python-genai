# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Metric-recording tests for the Anthropic instrumentation."""

import pytest

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import Anthropic, AsyncAnthropic
from anthropic.types.beta import BetaUsage

from opentelemetry.instrumentation.genai.anthropic import AnthropicInstrumentor
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from ._sse_transport import CHUNKS, sse

MODEL = "claude-sonnet-5-5"
MESSAGES = [{"role": "user", "content": "Say hello in one word."}]


def _metrics_by_name(metric_reader):
    by_name = {}
    for rm in metric_reader.get_metrics_data().resource_metrics:
        for scope in rm.scope_metrics:
            for metric in scope.metrics:
                by_name[metric.name] = metric
    return by_name


def _assert_streaming_timing_metrics(metric_reader):
    """Assert the streaming timing metrics are emitted through the real
    Anthropic stream wrapper path.

    Regression coverage for the ``invocation=invocation`` wiring in
    ``wrappers.py``: dropping it would keep every span/attribute test green but
    silently stop emitting TTFC and per-output-chunk metrics for Anthropic
    streaming.
    """
    metrics = _metrics_by_name(metric_reader)

    ttfc = metrics.get("gen_ai.client.inference.time_to_first_chunk")
    assert ttfc is not None
    ttfc_point = ttfc.data.data_points[0]
    assert ttfc_point.count == 1
    assert ttfc_point.sum >= 0
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert ttfc_point.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL

    per_chunk = metrics.get("gen_ai.client.inference.time_per_output_chunk")
    assert per_chunk is not None
    per_chunk_point = per_chunk.data.data_points[0]
    # One record per inter-chunk gap; the streaming cassette has several events.
    assert per_chunk_point.count >= 1
    assert per_chunk_point.sum >= 0


def test_sync_messages_streaming_timing_metrics(
    metric_reader, anthropic_client, instrument_with_content, vcr
):
    with vcr.use_cassette("test_sync_messages_create_streaming.yaml"):
        with anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            stream=True,
        ) as stream:
            for _ in stream:
                pass

    _assert_streaming_timing_metrics(metric_reader)


@pytest.mark.asyncio()
async def test_async_messages_streaming_timing_metrics(
    metric_reader, async_anthropic_client, instrument_with_content, vcr
):
    with vcr.use_cassette("test_async_messages_create_streaming.yaml"):
        async with await async_anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            stream=True,
        ) as stream:
            async for _ in stream:
                pass

    _assert_streaming_timing_metrics(metric_reader)


_CACHE_WRITE = "gen_ai.usage.cache_write.input_tokens"
_requires_iterations = pytest.mark.skipif(
    "iterations" not in BetaUsage.__annotations__,
    reason="SDK does not expose typed beta usage iterations",
)


@_requires_iterations
def test_beta_compaction_without_cache_fields(
    span_exporter: InMemorySpanExporter,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    usage = {
        "input_tokens": 23000,
        "output_tokens": 1000,
        "iterations": [
            {
                "type": "compaction",
                "input_tokens": 180000,
                "output_tokens": 3500,
            },
            {"type": "message", "input_tokens": 23000, "output_tokens": 1000},
        ],
    }
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": "Hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    transport = _http_lib.MockTransport(
        lambda _: _http_lib.Response(200, json=body)
    )
    with Anthropic(
        api_key="test_anthropic_api_key",
        http_client=_http_lib.Client(transport=transport),
    ) as client:
        message = client.beta.messages.create(
            model=MODEL, messages=MESSAGES, max_tokens=8192
        )
    assert message.id == "msg_1"
    (span,) = span_exporter.get_finished_spans()
    for key, expected in (
        (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, 203000),
        (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, 4500),
    ):
        assert type(span.attributes[key]) is int
        assert span.attributes[key] == expected
    assert (
        GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
        not in span.attributes
    )
    assert _CACHE_WRITE not in span.attributes


@_requires_iterations
@pytest.mark.asyncio()
async def test_beta_stream_counts_compactions_once(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    ordinary = {
        "input_tokens": 10,
        "output_tokens": 20,
        "cache_creation_input_tokens": 15,
        "cache_read_input_tokens": 5,
    }
    compact = {
        "type": "compaction",
        "input_tokens": 7,
        "output_tokens": 4,
        "cache_creation_input_tokens": 2,
        "cache_read_input_tokens": 3,
    }
    delta = sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {
                **ordinary,
                "iterations": [
                    compact,
                    {**compact, "input_tokens": 9},
                    {"type": "message", **ordinary},
                ],
            },
        },
    )
    body = b"".join([*CHUNKS[:-2], delta, delta, CHUNKS[-1]])
    transport = _http_lib.MockTransport(
        lambda _: _http_lib.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )
    async with AsyncAnthropic(
        api_key="test_anthropic_api_key",
        http_client=_http_lib.AsyncClient(transport=transport),
    ) as client:
        async with client.beta.messages.stream(
            model=MODEL, messages=MESSAGES, max_tokens=8192
        ) as stream:
            await stream.get_final_message()

    (span,) = span_exporter.get_finished_spans()
    metrics = _metrics_by_name(metric_reader)
    for key, suffix, expected in (
        (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, "input_tokens", 56),
        (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens", 28),
        (
            GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            "cache_read.input_tokens",
            11,
        ),
        (_CACHE_WRITE, "cache_write.input_tokens", 19),
    ):
        assert type(span.attributes[key]) is int
        assert span.attributes[key] == expected
        metric = metrics[f"gen_ai.client.inference.usage.{suffix}"]
        (point,) = metric.data.data_points
        assert type(point.value) is int
        assert point.value == expected
