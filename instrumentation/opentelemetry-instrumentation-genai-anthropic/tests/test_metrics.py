# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Metric-recording tests for the Anthropic instrumentation."""

from collections.abc import Iterator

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

from ._sse_transport import MESSAGE_START, READ_ERRORS, sse, sse_response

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


_ORDINARY_USAGE = {
    "input_tokens": 10,
    "output_tokens": 20,
    "cache_creation_input_tokens": 15,
    "cache_read_input_tokens": 5,
}
_COMPACTION_ITERATION = {
    "type": "compaction",
    "input_tokens": 7,
    "output_tokens": 4,
    "cache_creation_input_tokens": 2,
    "cache_read_input_tokens": 3,
}


def _single_compaction_usage() -> dict:
    """Top-level usage plus one compaction iteration and its message row."""
    return {
        **_ORDINARY_USAGE,
        "iterations": [
            _COMPACTION_ITERATION,
            {**_ORDINARY_USAGE, "type": "message"},
        ],
    }


def _beta_stream_chunks(usage: dict, repeats: int = 2) -> list[bytes]:
    """Chunks for a stream whose ``message_delta`` events repeat the same
    cumulative ``usage``; ``repeats`` sets how many times it is sent."""
    chunk = sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": usage,
        },
    )
    return [
        MESSAGE_START,
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        *[chunk] * repeats,
        sse("message_stop", {"type": "message_stop"}),
    ]


def _beta_stream_body(usage: dict, repeats: int = 2) -> bytes:
    return b"".join(_beta_stream_chunks(usage, repeats))


def _beta_stream_transport(body: bytes, client_cls):
    return client_cls(
        transport=_http_lib.MockTransport(
            lambda _: _http_lib.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body,
            )
        )
    )


def _assert_usage(
    span,
    metric_reader,
    expected: dict[tuple[str, str], int],
    absent: tuple[str, ...] = (),
) -> None:
    """Assert exact span attributes and usage metric points.

    ``expected`` maps ``(attribute, metric suffix)`` to the total.
    """
    metrics = _metrics_by_name(metric_reader)
    for attribute in absent:
        assert attribute not in span.attributes
    for (attribute, suffix), total in expected.items():
        value = span.attributes[attribute]
        assert type(value) is int
        assert value == total, attribute
        metric = metrics[f"gen_ai.client.inference.usage.{suffix}"]
        (point,) = metric.data.data_points
        assert type(point.value) is int
        assert point.value == total, metric.name
    if absent:
        assert not {
            name
            for name in metrics
            if name.startswith("gen_ai.client.inference.usage.cache_")
        }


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
async def test_async_beta_compaction_without_cache_fields(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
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
    async with AsyncAnthropic(
        api_key="test_anthropic_api_key",
        http_client=_http_lib.AsyncClient(transport=transport),
    ) as client:
        message = await client.beta.messages.create(
            model=MODEL, messages=MESSAGES, max_tokens=8192
        )

    assert message.id == "msg_1"
    (span,) = span_exporter.get_finished_spans()
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 203000,
            (
                GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
                "output_tokens",
            ): 4500,
        },
        absent=(
            GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            _CACHE_WRITE,
        ),
    )


@_requires_iterations
@pytest.mark.asyncio()
async def test_beta_stream_counts_compactions_once(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    body = _beta_stream_body(
        {
            **_ORDINARY_USAGE,
            "iterations": [
                _COMPACTION_ITERATION,
                {**_COMPACTION_ITERATION, "input_tokens": 9},
                {**_ORDINARY_USAGE, "type": "message"},
            ],
        }
    )
    async with AsyncAnthropic(
        api_key="test_anthropic_api_key",
        http_client=_beta_stream_transport(body, _http_lib.AsyncClient),
    ) as client:
        async with client.beta.messages.stream(
            model=MODEL, messages=MESSAGES, max_tokens=8192
        ) as stream:
            await stream.get_final_message()

    (span,) = span_exporter.get_finished_spans()
    # Top-level usage already includes the ``message`` iteration but not the
    # compactions: 30 + (7 + 2 + 3) + (9 + 2 + 3) = 56.
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 56,
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"): 28,
            (
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                "cache_read.input_tokens",
            ): 11,
            (_CACHE_WRITE, "cache_write.input_tokens"): 19,
        },
    )


@_requires_iterations
def test_sync_beta_stream_counts_compactions_once(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    """Sync ``beta.messages.stream`` and ``get_final_message`` reach the
    extractor through the SDK snapshot, a different path from raw events."""
    body = _beta_stream_body(_single_compaction_usage())
    with Anthropic(
        api_key="test_anthropic_api_key",
        http_client=_beta_stream_transport(body, _http_lib.Client),
    ) as client:
        with client.beta.messages.stream(
            model=MODEL, messages=MESSAGES, max_tokens=8192
        ) as stream:
            final = stream.get_final_message()

    assert final.id == "msg_1"
    (span,) = span_exporter.get_finished_spans()
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 42,
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"): 24,
            (
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                "cache_read.input_tokens",
            ): 8,
            (_CACHE_WRITE, "cache_write.input_tokens"): 17,
        },
    )


@_requires_iterations
def test_sync_beta_create_stream_counts_compactions_once(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    """Raw ``create(stream=True)`` events drive the SDK accumulation path, not
    the ``messages.stream`` helper's snapshot."""
    body = _beta_stream_body(_single_compaction_usage())
    with Anthropic(
        api_key="test_anthropic_api_key",
        http_client=_beta_stream_transport(body, _http_lib.Client),
    ) as client:
        with client.beta.messages.create(
            model=MODEL, messages=MESSAGES, max_tokens=8192, stream=True
        ) as stream:
            events = list(stream)

    assert [event.type for event in events].count("message_delta") == 2
    (span,) = span_exporter.get_finished_spans()
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 42,
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"): 24,
            (
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                "cache_read.input_tokens",
            ): 8,
            (_CACHE_WRITE, "cache_write.input_tokens"): 17,
        },
    )


@_requires_iterations
@pytest.mark.asyncio()
async def test_async_beta_create_stream_counts_compactions_once(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
) -> None:
    body = _beta_stream_body(_single_compaction_usage())
    async with AsyncAnthropic(
        api_key="test_anthropic_api_key",
        http_client=_beta_stream_transport(body, _http_lib.AsyncClient),
    ) as client:
        async with await client.beta.messages.create(
            model=MODEL, messages=MESSAGES, max_tokens=8192, stream=True
        ) as stream:
            events = [event async for event in stream]

    assert [event.type for event in events].count("message_delta") == 2
    (span,) = span_exporter.get_finished_spans()
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 42,
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"): 24,
            (
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                "cache_read.input_tokens",
            ): 8,
            (_CACHE_WRITE, "cache_write.input_tokens"): 17,
        },
    )


@_requires_iterations
@pytest.mark.parametrize(
    "read_error", [False, True], ids=["close", "read-error"]
)
def test_sync_beta_create_stream_interrupted_after_compaction_usage(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_no_content: AnthropicInstrumentor,
    read_error: bool,
) -> None:
    """Keep usage already received, even if the stream never reaches message_stop."""

    class Body(_http_lib.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            chunks = _beta_stream_chunks(_single_compaction_usage(), repeats=1)
            yield from chunks[:-1]  # Stop just before message_stop.
            if read_error:
                raise ConnectionError("connection dropped")
            yield chunks[-1]

    transport = _http_lib.MockTransport(lambda _: sse_response(Body()))
    with Anthropic(
        api_key="test_anthropic_api_key",
        max_retries=0,
        http_client=_http_lib.Client(transport=transport),
    ) as client:
        with client.beta.messages.create(
            model=MODEL, messages=MESSAGES, max_tokens=8192, stream=True
        ) as stream:
            events = iter(stream)
            for event in events:
                if event.type == "message_delta":
                    break
            else:
                pytest.fail("missing compaction usage delta")
            if read_error:
                with pytest.raises(READ_ERRORS):
                    next(events)

    (span,) = span_exporter.get_finished_spans()
    if read_error:
        assert "error.type" in span.attributes
    _assert_usage(
        span,
        metric_reader,
        {
            (
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
                "input_tokens",
            ): 42,
            (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"): 24,
            (
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                "cache_read.input_tokens",
            ): 8,
            (_CACHE_WRITE, "cache_write.input_tokens"): 17,
        },
    )
