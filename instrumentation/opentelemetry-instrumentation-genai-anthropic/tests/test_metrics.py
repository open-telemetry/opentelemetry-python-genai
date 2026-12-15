# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Metric-recording tests for the Anthropic instrumentation."""

from unittest.mock import patch

import pytest
from anthropic import Anthropic, AsyncAnthropic

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics

from ._sse_transport import MESSAGE_START, _http_lib, sse, sse_response

MODEL = "claude-sonnet-5-5"
MESSAGES = [{"role": "user", "content": "Say hi."}]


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

    ttfc = metrics.get(
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    )
    assert ttfc is not None
    ttfc_point = ttfc.data.data_points[0]
    assert ttfc_point.count == 1
    assert ttfc_point.sum >= 0
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert ttfc_point.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL

    per_chunk = metrics.get(
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    )
    assert per_chunk is not None
    per_chunk_point = per_chunk.data.data_points[0]
    # One record per inter-chunk gap; the streaming cassette has several events.
    assert per_chunk_point.count >= 1
    assert per_chunk_point.sum >= 0


def test_sync_messages_streaming_timing_metrics(
    metric_reader, anthropic_client, instrument_with_content, vcr
):
    with vcr.use_cassette(
        "test_sync_messages_create_streaming_iteration.yaml"
    ):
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
    with vcr.use_cassette(
        "test_async_messages_create_streaming_iteration.yaml"
    ):
        async with await async_anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            stream=True,
        ) as stream:
            async for _ in stream:
                pass

    _assert_streaming_timing_metrics(metric_reader)


class _SyncChunksStream(_http_lib.SyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks

    def __iter__(self):
        yield from self._chunks


class _AsyncChunksStream(_http_lib.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _make_sync_sse_client(chunks):
    transport = _http_lib.MockTransport(
        lambda request: sse_response(_SyncChunksStream(chunks))
    )
    return Anthropic(
        api_key="test-key", http_client=_http_lib.Client(transport=transport)
    )


def _make_async_sse_client(chunks):
    transport = _http_lib.MockTransport(
        lambda request: sse_response(_AsyncChunksStream(chunks))
    )
    return AsyncAnthropic(
        api_key="test-key",
        http_client=_http_lib.AsyncClient(transport=transport),
    )


_MIXED_ANTHROPIC_CHUNKS = [
    MESSAGE_START,
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig-only"},
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Thinking..."},
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "redacted_thinking",
                "data": "opaque-reasoning",
            },
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 1}),
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 2}),
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 3,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "lookup",
                "input": {},
            },
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 3,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"q": "hi"}',
            },
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 3}),
    sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
    ),
    sse("message_stop", {"type": "message_stop"}),
]

_METADATA_ONLY_ANTHROPIC_CHUNKS = [
    MESSAGE_START,
    sse(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    sse(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": ""},
        },
    ),
    sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 0},
        },
    ),
    sse("message_stop", {"type": "message_stop"}),
]


def test_sync_messages_create_stream_excludes_metadata_from_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    # start=100.0; 15 SSE events at +0.1 each:
    # qualifying indices: 3 (thinking_delta @ 100.4), 5 (redacted_thinking @ 100.6),
    # 8 (text_delta @ 100.9), 10 (tool_use start @ 101.1), 11 (input_json_delta @ 101.2)
    clock = iter([100.0 + 0.1 * i for i in range(16)] + [102.0])
    with _make_sync_sse_client(_MIXED_ANTHROPIC_CHUNKS) as client:
        with patch("timeit.default_timer", side_effect=clock):
            with client.messages.create(
                model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
            ) as stream:
                for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)

    (tpoc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    ].data.data_points
    # Gaps: 0.2, 0.3, 0.2, 0.1 -> count=4, sum=0.8.
    assert tpoc.count == 4
    assert tpoc.sum == pytest.approx(0.8)


def test_sync_messages_stream_manager_excludes_synthetic_sdk_events(
    span_exporter, metric_reader, instrument_no_content
):
    """MessageStream emits synthetic TextEvent/ThinkingEvent/InputJsonEvent after
    each content_block_delta; only decoded provider events should be counted."""
    chunks = [
        MESSAGE_START,
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello"},
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": " world"},
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]
    with _make_sync_sse_client(chunks) as client:
        with client.messages.stream(
            model=MODEL, max_tokens=100, messages=MESSAGES
        ) as stream:
            events = list(stream)

    # Confirm the SDK emitted synthetic TextEvents alongside raw SSE events.
    assert any(event.type == "text" for event in events)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    (tpoc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    ].data.data_points
    # Exactly 1 gap for the 2 text_delta events (synthetic TextEvents ignored).
    assert tpoc.count == 1


@pytest.mark.asyncio()
async def test_async_messages_stream_metadata_only_omits_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    async with _make_async_sse_client(
        _METADATA_ONLY_ANTHROPIC_CHUNKS
    ) as client:
        async with await client.messages.create(
            model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
        ) as stream:
            async for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )

    metrics = _metrics_by_name(metric_reader)
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
        not in metrics
    )
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
        not in metrics
    )


def test_beta_messages_stream_compaction_counts_non_empty_content(
    span_exporter, metric_reader, instrument_no_content
):
    chunks = [
        MESSAGE_START,
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "compaction",
                    "content": None,
                    "encrypted_content": "opaque",
                },
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "compaction_delta",
                    "content": "",
                    "encrypted_content": "opaque",
                },
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "compaction_delta",
                    "encrypted_content": "opaque",
                },
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "compaction_delta",
                    "content": "Summary of earlier turns.",
                    "encrypted_content": "opaque",
                },
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "compaction",
                    "content": "Initial summary.",
                },
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 1}),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]
    # start=100.0; 10 SSE events at +0.1 each -> qualifying outputs at idx 4
    # (100.5) and idx 6 (100.7); stop=102.0.
    clock = iter([100.0 + 0.1 * i for i in range(11)] + [102.0])
    with _make_sync_sse_client(chunks) as client:
        with patch("timeit.default_timer", side_effect=clock):
            with client.beta.messages.create(
                model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
            ) as stream:
                for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.5)

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.5)

    (tpoc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    ].data.data_points
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.2)


def test_beta_messages_stream_empty_compaction_omits_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    chunks = [
        MESSAGE_START,
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "compaction",
                    "content": None,
                    "encrypted_content": "opaque",
                    "signature": "sig-only",
                },
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "compaction_delta",
                    "content": None,
                    "encrypted_content": "opaque",
                },
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]
    with _make_sync_sse_client(chunks) as client:
        with client.beta.messages.create(
            model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
        ) as stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    metrics = _metrics_by_name(metric_reader)
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
        not in metrics
    )
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
        not in metrics
    )


def test_sync_beta_messages_single_output_chunk_omits_tpoc(
    span_exporter,
    metric_reader,
    anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette("test_sync_messages_beta_create_streaming.yaml"):
        with anthropic_client.beta.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        ) as stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK in span.attributes
    )

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
        not in metrics
    )


def test_sync_beta_messages_raw_response_single_output_chunk_omits_tpoc(
    span_exporter,
    metric_reader,
    anthropic_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_sync_messages_beta_create_streaming_with_raw_response.yaml"
    ):
        raw_response = anthropic_client.beta.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello in one word."}],
            stream=True,
        )
        for _ in raw_response.parse():
            pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK in span.attributes
    )

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
        not in metrics
    )
