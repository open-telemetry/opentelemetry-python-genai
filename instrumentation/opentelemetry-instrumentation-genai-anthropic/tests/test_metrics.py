# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Metric-recording tests for the Anthropic instrumentation."""

import pytest
from anthropic.types.beta import BetaUsage

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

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


_COMPACTION_REQUEST = {
    "model": MODEL,
    "messages": MESSAGES,
    "max_tokens": 8192,
    "betas": ["compact-2026-01-12"],
    "context_management": {"edits": [{"type": "compact_20260112"}]},
}


def _assert_compaction_usage(span_exporter, metric_reader):
    (span,) = span_exporter.get_finished_spans()
    metrics = _metrics_by_name(metric_reader)
    # Input includes 23k message tokens, 180k compaction tokens and 5k cache tokens.
    for attribute, suffix, total in (
        (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, "input_tokens", 208000),
        (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens", 4500),
        (
            GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            "cache_read.input_tokens",
            3000,
        ),
        (
            "gen_ai.usage.cache_write.input_tokens",
            "cache_write.input_tokens",
            2000,
        ),
    ):
        assert span.attributes[attribute] == total
        (point,) = metrics[
            f"gen_ai.client.inference.usage.{suffix}"
        ].data.data_points
        assert point.value == total


@pytest.mark.skipif(
    "iterations" not in BetaUsage.__annotations__,
    reason="SDK does not expose typed beta usage iterations",
)
class TestBetaCompaction:
    @pytest.mark.parametrize("stream", [False, True])
    def test_create(
        self,
        anthropic_client,
        instrument_no_content,
        span_exporter,
        metric_reader,
        vcr,
        stream,
    ):
        cassette = (
            "beta_compaction_stream.yaml" if stream else "beta_compaction.yaml"
        )
        with vcr.use_cassette(cassette):
            response = anthropic_client.beta.messages.create(
                stream=stream, **_COMPACTION_REQUEST
            )
            if stream:
                with response:
                    for _ in response:
                        pass
        _assert_compaction_usage(span_exporter, metric_reader)

    @pytest.mark.asyncio()
    @pytest.mark.parametrize("stream", [False, True])
    async def test_async_create(
        self,
        async_anthropic_client,
        instrument_no_content,
        span_exporter,
        metric_reader,
        vcr,
        stream,
    ):
        cassette = (
            "beta_compaction_stream.yaml" if stream else "beta_compaction.yaml"
        )
        with vcr.use_cassette(cassette):
            response = await async_anthropic_client.beta.messages.create(
                stream=stream, **_COMPACTION_REQUEST
            )
            if stream:
                async with response:
                    async for _ in response:
                        pass
        _assert_compaction_usage(span_exporter, metric_reader)

    def test_stream(
        self,
        anthropic_client,
        instrument_no_content,
        span_exporter,
        metric_reader,
        vcr,
    ):
        with vcr.use_cassette("beta_compaction_stream.yaml"):
            with anthropic_client.beta.messages.stream(
                **_COMPACTION_REQUEST
            ) as stream:
                stream.get_final_message()
        _assert_compaction_usage(span_exporter, metric_reader)

    @pytest.mark.asyncio()
    async def test_async_stream(
        self,
        async_anthropic_client,
        instrument_no_content,
        span_exporter,
        metric_reader,
        vcr,
    ):
        with vcr.use_cassette("beta_compaction_stream.yaml"):
            async with async_anthropic_client.beta.messages.stream(
                **_COMPACTION_REQUEST
            ) as stream:
                await stream.get_final_message()
        _assert_compaction_usage(span_exporter, metric_reader)

    def test_repeated_usage_before_read_error(
        self,
        anthropic_client,
        instrument_no_content,
        span_exporter,
        metric_reader,
        vcr,
        monkeypatch,
    ):
        def interrupt(events):
            for event in events:
                yield event
                if event.type == "message_delta":
                    # A cumulative usage update can be repeated before message_stop.
                    yield event
                    raise ConnectionError("reset after usage")

        with vcr.use_cassette("beta_compaction_stream.yaml"):
            with anthropic_client.beta.messages.create(
                stream=True, **_COMPACTION_REQUEST
            ) as stream:
                with monkeypatch.context() as patch:
                    patch.setattr(stream, "stream", interrupt(stream.stream))
                    with pytest.raises(
                        ConnectionError, match="reset after usage"
                    ):
                        for _ in stream:
                            pass

        _assert_compaction_usage(span_exporter, metric_reader)
        assert (
            span_exporter.get_finished_spans()[0].attributes["error.type"]
            == "ConnectionError"
        )
