# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""gen_ai.request.service_tier / gen_ai.response.service_tier tests."""

import inspect

import pytest
from anthropic.resources.messages import Messages

GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
GEN_AI_RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"
INFERENCE_DURATION = "gen_ai.client.inference.duration"
STREAMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
    INFERENCE_DURATION,
)

MODEL = "claude-sonnet-5-5"
MESSAGES = [{"role": "user", "content": "Say hello in one word."}]

requires_service_tier_param = pytest.mark.skipif(
    "service_tier" not in inspect.signature(Messages.create).parameters,
    reason="installed anthropic does not accept service_tier",
)


def _assert_metrics_response_tier(metric_reader, names, expected):
    points = {
        metric.name: metric.data.data_points
        for rm in metric_reader.get_metrics_data().resource_metrics
        for scope in rm.scope_metrics
        for metric in scope.metrics
    }
    for name in names:
        assert points[name]
        for point in points[name]:
            assert point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == expected
            assert GEN_AI_REQUEST_SERVICE_TIER not in point.attributes


@requires_service_tier_param
def test_sync_messages_create_records_service_tier(
    span_exporter, metric_reader, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_messages_create_basic.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            service_tier="auto",
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(
        metric_reader, [INFERENCE_DURATION], "standard"
    )


@requires_service_tier_param
def test_sync_beta_messages_create_records_service_tier(
    span_exporter, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_beta_messages_create_basic.yaml"):
        anthropic_client.beta.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            service_tier="standard_only",
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "standard_only"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"


def test_sync_messages_create_streaming_records_response_service_tier(
    span_exporter, metric_reader, anthropic_client, instrument_no_content, vcr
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

    (span,) = span_exporter.get_finished_spans()
    assert GEN_AI_REQUEST_SERVICE_TIER not in span.attributes
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(metric_reader, STREAMING_METRICS, "standard")


@requires_service_tier_param
def test_sync_messages_stream_records_service_tier(
    span_exporter, metric_reader, anthropic_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_sync_messages_stream.yaml"):
        with anthropic_client.messages.stream(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            service_tier="auto",
        ) as stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(metric_reader, STREAMING_METRICS, "standard")


@requires_service_tier_param
@pytest.mark.asyncio()
async def test_async_messages_create_streaming_records_service_tier(
    span_exporter,
    metric_reader,
    async_anthropic_client,
    instrument_no_content,
    vcr,
):
    with vcr.use_cassette("test_async_messages_create_streaming.yaml"):
        async with await async_anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            stream=True,
            service_tier="auto",
        ) as stream:
            async for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(metric_reader, STREAMING_METRICS, "standard")
