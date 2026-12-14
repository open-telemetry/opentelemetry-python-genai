# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from tests.test_utils import (
    DEFAULT_MODEL,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    REASONING_MODEL,
    REASONING_PROMPT,
    USER_ONLY_PROMPT,
)

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.util.genai.utils import is_experimental_mode

_DURATION_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
)
_TOKEN_USAGE_BUCKETS = (
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
)


def assert_all_metric_attributes(data_point, latest_experimental_enabled):
    assert GenAIAttributes.GEN_AI_OPERATION_NAME in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )

    provider_name_attr_name = (
        "gen_ai.provider.name"
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_SYSTEM
    )
    assert provider_name_attr_name in data_point.attributes
    assert (
        data_point.attributes[provider_name_attr_name]
        == GenAIAttributes.GenAiSystemValues.OPENAI.value
    )
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "gpt-4o-mini"
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-mini-2024-07-18"
    )

    system_fingerprint_attr_key = (
        OpenAIAttributes.OPENAI_RESPONSE_SYSTEM_FINGERPRINT
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_OPENAI_RESPONSE_SYSTEM_FINGERPRINT
    )

    assert system_fingerprint_attr_key in data_point.attributes
    assert (
        data_point.attributes[system_fingerprint_attr_key] == "fp_0ba0d124f1"
    )
    assert GEN_AI_REQUEST_SERVICE_TIER not in data_point.attributes
    assert data_point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"
    assert (
        data_point.attributes[ServerAttributes.SERVER_ADDRESS]
        == "api.openai.com"
    )


def _assert_token_metrics(
    metric_data, input_tokens, output_tokens, latest_experimental_enabled
):
    metrics = {metric.name: metric for metric in metric_data}
    assert "gen_ai.client.token.usage" not in metrics
    for direction, count in (
        ("input", input_tokens),
        ("output", output_tokens),
    ):
        (histogram,) = metrics[
            f"gen_ai.client.inference.operation.{direction}_tokens"
        ].data.data_points
        assert histogram.count == 1
        assert histogram.sum == count
        assert histogram.explicit_bounds == _TOKEN_USAGE_BUCKETS
        assert histogram.bucket_counts[2] == 1
        assert "gen_ai.token.type" not in histogram.attributes
        assert "gen_ai.token.modality" not in histogram.attributes
        assert_all_metric_attributes(histogram, latest_experimental_enabled)
        (usage,) = metrics[
            f"gen_ai.client.inference.usage.{direction}_tokens"
        ].data.data_points
        assert usage.value == count
        assert usage.attributes["gen_ai.token.modality"] == "unknown"
        assert_all_metric_attributes(usage, latest_experimental_enabled)


def test_chat_completion_metrics(
    metric_reader, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_metrics.yaml"):
        openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    assert len(metric_data) == 5

    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None

    duration_point = duration_metric.data.data_points[0]
    assert duration_point.sum > 0
    assert_all_metric_attributes(duration_point, latest_experimental_enabled)
    assert duration_point.explicit_bounds == _DURATION_BUCKETS

    _assert_token_metrics(metric_data, 12, 5, latest_experimental_enabled)


@pytest.mark.asyncio()
async def test_async_chat_completion_metrics(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_async_chat_completion_metrics.yaml"):
        await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    assert len(metric_data) == 5

    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert_all_metric_attributes(
        duration_metric.data.data_points[0], latest_experimental_enabled
    )

    _assert_token_metrics(metric_data, 12, 12, latest_experimental_enabled)


def _metrics_by_name(metric_reader):
    resource_metrics = metric_reader.get_metrics_data().resource_metrics
    by_name = {}
    for rm in resource_metrics:
        for scope in rm.scope_metrics:
            for metric in scope.metrics:
                by_name[metric.name] = metric
    return by_name


def _assert_streaming_timing_metrics(metric_reader):
    """Assert the streaming timing metrics are emitted through the real
    ChatStreamWrapper path.

    Regression coverage for the ``invocation=invocation`` wiring in
    chat_wrappers.py: dropping it would still pass every util-layer test but
    would silently stop emitting TTFC and per-output-chunk metrics for OpenAI
    streaming.
    """
    metrics = _metrics_by_name(metric_reader)

    ttfc = metrics.get(
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    )
    assert ttfc is not None
    ttfc_point = ttfc.data.data_points[0]
    # Exactly one time-to-first-chunk record per stream.
    assert ttfc_point.count == 1
    assert ttfc_point.sum >= 0
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    # response.model is set eagerly during streaming, so it lands on the
    # first-chunk metric too.
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4-0613"
    )

    per_chunk = metrics.get(
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    )
    assert per_chunk is not None
    per_chunk_point = per_chunk.data.data_points[0]
    # One record per inter-chunk gap; the streaming cassette has several
    # chunks, so at least one gap is recorded.
    assert per_chunk_point.count >= 1
    assert per_chunk_point.sum >= 0
    assert (
        per_chunk_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4-0613"
    )


def test_chat_completion_streaming_timing_metrics(
    metric_reader, openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    kwargs = {
        "model": "gpt-4",
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        for _ in response:
            pass

    _assert_streaming_timing_metrics(metric_reader)


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_timing_metrics(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    kwargs = {
        "model": "gpt-4",
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        response = await async_openai_client.chat.completions.create(**kwargs)
        async for _ in response:
            pass

    _assert_streaming_timing_metrics(metric_reader)


_REASONING_STREAM_KWARGS = {
    "messages": REASONING_PROMPT,
    "model": REASONING_MODEL,
    "stream": True,
    "stream_options": {"include_usage": True},
    "extra_body": {
        "max_completion_tokens": 1024,
        "reasoning_effort": "medium",
    },
}


def _assert_streaming_metrics_response_service_tier(metric_reader):
    metrics = _metrics_by_name(metric_reader)
    for name in (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK,
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK,
        "gen_ai.client.inference.duration",
    ):
        for point in metrics[name].data.data_points:
            assert point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


def test_chat_completion_streaming_metrics_record_response_service_tier(
    metric_reader, openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = openai_client.chat.completions.create(
            **_REASONING_STREAM_KWARGS
        )
        for _ in response:
            pass

    _assert_streaming_metrics_response_service_tier(metric_reader)


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_metrics_record_response_service_tier(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = await async_openai_client.chat.completions.create(
            **_REASONING_STREAM_KWARGS
        )
        async for _ in response:
            pass

    _assert_streaming_metrics_response_service_tier(metric_reader)
