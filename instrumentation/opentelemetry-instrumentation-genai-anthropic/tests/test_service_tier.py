# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""gen_ai.request.service_tier / gen_ai.response.service_tier tests.

Anthropic reports the tier only in ``message_start.message.usage`` (the first
stream event); ``message_delta`` usage has no tier, so a stream can't change
or report its tier after the first chunk.
"""

import inspect

import pytest
from anthropic.resources.messages import Messages

GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
GEN_AI_RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"
TOKEN_METRICS = (
    "gen_ai.client.inference.duration",
    "gen_ai.client.inference.operation.input_tokens",
    "gen_ai.client.inference.operation.output_tokens",
    "gen_ai.client.inference.usage.input_tokens",
    "gen_ai.client.inference.usage.output_tokens",
)
STREAMING_METRICS = TOKEN_METRICS + (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)

MODEL = "claude-sonnet-5-5"
MESSAGES = [{"role": "user", "content": "Say hello in one word."}]


def _assert_metrics_response_tier(metric_reader, names, expected):
    points = {
        metric.name: metric.data.data_points
        for rm in metric_reader.get_metrics_data().resource_metrics
        for scope in rm.scope_metrics
        for metric in scope.metrics
    }
    for name in names:
        assert points[name], name
        for point in points[name]:
            assert point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == expected
            assert GEN_AI_REQUEST_SERVICE_TIER not in point.attributes


@pytest.mark.skipif(
    "service_tier" not in inspect.signature(Messages.create).parameters,
    reason="installed anthropic does not accept service_tier",
)
@pytest.mark.parametrize(
    ("stream", "cassette", "messages", "metrics"),
    [
        (False, "inference_conformance.yaml", MESSAGES, TOKEN_METRICS),
        (
            True,
            "test_sync_messages_create_streaming_iteration.yaml",
            [{"role": "user", "content": "Say hi."}],
            STREAMING_METRICS,
        ),
    ],
)
def test_messages_create_records_service_tier(
    span_exporter,
    metric_reader,
    anthropic_client,
    instrument_no_content,
    vcr,
    stream: bool,
    cassette: str,
    messages: list[dict[str, str]],
    metrics: tuple[str, ...],
) -> None:
    with vcr.use_cassette(cassette):
        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=messages,
            service_tier="auto",
            stream=stream,
        )
        if stream:
            with response:
                for _ in response:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(metric_reader, metrics, "standard")


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="extra_body_only"),
        pytest.param(
            {"service_tier": "auto"},
            id="extra_body_overrides_kwarg",
            marks=pytest.mark.skipif(
                "service_tier"
                not in inspect.signature(Messages.create).parameters,
                reason="installed anthropic does not accept service_tier",
            ),
        ),
    ],
)
def test_messages_create_records_service_tier_from_extra_body(
    span_exporter, anthropic_client, instrument_no_content, vcr, kwargs
):
    with vcr.use_cassette("inference_conformance.yaml"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=MESSAGES,
            extra_body={"service_tier": "standard_only"},
            **kwargs,
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "standard_only"


def _create_stream(client):
    return client.messages.create(
        model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
    )


def _messages_stream(client):
    return client.messages.stream(
        model=MODEL, max_tokens=100, messages=MESSAGES
    )


def _beta_create_stream(client):
    return client.beta.messages.create(
        model=MODEL, max_tokens=100, messages=MESSAGES, stream=True
    )


@pytest.mark.parametrize(
    "start_stream, cassette",
    [
        (_create_stream, "test_sync_messages_create_streaming.yaml"),
        (_messages_stream, "test_sync_messages_stream.yaml"),
        (_beta_create_stream, "test_sync_beta_messages_create_streaming.yaml"),
    ],
    ids=["create_stream", "messages_stream", "beta_create_stream"],
)
def test_streaming_records_first_chunk_service_tier(
    span_exporter,
    metric_reader,
    anthropic_client,
    instrument_no_content,
    vcr,
    start_stream,
    cassette,
):
    with vcr.use_cassette(cassette):
        with start_stream(anthropic_client) as stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert GEN_AI_REQUEST_SERVICE_TIER not in span.attributes
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "standard"
    _assert_metrics_response_tier(metric_reader, STREAMING_METRICS, "standard")
