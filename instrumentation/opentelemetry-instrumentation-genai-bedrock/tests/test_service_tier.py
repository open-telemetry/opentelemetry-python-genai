# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
from typing import Any

import botocore.session
import pytest
from aiobotocore.response import StreamingBody as AioStreamingBody
from botocore.exceptions import IncompleteReadError
from botocore.response import StreamingBody

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from .test_async import _FakeHTTPResponse

GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
GEN_AI_RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"
TIMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)
NON_TIMING_METRICS = (
    "gen_ai.client.inference.duration",
    "gen_ai.client.inference.operation.input_tokens",
    "gen_ai.client.inference.operation.output_tokens",
)

NOVA_MODEL_ID = "us.amazon.nova-2-lite-v1:0"
NOVA_MESSAGES = [{"role": "user", "content": [{"text": "Say this is a test"}]}]
NOVA_INFERENCE_CONFIG = {
    "maxTokens": 10,
    "temperature": 0.8,
    "topP": 1,
    "stopSequences": ["|"],
}
NOVA_INVOKE_BODY = json.dumps(
    {
        "schemaVersion": "messages-v1",
        "messages": NOVA_MESSAGES,
        "inferenceConfig": {"maxTokens": 10, "temperature": 0.8, "topP": 0.9},
    }
)
LLAMA_MODEL_ID = "meta.llama3-8b-instruct-v1:0"
LLAMA_BODY = json.dumps(
    {
        "prompt": "Say this is a test",
        "max_gen_len": 10,
        "temperature": 0.8,
        "top_p": 0.9,
    }
)

requires_service_tier = pytest.mark.skipif(
    "serviceTier"
    not in botocore.session.get_session()
    .get_service_model("bedrock-runtime")
    .operation_model("Converse")
    .input_shape.members,
    reason="botocore version does not support serviceTier",
)


def _metric_points(
    metric_reader: InMemoryMetricReader, names: tuple[str, ...]
) -> dict[str, list[Any]]:
    points: dict[str, list[Any]] = {name: [] for name in names}
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name in points:
                    points[metric.name].extend(metric.data.data_points)
    for name, name_points in points.items():
        assert name_points, name
    return points


def _assert_metrics_tier(
    metric_reader: InMemoryMetricReader,
    names: tuple[str, ...],
    expected: str | None,
) -> None:
    for name, points in _metric_points(metric_reader, names).items():
        for point in points:
            assert GEN_AI_REQUEST_SERVICE_TIER not in point.attributes, name
            assert (
                point.attributes.get(GEN_AI_RESPONSE_SERVICE_TIER) == expected
            ), name


@requires_service_tier
@pytest.mark.vcr
@pytest.mark.cassette("test_converse_service_tier")
def test_converse_service_tier(
    bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    bedrock_client.converse(
        modelId=NOVA_MODEL_ID,
        messages=NOVA_MESSAGES,
        inferenceConfig=NOVA_INFERENCE_CONFIG,
        serviceTier={"type": "priority"},
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "priority"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "priority"
    _assert_metrics_tier(metric_reader, NON_TIMING_METRICS, "priority")


@requires_service_tier
@pytest.mark.vcr
@pytest.mark.cassette("test_converse_stream_service_tier")
def test_converse_stream_service_tier_in_last_event(
    bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    response = bedrock_client.converse_stream(
        modelId=NOVA_MODEL_ID,
        messages=NOVA_MESSAGES,
        inferenceConfig=NOVA_INFERENCE_CONFIG,
        serviceTier={"type": "priority"},
    )
    for _ in response["stream"]:
        pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "priority"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "priority"
    _assert_metrics_tier(metric_reader, NON_TIMING_METRICS, "priority")
    _assert_metrics_tier(metric_reader, TIMING_METRICS, None)


@requires_service_tier
@pytest.mark.vcr
@pytest.mark.cassette("test_invoke_model_service_tier")
def test_invoke_model_service_tier(
    bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    response = bedrock_client.invoke_model(
        modelId=NOVA_MODEL_ID, body=NOVA_INVOKE_BODY, serviceTier="flex"
    )
    response["body"].read()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "flex"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_metrics_tier(metric_reader, NON_TIMING_METRICS, "flex")


# Runs on botocore versions that don't model serviceTier too, covering the
# fallback to the raw response header.
@pytest.mark.vcr
@pytest.mark.cassette("test_invoke_model_stream_llama_conformance")
def test_invoke_model_stream_service_tier_on_first_chunk(
    bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    response = bedrock_client.invoke_model_with_response_stream(
        modelId=LLAMA_MODEL_ID, body=LLAMA_BODY
    )
    for _ in response["body"]:
        pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert GEN_AI_REQUEST_SERVICE_TIER not in span.attributes
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"
    _assert_metrics_tier(
        metric_reader, NON_TIMING_METRICS + TIMING_METRICS, "default"
    )


def _truncate_body(parsed: dict[str, Any], **_: Any) -> None:
    parsed["body"] = StreamingBody(io.BytesIO(b"{}"), 1000)


@requires_service_tier
@pytest.mark.vcr
@pytest.mark.cassette("test_invoke_model_service_tier")
def test_invoke_model_body_read_failure_keeps_service_tier(
    bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    bedrock_client.meta.events.register(
        "after-call.bedrock-runtime.InvokeModel", _truncate_body
    )
    with pytest.raises(IncompleteReadError):
        bedrock_client.invoke_model(
            modelId=NOVA_MODEL_ID, body=NOVA_INVOKE_BODY, serviceTier="flex"
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert (
        span.attributes["error.type"]
        == "botocore.exceptions.IncompleteReadError"
    )
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_metrics_tier(
        metric_reader, ("gen_ai.client.inference.duration",), "flex"
    )


@requires_service_tier
@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette("test_invoke_model_service_tier")
async def test_async_invoke_model_service_tier(
    async_bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    response = await async_bedrock_client.invoke_model(
        modelId=NOVA_MODEL_ID, body=NOVA_INVOKE_BODY, serviceTier="flex"
    )
    await response["body"].read()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "flex"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_metrics_tier(metric_reader, NON_TIMING_METRICS, "flex")


def _truncate_async_body(parsed: dict[str, Any], **_: Any) -> None:
    parsed["body"] = AioStreamingBody(_FakeHTTPResponse(b"{}"), 1000)


@requires_service_tier
@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.cassette("test_invoke_model_service_tier")
async def test_async_invoke_model_body_read_failure_keeps_service_tier(
    async_bedrock_client: Any,
    instrument_no_content: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    async_bedrock_client.meta.events.register(
        "after-call.bedrock-runtime.InvokeModel", _truncate_async_body
    )
    response = await async_bedrock_client.invoke_model(
        modelId=NOVA_MODEL_ID, body=NOVA_INVOKE_BODY, serviceTier="flex"
    )
    with pytest.raises(IncompleteReadError):
        await response["body"].read()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert (
        span.attributes["error.type"]
        == "botocore.exceptions.IncompleteReadError"
    )
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_metrics_tier(
        metric_reader, ("gen_ai.client.inference.duration",), "flex"
    )
