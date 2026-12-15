# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
from typing import Any

import aiobotocore.session
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
GEN_AI_RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"
GEN_AI_CLIENT_INFERENCE_DURATION = "gen_ai.client.inference.duration"

NOVA_MODEL_ID = "amazon.nova-micro-v1:0"
CLAUDE_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
MESSAGES = [{"role": "user", "content": [{"text": "Hello"}]}]
INVOKE_BODY = json.dumps(
    {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "Hello"}],
    }
)
INVOKE_STREAM_EVENTS = [
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "message_start",
                    "message": {
                        "role": "assistant",
                        "usage": {"input_tokens": 3},
                    },
                }
            ).encode("utf-8")
        }
    },
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hi"},
                }
            ).encode("utf-8")
        }
    },
    {
        "chunk": {
            "bytes": json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 1},
                }
            ).encode("utf-8")
        }
    },
]


def _skip_without_service_tier(client: Any, operation: str) -> None:
    input_shape = client.meta.service_model.operation_model(
        operation
    ).input_shape
    if "serviceTier" not in input_shape.members:
        pytest.skip("botocore version does not support serviceTier")


def _stub(
    client: Any, operation: str, response: dict[str, Any], **params: Any
) -> Stubber:
    stubber = Stubber(client)
    # Event streams and streaming bodies are not describable by the output
    # shape, so Stubber's response validation cannot accept them.
    stubber._validate_response = lambda *args, **kwargs: None
    stubber.add_response(
        operation, service_response=response, expected_params=params
    )
    return stubber


def _body(payload: dict[str, Any]) -> StreamingBody:
    raw = json.dumps(payload).encode("utf-8")
    return StreamingBody(io.BytesIO(raw), len(raw))


def _metric_points(metric_reader: Any) -> dict[str, list[Any]]:
    points: dict[str, list[Any]] = {}
    for resource_metrics in metric_reader.get_metrics_data().resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                points.setdefault(metric.name, []).extend(
                    metric.data.data_points
                )
    return points


def _assert_response_tier_on_metrics(
    metric_reader: Any, names: tuple[str, ...], expected: str
) -> None:
    points = _metric_points(metric_reader)
    for name in names:
        assert points[name]
        for point in points[name]:
            assert point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == expected
            assert GEN_AI_REQUEST_SERVICE_TIER not in point.attributes


def test_converse_service_tier(
    bedrock_client, instrument_no_content, span_exporter, metric_reader
) -> None:
    _skip_without_service_tier(bedrock_client, "Converse")
    params = {
        "modelId": NOVA_MODEL_ID,
        "messages": MESSAGES,
        "serviceTier": {"type": "flex"},
    }
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "Hi"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        "metrics": {"latencyMs": 10},
        "serviceTier": {"type": "default"},
    }
    with _stub(bedrock_client, "converse", response, **params):
        bedrock_client.converse(**params)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "flex"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"
    _assert_response_tier_on_metrics(
        metric_reader,
        (
            GEN_AI_CLIENT_INFERENCE_DURATION,
            "gen_ai.client.inference.operation.input_tokens",
        ),
        "default",
    )


def test_converse_without_service_tier(
    bedrock_client, instrument_no_content, span_exporter
) -> None:
    params = {"modelId": NOVA_MODEL_ID, "messages": MESSAGES}
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "Hi"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        "metrics": {"latencyMs": 10},
    }
    with _stub(bedrock_client, "converse", response, **params):
        bedrock_client.converse(**params)

    (span,) = span_exporter.get_finished_spans()
    assert GEN_AI_REQUEST_SERVICE_TIER not in span.attributes
    assert GEN_AI_RESPONSE_SERVICE_TIER not in span.attributes


def test_converse_stream_service_tier(
    bedrock_client, instrument_no_content, span_exporter, metric_reader
) -> None:
    _skip_without_service_tier(bedrock_client, "ConverseStream")
    params = {
        "modelId": NOVA_MODEL_ID,
        "messages": MESSAGES,
        "serviceTier": {"type": "priority"},
    }
    events = [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": "Hi"},
            }
        },
        {"messageStop": {"stopReason": "end_turn"}},
        {
            "metadata": {
                "usage": {"inputTokens": 3, "outputTokens": 1},
                "serviceTier": {"type": "priority"},
            }
        },
    ]
    with _stub(
        bedrock_client, "converse_stream", {"stream": iter(events)}, **params
    ):
        response = bedrock_client.converse_stream(**params)
        assert list(response["stream"]) == events

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "priority"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "priority"
    _assert_response_tier_on_metrics(
        metric_reader, (GEN_AI_CLIENT_INFERENCE_DURATION,), "priority"
    )


def test_invoke_model_service_tier(
    bedrock_client, instrument_no_content, span_exporter, metric_reader
) -> None:
    _skip_without_service_tier(bedrock_client, "InvokeModel")
    params = {
        "modelId": CLAUDE_MODEL_ID,
        "body": INVOKE_BODY,
        "serviceTier": "flex",
    }
    response = {
        "contentType": "application/json",
        "body": _body({"stop_reason": "end_turn", "content": []}),
        "serviceTier": "flex",
    }
    with _stub(bedrock_client, "invoke_model", response, **params):
        bedrock_client.invoke_model(**params)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "flex"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_response_tier_on_metrics(
        metric_reader, (GEN_AI_CLIENT_INFERENCE_DURATION,), "flex"
    )


def test_invoke_model_response_service_tier_from_header(
    bedrock_client, instrument_no_content, span_exporter
) -> None:
    params = {"modelId": CLAUDE_MODEL_ID, "body": INVOKE_BODY}
    response = {
        "contentType": "application/json",
        "body": _body({"stop_reason": "end_turn", "content": []}),
        "ResponseMetadata": {
            "HTTPHeaders": {"X-Amzn-Bedrock-Service-Tier": "default"}
        },
    }
    with _stub(bedrock_client, "invoke_model", response, **params):
        bedrock_client.invoke_model(**params)

    (span,) = span_exporter.get_finished_spans()
    assert GEN_AI_REQUEST_SERVICE_TIER not in span.attributes
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


def test_invoke_model_stream_service_tier(
    bedrock_client, instrument_no_content, span_exporter, metric_reader
) -> None:
    _skip_without_service_tier(bedrock_client, "InvokeModelWithResponseStream")
    params = {
        "modelId": CLAUDE_MODEL_ID,
        "body": INVOKE_BODY,
        "serviceTier": "priority",
    }
    response = {"body": iter(INVOKE_STREAM_EVENTS), "serviceTier": "priority"}
    with _stub(
        bedrock_client, "invoke_model_with_response_stream", response, **params
    ):
        result = bedrock_client.invoke_model_with_response_stream(**params)
        assert list(result["body"]) == INVOKE_STREAM_EVENTS

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "priority"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "priority"
    _assert_response_tier_on_metrics(
        metric_reader,
        (
            GEN_AI_CLIENT_INFERENCE_DURATION,
            "gen_ai.client.inference.time_to_first_chunk",
            "gen_ai.client.inference.time_per_output_chunk",
        ),
        "priority",
    )


def test_invoke_model_stream_response_service_tier_from_header(
    bedrock_client, instrument_no_content, span_exporter, metric_reader
) -> None:
    params = {"modelId": CLAUDE_MODEL_ID, "body": INVOKE_BODY}
    response = {
        "body": iter(INVOKE_STREAM_EVENTS),
        "ResponseMetadata": {
            "HTTPHeaders": {"x-amzn-bedrock-service-tier": "default"}
        },
    }
    with _stub(
        bedrock_client, "invoke_model_with_response_stream", response, **params
    ):
        result = bedrock_client.invoke_model_with_response_stream(**params)
        assert list(result["body"]) == INVOKE_STREAM_EVENTS

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"
    _assert_response_tier_on_metrics(
        metric_reader,
        ("gen_ai.client.inference.time_to_first_chunk",),
        "default",
    )


class _AsyncEventStream:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._iter = iter(events)

    def close(self) -> None:
        pass

    def __aiter__(self) -> _AsyncEventStream:
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


@pytest.mark.asyncio
async def test_async_invoke_model_stream_response_service_tier(
    instrument_no_content, span_exporter, metric_reader
) -> None:
    session = aiobotocore.session.AioSession()
    async with session.create_client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    ) as client:
        params = {"modelId": CLAUDE_MODEL_ID, "body": INVOKE_BODY}
        response = {
            "body": _AsyncEventStream(INVOKE_STREAM_EVENTS),
            "ResponseMetadata": {
                "HTTPHeaders": {"x-amzn-bedrock-service-tier": "flex"}
            },
        }
        with _stub(
            client, "invoke_model_with_response_stream", response, **params
        ):
            result = await client.invoke_model_with_response_stream(**params)
            async for _ in result["body"]:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "flex"
    _assert_response_tier_on_metrics(
        metric_reader,
        ("gen_ai.client.inference.time_to_first_chunk",),
        "flex",
    )
