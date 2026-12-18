# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the duration and token usage metrics."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import httpx
import ollama
import pytest

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)

from .conftest import CHAT_MODEL, EMBEDDING_MODEL, HOST

MESSAGES = [{"role": "user", "content": "Say hello in three words."}]


def _metrics(metric_reader) -> dict[str, Any]:
    return {
        metric.name: metric
        for resource_metrics in metric_reader.get_metrics_data().resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


def _token_usage(metrics, operation="inference") -> dict[str, Any]:
    usage = {}
    for direction in (
        ("input", "output") if operation == "inference" else ("input",)
    ):
        (point,) = metrics[
            f"gen_ai.client.{operation}.operation.{direction}_tokens"
        ].data.data_points
        assert point.count == 1
        usage[direction] = point
    return usage


def test_chat_records_duration_and_token_usage(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        response = ollama.Client(host=HOST).chat(
            model=CHAT_MODEL, messages=MESSAGES
        )

    metrics = _metrics(metric_reader)
    (duration,) = metrics["gen_ai.client.inference.duration"].data.data_points
    assert duration.count == 1
    assert duration.sum > 0
    assert duration.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert duration.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "ollama"
    assert duration.attributes[GenAI.GEN_AI_REQUEST_MODEL] == CHAT_MODEL
    assert duration.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == response.model
    assert duration.attributes[server_attributes.SERVER_ADDRESS] == "localhost"
    assert duration.attributes[server_attributes.SERVER_PORT] == 11434
    assert error_attributes.ERROR_TYPE not in duration.attributes

    usage = _token_usage(metrics)
    assert usage["input"].sum == response.prompt_eval_count
    assert usage["output"].sum == response.eval_count


def test_chat_stream_records_token_usage_from_the_final_chunk(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        chunks = list(
            ollama.Client(host=HOST).chat(
                model=CHAT_MODEL, messages=MESSAGES, stream=True
            )
        )

    metrics = _metrics(metric_reader)
    (duration,) = metrics["gen_ai.client.inference.duration"].data.data_points
    assert duration.count == 1
    usage = _token_usage(metrics)
    assert usage["input"].sum == chunks[-1].prompt_eval_count
    assert usage["output"].sum == chunks[-1].eval_count


def test_chat_stream_chunk_timings_share_one_series(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        chunks = list(
            ollama.Client(host=HOST).chat(
                model=CHAT_MODEL, messages=MESSAGES, stream=True
            )
        )

    metrics = _metrics(metric_reader)
    (first_chunk,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    (per_chunk,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # The final done=True chunk is metadata-only and excluded from timing.
    output_chunks = [chunk for chunk in chunks if chunk.message.content]
    assert first_chunk.count == 1
    assert per_chunk.count == len(output_chunks) - 1
    assert per_chunk.attributes == first_chunk.attributes


def test_chat_error_records_duration_with_error_type(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette("test_chat_error_is_recorded_and_reraised.yaml"):
        with pytest.raises(ollama.ResponseError):
            ollama.Client(host=HOST).chat(
                model="no-such-model:1b", messages=MESSAGES
            )

    metrics = _metrics(metric_reader)
    (duration,) = metrics["gen_ai.client.inference.duration"].data.data_points
    assert duration.count == 1
    assert (
        duration.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )
    assert set(metrics) == {
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
    }
    usage = _token_usage(metrics)
    assert usage["input"].sum == 0
    assert usage["output"].sum == 0


def test_embed_records_duration_and_input_token_usage(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette("test_embed_records_an_embeddings_span.yaml"):
        response = ollama.Client(host=HOST).embed(
            model=EMBEDDING_MODEL, input=["OpenTelemetry", "Ollama embeddings"]
        )

    metrics = _metrics(metric_reader)
    (duration,) = metrics["gen_ai.client.embeddings.duration"].data.data_points
    assert duration.count == 1
    assert duration.attributes[GenAI.GEN_AI_OPERATION_NAME] == "embeddings"
    assert error_attributes.ERROR_TYPE not in duration.attributes

    usage = _token_usage(metrics, operation="embeddings")
    assert usage["input"].sum == response.prompt_eval_count


def test_embed_error_records_duration_with_error_type(
    instrument_no_content, metric_reader, vcr
):
    with vcr.use_cassette("test_embed_error_is_recorded_and_reraised.yaml"):
        with pytest.raises(ollama.ResponseError):
            ollama.Client(host=HOST).embed(
                model="no-such-model:1b",
                input=["OpenTelemetry", "Ollama embeddings"],
            )

    metrics = _metrics(metric_reader)
    (duration,) = metrics["gen_ai.client.embeddings.duration"].data.data_points
    assert (
        duration.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


def _ndjson_response(payloads: list[dict[str, Any]]) -> httpx.Response:
    body = "".join(json.dumps(item) + "\n" for item in payloads).encode()
    return httpx.Response(
        200, headers={"content-type": "application/x-ndjson"}, content=body
    )


def test_chat_stream_excludes_metadata_chunks_from_ttfc_and_tpoc(
    instrument_no_content, span_exporter, metric_reader
):
    payloads = [
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "Hello"},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": " world"},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 5,
            "eval_count": 2,
        },
    ]
    transport = httpx.MockTransport(lambda request: _ndjson_response(payloads))
    # start=100.0; 5 chunks at 100.1..100.5 -> qualifying outputs at idx 1
    # (100.2) and idx 3 (100.4); stop=101.0.
    clock = iter([100.0, 100.1, 100.2, 100.3, 100.4, 100.5, 101.0])
    client = ollama.Client(host=HOST, transport=transport)
    with patch("timeit.default_timer", side_effect=clock):
        chunks = list(
            client.chat(model=CHAT_MODEL, messages=MESSAGES, stream=True)
        )
    assert len(chunks) == len(payloads)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.2)

    metrics = _metrics(metric_reader)
    (ttfc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.2)
    (tpoc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    ].data.data_points
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.2)


@pytest.mark.skipif(
    "thinking" not in ollama.Message.model_fields,
    reason="Message.thinking is not available on this ollama version",
)
def test_chat_stream_counts_thinking_chunks_as_output(
    instrument_no_content, span_exporter, metric_reader
):
    payloads = [
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "", "thinking": "hmm"},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "Hello"},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
        },
    ]
    transport = httpx.MockTransport(lambda request: _ndjson_response(payloads))
    clock = iter([100.0, 100.1, 100.2, 100.5, 100.6, 101.0])
    client = ollama.Client(host=HOST, transport=transport)
    with patch("timeit.default_timer", side_effect=clock):
        list(client.chat(model=CHAT_MODEL, messages=MESSAGES, stream=True))

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.2)
    metrics = _metrics(metric_reader)
    (tpoc,) = metrics[
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    ].data.data_points
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_async_chat_stream_metadata_only_omits_ttfc_and_tpoc(
    instrument_no_content, span_exporter, metric_reader
):
    payloads = [
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": False,
        },
        {
            "model": CHAT_MODEL,
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 4,
            "eval_count": 0,
        },
    ]
    transport = httpx.MockTransport(lambda request: _ndjson_response(payloads))
    client = ollama.AsyncClient(host=HOST, transport=transport)
    stream = await client.chat(
        model=CHAT_MODEL, messages=MESSAGES, stream=True
    )
    chunks = [chunk async for chunk in stream]
    assert len(chunks) == 2

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK not in span.attributes

    metrics = _metrics(metric_reader)
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
        not in metrics
    )
    assert (
        gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
        not in metrics
    )
