# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenAI Async Embeddings API instrumentation."""

import pytest
from openai import AsyncOpenAI, NotFoundError

from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_utils import (
    DEFAULT_EMBEDDING_MODEL,
    assert_all_attributes,
    assert_embedding_attributes,
)


@pytest.mark.asyncio
async def test_async_embeddings_no_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    """Test creating embeddings asynchronously with content capture disabled"""

    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for async embeddings"

    with vcr.use_cassette("test_async_embeddings_no_content.yaml"):
        response = await async_openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
        )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )

    # No logs should be emitted when content capture is disabled
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0


@pytest.mark.asyncio
async def test_async_embeddings_with_dimensions(
    span_exporter,
    metric_reader,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    """Test creating embeddings asynchronously with custom dimensions"""

    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for async embeddings with dimensions"
    dimensions = 512  # Using a smaller dimension than default

    with vcr.use_cassette("test_async_embeddings_with_dimensions.yaml"):
        response = await async_openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
            dimensions=dimensions,
        )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )

    # Verify dimensions attribute is set correctly
    assert (
        spans[0].attributes["gen_ai.embeddings.dimension.count"] == dimensions
    )

    # Verify actual embedding dimensions match the requested dimensions
    assert len(response.data[0].embedding) == dimensions


@pytest.mark.asyncio
async def test_async_embeddings_with_batch_input(
    span_exporter,
    metric_reader,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    """Test creating embeddings asynchronously with batch input"""

    latest_experimental_enabled = is_experimental_mode()

    input_texts = [
        "This is the first test string for async embeddings",
        "This is the second test string for async embeddings",
        "This is the third test string for async embeddings",
    ]

    with vcr.use_cassette("test_async_embeddings_with_batch_input.yaml"):
        response = await async_openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_texts,
        )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )

    # Content capture is enabled, but embeddings do not record input content
    recorded = str(dict(spans[0].attributes))
    for text in input_texts:
        assert text not in recorded
    assert "gen_ai.input.messages" not in spans[0].attributes

    # Verify results contain the same number of embeddings as input texts
    assert len(response.data) == len(input_texts)


@pytest.mark.asyncio
async def test_async_embeddings_event_only_records_no_input_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_event_only,
    vcr,
):
    """Test that event-only content capture emits no events for async embeddings"""
    input_texts = [
        "This is the first test string for async embeddings",
        "This is the second test string for async embeddings",
        "This is the third test string for async embeddings",
    ]

    with vcr.use_cassette("test_async_embeddings_with_batch_input.yaml"):
        await async_openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_texts,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    recorded = str(dict(spans[0].attributes))
    for text in input_texts:
        assert text not in recorded
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.asyncio
async def test_async_embeddings_error_handling(
    span_exporter, metric_reader, instrument_no_content, vcr
):
    """Test async embeddings error handling"""
    latest_experimental_enabled = is_experimental_mode()
    model_name = "non-existent-embedding-model"
    input_text = "This is a test for async embeddings with error"

    client = AsyncOpenAI()
    with vcr.use_cassette("test_async_embeddings_error_handling.yaml"):
        with pytest.raises(NotFoundError):
            await client.embeddings.create(
                model=model_name,
                input=input_text,
            )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        model_name,
        latest_experimental_enabled,
        operation_name="embeddings",
    )
    assert (
        "openai.NotFoundError"
        == spans[0].attributes[ErrorAttributes.ERROR_TYPE]
    )


@pytest.mark.parametrize("with_raw_response", [False, True])
@pytest.mark.asyncio
@pytest.mark.vcr()
async def test_async_embeddings_token_metrics(
    span_exporter,
    metric_reader,
    async_openai_client,
    instrument_no_content,
    vcr,
    with_raw_response,
):
    """Test that token usage metrics are correctly recorded for async embeddings"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for async embeddings token metrics"

    with vcr.use_cassette("test_async_embeddings_token_metrics.yaml"):
        if with_raw_response:
            raw_response = (
                await async_openai_client.embeddings.with_raw_response.create(
                    model=DEFAULT_EMBEDDING_MODEL,
                    input=input_text,
                )
            )
            # Headers-only caller: instrumentation must not have invoked SDK parse().
            assert raw_response.headers.get("content-type") is not None
            assert raw_response._parsed_by_type == {}
            response = raw_response.parse()
        else:
            response = await async_openai_client.embeddings.create(
                model=DEFAULT_EMBEDDING_MODEL,
                input=input_text,
            )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )
    if with_raw_response and latest_experimental_enabled:
        assert spans[0].attributes is not None
        assert (
            spans[0].attributes.get("gen_ai.embeddings.dimension.count")
            == 1536
        )

    # Verify metrics
    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics

    # Verify token usage metric
    token_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.embeddings.operation.input_tokens"
        ),
        None,
    )
    assert token_metric is not None

    (input_token_point,) = token_metric.data.data_points

    # Verify the token counts match what was reported in the response
    assert input_token_point.sum == response.usage.prompt_tokens


@pytest.mark.asyncio
async def test_async_embeddings_with_encoding_format(
    span_exporter,
    metric_reader,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    """Test creating embeddings with different encoding format"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for embeddings with encoding format"
    encoding_format = "base64"

    with vcr.use_cassette("test_async_embeddings_with_encoding_format.yaml"):
        response = await async_openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
            encoding_format=encoding_format,
        )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )

    # Verify encoding_format attribute is set correctly
    assert spans[0].attributes["gen_ai.request.encoding_formats"] == (
        encoding_format,
    )
    assert (
        GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT
        in spans[0].attributes
    )
    assert isinstance(response.data[0].embedding, str)


@pytest.mark.asyncio
async def test_async_embeddings_with_streaming_response_does_not_buffer_stream(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """Async with_streaming_response must not eagerly call parse() or buffer the stream."""
    input_text = "This is a test for async embeddings token metrics"

    with vcr.use_cassette("test_async_embeddings_token_metrics.yaml"):
        async with (
            async_openai_client.embeddings.with_streaming_response.create(
                model=DEFAULT_EMBEDDING_MODEL,
                input=input_text,
            ) as stream_response
        ):
            assert stream_response.http_response.is_stream_consumed is False
            response = await stream_response.parse()
            assert stream_response.http_response.is_stream_consumed is True
            assert len(response.data[0].embedding) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
