# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenAI Embeddings API instrumentation."""

from unittest import mock

import pytest
from openai import (
    NOT_GIVEN,
    APIConnectionError,
    NotFoundError,
    OpenAI,
)
from openai._legacy_response import LegacyAPIResponse

try:
    import httpx2 as httpx
except ImportError:
    import httpx

try:
    from openai import not_given  # pylint: disable=no-name-in-module
except ImportError:
    not_given = NOT_GIVEN

from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_utils import (
    DEFAULT_EMBEDDING_MODEL,
    assert_all_attributes,
    assert_embedding_attributes,
)


def test_embeddings_no_content(
    span_exporter, log_exporter, openai_client, instrument_no_content, vcr
):
    """Test creating embeddings with content capture disabled"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for embeddings"

    with vcr.use_cassette("test_embeddings_no_content.yaml"):
        response = openai_client.embeddings.create(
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


def test_embeddings_with_dimensions(
    span_exporter, metric_reader, openai_client, instrument_no_content, vcr
):
    """Test creating embeddings with custom dimensions parameter"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for embeddings with dimensions"
    dimensions = 512  # Using a smaller dimension than default

    with vcr.use_cassette("test_embeddings_with_dimensions.yaml"):
        response = openai_client.embeddings.create(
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

    # Verify metrics
    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.embeddings.duration"
        ),
        None,
    )
    assert duration_metric is not None

    for point in duration_metric.data.data_points:
        assert "gen_ai.embeddings.dimension.count" not in point.attributes


def test_embeddings_with_batch_input(
    span_exporter, metric_reader, openai_client, instrument_with_content, vcr
):
    """Test creating embeddings with batch input (list of strings)"""
    latest_experimental_enabled = is_experimental_mode()

    input_texts = [
        "This is the first test string for embeddings",
        "This is the second test string for embeddings",
        "This is the third test string for embeddings",
    ]

    with vcr.use_cassette("test_embeddings_with_batch_input.yaml"):
        response = openai_client.embeddings.create(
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


def test_embeddings_event_only_records_no_input_content(
    span_exporter, log_exporter, openai_client, instrument_event_only, vcr
):
    """Test that event-only content capture emits no events for embeddings"""
    input_texts = [
        "This is the first test string for embeddings",
        "This is the second test string for embeddings",
        "This is the third test string for embeddings",
    ]

    with vcr.use_cassette("test_embeddings_with_batch_input.yaml"):
        openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_texts,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    recorded = str(dict(spans[0].attributes))
    for text in input_texts:
        assert text not in recorded
    assert len(log_exporter.get_finished_logs()) == 0


def test_embeddings_with_encoding_format(
    span_exporter, metric_reader, openai_client, instrument_no_content, vcr
):
    """Test creating embeddings with different encoding format"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for embeddings with encoding format"
    encoding_format = "base64"

    with vcr.use_cassette("test_embeddings_with_encoding_format.yaml"):
        response = openai_client.embeddings.create(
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


@pytest.mark.parametrize("not_given_value", [NOT_GIVEN, not_given])
def test_embeddings_with_not_given_values(
    span_exporter,
    metric_reader,
    openai_client,
    instrument_no_content,
    not_given_value,
    vcr,
):
    """Test creating embeddings with NOT_GIVEN and not_given values"""
    latest_experimental_enabled = is_experimental_mode()

    input_text = "This is a test for embeddings with encoding format"

    with vcr.use_cassette("test_embeddings_with_not_given_values.yaml"):
        response = openai_client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
            dimensions=not_given_value,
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

    assert "gen_ai.request.dimensions" not in spans[0].attributes


def test_embeddings_bad_endpoint(
    span_exporter, metric_reader, instrument_no_content, vcr
):
    """Test error handling for bad endpoint"""
    latest_experimental_enabled = is_experimental_mode()
    input_text = "This is a test for embeddings with bad endpoint"

    client = OpenAI(base_url="http://localhost:4242")

    with vcr.use_cassette("test_embeddings_bad_endpoint.yaml"):
        with pytest.raises(APIConnectionError):
            client.embeddings.create(
                model=DEFAULT_EMBEDDING_MODEL,
                input=input_text,
                timeout=0.1,
            )

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        operation_name="embeddings",
        server_address="localhost",
    )
    assert 4242 == spans[0].attributes[ServerAttributes.SERVER_PORT]
    assert (
        "openai.APIConnectionError"
        == spans[0].attributes[ErrorAttributes.ERROR_TYPE]
    )

    # Verify metrics
    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.embeddings.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert (
        duration_metric.data.data_points[0].attributes[
            ErrorAttributes.ERROR_TYPE
        ]
        == "openai.APIConnectionError"
    )


def test_embeddings_model_not_found(
    span_exporter, metric_reader, openai_client, instrument_no_content, vcr
):
    """Test error handling for non-existent model"""
    latest_experimental_enabled = is_experimental_mode()
    model_name = "non-existent-embedding-model"
    input_text = "This is a test for embeddings with bad model"

    with vcr.use_cassette("test_embeddings_model_not_found.yaml"):
        with pytest.raises(NotFoundError):
            openai_client.embeddings.create(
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

    # Verify metrics
    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.embeddings.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert (
        duration_metric.data.data_points[0].attributes[
            ErrorAttributes.ERROR_TYPE
        ]
        == "openai.NotFoundError"
    )


@pytest.mark.parametrize(
    "raw", [False, True], ids=["create", "with_raw_response"]
)
def test_embeddings_token_metrics(
    span_exporter,
    metric_reader,
    openai_client,
    instrument_no_content,
    vcr,
    raw,
):
    """Test that token usage metrics are correctly recorded"""

    latest_experimental_enabled = is_experimental_mode()

    input_text = "This is a test for embeddings token metrics"

    embeddings = openai_client.embeddings
    if raw:
        embeddings = embeddings.with_raw_response
    with vcr.use_cassette("test_embeddings_token_metrics.yaml"):
        response = embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
        )
    if raw:
        response = response.parse()

    # Verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_embedding_attributes(
        spans[0],
        DEFAULT_EMBEDDING_MODEL,
        latest_experimental_enabled,
        response,
    )

    # Verify metrics
    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics

    # Verify operation duration metric
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.embeddings.duration"
        ),
        None,
    )
    assert duration_metric is not None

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


@pytest.mark.parametrize(
    "cassette, extra_kwargs",
    [
        ("test_embeddings_no_content.yaml", {}),
        (
            "test_embeddings_with_encoding_format.yaml",
            {"encoding_format": "base64"},
        ),
    ],
    ids=["float", "base64"],
)
def test_embeddings_with_raw_response_without_parse(
    span_exporter,
    openai_client,
    instrument_no_content,
    vcr,
    cassette,
    extra_kwargs,
):
    """Recorded when the caller only reads headers, without running parse()."""
    with (
        vcr.use_cassette(cassette),
        mock.patch.object(LegacyAPIResponse, "parse", autospec=True) as parse,
    ):
        raw_response = openai_client.embeddings.with_raw_response.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input="This is a test for embeddings",
            **extra_kwargs,
        )
        assert raw_response.headers
    parse.assert_not_called()

    (span,) = span_exporter.get_finished_spans()
    assert_embedding_attributes(
        span,
        DEFAULT_EMBEDDING_MODEL,
        is_experimental_mode(),
        raw_response.parse(),
    )
    # The helper skips the dimension check when the attribute is missing.
    assert (
        span.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT]
        == 1536
    )


def test_embeddings_with_raw_response_null_data(
    span_exporter, instrument_no_content
):
    """A null ``data`` must not drop the model and token usage."""
    body = {
        "object": "list",
        "data": None,
        "model": DEFAULT_EMBEDDING_MODEL,
        "usage": {"prompt_tokens": 7, "total_tokens": 7},
    }
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=body)
    )
    with httpx.Client(transport=transport) as http_client:
        OpenAI(
            api_key="test", http_client=http_client
        ).embeddings.with_raw_response.create(
            model=DEFAULT_EMBEDDING_MODEL, input="test"
        )

    (span,) = span_exporter.get_finished_spans()
    attributes = span.attributes
    assert (
        attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == DEFAULT_EMBEDDING_MODEL
    )
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT not in attributes


def test_embeddings_with_streaming_response_does_not_buffer_stream(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """Sync with_streaming_response must not eagerly call parse() or buffer the stream."""
    input_text = "This is a test for embeddings token metrics"

    with vcr.use_cassette("test_embeddings_token_metrics.yaml"):
        with openai_client.embeddings.with_streaming_response.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=input_text,
        ) as stream_response:
            assert stream_response.http_response.is_stream_consumed is False
            response = stream_response.parse()
            assert stream_response.http_response.is_stream_consumed is True
            assert len(response.data[0].embedding) > 0

    (span,) = span_exporter.get_finished_spans()
    # Response telemetry is unset for with_streaming_response (see #1329).
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert (
        GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT
        not in span.attributes
    )
