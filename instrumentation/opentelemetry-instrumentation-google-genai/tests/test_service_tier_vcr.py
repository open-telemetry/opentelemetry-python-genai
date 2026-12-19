# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# Unlike test_service_tier.py, these replay cassettes so they also run on SDKs
# that only expose the tier through extra_body and the response header.

from __future__ import annotations

from collections.abc import Iterator

import pytest
from google.genai import Client, types

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument

_MODEL = "gemini-2.5-flash"
_API_KEY = "test_google_genai_api_key"
_EXTRA_BODY = {"serviceTier": "flex"}


@pytest.fixture
def instrumented(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
) -> Iterator[None]:
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        yield


def _assert_tiers(
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    *,
    streaming: bool,
) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes.get("gen_ai.request.service_tier") == "flex"
    assert span.attributes.get("gen_ai.response.service_tier") == "flex"

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    tiers = {
        metric.name: {
            (point.attributes or {}).get("gen_ai.response.service_tier")
            for point in metric.data.data_points
        }
        for resource_metrics in metrics_data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }
    assert "gen_ai.client.inference.duration" in tiers
    assert (
        "gen_ai.client.inference.time_to_first_chunk" in tiers
    ) is streaming
    for name, values in tiers.items():
        assert values == {"flex"}, name


def test_generate_content_config_extra_body_and_header(
    instrumented: None,
    vcr,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = Client(api_key=_API_KEY, vertexai=False)
    with vcr.use_cassette("service_tier_extra_body.yaml"):
        client.models.generate_content(
            model=_MODEL,
            contents="Say this is a test",
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(extra_body=_EXTRA_BODY)
            ),
        )

    _assert_tiers(span_exporter, metric_reader, streaming=False)


def test_generate_content_stream_client_extra_body_and_header(
    instrumented: None,
    vcr,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = Client(
        api_key=_API_KEY,
        vertexai=False,
        http_options=types.HttpOptions(extra_body=_EXTRA_BODY),
    )
    with vcr.use_cassette("service_tier_extra_body_stream.yaml"):
        for _ in client.models.generate_content_stream(
            model=_MODEL, contents="Say this is a test"
        ):
            pass

    _assert_tiers(span_exporter, metric_reader, streaming=True)
