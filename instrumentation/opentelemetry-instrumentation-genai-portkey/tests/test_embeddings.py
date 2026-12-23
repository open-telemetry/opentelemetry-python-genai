# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Portkey AI embeddings instrumentation."""

from __future__ import annotations

import array
import asyncio
import base64
import inspect
from typing import Any

import httpx
import portkey_ai
import pytest
from portkey_ai.api_resources.apis.embeddings import Embeddings

from opentelemetry import context as context_api
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.trace import SpanKind, StatusCode, get_current_span
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import CLIENT_EMBEDDING_CONTEXT_KEY

from ._http_fake import json_response, patch_transport

_SUPPORTS_ASYNC = hasattr(portkey_ai, "AsyncPortkey")
_SUPPORTS_EMBEDDING_PARAMS = (
    "dimensions" in inspect.signature(Embeddings.create).parameters
)
_DEFAULT_MODEL = (
    inspect.signature(Embeddings.create).parameters["model"].default
)


def _embedding_body(
    *,
    model: str | None = "text-embedding-3-small",
    embedding: list[float] | str | None = None,
    usage: dict[str, object] | None = None,
    include_data: bool = True,
) -> dict[str, object]:
    body: dict[str, object] = {"object": "list"}
    if model is not None:
        body["model"] = model
    if include_data:
        vec: list[float] | str = (
            [0.1, 0.2, 0.3, 0.4] if embedding is None else embedding
        )
        body["data"] = [{"object": "embedding", "index": 0, "embedding": vec}]
    if usage is not None:
        body["usage"] = usage
    return body


def _make_client(
    *,
    asynchronous: bool = False,
    provider: str | None = "openai",
    base_url: str = "https://portkey.test:8443/v1",
) -> Any:
    client_cls = (
        getattr(portkey_ai, "AsyncPortkey")
        if asynchronous
        else portkey_ai.Portkey
    )
    kwargs: dict[str, object] = {
        "api_key": "test-key",
        "base_url": base_url,
    }
    if provider is not None:
        kwargs["provider"] = provider
    return client_cls(**kwargs)


def _metric_points(
    metric_reader: InMemoryMetricReader,
) -> dict[str, list[Any]]:
    data = metric_reader.get_metrics_data()
    if data is None:
        return {}
    points: dict[str, list[Any]] = {}
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                points.setdefault(metric.name, []).extend(
                    metric.data.data_points
                )
    return points


@pytest.mark.parametrize(
    "asynchronous",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not _SUPPORTS_ASYNC,
                reason="AsyncPortkey is unavailable in this SDK version",
            ),
        ),
    ],
    ids=["sync", "async"],
)
@pytest.mark.asyncio
async def test_embeddings_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    log_exporter: InMemoryLogRecordExporter,
    asynchronous: bool,
) -> None:
    seen_context_data: list[object] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_context_data.append(
            context_api.get_value(CLIENT_EMBEDDING_CONTEXT_KEY)
        )
        return json_response(
            request,
            _embedding_body(
                model="text-embedding-3-small-2025",
                embedding=[0.1, 0.2, 0.3, 0.4, 0.5],
                usage={"prompt_tokens": 12, "total_tokens": 12},
            ),
        )

    patch_transport(monkeypatch, respond)
    client = _make_client(asynchronous=asynchronous, provider="openai")

    create_kwargs: dict[str, object] = {
        "input": "hello world",
        "model": "text-embedding-3-small",
    }
    if _SUPPORTS_EMBEDDING_PARAMS:
        create_kwargs["encoding_format"] = "float"

    result = client.embeddings.create(**create_kwargs)
    if asynchronous:
        result = await result

    # Return value preserved and span/context detached after return.
    assert result is not None
    assert not get_current_span().is_recording()
    assert context_api.get_value(CLIENT_EMBEDDING_CONTEXT_KEY) is None
    assert len(seen_context_data) == 1
    assert seen_context_data[0] is not None

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "embeddings text-embedding-3-small"
    assert span.kind == SpanKind.CLIENT
    assert span.status.status_code == StatusCode.UNSET

    attrs = span.attributes
    assert attrs is not None
    assert (
        attrs[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.EMBEDDINGS.value
    )
    assert attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"
    assert (
        attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "text-embedding-3-small"
    )
    assert (
        attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "text-embedding-3-small-2025"
    )
    assert attrs[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT] == 5
    assert isinstance(
        attrs[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT], int
    )
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert isinstance(attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], int)
    assert attrs[server_attributes.SERVER_ADDRESS] == "portkey.test"
    assert attrs[server_attributes.SERVER_PORT] == 8443
    if _SUPPORTS_EMBEDDING_PARAMS:
        assert attrs[GenAIAttributes.GEN_AI_REQUEST_ENCODING_FORMATS] == (
            "float",
        )

    assert len(log_exporter.get_finished_logs()) == 0

    metrics = _metric_points(metric_reader)
    (duration,) = metrics["gen_ai.client.embeddings.duration"]
    assert duration.count == 1
    assert duration.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == (
        "embeddings"
    )
    assert duration.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == (
        "openai"
    )
    assert duration.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == (
        "text-embedding-3-small"
    )
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == (
        "text-embedding-3-small-2025"
    )
    assert duration.attributes[server_attributes.SERVER_ADDRESS] == (
        "portkey.test"
    )
    assert duration.attributes[server_attributes.SERVER_PORT] == 8443

    (tokens,) = metrics["gen_ai.client.embeddings.operation.input_tokens"]
    assert tokens.count == 1
    assert tokens.sum == 12
    assert tokens.attributes == duration.attributes


def test_embeddings_default_model_and_provider_mapping(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    patch_transport(
        monkeypatch,
        lambda req: json_response(
            req,
            _embedding_body(
                model="gemini-embedding-001",
                usage={"prompt_tokens": 4, "total_tokens": 4},
            ),
        ),
    )

    client_google = _make_client(
        provider="google", base_url="https://api.portkey.ai/v1"
    )
    client_google.embeddings.create(input="hello")

    client_default = _make_client(
        provider=None, base_url="https://api.portkey.ai/v1"
    )
    client_default.embeddings.create(
        input="hello", model="text-embedding-3-small"
    )

    span_google, span_default = span_exporter.get_finished_spans()
    assert span_google.attributes is not None
    assert (
        span_google.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value
    )
    assert (
        span_google.attributes[server_attributes.SERVER_ADDRESS]
        == "api.portkey.ai"
    )
    assert server_attributes.SERVER_PORT not in span_google.attributes
    if isinstance(_DEFAULT_MODEL, str):
        assert span_google.name == f"embeddings {_DEFAULT_MODEL}"
        assert (
            span_google.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
            == _DEFAULT_MODEL
        )
    else:
        assert span_google.name == "embeddings"
        assert (
            GenAIAttributes.GEN_AI_REQUEST_MODEL not in span_google.attributes
        )

    assert span_default.attributes is not None
    assert (
        span_default.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == "unknown"
    )

    metrics = _metric_points(metric_reader)
    for metric_name in (
        "gen_ai.client.embeddings.duration",
        "gen_ai.client.embeddings.operation.input_tokens",
    ):
        providers = {
            dp.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
            for dp in metrics[metric_name]
        }
        assert providers == {
            GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value,
            "unknown",
        }


@pytest.mark.skipif(
    not _SUPPORTS_EMBEDDING_PARAMS,
    reason="dimensions/encoding_format are unavailable in this SDK version",
)
def test_embeddings_base64_and_dimensions(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
) -> None:
    encoded = base64.b64encode(
        array.array("f", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).tobytes()
    ).decode("ascii")
    responses = iter(
        [
            _embedding_body(
                embedding=encoded,
                usage={"prompt_tokens": 6, "total_tokens": 6},
            ),
            # Malformed base64 falls back to requested dimensions without raising.
            _embedding_body(
                embedding="not-valid-base64!!!",
                usage={"prompt_tokens": 6, "total_tokens": 6},
            ),
            # Empty data falls back to requested dimensions.
            _embedding_body(
                include_data=False,
                usage={"prompt_tokens": 0, "total_tokens": 0},
            ),
        ]
    )
    patch_transport(
        monkeypatch, lambda req: json_response(req, next(responses))
    )

    client = _make_client(provider="openai")
    # Omit ``dimensions`` so dimension_count must come from base64 decoding.
    client.embeddings.create(
        input="hello",
        model="text-embedding-3-small",
        encoding_format="base64",
    )
    client.embeddings.create(
        input="hello",
        model="text-embedding-3-small",
        dimensions=128,
        encoding_format="base64",
    )
    client.embeddings.create(
        input="hello",
        model="text-embedding-3-small",
        dimensions=256,
    )

    span_b64, span_bad_b64, span_zero = span_exporter.get_finished_spans()
    assert span_b64.attributes is not None
    assert (
        span_b64.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT]
        == 6
    )
    assert span_b64.attributes[
        GenAIAttributes.GEN_AI_REQUEST_ENCODING_FORMATS
    ] == ("base64",)

    assert span_bad_b64.attributes is not None
    assert (
        span_bad_b64.attributes[
            GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT
        ]
        == 128
    )

    assert span_zero.attributes is not None
    assert (
        span_zero.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT]
        == 256
    )
    assert span_zero.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0


def test_embeddings_usage_total_tokens_fallback(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    responses = iter(
        [
            _embedding_body(usage={"total_tokens": 9}),
            # Portkey's Google embed transform returns -1 sentinel token counts.
            _embedding_body(usage={"prompt_tokens": -1, "total_tokens": -1}),
        ]
    )
    patch_transport(
        monkeypatch, lambda req: json_response(req, next(responses))
    )
    client = _make_client(provider="openai")
    client.embeddings.create(input="hello", model="text-embedding-3-small")
    client.embeddings.create(input="hello", model="gemini-embedding-001")

    span_fallback, span_negative = span_exporter.get_finished_spans()
    assert span_fallback.attributes is not None
    assert (
        span_fallback.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == 9
    )
    assert span_negative.attributes is not None
    assert (
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
        not in span_negative.attributes
    )

    metrics = _metric_points(metric_reader)
    by_model = {
        dp.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]: dp
        for dp in metrics["gen_ai.client.embeddings.operation.input_tokens"]
    }
    assert by_model["text-embedding-3-small"].sum == 9
    assert by_model["gemini-embedding-001"].sum == 0


@pytest.mark.parametrize(
    "asynchronous",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not _SUPPORTS_ASYNC,
                reason="AsyncPortkey is unavailable in this SDK version",
            ),
        ),
    ],
    ids=["sync", "async"],
)
@pytest.mark.asyncio
async def test_embeddings_provider_error(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    log_exporter: InMemoryLogRecordExporter,
    asynchronous: bool,
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    patch_transport(monkeypatch, fail)
    client = _make_client(asynchronous=asynchronous, provider="openai")

    with pytest.raises(Exception) as exc_info:
        result = client.embeddings.create(
            input="hello", model="text-embedding-3-small"
        )
        if asynchronous:
            await result

    assert not get_current_span().is_recording()
    assert context_api.get_value(CLIENT_EMBEDDING_CONTEXT_KEY) is None

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    exc_type = type(exc_info.value)
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"{exc_type.__module__}.{exc_type.__qualname__}"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    assert (
        logs[0].log_record.event_name == "gen_ai.client.embeddings.exception"
    )


@pytest.mark.skipif(
    not _SUPPORTS_ASYNC,
    reason="AsyncPortkey is unavailable in this SDK version",
)
@pytest.mark.asyncio
async def test_async_embeddings_cancellation_finalizes_span(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    log_exporter: InMemoryLogRecordExporter,
) -> None:
    def cancel(_request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError()

    patch_transport(monkeypatch, cancel)
    client = _make_client(asynchronous=True, provider="openai")

    with pytest.raises(asyncio.CancelledError):
        await client.embeddings.create(
            input="hello", model="text-embedding-3-small"
        )

    assert not get_current_span().is_recording()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"{asyncio.CancelledError.__module__}.{asyncio.CancelledError.__qualname__}"
    )
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.skipif(
    not _SUPPORTS_ASYNC,
    reason="AsyncPortkey is unavailable in this SDK version",
)
@pytest.mark.asyncio
async def test_async_embeddings_concurrent_calls_do_not_nest(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
) -> None:
    patch_transport(
        monkeypatch,
        lambda req: json_response(
            req,
            _embedding_body(usage={"prompt_tokens": 5, "total_tokens": 5}),
        ),
    )
    client = _make_client(asynchronous=True, provider="openai")

    coro1 = client.embeddings.create(
        input="first", model="text-embedding-3-small"
    )
    coro2 = client.embeddings.create(
        input="second", model="text-embedding-3-small"
    )
    # Creating coroutines must not start or attach spans before awaiting.
    assert not get_current_span().is_recording()
    assert len(span_exporter.get_finished_spans()) == 0

    await asyncio.gather(coro1, coro2)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert all(span.parent is None for span in spans)


def test_embeddings_suppressed_under_outer_embedding_context(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    tracer_provider: Any,
    meter_provider: Any,
    logger_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    patch_transport(
        monkeypatch,
        lambda req: json_response(
            req,
            _embedding_body(
                model="text-embedding-3-small-2025",
                embedding=[0.1, 0.2, 0.3],
                usage={"prompt_tokens": 7, "total_tokens": 7},
            ),
        ),
    )

    outer_handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    client = _make_client(provider="openai")
    with outer_handler.embedding(
        "outer-provider", request_model="text-embedding-3-small"
    ):
        client.embeddings.create(input="hello", model="text-embedding-3-small")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == (
        "outer-provider"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "text-embedding-3-small-2025"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT] == 3
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7


def test_embeddings_uninstrumented_emits_no_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    uninstrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    patch_transport(
        monkeypatch,
        lambda req: json_response(
            req,
            _embedding_body(usage={"prompt_tokens": 5, "total_tokens": 5}),
        ),
    )
    client = _make_client(provider="openai")
    result = client.embeddings.create(
        input="hello", model="text-embedding-3-small"
    )
    assert result is not None
    assert len(span_exporter.get_finished_spans()) == 0
    assert _metric_points(metric_reader) == {}
