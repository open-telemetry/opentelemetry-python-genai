# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for DSPy Embedder instrumentation."""

from __future__ import annotations

import copy
import importlib.util
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import dspy
import dspy.clients.embedding
import pytest
from tests.conftest import MockServer

from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler

_USES_LITELLM_EMBEDDER = hasattr(dspy.clients.embedding, "_get_litellm")


def _custom_embed_fn(texts: list[str], **kwargs: Any) -> list[list[float]]:
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def test_sync_embedder_custom_callable_batch(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        embedder = dspy.Embedder(_custom_embed_fn, caching=False)
        result = embedder(["hello", "world"])
        assert result.shape == (2, 4)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "embeddings"
    assert span.status.status_code == StatusCode.UNSET

    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "embeddings"
    assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == "unknown"
    assert GenAI.GEN_AI_REQUEST_MODEL not in attrs
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 4
    assert isinstance(attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT), int)

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names = [
        m.name
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    ]
    assert "gen_ai.client.embeddings.duration" in metric_names


def test_sync_embedder_single_string_input(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_custom_embed_fn, caching=False)
        result = embedder("hello")
        assert result.shape == (4,)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes or {}
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 4


@pytest.mark.anyio
async def test_async_embedder_custom_callable(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    class _EncoderModel:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"

        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [[0.5, 0.6, 0.7] for _ in texts]

    encoder = _EncoderModel()

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(encoder.encode, caching=False)
        result = await embedder.acall(["first", "second"])
        assert result.shape == (2, 3)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "embeddings sentence-transformers/all-MiniLM-L6-v2"
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "embeddings"
    assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == "unknown"
    assert (
        attrs.get(GenAI.GEN_AI_REQUEST_MODEL)
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 3


def _configure_sync_hosted_embedder(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[str, str, int, str, tuple[int, int]]:
    if _USES_LITELLM_EMBEDDER:

        def _fake_embedding(
            model: str, input: list[str], **kwargs: Any
        ) -> SimpleNamespace:
            return SimpleNamespace(
                model="text-embedding-3-small-2024",
                data=[{"embedding": [0.1, 0.2, 0.3, 0.4, 0.5]} for _ in input],
                usage=SimpleNamespace(prompt_tokens=len(input) * 3),
            )

        fake_litellm = SimpleNamespace(
            cache=None,
            embedding=MagicMock(side_effect=_fake_embedding),
        )
        monkeypatch.setattr(
            dspy.clients.embedding,
            "_get_litellm",
            lambda: fake_litellm,
            raising=False,
        )
        monkeypatch.setattr(
            dspy.clients.embedding,
            "litellm",
            fake_litellm,
            raising=False,
        )
        return (
            "https://api.example.com:8443/v1",
            "api.example.com",
            8443,
            "text-embedding-3-small-2024",
            (6, 3),
        )
    return (
        mock_server.url,
        "127.0.0.1",
        mock_server.port,
        "text-embedding-3-small",
        (16, 8),
    )


def test_sync_embedder_hosted_model(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        api_base,
        expected_address,
        expected_port,
        expected_response_model,
        expected_tokens,
    ) = _configure_sync_hosted_embedder(mock_server, monkeypatch)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            "openai/text-embedding-3-small",
            batch_size=2,
            caching=False,
            dimensions=5,
            encoding_format="float",
            api_base=api_base,
            api_key="local-test-key",
        )
        result = embedder(["one", "two", "three"])
        assert result.shape == (3, 5)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    for span, expected_input_tokens in zip(
        spans, expected_tokens, strict=True
    ):
        assert span.name == "embeddings text-embedding-3-small"
        attrs = span.attributes or {}
        assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "embeddings"
        assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == "openai"
        assert (
            attrs.get(GenAI.GEN_AI_REQUEST_MODEL) == "text-embedding-3-small"
        )
        assert (
            attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == expected_response_model
        )
        assert attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == (
            expected_input_tokens
        )
        assert type(attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS)) is int
        assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 5
        assert attrs.get(GenAI.GEN_AI_REQUEST_ENCODING_FORMATS) == ("float",)
        assert attrs.get(server_attributes.SERVER_ADDRESS) == expected_address
        assert attrs.get(server_attributes.SERVER_PORT) == expected_port

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names = [
        m.name
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    ]
    assert "gen_ai.client.embeddings.duration" in metric_names
    assert "gen_ai.client.embeddings.operation.input_tokens" in metric_names


@pytest.mark.anyio
async def test_async_embedder_hosted_model(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if _USES_LITELLM_EMBEDDER:

        async def _fake_aembedding(
            model: str, input: list[str], **kwargs: Any
        ) -> SimpleNamespace:
            return SimpleNamespace(
                model="embed-english-v3.0",
                data=[{"embedding": [0.1, 0.2]} for _ in input],
                usage={"prompt_tokens": 7},
            )

        fake_litellm = SimpleNamespace(
            cache=None,
            aembedding=AsyncMock(side_effect=_fake_aembedding),
        )
        monkeypatch.setattr(
            dspy.clients.embedding,
            "_get_litellm",
            lambda: fake_litellm,
            raising=False,
        )
        monkeypatch.setattr(
            dspy.clients.embedding,
            "litellm",
            fake_litellm,
            raising=False,
        )
        model_id = "cohere/embed-english-v3.0"
        embedder_kwargs: dict[str, Any] = {}
        expected_provider = "cohere"
        expected_model = "embed-english-v3.0"
        expected_tokens = 7
    else:
        model_id = "azure/my-embed-deployment"
        embedder_kwargs = {
            "azure_endpoint": mock_server.base_url,
            "api_version": "2024-02-01",
            "api_key": "local-test-key",
            "dimensions": 2,
        }
        expected_provider = "azure.ai.openai"
        expected_model = "my-embed-deployment"
        expected_tokens = 8

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            model_id,
            caching=False,
            **embedder_kwargs,
        )
        result = await embedder.acall(["async text"])
        assert result.shape == (1, 2)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == f"embeddings {expected_model}"
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == expected_provider
    assert attrs.get(GenAI.GEN_AI_REQUEST_MODEL) == expected_model
    assert attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == expected_model
    assert attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == expected_tokens
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 2
    if not _USES_LITELLM_EMBEDDER:
        assert attrs.get(server_attributes.SERVER_ADDRESS) == "127.0.0.1"
        assert attrs.get(server_attributes.SERVER_PORT) == mock_server.port


@pytest.mark.skipif(
    _USES_LITELLM_EMBEDDER and importlib.util.find_spec("litellm") is None,
    reason="requires litellm",
)
@pytest.mark.parametrize(
    ("model", "extra_kwargs"),
    [
        pytest.param(
            "mistral-embed",
            {"custom_llm_provider": "mistral"}
            if _USES_LITELLM_EMBEDDER
            else {},
            id="model_prefix",
        ),
        pytest.param(
            "mistral/mistral-embed",
            {},
            marks=pytest.mark.skipif(
                not _USES_LITELLM_EMBEDDER,
                reason="requires LiteLLM-backed DSPy Embedder (<3.5)",
            ),
            id="mistral_provider",
        ),
        pytest.param(
            "mistral_ai/mistral-embed",
            {"custom_llm_provider": "mistral"},
            marks=pytest.mark.skipif(
                not _USES_LITELLM_EMBEDDER,
                reason="requires LiteLLM-backed DSPy Embedder (<3.5)",
            ),
            id="legacy_mistral_ai_provider",
        ),
    ],
)
def test_sync_embedder_mistral_provider(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    model: str,
    extra_kwargs: dict[str, Any],
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            model,
            caching=False,
            api_base=f"{mock_server.base_url}/mistral/v1",
            api_key="local-test-key",
            **extra_kwargs,
        )
        result = embedder(["hello"])
        assert result.shape == (1, 256)

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "embeddings mistral-embed"
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "embeddings"
    assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == "mistral"
    assert attrs.get(GenAI.GEN_AI_REQUEST_MODEL) == "mistral-embed"
    assert attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 8
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 256


def test_sync_embedder_error_records_failure(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    def _failing_embedder(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding service failed")

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_failing_embedder, caching=False)
        with pytest.raises(RuntimeError, match="embedding service failed"):
            embedder(["hello"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "RuntimeError"


@pytest.mark.anyio
async def test_async_embedder_error_records_failure(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    def _failing_embedder(texts: list[str]) -> list[list[float]]:
        raise ConnectionError("async embedding network error")

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_failing_embedder, caching=False)
        with pytest.raises(
            ConnectionError, match="async embedding network error"
        ):
            await embedder.acall(["hello"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "ConnectionError"


def test_embedder_copy_and_deepcopy(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_custom_embed_fn, caching=False)
        copied = copy.copy(embedder)
        deep_copied = copy.deepcopy(embedder)
        assert copied("hello").shape == (4,)
        assert deep_copied("world").shape == (4,)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2


def test_embedder_constructor_kwargs(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            _custom_embed_fn,
            caching=False,
            api_base="https://init.example.com:8443",
            encoding_format="base64",
        )
        embedder("hello")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes or {}
    assert attrs.get(server_attributes.SERVER_ADDRESS) == "init.example.com"
    assert attrs.get(server_attributes.SERVER_PORT) == 8443
    assert attrs.get(GenAI.GEN_AI_REQUEST_ENCODING_FORMATS) == ("base64",)


def test_sync_embedder_cache_hit_skips_span(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_custom_embed_fn, caching=True)
        res1 = embedder(["alpha", "beta"])
        assert res1.shape == (2, 4)
        assert len(span_exporter.get_finished_spans()) == 1

        res2 = embedder(["alpha", "beta"])
        assert res2.shape == (2, 4)
        # Cache hit skips model call and emits no span
        assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.anyio
async def test_async_embedder_cache_hit_skips_span(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_custom_embed_fn, caching=True)
        res1 = await embedder.acall(["gamma"])
        assert res1.shape == (1, 4)
        assert len(span_exporter.get_finished_spans()) == 1

        res2 = await embedder.acall(["gamma"])
        assert res2.shape == (1, 4)
        # Cache hit skips model call and emits no span
        assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.anyio
async def test_async_embedder_multiple_batches(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_custom_embed_fn, batch_size=2, caching=False)
        res = await embedder.acall(["a", "b", "c"])
        assert res.shape == (3, 4)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2


def test_nested_embedding_invocation_suppression(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        handler = TelemetryHandler(
            instrumentation_scope_name="test",
            instrumentation_scope_version="1.0",
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        )
        embedder = dspy.Embedder(_custom_embed_fn, caching=False)
        with handler.embedding(provider="test", request_model="parent_model"):
            embedder(["hello"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "embeddings parent_model"


class _SentenceTransformerLike:
    """Like SentenceTransformer: no `model_name` attribute."""

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(_SentenceTransformerLike().encode, id="bound_method"),
        pytest.param(_custom_embed_fn, id="function"),
        pytest.param(lambda texts, **kw: [[0.1] for _ in texts], id="lambda"),
    ],
)
def test_callable_without_model_name_has_no_request_model(
    model: Any,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        dspy.Embedder(model, caching=False)(["hello"])

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "embeddings"
    assert GenAI.GEN_AI_REQUEST_MODEL not in (span.attributes or {})
    assert (span.attributes or {}).get(GenAI.GEN_AI_PROVIDER_NAME) == "unknown"


def test_sync_embedder_preserves_requested_dimensions_when_result_unextractable(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            lambda texts, **kw: [], caching=False, dimensions=256
        )
        embedder(["hello"])

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 256


@pytest.mark.anyio
async def test_async_embedder_preserves_requested_dimensions_when_result_unextractable(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            lambda texts, **kw: [], caching=False, dimensions=256
        )
        await embedder.acall(["hello"])

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 256


def test_sync_embedder_uncached_repeats_and_uninstrument(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()
    calls = 0

    def _counting_embed(texts: list[str], **kwargs: Any) -> list[list[float]]:
        nonlocal calls
        calls += 1
        return [[0.1, 0.2] for _ in texts]

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_counting_embed, caching=False)
        embedder(["same"])
        embedder(["same"])
        assert calls == 2
        assert len(span_exporter.get_finished_spans()) == 2

    span_exporter.clear()
    embedder(["same"])
    assert calls == 3
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.anyio
async def test_async_embedder_uncached_repeats_and_uninstrument(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()
    calls = 0

    def _counting_embed(texts: list[str], **kwargs: Any) -> list[list[float]]:
        nonlocal calls
        calls += 1
        return [[0.1, 0.2] for _ in texts]

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(_counting_embed, caching=False)
        await embedder.acall(["same"])
        await embedder.acall(["same"])
        assert calls == 2
        assert len(span_exporter.get_finished_spans()) == 2

    span_exporter.clear()
    await embedder.acall(["same"])
    assert calls == 3
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_embedder_nested_hosted_batches_preserve_separate_spans(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    (
        api_base,
        _expected_address,
        _expected_port,
        expected_response_model,
        expected_tokens,
    ) = _configure_sync_hosted_embedder(mock_server, monkeypatch)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        inner = dspy.Embedder(
            "openai/text-embedding-3-small",
            batch_size=2,
            caching=False,
            dimensions=5,
            api_base=api_base,
            api_key="local-test-key",
        )

        def _nested_embed(texts: list[str], **kwargs: Any) -> Any:
            from opentelemetry import context as otel_context

            ctx_token = otel_context.attach(otel_context.Context())
            try:
                return inner(texts)
            finally:
                otel_context.detach(ctx_token)

        outer = dspy.Embedder(_nested_embed, caching=False)
        if use_async:
            result = await outer.acall(["one", "two", "three"])
        else:
            result = outer(["one", "two", "three"])
        assert result.shape == (3, 5)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3

    inner_spans = [
        s for s in spans if s.name == "embeddings text-embedding-3-small"
    ]
    outer_spans = [s for s in spans if s.name == "embeddings"]
    assert len(inner_spans) == 2
    assert len(outer_spans) == 1

    outer_span = outer_spans[0]
    outer_attrs = outer_span.attributes or {}
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in outer_attrs
    assert GenAI.GEN_AI_RESPONSE_MODEL not in outer_attrs

    for inner_span, tokens in zip(inner_spans, expected_tokens, strict=True):
        inner_attrs = inner_span.attributes or {}
        assert (
            inner_attrs.get(GenAI.GEN_AI_RESPONSE_MODEL)
            == expected_response_model
        )
        assert inner_attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == tokens


@pytest.mark.skipif(
    _USES_LITELLM_EMBEDDER, reason="requires DSPy 3.5+ OpenAI SDK embedder"
)
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_hosted_embedder_suppresses_inner_sdk_embedding(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings

    sdk_handler = TelemetryHandler(
        instrumentation_scope_name="test.openai.sdk",
        instrumentation_scope_version="1.0",
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    sdk_calls = 0

    if use_async:
        orig_async_create = AsyncEmbeddings.create

        async def _spy_async_create(
            self: Any, *args: Any, **kwargs: Any
        ) -> Any:
            nonlocal sdk_calls
            sdk_calls += 1
            with sdk_handler.embedding(
                provider="openai",
                request_model=str(kwargs.get("model")),
            ):
                return await orig_async_create(self, *args, **kwargs)

        monkeypatch.setattr(AsyncEmbeddings, "create", _spy_async_create)
    else:
        orig_sync_create = Embeddings.create

        def _spy_sync_create(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal sdk_calls
            sdk_calls += 1
            with sdk_handler.embedding(
                provider="openai",
                request_model=str(kwargs.get("model")),
            ):
                return orig_sync_create(self, *args, **kwargs)

        monkeypatch.setattr(Embeddings, "create", _spy_sync_create)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            "openai/text-embedding-3-small",
            caching=False,
            dimensions=5,
            api_base=mock_server.url,
            api_key="local-test-key",
        )
        if use_async:
            result = await embedder.acall(["hello"])
        else:
            result = embedder(["hello"])
        assert result.shape == (1, 5)

    assert sdk_calls == 1
    (span,) = span_exporter.get_finished_spans()
    assert span.instrumentation_scope is not None
    assert (
        span.instrumentation_scope.name
        == "opentelemetry.instrumentation.genai.dspy"
    )
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == "text-embedding-3-small"
    assert attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 8


@pytest.mark.skipif(
    _USES_LITELLM_EMBEDDER, reason="requires DSPy 3.5+ OpenAI SDK embedder"
)
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("provider", ["openai", "azure"])
async def test_hosted_embedder_http_error(
    mock_server: MockServer,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    provider: str,
) -> None:
    import openai

    if provider == "openai":
        model_id = "openai/text-embedding-3-small"
        expected_provider = "openai"
        expected_model = "text-embedding-3-small"
        embedder_kwargs: dict[str, Any] = {
            "api_base": mock_server.url,
            "api_key": "local-test-key",
        }
    else:
        model_id = "azure/my-embed-deployment"
        expected_provider = "azure.ai.openai"
        expected_model = "my-embed-deployment"
        embedder_kwargs = {
            "azure_endpoint": mock_server.base_url,
            "api_version": "2024-02-01",
            "api_key": "local-test-key",
        }

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        embedder = dspy.Embedder(
            model_id,
            caching=False,
            **embedder_kwargs,
        )
        with pytest.raises(
            openai.BadRequestError, match="mock server rejected"
        ):
            if use_async:
                await embedder.acall(["[MOCK_BAD_REQUEST]"])
            else:
                embedder(["[MOCK_BAD_REQUEST]"])

    assert len(mock_server.requests) == 1
    assert mock_server.requests[0]["path"].endswith("/embeddings")
    (span,) = span_exporter.get_finished_spans()
    assert span.name == f"embeddings {expected_model}"
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "embeddings"
    assert attrs.get(GenAI.GEN_AI_PROVIDER_NAME) == expected_provider
    assert attrs.get(GenAI.GEN_AI_REQUEST_MODEL) == expected_model
    assert attrs.get(error_attributes.ERROR_TYPE) == "openai.BadRequestError"
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in attrs
