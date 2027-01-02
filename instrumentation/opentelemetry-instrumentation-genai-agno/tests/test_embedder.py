# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for standalone Agno Embedder instrumentation."""

from __future__ import annotations

import array
import asyncio
import base64
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import ollama
import openai
import pytest

try:
    from agno.exceptions import EmbeddingError
except ImportError:
    EmbeddingError = None
from agno.knowledge.embedder.azure_openai import AzureOpenAIEmbedder
from agno.knowledge.embedder.base import Embedder
from agno.knowledge.embedder.google import GeminiEmbedder
from agno.knowledge.embedder.ollama import OllamaEmbedder
from agno.knowledge.embedder.openai import OpenAIEmbedder
from google import genai
from google.genai import types as genai_types

try:
    from agno.knowledge.embedder.openai_like import OpenAILikeEmbedder
except ImportError:

    class OpenAILikeEmbedder(OpenAIEmbedder):
        __module__ = "agno.knowledge.embedder.openai_like"


try:
    from agno.knowledge.embedder.google import GeminiEmbedder
except ImportError:
    GeminiEmbedder = None

from opentelemetry.instrumentation.genai.agno.utils import (
    resolve_embedder_provider,
)
from opentelemetry.semconv._incubating.attributes.error_attributes import (
    ERROR_TYPE,
)
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_EMBEDDINGS_DIMENSION_COUNT,
    GEN_AI_OPERATION_NAME,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_ENCODING_FORMATS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_USAGE_INPUT_TOKENS,
)
from opentelemetry.semconv.attributes.server_attributes import (
    SERVER_ADDRESS,
    SERVER_PORT,
)
from opentelemetry.trace.status import StatusCode


def _create_mock_response(
    embedding: list[float] | str, usage: dict[str, Any] | None = None
) -> MagicMock:
    entry = MagicMock(embedding=embedding)
    resp = MagicMock(data=[entry])
    if usage is not None:
        mock_usage = MagicMock()
        mock_usage.model_dump.return_value = usage
        resp.usage = mock_usage
    else:
        resp.usage = None
    return resp


def _duration_endpoints(metric_reader: Any) -> set[tuple[Any, Any]]:
    return {
        (
            point.attributes.get(SERVER_ADDRESS),
            point.attributes.get(SERVER_PORT),
        )
        for resource_metric in metric_reader.get_metrics_data().resource_metrics
        for scope_metric in resource_metric.scope_metrics
        for metric in scope_metric.metrics
        if metric.name == "gen_ai.client.embeddings.duration"
        for point in metric.data.data_points
    }


def test_embedder_get_embedding_sync(
    instrument_agno,
    span_exporter,
) -> None:
    """Test sync get_embedding on a known embedder class."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2, 0.3, 0.4, 0.5]
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="text-embedding-3-small",
        openai_client=mock_client,
    )
    res = embedder.get_embedding("test string for embedding")
    assert res == [0.1, 0.2, 0.3, 0.4, 0.5]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "embeddings text-embedding-3-small"
    assert span.attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
    assert span.attributes.get(GEN_AI_PROVIDER_NAME) == "openai"
    assert (
        span.attributes.get(GEN_AI_REQUEST_MODEL) == "text-embedding-3-small"
    )
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 5
    assert GEN_AI_RESPONSE_MODEL not in span.attributes
    assert span.status.status_code != StatusCode.ERROR


def test_embedder_get_embedding_and_usage_sync(
    instrument_agno,
    span_exporter,
) -> None:
    """Test sync get_embedding_and_usage records input_tokens attribute."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2, 0.3], {"input_tokens": 12, "total_tokens": 12}
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="text-embedding-usage",
        openai_client=mock_client,
    )
    vec, usage = embedder.get_embedding_and_usage("sample text")
    assert vec == [0.1, 0.2, 0.3]
    assert usage == {"input_tokens": 12, "total_tokens": 12}

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "embeddings text-embedding-usage"
    assert span.attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
    assert span.attributes.get(GEN_AI_PROVIDER_NAME) == "openai"
    assert span.attributes.get(GEN_AI_REQUEST_MODEL) == "text-embedding-usage"
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 3
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 12
    assert GEN_AI_RESPONSE_MODEL not in span.attributes


def test_embedder_async_get_embedding(
    instrument_agno,
    span_exporter,
) -> None:
    """Test async async_get_embedding on a known embedder class."""
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(
        return_value=_create_mock_response([0.7, 0.8])
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="async-embed-model",
        async_client=mock_client,
    )

    async def _test() -> None:
        res = await embedder.async_get_embedding("async text")
        assert res == [0.7, 0.8]

    asyncio.run(_test())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "embeddings async-embed-model"
    assert span.attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
    assert span.attributes.get(GEN_AI_PROVIDER_NAME) == "openai"
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 2


def test_embedder_async_get_embedding_and_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """Test async async_get_embedding_and_usage records usage."""
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(
        return_value=_create_mock_response([0.7, 0.8], {"prompt_tokens": 5})
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="async-embed-model",
        async_client=mock_client,
    )

    async def _test() -> None:
        vec, usage = await embedder.async_get_embedding_and_usage("async text")
        assert vec == [0.7, 0.8]
        assert usage == {"prompt_tokens": 5}

    asyncio.run(_test())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 5
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 2


def test_embedder_nested_call_suppression_sync(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that when an embedder internally invokes another embedder method, only 1 span is emitted."""
    mock_client = MagicMock()

    embedder = OpenAIEmbedder(
        api_key="fake",
        id="nested-embedder",
        openai_client=mock_client,
    )

    call_count = 0

    def side_effect(*args: Any, **kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Simulate inner embedder call
            embedder.get_embedding("inner")
        return _create_mock_response([0.1, 0.2], {"input_tokens": 4})

    mock_client.embeddings.create.side_effect = side_effect
    vec, usage = embedder.get_embedding_and_usage("nested test")
    assert vec == [0.1, 0.2]
    assert usage == {"input_tokens": 4}

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 2
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 4


def test_embedder_nested_call_suppression_async(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that when async embedder internally invokes another embedder method, only 1 span is emitted."""
    mock_client = MagicMock()

    embedder = OpenAIEmbedder(
        api_key="fake",
        id="nested-embedder",
        async_client=mock_client,
    )

    call_count = 0

    async def side_effect(*args: Any, **kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await embedder.async_get_embedding("inner async")
        return _create_mock_response([0.3, 0.4], {"input_tokens": 6})

    mock_client.embeddings.create = AsyncMock(side_effect=side_effect)

    async def _test() -> None:
        vec, usage = await embedder.async_get_embedding_and_usage(
            "nested test"
        )
        assert vec == [0.3, 0.4]
        assert usage == {"input_tokens": 6}

    asyncio.run(_test())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 2
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 6


def test_embedder_error_handling(
    instrument_agno,
    span_exporter,
    metric_reader,
) -> None:
    """Test that an error raised by get_embedding marks the span as failed."""
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = ValueError(
        "Invalid embedding request"
    )
    embedder = AzureOpenAIEmbedder(
        api_key="fake",
        azure_endpoint="https://test.openai.azure.com:8443",
        openai_client=mock_client,
    )

    expected_error = EmbeddingError or ValueError
    expected_error_type = (
        "agno.exceptions.EmbeddingError" if EmbeddingError else "ValueError"
    )

    with pytest.raises(expected_error, match="Invalid embedding request"):
        embedder.get_embedding("failing input")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == expected_error_type
    assert span.attributes[SERVER_ADDRESS] == "test.openai.azure.com"
    assert span.attributes[SERVER_PORT] == 8443
    assert _duration_endpoints(metric_reader) == {
        ("test.openai.azure.com", 8443)
    }


def test_embedder_async_error_handling(
    instrument_agno,
    span_exporter,
    metric_reader,
) -> None:
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(
        side_effect=ValueError("Invalid embedding request")
    )
    embedder = AzureOpenAIEmbedder(
        api_key="fake",
        azure_endpoint="https://test.openai.azure.com:8443",
        async_client=mock_client,
    )
    expected_error = EmbeddingError or ValueError
    expected_error_type = (
        "agno.exceptions.EmbeddingError" if EmbeddingError else "ValueError"
    )

    with pytest.raises(expected_error, match="Invalid embedding request"):
        asyncio.run(embedder.async_get_embedding_and_usage("failing input"))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert spans[0].attributes.get(ERROR_TYPE) == expected_error_type
    assert spans[0].attributes[SERVER_ADDRESS] == "test.openai.azure.com"
    assert spans[0].attributes[SERVER_PORT] == 8443
    assert _duration_endpoints(metric_reader) == {
        ("test.openai.azure.com", 8443)
    }


def test_embedder_provider_extraction_azure(
    instrument_agno,
    span_exporter,
) -> None:
    """Test provider extraction for AzureOpenAIEmbedder."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2]
    )
    embedder = AzureOpenAIEmbedder(
        api_key="fake",
        azure_endpoint="https://test.openai.azure.com",
        openai_client=mock_client,
    )
    res = embedder.get_embedding("test")
    assert res == [0.1, 0.2]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get(GEN_AI_PROVIDER_NAME) == "azure.ai.openai"


def test_embedder_uninstrument_restores_untraced_behavior(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that uninstrumenting restores clean behavior and stops emitting spans."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response([0.1])
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="test-uninstrument",
        openai_client=mock_client,
    )
    embedder.get_embedding("traced")
    assert len(span_exporter.get_finished_spans()) == 1

    instrument_agno.uninstrument()
    span_exporter.clear()

    embedder.get_embedding("untraced")
    assert len(span_exporter.get_finished_spans()) == 0


def test_embedder_zero_input_tokens_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that 0 prompt_tokens is recorded as 0 and not overridden by total_tokens."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2], {"prompt_tokens": 0, "total_tokens": 12}
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="zero-tokens-model",
        openai_client=mock_client,
    )
    _, usage = embedder.get_embedding_and_usage("zero text")
    assert usage.get("prompt_tokens") == 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 0

    span_exporter.clear()

    mock_async_client = MagicMock()
    mock_async_client.embeddings.create = AsyncMock(
        return_value=_create_mock_response(
            [0.3, 0.4], {"prompt_tokens": 0, "total_tokens": 10}
        )
    )
    async_embedder = OpenAIEmbedder(
        api_key="fake",
        id="zero-tokens-model",
        async_client=mock_async_client,
    )

    async def _test() -> None:
        await async_embedder.async_get_embedding_and_usage("zero text async")

    asyncio.run(_test())
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 0


@pytest.mark.skipif(
    GeminiEmbedder is None, reason="google-genai not installed"
)
def test_embedder_provider_extraction_gemini(
    instrument_agno,
    span_exporter,
) -> None:
    """Test provider extraction for GeminiEmbedder."""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.embeddings = [MagicMock(values=[0.1, 0.2])]
    mock_client.models.embed_content.return_value = mock_resp

    embedder = GeminiEmbedder(
        api_key="fake",
        gemini_client=mock_client,
    )
    res = embedder.get_embedding("test")
    assert res == [0.1, 0.2]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get(GEN_AI_PROVIDER_NAME) == "gcp.gemini"

    span_exporter.clear()
    embedder_vertex = GeminiEmbedder(
        api_key="fake",
        gemini_client=mock_client,
        vertexai=True,
    )
    res = embedder_vertex.get_embedding("test")
    assert res == [0.1, 0.2]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get(GEN_AI_PROVIDER_NAME) == "gcp.vertex_ai"


def test_embedder_provider_extraction_openai_like(
    instrument_agno,
    span_exporter,
) -> None:
    """Test provider extraction for OpenAILikeEmbedder falls back to unknown."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2]
    )
    embedder = OpenAILikeEmbedder(
        api_key="fake",
        openai_client=mock_client,
    )
    res = embedder.get_embedding("test")
    assert res == [0.1, 0.2]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    # Must NOT fall back to "openai" or "agno"
    assert spans[0].attributes.get(GEN_AI_PROVIDER_NAME) == "unknown"


def test_resolve_embedder_provider_unit() -> None:
    """Test resolve_embedder_provider maps known classes and falls back to unknown."""
    # Standard semconv values
    assert (
        resolve_embedder_provider(OpenAIEmbedder(api_key="fake")) == "openai"
    )
    assert (
        resolve_embedder_provider(AzureOpenAIEmbedder(api_key="fake"))
        == "azure.ai.openai"
    )
    if GeminiEmbedder is not None:
        assert (
            resolve_embedder_provider(GeminiEmbedder(api_key="fake"))
            == "gcp.gemini"
        )
        assert (
            resolve_embedder_provider(
                GeminiEmbedder(api_key="fake", vertexai=True)
            )
            == "gcp.vertex_ai"
        )
        vertex_override_embedder = GeminiEmbedder(
            api_key="fake",
            client_params={
                "vertexai": True,
                "project": "test-project",
                "location": "us-central1",
            },
        )
        assert (
            resolve_embedder_provider(vertex_override_embedder)
            == "gcp.vertex_ai"
        )
        assert vertex_override_embedder.gemini_client is None
    else:
        gemini_stub = type("GeminiEmbedder", (Embedder,), {})
        assert resolve_embedder_provider(gemini_stub()) == "gcp.gemini"

    # Class hierarchy check for other embedders via stub subclasses of Embedder
    class AwsBedrockEmbedder(Embedder):
        pass

    class CohereEmbedder(Embedder):
        pass

    class MistralEmbedder(Embedder):
        pass

    class OllamaEmbedder(Embedder):
        pass

    class FireworksEmbedder(OpenAIEmbedder):
        pass

    class TogetherEmbedder(OpenAIEmbedder):
        pass

    class VoyageAIEmbedder(Embedder):
        pass

    class FastEmbedEmbedder(Embedder):
        pass

    class SentenceTransformerEmbedder(Embedder):
        pass

    class HuggingfaceCustomEmbedder(Embedder):
        pass

    class LangDBEmbedder(OpenAIEmbedder):
        pass

    class NebiusEmbedder(OpenAIEmbedder):
        pass

    class VLLMEmbedder(Embedder):
        pass

    class JinaEmbedder(Embedder):
        pass

    assert resolve_embedder_provider(AwsBedrockEmbedder()) == "aws.bedrock"
    assert resolve_embedder_provider(CohereEmbedder()) == "cohere"
    assert resolve_embedder_provider(MistralEmbedder()) == "mistral"
    assert resolve_embedder_provider(OllamaEmbedder()) == "ollama"
    assert (
        resolve_embedder_provider(FireworksEmbedder(api_key="fake"))
        == "fireworks"
    )
    assert (
        resolve_embedder_provider(TogetherEmbedder(api_key="fake"))
        == "together"
    )
    assert resolve_embedder_provider(VoyageAIEmbedder()) == "voyageai"
    assert resolve_embedder_provider(FastEmbedEmbedder()) == "fastembed"
    assert (
        resolve_embedder_provider(SentenceTransformerEmbedder())
        == "sentence_transformer"
    )
    assert (
        resolve_embedder_provider(HuggingfaceCustomEmbedder()) == "huggingface"
    )
    assert (
        resolve_embedder_provider(LangDBEmbedder(api_key="fake")) == "langdb"
    )
    assert (
        resolve_embedder_provider(NebiusEmbedder(api_key="fake")) == "nebius"
    )
    assert resolve_embedder_provider(VLLMEmbedder()) == "vllm"
    assert resolve_embedder_provider(JinaEmbedder()) == "jina"

    # User subclass of a known embedder should resolve to that provider
    class CustomOpenAI(OpenAIEmbedder):
        pass

    assert resolve_embedder_provider(CustomOpenAI(api_key="fake")) == "openai"

    # Fallback to unknown: orchestrator (agno) and arbitrary suffixes must not be returned
    assert resolve_embedder_provider(Embedder()) == "unknown"
    assert (
        resolve_embedder_provider(OpenAILikeEmbedder(api_key="fake"))
        == "unknown"
    )

    class ArbitraryCustomEmbedder(Embedder):
        pass

    assert resolve_embedder_provider(ArbitraryCustomEmbedder()) == "unknown"

    class SimpleEmbedder:
        pass

    assert resolve_embedder_provider(SimpleEmbedder()) == "unknown"


def test_embedder_dual_instrumentation_suppressed_inner(
    span_exporter, tracer_provider, logger_provider, meter_provider
) -> None:
    """Test that inner client embedding invocation is suppressed when both Agno and client are instrumented."""
    pytest.importorskip("opentelemetry.instrumentation.genai.openai")
    from unittest.mock import patch

    import openai
    from openai.types import CreateEmbeddingResponse, Embedding

    from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor
    from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
    from opentelemetry.test_util_genai.instrumentor import instrument

    with (
        instrument(
            AgnoInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
        instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
    ):
        client = openai.OpenAI(api_key="fake")
        fake_response = CreateEmbeddingResponse(
            data=[
                Embedding(embedding=[0.1, 0.2], index=0, object="embedding")
            ],
            model="text-embedding-3-small",
            object="list",
            usage={"prompt_tokens": 5, "total_tokens": 5},
        )
        with patch.object(client, "post", return_value=fake_response):
            embedder = OpenAIEmbedder(
                api_key="fake",
                id="text-embedding-3-small",
                openai_client=client,
            )
            res = embedder.get_embedding("test")
        assert res == [0.1, 0.2]
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].instrumentation_scope.name
            == "opentelemetry.instrumentation.genai.agno"
        )


def test_embedder_base64_encoding_dimensions(
    instrument_agno,
    span_exporter,
) -> None:
    """Test base64-encoded embedding strings decode to the float32 dimension count."""
    raw_floats = array.array("f", [0.1, 0.2, 0.3, 0.4])
    b64_embedding = base64.b64encode(raw_floats.tobytes()).decode("ascii")

    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        b64_embedding, {"prompt_tokens": 3}
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="text-embedding-3-small",
        encoding_format="base64",
        dimensions=1536,
        openai_client=mock_client,
    )
    res, usage = embedder.get_embedding_and_usage("test base64")
    assert res == b64_embedding
    assert usage == {"prompt_tokens": 3}

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GEN_AI_REQUEST_ENCODING_FORMATS) == ("base64",)
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 4
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 3


@pytest.mark.parametrize("invalid_b64", ["AQID", "AQI"])
def test_embedder_invalid_base64_falls_back_to_dimensions(
    instrument_agno,
    span_exporter,
    invalid_b64: str,
) -> None:
    """Test invalid base64 embedding falls back to embedder.dimensions."""
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = _create_mock_response(
        invalid_b64, {"prompt_tokens": 7}
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        id="text-embedding-3-small",
        encoding_format="base64",
        dimensions=256,
        openai_client=mock_client,
    )
    res, usage = embedder.get_embedding_and_usage("test invalid base64")
    assert res == invalid_b64
    assert usage == {"prompt_tokens": 7}

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 256
    assert span.attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 7


def test_embedder_async_executor_delegation_suppression(
    instrument_agno,
    span_exporter,
) -> None:
    """Test async embedders that call sync methods via loop.run_in_executor emit only 1 span."""
    import threading

    mock_sync_client = MagicMock()
    mock_sync_client.embeddings.create.return_value = _create_mock_response(
        [0.1, 0.2, 0.3], {"input_tokens": 9}
    )
    mock_async_client = MagicMock()

    embedder = OpenAIEmbedder(
        api_key="fake",
        id="executor-embedder",
        openai_client=mock_sync_client,
        async_client=mock_async_client,
    )

    in_executor_event = threading.Event()
    direct_sync_done = threading.Event()

    async def create_via_executor(*args: Any, **kwargs: Any) -> MagicMock:
        loop = asyncio.get_running_loop()

        # Bind embedder.get_embedding_and_usage on the event loop thread just like
        # FastEmbedEmbedder / SentenceTransformerEmbedder:
        # loop.run_in_executor(None, self.get_embedding_and_usage, text)
        if kwargs.get("input") == "executor text":
            vec = await loop.run_in_executor(
                None, embedder.get_embedding, "executor text"
            )
            return _create_mock_response(vec)

        # For the second call, also run a concurrent direct sync call on another thread
        # while the async call is active to ensure the direct sync call is NOT suppressed.
        def _concurrent_sync_caller() -> None:
            in_executor_event.wait(timeout=5.0)
            embedder.get_embedding("concurrent direct sync")
            direct_sync_done.set()

        t = threading.Thread(target=_concurrent_sync_caller)
        t.start()
        try:
            in_executor_event.set()
            direct_sync_done.wait(timeout=5.0)
            vec, usage = await loop.run_in_executor(
                None, embedder.get_embedding_and_usage, "executor text 2"
            )
            return _create_mock_response(vec, usage)
        finally:
            t.join(timeout=5.0)

    mock_async_client.embeddings.create = AsyncMock(
        side_effect=create_via_executor
    )

    async def _test() -> None:
        vec = await embedder.async_get_embedding("executor text")
        assert vec == [0.1, 0.2, 0.3]
        vec2, usage = await embedder.async_get_embedding_and_usage(
            "executor text 2"
        )
        assert vec2 == [0.1, 0.2, 0.3]
        assert usage == {"input_tokens": 9}

    asyncio.run(_test())

    spans = span_exporter.get_finished_spans()
    # 2 async calls (their inner executor sync calls are suppressed) + 1 concurrent direct sync call = 3 spans
    assert len(spans) == 3
    for span in spans:
        assert span.attributes.get(GEN_AI_EMBEDDINGS_DIMENSION_COUNT) == 3
    assert spans[2].attributes.get(GEN_AI_USAGE_INPUT_TOKENS) == 9


def test_cached_embedding_preserves_worker_context(
    instrument_agno, span_exporter, tracer_provider
) -> None:
    client = MagicMock()
    client.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1, 0.2])], usage=None
    )
    embedder = OpenAIEmbedder(api_key="fake", openai_client=client)
    embed = embedder.get_embedding
    tracer = tracer_provider.get_tracer(__name__)

    async def run() -> None:
        with tracer.start_as_current_span("request"):
            await asyncio.to_thread(embed, "text")

    asyncio.run(run())
    spans = span_exporter.get_finished_spans()
    parent = next(s for s in spans if s.name == "request")
    embedding = next(s for s in spans if s.name.startswith("embeddings "))
    assert embedding.parent is not None
    assert embedding.parent.span_id == parent.context.span_id


_EMBEDDINGS_PAYLOAD = {
    "object": "list",
    "model": "text-embedding-3-small",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "usage": {"prompt_tokens": 2, "total_tokens": 2},
}


def _mock_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda _request: httpx.Response(200, json=_EMBEDDINGS_PAYLOAD)
    )


def _openai_client(**kwargs: Any) -> openai.OpenAI:
    return openai.OpenAI(
        api_key="fake",
        http_client=httpx.Client(transport=_mock_transport()),
        **kwargs,
    )


def _async_openai_client(**kwargs: Any) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key="fake",
        http_client=httpx.AsyncClient(transport=_mock_transport()),
        **kwargs,
    )


def test_embedder_server_address_from_client(
    instrument_agno,
    span_exporter,
    metric_reader,
) -> None:
    """The endpoint comes from the client that serves the call."""
    embedder = OpenAIEmbedder(
        base_url="https://unused.example.com/v1",
        openai_client=_openai_client(
            base_url="https://sync.example.com:8443/v1"
        ),
        async_client=_async_openai_client(
            base_url="https://async.example.com:9443/v1"
        ),
    )

    async def _async_calls() -> None:
        await embedder.async_get_embedding("text")
        await embedder.async_get_embedding_and_usage("text")

    embedder.get_embedding("text")
    embedder.get_embedding_and_usage("text")
    asyncio.run(_async_calls())

    expected = [("sync.example.com", 8443)] * 2 + [
        ("async.example.com", 9443)
    ] * 2
    spans = span_exporter.get_finished_spans()
    assert [
        (span.attributes[SERVER_ADDRESS], span.attributes[SERVER_PORT])
        for span in spans
    ] == expected

    assert _duration_endpoints(metric_reader) == set(expected)


@pytest.mark.parametrize("base_url", [None, "https://api.openai.com:443/v1"])
def test_embedder_server_address_default_openai_endpoint(
    base_url,
    instrument_agno,
    span_exporter,
    metric_reader,
    monkeypatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = _openai_client(base_url=base_url)
    embedder = OpenAIEmbedder(openai_client=client)

    embedder.get_embedding("text")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[SERVER_ADDRESS] == "api.openai.com"
    assert span.attributes[SERVER_PORT] == 443
    assert _duration_endpoints(metric_reader) == {("api.openai.com", 443)}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_http_transport_base_url_is_not_the_embedding_endpoint(
    instrument_agno, span_exporter, metric_reader, monkeypatch, asynchronous
):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requested = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.host)
        return httpx.Response(200, json=_EMBEDDINGS_PAYLOAD)

    client_class = httpx.AsyncClient if asynchronous else httpx.Client
    client = client_class(
        base_url="https://unrelated.example.com",
        transport=httpx.MockTransport(respond),
    )
    embedder = OpenAIEmbedder(
        api_key="fake", client_params={"http_client": client}
    )
    if asynchronous:
        asyncio.run(embedder.async_get_embedding("text"))
    else:
        embedder.get_embedding("text")

    assert requested == ["api.openai.com"]
    (span,) = span_exporter.get_finished_spans()
    assert SERVER_ADDRESS not in span.attributes
    assert SERVER_PORT not in span.attributes
    assert _duration_endpoints(metric_reader) == {(None, None)}


def test_wrapped_http_client_url_is_only_used_for_ollama(
    instrument_agno, span_exporter
) -> None:
    """Other SDK clients can wrap a transport that has an unrelated URL."""

    class _Client:
        embeddings = _openai_client().embeddings
        _client = httpx.Client(base_url="https://unrelated.example.com")

    embedder = OpenAIEmbedder(openai_client=_Client())

    embedder.get_embedding("text")

    (span,) = span_exporter.get_finished_spans()
    assert SERVER_ADDRESS not in span.attributes
    assert SERVER_PORT not in span.attributes


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"base_url": "https://proxy.example.com:8443/v1"},
        {
            "base_url": "https://unused.example.com/v1",
            "client_params": {"base_url": "https://proxy.example.com:8443/v1"},
        },
    ],
    ids=["base_url", "client_params"],
)
def test_embedder_server_address_before_client_exists(
    instrument_agno,
    span_exporter,
    options,
    asynchronous,
) -> None:
    """The first call reports the endpoint of the client agno then builds."""
    requested: list[tuple[str, int | None]] = []

    def _respond(request: httpx.Request) -> httpx.Response:
        requested.append((request.url.host, request.url.port))
        return httpx.Response(200, json=_EMBEDDINGS_PAYLOAD)

    transport = httpx.MockTransport(_respond)
    http_client = (
        httpx.AsyncClient(transport=transport)
        if asynchronous
        else httpx.Client(transport=transport)
    )
    embedder = OpenAIEmbedder(
        api_key="fake",
        base_url=options["base_url"],
        client_params={
            **options.get("client_params", {}),
            "http_client": http_client,
        },
    )

    if asynchronous:
        asyncio.run(embedder.async_get_embedding("text"))
    else:
        embedder.get_embedding("text")

    assert requested == [("proxy.example.com", 8443)]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[SERVER_ADDRESS] == "proxy.example.com"
    assert span.attributes[SERVER_PORT] == 8443


@pytest.mark.parametrize("asynchronous", [False, True])
def test_gemini_embedder_server_address_from_client(
    instrument_agno,
    span_exporter,
    asynchronous,
) -> None:
    """An injected client wins over the endpoint in ``client_params``."""
    requested: list[tuple[str, int | None]] = []

    def _respond(request: httpx.Request) -> httpx.Response:
        requested.append((request.url.host, request.url.port))
        return httpx.Response(
            200, json={"embeddings": [{"values": [0.1, 0.2]}]}
        )

    transport = httpx.MockTransport(_respond)
    embedder = GeminiEmbedder(
        gemini_client=genai.Client(
            api_key="fake",
            http_options=genai_types.HttpOptions(
                base_url="https://proxy.example.com:8443",
                httpx_client=httpx.Client(transport=transport),
                httpx_async_client=httpx.AsyncClient(transport=transport),
            ),
        ),
        client_params={
            "http_options": {"base_url": "https://unused.example.com"}
        },
    )

    if asynchronous:
        asyncio.run(embedder.async_get_embedding("text"))
    else:
        embedder.get_embedding("text")

    assert requested == [("proxy.example.com", 8443)]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[SERVER_ADDRESS] == "proxy.example.com"
    assert span.attributes[SERVER_PORT] == 8443


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize(
    ("host", "address", "port"),
    [
        ("https://proxy.example.com:8443", "proxy.example.com", 8443),
        ("localhost:11450", "localhost", 11450),
        ("localhost", "localhost", 11434),
    ],
)
def test_ollama_embedder_server_address(
    instrument_agno,
    span_exporter,
    host,
    address,
    port,
    metric_reader,
    injected,
    asynchronous,
) -> None:
    """An injected client wins, then ``client_kwargs``, then ``host``."""
    requested: list[tuple[str, int | None]] = []

    def _respond(request: httpx.Request) -> httpx.Response:
        requested.append((request.url.host, request.url.port))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    proxy = {
        "host": host,
        "transport": httpx.MockTransport(_respond),
    }
    options: dict[str, Any] = {"client_kwargs": proxy}
    if injected:
        options = {
            "client_kwargs": {"host": "https://unused.example.com"},
            "ollama_client": ollama.Client(**proxy),
            "async_client": ollama.AsyncClient(**proxy),
        }

    class CustomOllamaEmbedder(OllamaEmbedder):
        pass

    embedder = CustomOllamaEmbedder(
        host="https://unused.example.com", dimensions=2, **options
    )

    if asynchronous:
        asyncio.run(embedder.async_get_embedding("text"))
    else:
        embedder.get_embedding("text")

    assert requested == [(address, port)]
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[SERVER_ADDRESS] == address
    assert span.attributes[SERVER_PORT] == port
    assert _duration_endpoints(metric_reader) == {(address, port)}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_vllm_embedder_server_address_from_client(
    instrument_agno,
    span_exporter,
    monkeypatch,
    asynchronous,
) -> None:
    # vllm is only needed for local models, but agno imports it regardless.
    monkeypatch.setitem(sys.modules, "vllm", MagicMock())
    monkeypatch.setitem(sys.modules, "vllm.outputs", MagicMock())
    from agno.knowledge.embedder.vllm import (
        VLLMEmbedder,
    )

    embedder = VLLMEmbedder(
        base_url="https://unused.example.com/v1",
        remote_client=_openai_client(
            base_url="https://sync.example.com:8443/v1"
        ),
        async_remote_client=_async_openai_client(
            base_url="https://async.example.com:9443/v1"
        ),
    )

    if asynchronous:
        asyncio.run(embedder.async_get_embedding("text"))
        expected = ("async.example.com", 9443)
    else:
        embedder.get_embedding("text")
        expected = ("sync.example.com", 8443)

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[SERVER_ADDRESS],
        span.attributes[SERVER_PORT],
    ) == expected


def test_embedder_server_address_omitted_when_unknown(
    instrument_agno,
    span_exporter,
) -> None:
    class _LocalEmbedder(OpenAIEmbedder):
        def response(self, text: str) -> Any:
            return _create_mock_response([0.1, 0.2])

    _LocalEmbedder(api_key="fake").get_embedding("text")

    (span,) = span_exporter.get_finished_spans()
    assert SERVER_ADDRESS not in span.attributes
    assert SERVER_PORT not in span.attributes
