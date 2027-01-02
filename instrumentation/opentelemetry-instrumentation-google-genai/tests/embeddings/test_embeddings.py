# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import google.genai

try:
    import httpx
except ImportError:
    import httpx2 as httpx
from google.genai._api_client import BaseApiClient
from google.genai.models import AsyncModels, Models
from google.genai.types import (
    ContentEmbedding,
    ContentEmbeddingStatistics,
    EmbedContentResponse,
    HttpOptions,
    UsageMetadata,
)

from opentelemetry.instrumentation.google_genai import embeddings
from opentelemetry.instrumentation.google_genai.embeddings import (
    _HAS_EMBED_USAGE_METADATA,
    _RAW_RESPONSE_BODY,
    _apply_embedding_response_attributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode

from ..common.base import TestCase


class TestEmbeddings(TestCase):
    def setUp(self):
        super().setUp()
        self._original_embed_content = Models.embed_content
        self._original_async_embed_content = AsyncModels.embed_content

        self.mock_response = EmbedContentResponse(
            embeddings=[
                ContentEmbedding(
                    values=[0.1, 0.2, 0.3],
                    statistics=ContentEmbeddingStatistics(
                        token_count=5,
                        truncated=False,
                    ),
                )
            ]
        )

        self.embed_content_mock = MagicMock(return_value=self.mock_response)
        self.async_embed_content_mock = AsyncMock(
            return_value=self.mock_response
        )

        def _sync_embed_wrapped(self_obj, *args, **kwargs):
            return self.embed_content_mock(*args, **kwargs)

        async def _async_embed_wrapped(self_obj, *args, **kwargs):
            return await self.async_embed_content_mock(*args, **kwargs)

        Models.embed_content = _sync_embed_wrapped
        AsyncModels.embed_content = _async_embed_wrapped

    def tearDown(self):
        super().tearDown()
        Models.embed_content = self._original_embed_content
        AsyncModels.embed_content = self._original_async_embed_content

    def test_sync_embed_content(self):
        response = self.client.models.embed_content(
            model="text-embedding-004",
            contents="hello world",
        )

        self.assertEqual(response, self.mock_response)
        self.embed_content_mock.assert_called_once_with(
            model="text-embedding-004",
            contents="hello world",
        )

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]

        self.assertEqual(span.name, "embeddings text-embedding-004")
        self.assertEqual(span.status.status_code, StatusCode.UNSET)

        attrs = span.attributes
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_OPERATION_NAME], "embeddings"
        )
        self.assertEqual(attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME], "gemini")
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL], "text-embedding-004"
        )
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT], 3
        )
        self.assertEqual(
            attrs["server.address"],
            "generativelanguage.googleapis.com",
        )

    def test_async_embed_content(self):
        async def run_test():
            response = await self.client.aio.models.embed_content(
                model="text-embedding-004",
                contents="hello world",
            )
            self.assertEqual(response, self.mock_response)
            self.async_embed_content_mock.assert_called_once_with(
                model="text-embedding-004",
                contents="hello world",
            )

        asyncio.run(run_test())

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]

        self.assertEqual(span.name, "embeddings text-embedding-004")
        self.assertEqual(span.status.status_code, StatusCode.UNSET)

        attrs = span.attributes
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_OPERATION_NAME], "embeddings"
        )
        self.assertEqual(attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME], "gemini")
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL], "text-embedding-004"
        )
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT], 3
        )
        self.assertEqual(
            attrs["server.address"],
            "generativelanguage.googleapis.com",
        )

    def test_embed_content_multiple_inputs(self):
        _ = self.client.models.embed_content(
            model="text-embedding-004",
            contents=["hello", "world"],
        )

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]

        attrs = span.attributes
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_OPERATION_NAME], "embeddings"
        )
        self.assertEqual(attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME], "gemini")
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL], "text-embedding-004"
        )
        self.assertEqual(
            attrs[GenAIAttributes.GEN_AI_EMBEDDINGS_DIMENSION_COUNT], 3
        )

    def test_embed_content_error(self):
        self.embed_content_mock.side_effect = ValueError("invalid model")

        with self.assertRaises(ValueError):
            self.client.models.embed_content(
                model="bad-model",
                contents="test",
            )

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]

        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.status.description, "invalid model")

    def test_malformed_raw_body_logs_debug(self):
        invocation = types.SimpleNamespace()
        token = _RAW_RESPONSE_BODY.set("{not valid json")
        try:
            with (
                patch.object(embeddings, "_HAS_EMBED_USAGE_METADATA", False),
                self.assertLogs(
                    "opentelemetry.instrumentation.google_genai.embeddings",
                    level="DEBUG",
                ) as captured,
            ):
                _apply_embedding_response_attributes(
                    self.mock_response, invocation
                )
        finally:
            _RAW_RESPONSE_BODY.reset(token)

        self.assertTrue(
            any("usageMetadata" in message for message in captured.output),
            captured.output,
        )

    def test_base_api_client_not_wrapped_when_usage_metadata_available(self):
        orig_request = BaseApiClient.request
        orig_async_request = BaseApiClient.async_request
        with patch.object(embeddings, "_HAS_EMBED_USAGE_METADATA", True):
            _ = self.client
            self.assertIs(BaseApiClient.request, orig_request)
            self.assertIs(BaseApiClient.async_request, orig_async_request)
            self.reset_instrumentation()
        self.assertIs(BaseApiClient.request, orig_request)
        self.assertIs(BaseApiClient.async_request, orig_async_request)

    def test_base_api_client_wrapped_and_restored_on_legacy_sdk(self):
        orig_request = BaseApiClient.request
        orig_async_request = BaseApiClient.async_request
        with patch.object(embeddings, "_HAS_EMBED_USAGE_METADATA", False):
            _ = self.client
            self.assertIsNot(BaseApiClient.request, orig_request)
            self.assertIsNot(BaseApiClient.async_request, orig_async_request)
            self.reset_instrumentation()
        self.assertIs(BaseApiClient.request, orig_request)
        self.assertIs(BaseApiClient.async_request, orig_async_request)

    @unittest.skipUnless(
        _HAS_EMBED_USAGE_METADATA,
        "EmbedContentResponse.usage_metadata requires google-genai >= 3.1.0",
    )
    def test_sync_embed_content_usage_metadata(self):
        self.embed_content_mock.return_value = EmbedContentResponse(
            embeddings=[ContentEmbedding(values=[0.1, 0.2, 0.3])],
            usage_metadata=UsageMetadata(prompt_token_count=7),
        )
        self.client.models.embed_content(
            model="text-embedding-004",
            contents="hello world",
        )

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], 7
        )

    @unittest.skipUnless(
        _HAS_EMBED_USAGE_METADATA,
        "EmbedContentResponse.usage_metadata requires google-genai >= 3.1.0",
    )
    def test_async_embed_content_usage_metadata(self):
        self.async_embed_content_mock.return_value = EmbedContentResponse(
            embeddings=[ContentEmbedding(values=[0.1, 0.2, 0.3])],
            usage_metadata=UsageMetadata(prompt_token_count=9),
        )

        async def run_test():
            await self.client.aio.models.embed_content(
                model="text-embedding-004",
                contents="hello world",
            )

        asyncio.run(run_test())

        spans = self.otel.get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS], 9
        )


def _predict_body(*token_counts):
    """A Vertex AI ``:predict`` body; ``None`` omits that item's statistics."""
    predictions = []
    for token_count in token_counts:
        embedding = {"values": [0.1, 0.2, 0.3]}
        if token_count is not None:
            embedding["statistics"] = {
                "token_count": token_count,
                "truncated": False,
            }
        predictions.append({"embeddings": embedding})
    return {"predictions": predictions}


class TestVertexPredictEmbeddings(TestCase):
    def _vertex_client(self, body):
        self._lazy_init()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json=body)
        )
        return google.genai.Client(
            vertexai=True,
            project=self._project,
            location=self._location,
            credentials=self._credentials,
            http_options=HttpOptions(
                client_args={"transport": transport},
                async_client_args={"transport": transport},
            ),
        )

    def _input_tokens(self):
        (span,) = self.otel.get_finished_spans()
        return span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)

    def test_sync_sums_token_counts(self):
        client = self._vertex_client(_predict_body(4, 6))

        client.models.embed_content(
            model="text-embedding-005", contents=["alpha", "beta"]
        )

        input_tokens = self._input_tokens()
        self.assertEqual(input_tokens, 10)
        self.assertIsInstance(input_tokens, int)

    def test_async_sums_token_counts(self):
        client = self._vertex_client(_predict_body(4, 6))

        asyncio.run(
            client.aio.models.embed_content(
                model="text-embedding-005", contents=["alpha", "beta"]
            )
        )

        self.assertEqual(self._input_tokens(), 10)

    def test_partial_token_counts_are_not_reported(self):
        client = self._vertex_client(_predict_body(4, None))

        client.models.embed_content(
            model="text-embedding-005", contents=["alpha", "beta"]
        )

        self.assertIsNone(self._input_tokens())

    def test_usage_metadata_takes_precedence(self):
        body = _predict_body(4, 6)
        body["usageMetadata"] = {"promptTokenCount": 7}
        client = self._vertex_client(body)

        client.models.embed_content(
            model="text-embedding-005", contents=["alpha", "beta"]
        )

        self.assertEqual(self._input_tokens(), 7)

    def _embed_with_usage_metadata(self, usage_metadata):
        body = _predict_body(4, 6)
        body["usageMetadata"] = usage_metadata
        client = self._vertex_client(body)
        client.models.embed_content(
            model="text-embedding-005", contents=["alpha", "beta"]
        )

    def test_empty_usage_metadata_keeps_the_sum(self):
        self._embed_with_usage_metadata({})

        self.assertEqual(self._input_tokens(), 10)

    def test_null_prompt_token_count_keeps_the_sum(self):
        self._embed_with_usage_metadata({"promptTokenCount": None})

        self.assertEqual(self._input_tokens(), 10)

    @unittest.skipIf(
        _HAS_EMBED_USAGE_METADATA,
        "google-genai >= 3.1.0 parses usageMetadata itself",
    )
    def test_non_integer_prompt_token_count_keeps_the_sum(self):
        self._embed_with_usage_metadata({"promptTokenCount": "7"})

        self.assertEqual(self._input_tokens(), 10)

    def test_statistics_without_a_count_are_not_reported(self):
        body = _predict_body(4, 6)
        del body["predictions"][1]["embeddings"]["statistics"]["token_count"]
        client = self._vertex_client(body)

        client.models.embed_content(
            model="text-embedding-005", contents=["alpha", "beta"]
        )

        self.assertIsNone(self._input_tokens())

    def test_no_predictions_reports_no_tokens(self):
        client = self._vertex_client(_predict_body())

        client.models.embed_content(
            model="text-embedding-005", contents=["alpha"]
        )

        self.assertIsNone(self._input_tokens())
