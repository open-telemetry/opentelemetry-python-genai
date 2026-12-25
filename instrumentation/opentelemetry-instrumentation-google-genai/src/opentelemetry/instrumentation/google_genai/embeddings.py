# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from types import CodeType
from typing import Any, Protocol, cast

from google.genai.models import AsyncModels, Models
from google.genai.types import EmbedContentResponse
from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.google_genai.client_info import (
    get_client_info as _get_client_info,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
)

# google-genai >= 3.1.0 exposes usage_metadata on EmbedContentResponse; older
# versions require capturing the raw body from BaseApiClient
# (https://github.com/googleapis/python-genai/issues/2658).
_HAS_EMBED_USAGE_METADATA: bool = (
    "usage_metadata" in EmbedContentResponse.model_fields
)

_RAW_RESPONSE_BODY: ContextVar[str | None] = ContextVar(
    "raw_response_body", default=None
)

_logger = logging.getLogger(__name__)


class _HasCode(Protocol):
    __code__: CodeType


class _WrappedWithCode(Protocol):
    __wrapped__: _HasCode


class _HttpResponse(Protocol):
    @property
    def body(self) -> str | None: ...


class _EmbeddingMethodsSnapshot:
    def __init__(self) -> None:
        self._original_embed_content: _HasCode = cast(
            _HasCode, Models.embed_content
        )
        self._original_embed_content_code: CodeType = (
            self._original_embed_content.__code__
        )
        self._original_async_embed_content: _HasCode = cast(
            _HasCode, AsyncModels.embed_content
        )
        self._original_async_embed_content_code: CodeType = (
            self._original_async_embed_content.__code__
        )
        if _HAS_EMBED_USAGE_METADATA:
            self._client_methods = None
        else:
            from google.genai._api_client import BaseApiClient

            self._client_methods = (
                BaseApiClient,
                BaseApiClient.request,
                BaseApiClient.async_request,
            )

    def restore(self) -> None:
        self._original_embed_content.__code__ = (
            self._original_embed_content_code
        )
        self._original_async_embed_content.__code__ = (
            self._original_async_embed_content_code
        )

        setattr(Models, "embed_content", self._original_embed_content)
        setattr(
            AsyncModels, "embed_content", self._original_async_embed_content
        )
        if self._client_methods is not None:
            base_api_client, request, async_request = self._client_methods
            base_api_client.request = request
            base_api_client.async_request = async_request


# Magic incantation used by native Google ADK instrumentation to identify
# instrumented functions and suppress its own internal tracing when OTel is active.
def _set_co_filename(wrapped: object) -> None:
    fn = cast(_WrappedWithCode, wrapped).__wrapped__
    fn.__code__ = fn.__code__.replace(co_filename=__file__.replace("\\", "/"))


def _apply_embedding_response_attributes(
    response: EmbedContentResponse,
    invocation: EmbeddingInvocation,
) -> None:
    if response.embeddings:
        first_embedding = response.embeddings[0]
        if first_embedding.values:
            invocation.dimension_count = len(first_embedding.values)

    if _HAS_EMBED_USAGE_METADATA:
        usage_metadata = response.usage_metadata
        if (
            usage_metadata is not None
            and usage_metadata.prompt_token_count is not None
        ):
            invocation.input_tokens = usage_metadata.prompt_token_count
        return

    # Fallback for google-genai < 3.1.0, which discards usageMetadata from
    # EmbedContentResponse: https://github.com/googleapis/python-genai/issues/2658
    if raw_body := _RAW_RESPONSE_BODY.get():
        try:
            body_dict = json.loads(raw_body)
            raw_usage_metadata = body_dict.get("usageMetadata")
            if isinstance(raw_usage_metadata, dict):
                invocation.input_tokens = cast(
                    dict[str, Any], raw_usage_metadata
                ).get("promptTokenCount")
        except Exception:
            _logger.debug(
                "Could not parse usageMetadata from the raw embedding "
                "response body; input tokens are not recorded.",
                exc_info=True,
            )


def _create_instrumented_embed_content(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., EmbedContentResponse],
        Models,
        tuple[Any, ...],
        dict[str, Any],
    ],
    EmbedContentResponse,
]:
    def instrumented_embed_content(
        wrapped: Callable[..., EmbedContentResponse],
        instance: Models,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> EmbedContentResponse:
        is_vertex, server_address = _get_client_info(instance)
        with telemetry_handler.embedding(
            provider=(
                GenAIAttributes.GenAiSystemValues.VERTEX_AI.value
                if is_vertex
                else GenAIAttributes.GenAiSystemValues.GEMINI.value
            ),
            request_model=kwargs.get("model"),
            server_address=server_address,
            _attach_to_context=False,
        ) as invocation:
            response = wrapped(*args, **kwargs)
            _apply_embedding_response_attributes(response, invocation)
            if not _HAS_EMBED_USAGE_METADATA:
                _RAW_RESPONSE_BODY.set(None)
            return response

    return instrumented_embed_content


def _create_instrumented_async_embed_content(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., Awaitable[EmbedContentResponse]],
        AsyncModels,
        tuple[Any, ...],
        dict[str, Any],
    ],
    Awaitable[EmbedContentResponse],
]:
    async def instrumented_embed_content(
        wrapped: Callable[..., Awaitable[EmbedContentResponse]],
        instance: AsyncModels,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> EmbedContentResponse:
        is_vertex, server_address = _get_client_info(instance)
        with telemetry_handler.embedding(
            provider=(
                GenAIAttributes.GenAiSystemValues.VERTEX_AI.value
                if is_vertex
                else GenAIAttributes.GenAiSystemValues.GEMINI.value
            ),
            request_model=kwargs.get("model"),
            server_address=server_address,
            _attach_to_context=False,
        ) as invocation:
            response = await wrapped(*args, **kwargs)
            _apply_embedding_response_attributes(response, invocation)
            if not _HAS_EMBED_USAGE_METADATA:
                _RAW_RESPONSE_BODY.set(None)
            return response

    return instrumented_embed_content


def uninstrument_embeddings(snapshot: object) -> None:
    assert isinstance(snapshot, _EmbeddingMethodsSnapshot)
    snapshot.restore()


def instrument_embeddings(
    telemetry_handler: TelemetryHandler,
) -> object:
    snapshot = _EmbeddingMethodsSnapshot()

    wrapped = wrap_function_wrapper(
        "google.genai.models",
        "Models.embed_content",
        _create_instrumented_embed_content(telemetry_handler),
    )
    wrapped2 = wrap_function_wrapper(
        "google.genai.models",
        "AsyncModels.embed_content",
        _create_instrumented_async_embed_content(telemetry_handler),
    )
    _set_co_filename(wrapped)
    _set_co_filename(wrapped2)

    if not _HAS_EMBED_USAGE_METADATA:

        def instrumented_request(
            wrapped: Callable[..., _HttpResponse],
            instance: object,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> _HttpResponse:
            response = wrapped(*args, **kwargs)
            if response and response.body:
                _RAW_RESPONSE_BODY.set(response.body)
            return response

        async def instrumented_async_request(
            wrapped: Callable[..., Awaitable[_HttpResponse]],
            instance: object,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> _HttpResponse:
            response = await wrapped(*args, **kwargs)
            if response and response.body:
                _RAW_RESPONSE_BODY.set(response.body)
            return response

        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.request",
            instrumented_request,
        )
        wrap_function_wrapper(
            "google.genai._api_client",
            "BaseApiClient.async_request",
            instrumented_async_request,
        )

    return snapshot
