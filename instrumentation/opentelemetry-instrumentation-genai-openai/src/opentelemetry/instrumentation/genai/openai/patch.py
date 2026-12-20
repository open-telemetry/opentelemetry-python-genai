# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import array
import base64
import inspect
import json
import logging
from collections.abc import (
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    MutableMapping,
)
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

from openai import AsyncStream, Stream
from openai.types import Completion, CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
    InferenceInvocation,
)
from opentelemetry.util.genai.iterator_capture import IteratorCapture

from ._raw_response import (
    ParsableResponse,
    RawResponseLike,
    wrap_stream_result,
)
from .chat_wrappers import (
    AsyncChatStreamManagerWrapper,
    AsyncChatStreamWrapper,
    ChatStreamManagerWrapper,
    ChatStreamWrapper,
)
from .completion_wrappers import (
    AsyncCompletionStreamWrapper,
    CompletionStreamWrapper,
)
from .utils import (
    _prepare_input_messages,
    _prepare_output_messages,
    _prepare_tool_definitions,
    create_chat_invocation,
    create_completion_invocation,
    get_server_address_and_port,
    get_value,
    is_streaming,
    map_finish_reason,
    set_chat_usage,
    set_completion_response,
    set_system_fingerprint,
)

if TYPE_CHECKING:
    from openai.lib.streaming.chat import (  # pylint: disable=no-name-in-module
        AsyncChatCompletionStreamManager,
        ChatCompletionStreamManager,
    )
    from openai.resources.chat.completions import (
        AsyncCompletions,
        Completions,
    )
    from openai.resources.completions import (
        AsyncCompletions as AsyncLegacyCompletions,
    )
    from openai.resources.completions import (
        Completions as LegacyCompletions,
    )
    from openai.types.chat import CompletionCreateParams

_logger = logging.getLogger(__name__)


def _create_embedding_invocation(
    handler: TelemetryHandler,
    kwargs,
    client_instance,
) -> EmbeddingInvocation:
    address, port = get_server_address_and_port(client_instance)
    invocation = handler.embedding(
        GenAIAttributes.GenAiProviderNameValues.OPENAI.value,
        request_model=get_value(kwargs.get("model")),
        server_address=address if address else None,
        server_port=port if port else None,
        _attach_to_context=False,
    )

    if (dimensions := get_value(kwargs.get("dimensions"))) is not None:
        invocation.dimension_count = dimensions

    if (
        encoding_format := get_value(kwargs.get("encoding_format"))
    ) is not None:
        invocation.encoding_formats = [encoding_format]

    return invocation


@contextmanager
def _capture_chat_request(
    kwargs: CompletionCreateParams,
    invocation: InferenceInvocation,
    capture_content: bool,
) -> Iterator[None]:
    """Record ``messages`` and ``tools`` on ``invocation`` as the SDK reads them."""
    if not capture_content:
        yield
        return

    # IteratorCapture rewrites the request properties in place; TypedDict keys
    # are not visible to a MutableMapping[str, object] parameter.
    properties = cast("MutableMapping[str, object]", kwargs)
    messages_capture = IteratorCapture.from_property(properties, "messages")
    tools_capture = IteratorCapture.from_property(properties, "tools")
    try:
        yield
    finally:
        # The SDK consumes request iterators even when it raises.
        invocation.input_messages = (
            messages_capture.extract(_prepare_input_messages) or []
        )
        invocation.tool_definitions = tools_capture.extract(
            _prepare_tool_definitions
        )


def chat_completions_create_v_new(
    handler: TelemetryHandler,
):
    """Wrap the `create` method of the `ChatCompletion` class to trace it."""
    capture_content = handler.should_capture_content()

    def traced_method(wrapped, instance, args, kwargs):
        chat_invocation = create_chat_invocation(handler, kwargs, instance)

        with chat_invocation.activate():
            with _capture_chat_request(
                kwargs, chat_invocation, capture_content
            ):
                result = wrapped(*args, **kwargs)

            if is_streaming(kwargs):
                return wrap_stream_result(
                    ChatStreamWrapper,
                    result,
                    chat_invocation,
                    capture_content,
                )

            _set_response_properties(chat_invocation, result, capture_content)
            chat_invocation.stop()
            return result

    return traced_method


def async_chat_completions_create_v_new(
    handler: TelemetryHandler,
):
    """Wrap the `create` method of the `AsyncChatCompletion` class to trace it."""
    capture_content = handler.should_capture_content()

    async def traced_method(wrapped, instance, args, kwargs):
        chat_invocation = create_chat_invocation(handler, kwargs, instance)

        with chat_invocation.activate():
            with _capture_chat_request(
                kwargs, chat_invocation, capture_content
            ):
                result = await wrapped(*args, **kwargs)

            if is_streaming(kwargs):
                return wrap_stream_result(
                    AsyncChatStreamWrapper,
                    result,
                    chat_invocation,
                    capture_content,
                )

            _set_response_properties(chat_invocation, result, capture_content)
            chat_invocation.stop()
            return result

    return traced_method


def chat_completions_stream(
    wrapped: Callable[..., ChatCompletionStreamManager[Any]],
    instance: Completions,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ChatStreamManagerWrapper[Any]:
    """Wrap the manager returned by `Completions.stream`."""
    return ChatStreamManagerWrapper(wrapped(*args, **kwargs))


def async_chat_completions_stream(
    wrapped: Callable[..., AsyncChatCompletionStreamManager[Any]],
    instance: AsyncCompletions,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> AsyncChatStreamManagerWrapper[Any]:
    """Wrap the manager returned by `AsyncCompletions.stream`."""
    return AsyncChatStreamManagerWrapper(wrapped(*args, **kwargs))


def completions_create(
    handler: TelemetryHandler,
) -> Callable[..., Completion | Stream[Completion] | CompletionStreamWrapper]:
    """Wrap the legacy ``Completions.create`` to trace it as text_completion."""

    def traced_method(
        wrapped: Callable[..., Completion | Stream[Completion]],
        instance: LegacyCompletions,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Completion | Stream[Completion] | CompletionStreamWrapper:
        invocation = create_completion_invocation(handler, kwargs, instance)
        with invocation.activate():
            result = wrapped(*args, **kwargs)
            if is_streaming(kwargs):
                return wrap_stream_result(
                    CompletionStreamWrapper,
                    result,
                    invocation,
                    invocation.should_capture_content,
                )
            _stop_completion(invocation, result)
            return result

    return traced_method


def async_completions_create(
    handler: TelemetryHandler,
) -> Callable[
    ...,
    Awaitable[
        Completion | AsyncStream[Completion] | AsyncCompletionStreamWrapper
    ],
]:
    """Wrap the legacy ``AsyncCompletions.create`` to trace it as text_completion."""

    async def traced_method(
        wrapped: Callable[
            ..., Awaitable[Completion | AsyncStream[Completion]]
        ],
        instance: AsyncLegacyCompletions,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Completion | AsyncStream[Completion] | AsyncCompletionStreamWrapper:
        invocation = create_completion_invocation(handler, kwargs, instance)
        with invocation.activate():
            result = await wrapped(*args, **kwargs)
            if is_streaming(kwargs):
                return wrap_stream_result(
                    AsyncCompletionStreamWrapper,
                    result,
                    invocation,
                    invocation.should_capture_content,
                )
            _stop_completion(invocation, result)
            return result

    return traced_method


def embeddings_create(handler: TelemetryHandler):
    """Wrap the `create` method of the `Embeddings` class to trace it."""

    def traced_method(wrapped, instance, args, kwargs):
        with _create_embedding_invocation(
            handler, kwargs, instance
        ) as invocation:
            result = wrapped(*args, **kwargs)
            _safe_set_embeddings_response_properties(invocation, result)
        return result

    return traced_method


def async_embeddings_create(handler: TelemetryHandler):
    """Wrap the `create` method of the `AsyncEmbeddings` class to trace it."""

    async def traced_method(wrapped, instance, args, kwargs):
        with _create_embedding_invocation(
            handler, kwargs, instance
        ) as invocation:
            result = await wrapped(*args, **kwargs)
            _safe_set_embeddings_response_properties(invocation, result)
        return result

    return traced_method


def _set_response_properties(
    chat_invocation: InferenceInvocation,
    result: ChatCompletion | ParsableResponse,
    capture_content: bool,
) -> InferenceInvocation:
    if isinstance(result, ParsableResponse):
        # with_raw_response: safe to parse() here since this is the
        # non-streaming path, so it has no side effects on the caller's stream.
        result = result.parse()

    if getattr(result, "model", None):
        chat_invocation.response_model_name = result.model

    if getattr(result, "choices", None):
        finish_reasons = []
        for choice in result.choices:
            finish_reasons.append(map_finish_reason(choice.finish_reason))

        chat_invocation.finish_reasons = finish_reasons

        if capture_content:  # optimization
            chat_invocation.output_messages = _prepare_output_messages(
                result.choices
            )

    if getattr(result, "id", None):
        chat_invocation.response_id = result.id

    if getattr(result, "service_tier", None):
        chat_invocation.response_service_tier = result.service_tier

    if getattr(result, "usage", None):
        set_chat_usage(invocation=chat_invocation, usage=result.usage)

    if getattr(result, "system_fingerprint", None):
        set_system_fingerprint(chat_invocation, result.system_fingerprint)

    return chat_invocation


def _stop_completion(
    invocation: InferenceInvocation,
    result: Completion | ParsableResponse,
) -> None:
    if isinstance(result, ParsableResponse):
        if inspect.iscoroutinefunction(result.parse):
            # Async with_streaming_response: the caller awaits parse(), which
            # reads the body, so there is nothing to record yet.
            invocation.stop()
            return
        # with_raw_response: parse() memoizes its result, so the caller's own
        # parse() returns the same object.
        result = result.parse()
    if isinstance(result, Completion):
        invocation.response_model_name = result.model
        set_completion_response(
            invocation,
            response_id=result.id,
            system_fingerprint=result.system_fingerprint,
            usage=result.usage,
            finish_reasons=[choice.finish_reason for choice in result.choices],
            texts=[choice.text for choice in result.choices]
            if invocation.should_capture_content
            else None,
        )
    invocation.stop()


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _read_embeddings_payload(
    result: CreateEmbeddingResponse | ParsableResponse,
) -> Mapping[str, Any] | CreateEmbeddingResponse | None:
    if isinstance(result, RawResponseLike):
        http_response = result.http_response
        if inspect.iscoroutinefunction(result.parse) or not getattr(
            http_response, "is_stream_consumed", False
        ):
            # with_streaming_response: avoid buffering an unread stream.
            return None
        try:
            payload = json.loads(http_response.content)
        except (TypeError, ValueError, AttributeError):
            return None
        return payload if isinstance(payload, Mapping) else None
    if isinstance(result, ParsableResponse):
        return None
    return result


def _set_embeddings_response_properties(
    invocation: EmbeddingInvocation,
    result: CreateEmbeddingResponse | ParsableResponse,
) -> None:
    payload = _read_embeddings_payload(result)
    if payload is None:
        return

    model = _field(payload, "model")
    if isinstance(model, str) and model:
        invocation.response_model_name = model

    # Set embeddings dimensions if we can determine it from the response
    data = _field(payload, "data")
    if isinstance(data, list) and len(data) > 0:
        embedding = _field(data[0], "embedding")
        if embedding:
            if isinstance(embedding, str):
                try:
                    embedding = array.array("f", base64.b64decode(embedding))
                except ValueError:
                    _logger.debug(
                        "Failed to decode base64 embedding dimensions",
                        exc_info=True,
                    )
                else:
                    invocation.dimension_count = len(embedding)
            else:
                invocation.dimension_count = len(embedding)

    # Embeddings only have input tokens; output tokens are not applicable.
    usage = _field(payload, "usage")
    prompt_tokens = _field(usage, "prompt_tokens") if usage else None
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        invocation.input_tokens = prompt_tokens


def _safe_set_embeddings_response_properties(
    invocation: EmbeddingInvocation,
    result: CreateEmbeddingResponse | ParsableResponse,
) -> None:
    """Best-effort wrapper around ``_set_embeddings_response_properties``.

    Instrumentation must never break the wrapped library call, so extraction
    errors (e.g., from an unexpected SDK response shape) are caught and logged
    rather than propagated.
    """
    try:
        _set_embeddings_response_properties(invocation, result)
    except Exception:  # pylint: disable=broad-except
        _logger.debug(
            "Failed to extract embeddings response properties",
            exc_info=True,
        )
