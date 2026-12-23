# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Patching functions for Portkey AI instrumentation."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, cast

from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.portkey.utils import (
    create_embedding_invocation,
    create_inference_invocation,
    is_streaming,
    prepare_input_messages,
    prepare_tool_definitions,
    set_embedding_response_properties,
    set_response_properties,
)
from opentelemetry.instrumentation.genai.portkey.wrappers import (
    AsyncPortkeyStreamWrapper,
    PortkeyStreamWrapper,
)
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.iterator_capture import IteratorCapture

if TYPE_CHECKING:
    from portkey_ai.api_resources.apis.embeddings import (
        AsyncEmbeddings,
        Embeddings,
    )
    from portkey_ai.api_resources.types.embeddings_type import (
        CreateEmbeddingResponse,
    )

logger = logging.getLogger(__name__)

_CHAT_COMPLETE_MODULE = "portkey_ai.api_resources.apis.chat_complete"
_GENERATION_MODULE = "portkey_ai.api_resources.apis.generation"
_EMBEDDINGS_MODULE = "portkey_ai.api_resources.apis.embeddings"
_COMPLETIONS_CLASS = "Completions"
_ASYNC_COMPLETIONS_CLASS = "AsyncCompletions"
_EMBEDDINGS_CLASS = "Embeddings"
_ASYNC_EMBEDDINGS_CLASS = "AsyncEmbeddings"


def _default_embedding_model(
    cls: type[Embeddings | AsyncEmbeddings],
) -> str | None:
    create = cast("Callable[..., object]", vars(cls)["create"])
    param = inspect.signature(create).parameters.get("model")
    return (
        param.default
        if param is not None and isinstance(param.default, str)
        else None
    )


def patch_portkey(handler: TelemetryHandler) -> None:
    """Apply patches to Portkey AI completion and embedding methods."""
    try:
        wrap_function_wrapper(
            _CHAT_COMPLETE_MODULE,
            f"{_COMPLETIONS_CLASS}.create",
            _sync_completions_create(handler, is_prompt=False),
        )
        wrap_function_wrapper(
            _CHAT_COMPLETE_MODULE,
            f"{_ASYNC_COMPLETIONS_CLASS}.create",
            _async_completions_create(handler, is_prompt=False),
        )
    except (ImportError, AttributeError) as exc:
        logger.debug("Failed to patch Portkey chat completions: %s", exc)

    try:
        wrap_function_wrapper(
            _GENERATION_MODULE,
            f"{_COMPLETIONS_CLASS}.create",
            _sync_completions_create(handler, is_prompt=True),
        )
        wrap_function_wrapper(
            _GENERATION_MODULE,
            f"{_ASYNC_COMPLETIONS_CLASS}.create",
            _async_completions_create(handler, is_prompt=True),
        )
    except (ImportError, AttributeError) as exc:
        logger.debug("Failed to patch Portkey prompt completions: %s", exc)

    try:
        from portkey_ai.api_resources.apis import (  # pylint: disable=import-outside-toplevel
            embeddings,
        )

        wrap_function_wrapper(
            _EMBEDDINGS_MODULE,
            f"{_EMBEDDINGS_CLASS}.create",
            _sync_embeddings_create(
                handler,
                default_model=_default_embedding_model(embeddings.Embeddings),
            ),
        )
    except (ImportError, AttributeError) as exc:
        logger.debug("Failed to patch Portkey embeddings: %s", exc)

    try:
        from portkey_ai.api_resources.apis import (  # pylint: disable=import-outside-toplevel
            embeddings,
        )

        wrap_function_wrapper(
            _EMBEDDINGS_MODULE,
            f"{_ASYNC_EMBEDDINGS_CLASS}.create",
            _async_embeddings_create(
                handler,
                default_model=_default_embedding_model(
                    embeddings.AsyncEmbeddings
                ),
            ),
        )
    except (ImportError, AttributeError) as exc:
        logger.debug("Failed to patch Portkey async embeddings: %s", exc)


def unpatch_portkey() -> None:
    """Remove patches from Portkey AI completion and embedding methods."""
    try:
        from portkey_ai.api_resources.apis import (  # pylint: disable=import-outside-toplevel
            chat_complete,
        )

        unwrap(chat_complete.Completions, "create")
        unwrap(chat_complete.AsyncCompletions, "create")
    except (ImportError, AttributeError):
        pass

    try:
        from portkey_ai.api_resources.apis import (  # pylint: disable=import-outside-toplevel
            generation,
        )

        unwrap(generation.Completions, "create")
        unwrap(generation.AsyncCompletions, "create")
    except (ImportError, AttributeError):
        pass

    try:
        from portkey_ai.api_resources.apis import (  # pylint: disable=import-outside-toplevel
            embeddings,
        )

        unwrap(embeddings.Embeddings, "create")
        if hasattr(embeddings, _ASYNC_EMBEDDINGS_CLASS):
            unwrap(embeddings.AsyncEmbeddings, "create")
    except (ImportError, AttributeError):
        pass


def _sync_completions_create(
    handler: TelemetryHandler,
    *,
    is_prompt: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        messages_capture = IteratorCapture.from_property(
            kwargs, "messages", enabled=capture_content
        )
        tools_capture = IteratorCapture.from_property(
            kwargs, "tools", enabled=capture_content
        )
        invocation = create_inference_invocation(
            handler, instance, kwargs, is_prompt=is_prompt
        )
        with invocation.activate():
            try:
                result = wrapped(*args, **kwargs)
            finally:
                invocation.input_messages = (
                    messages_capture.extract(prepare_input_messages) or []
                )
                invocation.tool_definitions = tools_capture.extract(
                    prepare_tool_definitions
                )
            if is_streaming(kwargs):
                return PortkeyStreamWrapper(
                    result, invocation, capture_content
                )

            set_response_properties(invocation, result, capture_content)
            invocation.stop()
            return result

    return traced_method


def _async_completions_create(
    handler: TelemetryHandler,
    *,
    is_prompt: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        messages_capture = IteratorCapture.from_property(
            kwargs, "messages", enabled=capture_content
        )
        tools_capture = IteratorCapture.from_property(
            kwargs, "tools", enabled=capture_content
        )
        invocation = create_inference_invocation(
            handler, instance, kwargs, is_prompt=is_prompt
        )
        with invocation.activate():
            try:
                result = await wrapped(*args, **kwargs)
            finally:
                invocation.input_messages = (
                    messages_capture.extract(prepare_input_messages) or []
                )
                invocation.tool_definitions = tools_capture.extract(
                    prepare_tool_definitions
                )
            if is_streaming(kwargs):
                return AsyncPortkeyStreamWrapper(
                    result, invocation, capture_content
                )

            set_response_properties(invocation, result, capture_content)
            invocation.stop()
            return result

    return cast(Callable[..., Any], traced_method)


def _sync_embeddings_create(
    handler: TelemetryHandler,
    *,
    default_model: str | None = None,
) -> Callable[..., CreateEmbeddingResponse]:
    def traced_method(
        wrapped: Callable[..., CreateEmbeddingResponse],
        instance: Embeddings,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> CreateEmbeddingResponse:
        with create_embedding_invocation(
            handler, instance, kwargs, default_model=default_model
        ) as invocation:
            result = wrapped(*args, **kwargs)
            set_embedding_response_properties(invocation, result)
            return result

    return traced_method


def _async_embeddings_create(
    handler: TelemetryHandler,
    *,
    default_model: str | None = None,
) -> Callable[..., Awaitable[CreateEmbeddingResponse]]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[CreateEmbeddingResponse]],
        instance: AsyncEmbeddings,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> CreateEmbeddingResponse:
        with create_embedding_invocation(
            handler, instance, kwargs, default_model=default_model
        ) as invocation:
            result = await wrapped(*args, **kwargs)
            set_embedding_response_properties(invocation, result)
            return result

    return traced_method
