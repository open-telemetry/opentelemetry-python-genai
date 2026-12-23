# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Patching functions for Portkey AI instrumentation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.portkey.utils import (
    create_inference_invocation,
    is_streaming,
    prepare_input_messages,
    prepare_tool_definitions,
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
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from typing import Protocol, TypeVar

    from portkey_ai.api_resources.apis import (
        chat_complete,
        generation,
    )
    from portkey_ai.api_resources.streaming import AsyncStream, Stream
    from portkey_ai.api_resources.types.chat_complete_type import (
        ChatCompletionChunk,
        ChatCompletions,
    )
    from portkey_ai.api_resources.types.generation_type import (
        PromptCompletion,
        PromptCompletionChunk,
    )

    _SyncCompletions = chat_complete.Completions | generation.Completions
    _AsyncCompletions = (
        chat_complete.AsyncCompletions | generation.AsyncCompletions
    )
    _CompletionsClass = type[_SyncCompletions | _AsyncCompletions]
    _SyncCompletionResult = (
        ChatCompletions
        | Iterator[ChatCompletionChunk]
        | PromptCompletion
        | Stream[PromptCompletionChunk]
    )
    _AsyncCompletionResult = (
        ChatCompletions
        | AsyncIterator[ChatCompletionChunk]
        | PromptCompletion
        | AsyncStream[PromptCompletionChunk]
    )

    _CompletionsT = TypeVar(
        "_CompletionsT", bound=_SyncCompletions | _AsyncCompletions
    )
    _CompletionsT_contra = TypeVar(
        "_CompletionsT_contra",
        bound=_SyncCompletions | _AsyncCompletions,
        contravariant=True,
    )
    _ResultT = TypeVar(
        "_ResultT",
        bound=_SyncCompletionResult | Awaitable[_AsyncCompletionResult],
    )

    class _CompletionsWrapper(Protocol[_CompletionsT_contra, _ResultT]):
        def __call__(
            self,
            wrapped: Callable[..., _ResultT],
            instance: _CompletionsT_contra,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            /,
        ) -> _ResultT: ...

    _SyncCompletionsWrapper = _CompletionsWrapper[
        _SyncCompletions, _SyncCompletionResult
    ]
    _AsyncCompletionsWrapper = _CompletionsWrapper[
        _AsyncCompletions, Awaitable[_AsyncCompletionResult]
    ]

_patched_targets: list[tuple[_CompletionsClass, str]] = []


def patch_portkey(handler: TelemetryHandler) -> None:
    """Apply patches to Portkey AI completion methods."""
    if _patched_targets:
        return

    from portkey_ai.api_resources.apis import chat_complete, generation

    applied: list[tuple[_CompletionsClass, str]] = []

    def _apply(
        cls: type[_CompletionsT],
        method: str,
        wrapper: _CompletionsWrapper[_CompletionsT, _ResultT],
    ) -> None:
        wrap_function_wrapper(cls, method, wrapper)
        applied.append((cls, method))

    try:
        _apply(
            chat_complete.Completions,
            "create",
            _sync_completions_create(handler, is_prompt=False),
        )
        # AsyncCompletions was added after portkey-ai 1.0.0.
        if hasattr(chat_complete, "AsyncCompletions"):
            _apply(
                chat_complete.AsyncCompletions,
                "create",
                _async_completions_create(handler, is_prompt=False),
            )
        _apply(
            generation.Completions,
            "create",
            _sync_completions_create(handler, is_prompt=True),
        )
        if hasattr(generation, "AsyncCompletions"):
            _apply(
                generation.AsyncCompletions,
                "create",
                _async_completions_create(handler, is_prompt=True),
            )
    except BaseException:
        for cls, method in reversed(applied):
            unwrap(cls, method)
        raise
    _patched_targets.extend(applied)


def unpatch_portkey() -> None:
    """Remove patches from Portkey AI completion methods."""
    while _patched_targets:
        cls, method = _patched_targets.pop()
        unwrap(cls, method)


def _sync_completions_create(
    handler: TelemetryHandler,
    *,
    is_prompt: bool = False,
) -> _SyncCompletionsWrapper:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., _SyncCompletionResult],
        instance: _SyncCompletions,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> _SyncCompletionResult:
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
) -> _AsyncCompletionsWrapper:
    capture_content = handler.should_capture_content()

    async def traced_method(
        wrapped: Callable[..., Awaitable[_AsyncCompletionResult]],
        instance: _AsyncCompletions,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> _AsyncCompletionResult:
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

    return traced_method
