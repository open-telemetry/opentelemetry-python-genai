# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Patching functions for Portkey AI instrumentation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, cast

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
    from portkey_ai.api_resources.apis import (
        chat_complete,
        generation,
    )

    _CompletionsClass = type[
        chat_complete.Completions
        | chat_complete.AsyncCompletions
        | generation.Completions
        | generation.AsyncCompletions
    ]

_patched_targets: list[tuple[_CompletionsClass, str]] = []


def patch_portkey(handler: TelemetryHandler) -> None:
    """Apply patches to Portkey AI completion methods."""
    if _patched_targets:
        return

    from portkey_ai.api_resources.apis import chat_complete, generation

    targets: list[tuple[_CompletionsClass, str, Callable[..., Any]]] = [
        (
            chat_complete.Completions,
            "create",
            _sync_completions_create(handler, is_prompt=False),
        ),
    ]
    # AsyncCompletions was added after portkey-ai 1.0.0.
    if hasattr(chat_complete, "AsyncCompletions"):
        targets.append(
            (
                chat_complete.AsyncCompletions,
                "create",
                _async_completions_create(handler, is_prompt=False),
            )
        )
    targets.append(
        (
            generation.Completions,
            "create",
            _sync_completions_create(handler, is_prompt=True),
        )
    )
    if hasattr(generation, "AsyncCompletions"):
        targets.append(
            (
                generation.AsyncCompletions,
                "create",
                _async_completions_create(handler, is_prompt=True),
            )
        )

    applied: list[tuple[_CompletionsClass, str]] = []
    try:
        for cls, method, wrapper in targets:
            wrap_function_wrapper(cls, method, wrapper)
            applied.append((cls, method))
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
