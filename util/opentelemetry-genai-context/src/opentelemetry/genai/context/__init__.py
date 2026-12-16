# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Process-local OpenTelemetry Context propagation for GenAI instrumentations.

Depends only on ``opentelemetry-api`` so native agent SDKs, frameworks, and
standalone LLM client instrumentations can share the same Context keys without
pulling in SDK or handler dependencies.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final, Never, TypeVar, overload

from opentelemetry import context as otel_context
from opentelemetry.context import Context

from ._scoping import use_context, wrap_async_generator
from ._suppression import (
    CLIENT_EMBEDDING_CONTEXT_KEY,
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
    CLIENT_INFERENCE_CONTEXT_KEY,
    CLIENT_RETRIEVAL_CONTEXT_KEY,
    ClientOperation,
    clear_client_operations,
    is_operation_suppressed,
    suppress_operation,
    with_suppressed_operation,
)

_T = TypeVar("_T")
_S = TypeVar("_S")


class _UnsetType:
    pass


_UNSET: Final = _UnsetType()

_GENAI_CONTEXT_KEY: Final[str] = "opentelemetry.genai.context"

# Literal semconv attribute keys to avoid an opentelemetry-semantic-conventions dep.
_ATTR_AGENT_NAME: Final[str] = "gen_ai.agent.name"
_ATTR_MAIN_AGENT_NAME: Final[str] = "gen_ai.main_agent.name"


@dataclass(frozen=True, slots=True)
class GenAIContext:
    """Immutable GenAI ambient state stored on an OpenTelemetry ``Context``.

    Attributes:
        agent_name: Innermost active agent or workflow name, or ``None`` if
            unnamed or inside a non-agent wrapper such as ``invoke_runner``.
        main_agent_name: Top-level agent name in the process for this
            invocation tree, or ``None`` if the top-level agent is unnamed.
        main_agent_locked: Whether ``main_agent_name`` has been established by
            the top-level agent or runner. When ``True``, nested invocations
            preserve ``main_agent_name`` even if it is ``None``.
        in_invocation: Whether an agent or runner invocation scope is already
            active in this Context.
        conversation_id: Active conversation or session ID, if propagated.
    """

    agent_name: str | None = None
    main_agent_name: str | None = None
    main_agent_locked: bool = False
    in_invocation: bool = False
    conversation_id: str | None = None


def get_genai_context(context: Context | None = None) -> GenAIContext | None:
    """Return the active ``GenAIContext`` from ``context`` (or current Context)."""
    value = otel_context.get_value(_GENAI_CONTEXT_KEY, context=context)
    return value if isinstance(value, GenAIContext) else None


def get_agent_name(context: Context | None = None) -> str | None:
    """Return the active innermost ``gen_ai.agent.name``, if any."""
    state = get_genai_context(context)
    return state.agent_name if state is not None else None


def get_main_agent_name(context: Context | None = None) -> str | None:
    """Return the top-level ``gen_ai.main_agent.name`` for the invocation tree."""
    state = get_genai_context(context)
    return state.main_agent_name if state is not None else None


def get_conversation_id(context: Context | None = None) -> str | None:
    """Return the ambient ``gen_ai.conversation.id``, if any."""
    state = get_genai_context(context)
    return state.conversation_id if state is not None else None


def is_root_invocation(context: Context | None = None) -> bool:
    """Return ``True`` if no agent or runner invocation is active in ``context``."""
    state = get_genai_context(context)
    return state is None or not state.in_invocation


def get_agent_metric_attributes(
    context: Context | None = None,
) -> dict[str, str]:
    """Read low-cardinality agent attributes for metrics.

    For streaming inference calls, call this at request start so attributes are
    preserved if the caller drains the stream after the agent scope exits.
    """
    state = get_genai_context(context)
    if state is None:
        return {}
    attrs: dict[str, str] = {}
    if state.agent_name is not None:
        attrs[_ATTR_AGENT_NAME] = state.agent_name
    if state.main_agent_name is not None:
        attrs[_ATTR_MAIN_AGENT_NAME] = state.main_agent_name
    return attrs


def with_agent_invocation(
    agent_name: str | None = None,
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> Context:
    """Return a new ``Context`` for entering an agent or workflow invocation.

    Also clears active client leaf-operation suppression keys so model calls
    inside nested agents emit their own telemetry.
    """
    base = clear_client_operations(
        otel_context.get_current() if context is None else context
    )
    existing = get_genai_context(base)
    name = agent_name or None

    if existing is not None and existing.main_agent_locked:
        resolved_main = existing.main_agent_name
    elif not isinstance(main_agent_name, _UnsetType):
        resolved_main = main_agent_name or None
    else:
        resolved_main = name

    resolved_conv = (
        conversation_id
        if conversation_id
        else (existing.conversation_id if existing is not None else None)
    )

    new_state = GenAIContext(
        agent_name=name,
        main_agent_name=resolved_main,
        main_agent_locked=True,
        in_invocation=True,
        conversation_id=resolved_conv,
    )
    return otel_context.set_value(_GENAI_CONTEXT_KEY, new_state, context=base)


def with_runner_invocation(
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> Context:
    """Return a new ``Context`` for entering a runner or entrypoint scope.

    Clears ``agent_name`` and client-operation suppression keys while anchoring
    ``main_agent_name`` across the run (including sibling handoffs) when
    provided.
    """
    base = clear_client_operations(
        otel_context.get_current() if context is None else context
    )
    existing = get_genai_context(base)

    if existing is not None and existing.main_agent_locked:
        resolved_main = existing.main_agent_name
        locked = True
    elif not isinstance(main_agent_name, _UnsetType):
        resolved_main = main_agent_name or None
        locked = True
    else:
        resolved_main = None
        locked = False

    resolved_conv = (
        conversation_id
        if conversation_id
        else (existing.conversation_id if existing is not None else None)
    )

    new_state = GenAIContext(
        agent_name=None,
        main_agent_name=resolved_main,
        main_agent_locked=locked,
        in_invocation=True,
        conversation_id=resolved_conv,
    )
    return otel_context.set_value(_GENAI_CONTEXT_KEY, new_state, context=base)


def with_tool_invocation(context: Context | None = None) -> Context:
    """Return a new ``Context`` for entering a tool execution scope.

    Preserves agent and conversation fields while clearing client leaf-operation
    suppression keys so model, embedding, or retrieval calls inside a tool emit
    their own telemetry.
    """
    return clear_client_operations(
        otel_context.get_current() if context is None else context
    )


def with_conversation_id(
    conversation_id: str | None,
    context: Context | None = None,
) -> Context:
    """Propagate ``gen_ai.conversation.id`` without altering other GenAI fields.

    Passing ``None`` or ``""`` returns ``context`` unchanged so an empty value
    on a child does not erase an enclosing conversation ID.
    """
    base = otel_context.get_current() if context is None else context
    if not conversation_id:
        return base
    existing = get_genai_context(base)
    new_state = GenAIContext(
        agent_name=existing.agent_name if existing is not None else None,
        main_agent_name=(
            existing.main_agent_name if existing is not None else None
        ),
        main_agent_locked=(
            existing.main_agent_locked if existing is not None else False
        ),
        in_invocation=(
            existing.in_invocation if existing is not None else False
        ),
        conversation_id=conversation_id,
    )
    return otel_context.set_value(_GENAI_CONTEXT_KEY, new_state, context=base)


def with_main_agent(
    main_agent_name: str | None,
    *,
    override: bool = False,
    context: Context | None = None,
) -> Context:
    """Explicitly set or clear ``main_agent_name`` without changing ``agent_name``."""
    base = otel_context.get_current() if context is None else context
    existing = get_genai_context(base)
    if existing is not None and existing.main_agent_locked and not override:
        return base

    new_state = GenAIContext(
        agent_name=existing.agent_name if existing is not None else None,
        main_agent_name=main_agent_name or None,
        main_agent_locked=True,
        in_invocation=(
            existing.in_invocation if existing is not None else False
        ),
        conversation_id=(
            existing.conversation_id if existing is not None else None
        ),
    )
    return otel_context.set_value(_GENAI_CONTEXT_KEY, new_state, context=base)


@contextmanager
def agent_invocation(
    agent_name: str | None = None,
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> Iterator[Context]:
    """Context manager for a non-generator agent or workflow invocation."""
    new_ctx = with_agent_invocation(
        agent_name,
        main_agent_name=main_agent_name,
        conversation_id=conversation_id,
        context=context,
    )
    with use_context(new_ctx):
        yield new_ctx


@contextmanager
def runner_invocation(
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> Iterator[Context]:
    """Context manager for a non-generator runner invocation."""
    new_ctx = with_runner_invocation(
        main_agent_name=main_agent_name,
        conversation_id=conversation_id,
        context=context,
    )
    with use_context(new_ctx):
        yield new_ctx


@contextmanager
def tool_invocation(context: Context | None = None) -> Iterator[Context]:
    """Context manager for a tool execution suppression boundary."""
    new_ctx = with_tool_invocation(context=context)
    with use_context(new_ctx):
        yield new_ctx


@overload
def wrap_agent_async_generator(
    agen: AsyncGenerator[_T, _S],
    agent_name: str | None = None,
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, _S]: ...


@overload
def wrap_agent_async_generator(
    agen: AsyncIterable[_T],
    agent_name: str | None = None,
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, None]: ...


def wrap_agent_async_generator(
    agen: AsyncIterable[_T],
    agent_name: str | None = None,
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, Never]:
    """Capture agent context eagerly at call time and wrap an async generator."""
    captured_ctx = with_agent_invocation(
        agent_name,
        main_agent_name=main_agent_name,
        conversation_id=conversation_id,
        context=context,
    )
    return wrap_async_generator(agen, captured_ctx)


@overload
def wrap_runner_async_generator(
    agen: AsyncGenerator[_T, _S],
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, _S]: ...


@overload
def wrap_runner_async_generator(
    agen: AsyncIterable[_T],
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, None]: ...


def wrap_runner_async_generator(
    agen: AsyncIterable[_T],
    *,
    main_agent_name: str | None | _UnsetType = _UNSET,
    conversation_id: str | None = None,
    context: Context | None = None,
) -> AsyncGenerator[_T, Never]:
    """Capture runner context eagerly at call time and wrap an async generator."""
    captured_ctx = with_runner_invocation(
        main_agent_name=main_agent_name,
        conversation_id=conversation_id,
        context=context,
    )
    return wrap_async_generator(agen, captured_ctx)


__all__ = [
    "CLIENT_EMBEDDING_CONTEXT_KEY",
    "CLIENT_FETCH_RESPONSE_CONTEXT_KEY",
    "CLIENT_INFERENCE_CONTEXT_KEY",
    "CLIENT_RETRIEVAL_CONTEXT_KEY",
    "ClientOperation",
    "GenAIContext",
    "agent_invocation",
    "clear_client_operations",
    "get_agent_metric_attributes",
    "get_agent_name",
    "get_conversation_id",
    "get_genai_context",
    "get_main_agent_name",
    "is_operation_suppressed",
    "is_root_invocation",
    "runner_invocation",
    "suppress_operation",
    "tool_invocation",
    "with_agent_invocation",
    "with_conversation_id",
    "with_main_agent",
    "with_runner_invocation",
    "with_suppressed_operation",
    "with_tool_invocation",
    "wrap_agent_async_generator",
    "wrap_runner_async_generator",
]
