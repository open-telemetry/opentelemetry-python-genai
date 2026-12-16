# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Client leaf-operation suppression via well-known OTel Context keys.

Uses plain-string Context keys so zero-dependency SDKs and layered GenAI
instrumentations can suppress duplicate leaf spans across package boundaries
using only ``opentelemetry-api``.
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Final, Literal

from opentelemetry import context as otel_context
from opentelemetry.context import Context

from ._scoping import use_context

ClientOperation = Literal[
    "inference",
    "embedding",
    "embeddings",
    "retrieval",
    "fetch_response",
]

# Plain-string Context keys (no random UUID) for cross-package interop.
CLIENT_INFERENCE_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.inference.context"
)
CLIENT_EMBEDDING_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.embedding.context"
)
CLIENT_RETRIEVAL_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.retrieval.context"
)
CLIENT_FETCH_RESPONSE_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.fetch_response.context"
)

_OPERATION_KEYS: Final[dict[str, str]] = {
    "inference": CLIENT_INFERENCE_CONTEXT_KEY,
    "embedding": CLIENT_EMBEDDING_CONTEXT_KEY,
    "embeddings": CLIENT_EMBEDDING_CONTEXT_KEY,
    "retrieval": CLIENT_RETRIEVAL_CONTEXT_KEY,
    "fetch_response": CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
}

_ALL_CLIENT_KEYS: Final[tuple[str, ...]] = (
    CLIENT_INFERENCE_CONTEXT_KEY,
    CLIENT_EMBEDDING_CONTEXT_KEY,
    CLIENT_RETRIEVAL_CONTEXT_KEY,
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
)


def _resolve_key(operation: str) -> str:
    try:
        return _OPERATION_KEYS[operation]
    except KeyError as exc:
        raise ValueError(f"Unknown client operation: {operation!r}") from exc


def _is_active_marker(value: object) -> bool:
    """Return True for valid suppression markers (True, mapping, or context data)."""
    return (
        value is True
        or isinstance(value, MutableMapping)
        or callable(getattr(value, "merge", None))
    )


def is_operation_suppressed(
    operation: ClientOperation | str,
    context: Context | None = None,
) -> bool:
    """Return ``True`` if an outer ``operation`` of the same type is active."""
    value = otel_context.get_value(_resolve_key(operation), context=context)
    return _is_active_marker(value)


def with_suppressed_operation(
    operation: ClientOperation | str,
    *,
    context: Context | None = None,
) -> Context:
    """Return a ``Context`` marking ``operation`` active so inner layers suppress."""
    base = otel_context.get_current() if context is None else context
    key = _resolve_key(operation)
    if _is_active_marker(otel_context.get_value(key, context=base)):
        return base
    return otel_context.set_value(key, True, context=base)


@contextmanager
def suppress_operation(
    operation: ClientOperation | str,
    *,
    context: Context | None = None,
) -> Iterator[Context]:
    """Context manager marking ``operation`` active for nested suppression."""
    new_ctx = with_suppressed_operation(operation, context=context)
    with use_context(new_ctx):
        yield new_ctx


def clear_client_operations(context: Context | None = None) -> Context:
    """Clear all client leaf-operation suppression keys on ``context``."""
    updated = otel_context.get_current() if context is None else context
    for key in _ALL_CLIENT_KEYS:
        if otel_context.get_value(key, context=updated) is not None:
            updated = otel_context.set_value(key, None, context=updated)
    return updated
