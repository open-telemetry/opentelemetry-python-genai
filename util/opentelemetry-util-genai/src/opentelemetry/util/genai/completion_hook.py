# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""This module defines the generic hooks for GenAI content completion.

The hooks are specified as part of semconv in `Uploading content to external storage
<https://github.com/open-telemetry/semantic-conventions/blob/v1.37.0/docs/gen-ai/gen-ai-spans.md#uploading-content-to-external-storage>`__.

This module defines the `CompletionHook` base class that custom implementations should subclass,
and a `load_completion_hook` function to load it from an entry point.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

from opentelemetry.context import Context
from opentelemetry.logs import LogRecord
from opentelemetry.trace import Span
from opentelemetry.util._importlib_metadata import (
    entry_points,  # pyright: ignore[reportUnknownVariableType]
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
    OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK,
)
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import _resolve_envvar
from opentelemetry.util.types import AttributeValue

_logger = logging.getLogger(__name__)


class CompletionHook:
    """Base class for hooks called on completion of a GenAI operation.

    Subclass this type and override :meth:`on_content` (and optionally
    :meth:`enabled`) to inspect, transform, or upload GenAI content to external
    storage such as a database, a file system, or a cloud storage service.

    .. note::
        Hooks provided to ``TelemetryHandler`` or returned from :func:`load_completion_hook`
        are wrapped so any exception raised by :meth:`enabled`, :meth:`on_content`, or
        :meth:`on_completion` is logged and swallowed. Instrumentation code does not need
        a ``try``/``except`` around hook calls - exceptions never escape into the
        instrumented application.
    """

    def enabled(
        self,
        *,
        operation_name: str | None = None,
        context: Context | None = None,
    ) -> bool:
        """Return whether this hook should capture and receive content.

        Evaluated dynamically when determining whether content should be
        captured and before invoking the hook when an operation finishes.
        Returning ``False`` skips this hook without disabling inline content
        capture configured via
        :class:`~opentelemetry.util.genai.types.ContentCapturingMode`.

        Args:
            operation_name: The ``gen_ai.operation.name`` value for the
                operation, or ``None`` when queried outside a specific
                invocation.
            context: The OpenTelemetry context for the operation, or the
                current context when queried from ``TelemetryHandler``.
        """
        return True

    def on_content(
        self,
        *,
        attributes: dict[str, AttributeValue],
        span: Span,
        event_attributes: dict[str, AttributeValue] | None = None,
        operation_name: str | None = None,
    ) -> None:
        """Handle in-scope content attributes for a completing GenAI operation.

        Called after non-content attributes are recorded on ``span`` and before
        content attributes are recorded on ``span`` or the emitted event.
        Implementations may mutate ``attributes`` in place (for example, to
        redact values or replace parts) and add reference attributes (such as
        ``*_ref``) via ``span.set_attributes(...)`` and ``event_attributes``.

        Args:
            attributes: Mutable mapping of non-empty in-scope content capture
                attributes keyed by semantic convention attribute name.
            span: The span associated with the GenAI operation.
            event_attributes: Mutable mapping of attributes for the operation's
                event when an event will be emitted, or ``None`` otherwise.
            operation_name: The ``gen_ai.operation.name`` value for the
                operation.
        """
        return

    def on_completion(
        self,
        *,
        inputs: list[InputMessage],
        outputs: list[OutputMessage],
        system_instruction: list[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
        span: Span | None = None,
        log_record: LogRecord | None = None,
    ) -> None:
        """Handle completion content for a GenAI operation.

        .. deprecated:: 1.4b0
            Override :meth:`on_content` instead.

        Args:
            inputs: The inputs of the GenAI interaction.
            outputs: The outputs of the GenAI interaction.
            system_instruction: The system instruction of the GenAI
                interaction.
            tool_definitions: The list of source system tool definitions
                available to the GenAI agent or model.
            span: The span associated with the GenAI interaction.
            log_record: The event log associated with the GenAI
                interaction.
        """
        return


@runtime_checkable
class _LegacyCompletionHook(Protocol):
    """Structural protocol for legacy hooks that do not subclass ``CompletionHook``."""

    def on_completion(
        self,
        *,
        inputs: list[InputMessage],
        outputs: list[OutputMessage],
        system_instruction: list[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
        span: Span | None = None,
        log_record: LogRecord | None = None,
    ) -> None: ...


class _NoOpCompletionHook(CompletionHook):
    def enabled(
        self,
        *,
        operation_name: str | None = None,
        context: Context | None = None,
    ) -> bool:
        return False

    def on_completion(self, **kwargs: Any) -> None:
        return None


class _SafeCompletionHook(CompletionHook):
    """Wraps a :class:`CompletionHook` so exceptions raised by hook methods
    are logged and swallowed instead of propagating to the caller.

    Instrumentation code calls hooks from telemetry paths that must not surface
    telemetry errors to the user's application. Wrapping at the boundary keeps
    each call site free of repetitive ``try/except`` blocks.
    """

    def __init__(
        self, wrapped: CompletionHook | _LegacyCompletionHook
    ) -> None:
        self._wrapped = wrapped

    def enabled(
        self,
        *,
        operation_name: str | None = None,
        context: Context | None = None,
    ) -> bool:
        if not isinstance(self._wrapped, CompletionHook):
            return True
        try:
            return bool(
                self._wrapped.enabled(
                    operation_name=operation_name,
                    context=context,
                )
            )
        except Exception as ex:  # pylint: disable=broad-except
            _logger.warning(
                "CompletionHook %r raised an exception; suppressing",
                self._wrapped,
                exc_info=ex,
            )
            return False

    def on_content(
        self,
        *,
        attributes: dict[str, AttributeValue],
        span: Span,
        event_attributes: dict[str, AttributeValue] | None = None,
        operation_name: str | None = None,
    ) -> None:
        if not isinstance(self._wrapped, CompletionHook):
            return
        try:
            self._wrapped.on_content(
                attributes=attributes,
                span=span,
                event_attributes=event_attributes,
                operation_name=operation_name,
            )
        except Exception as ex:  # pylint: disable=broad-except
            _logger.warning(
                "CompletionHook %r raised an exception; suppressing",
                self._wrapped,
                exc_info=ex,
            )

    def on_completion(self, **kwargs: Any) -> None:
        try:
            self._wrapped.on_completion(**kwargs)
        except Exception as ex:  # pylint: disable=broad-except
            _logger.warning(
                "CompletionHook %r raised an exception; suppressing",
                self._wrapped,
                exc_info=ex,
            )


def load_completion_hook() -> CompletionHook:
    """Load the completion hook from entry point or return a noop implementation

    This function loads an completion hook from the entry point group
    ``opentelemetry_genai_completion_hook`` with name coming from
    :envvar:`OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK` (falling back to the
    deprecated :envvar:`OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK` when unset
    or empty). If the configured name cannot be resolved to a valid hook, a
    warning is logged and a no-op implementation is returned.

    The returned hook wraps the user-provided implementation so any exception
    raised by :meth:`~CompletionHook.enabled`, :meth:`~CompletionHook.on_content`,
    or :meth:`~CompletionHook.on_completion` is logged and swallowed.
    """
    resolved = _resolve_envvar(
        OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK,
        OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
        log=_logger,
    )
    if resolved is None:
        return _NoOpCompletionHook()
    envvar_name, hook_name = resolved

    hook_names: list[str] = []
    for entry_point in entry_points(
        group="opentelemetry_genai_completion_hook"
    ):
        name = entry_point.name
        hook_names.append(name)
        try:
            if hook_name != name:
                continue

            hook = entry_point.load()()
            if not isinstance(hook, (CompletionHook, _LegacyCompletionHook)):
                _logger.warning(
                    "%s is not a valid CompletionHook. Using noop", name
                )
                continue

            _logger.debug("Using CompletionHook %s", name)
            return _SafeCompletionHook(hook)

        except Exception:  # pylint: disable=broad-except
            _logger.exception(
                "CompletionHook %s configuration failed. Using noop", name
            )

    if hook_name not in hook_names:
        _logger.warning(
            "%s is not a valid option for %s. Must be one of %s. Using noop.",
            hook_name,
            envvar_name,
            ", ".join(hook_names) or "none",
        )
    return _NoOpCompletionHook()


__all__ = ["CompletionHook", "load_completion_hook"]
