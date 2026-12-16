# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""
OpenTelemetry Anthropic Instrumentation
========================================

Instrumentation for the Anthropic Python SDK.

Usage
-----

.. code-block:: python

    from opentelemetry.instrumentation.genai.anthropic import (
        AnthropicInstrumentor,
    )
    import anthropic

    # Enable instrumentation
    AnthropicInstrumentor().instrument()

    # Use Anthropic client normally
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello!"}],
    )

Configuration
-------------

Message content capture can be enabled by setting the environment variable:
``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true``

API
---
"""

from collections.abc import Callable, Collection
from typing import Any

from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.anthropic.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import TelemetryHandler

from .package import _instruments
from .patch import (
    async_messages_create,
    async_messages_stream,
    async_response_context_manager_exit,
    messages_create,
    messages_stream,
    response_context_manager_exit,
)


def _is_parse_supported() -> bool:
    """Check if parse() is available on the Messages classes.

    Messages.parse() for structured outputs was added in a newer anthropic
    SDK release; create() and stream() are always present.
    """
    try:
        from anthropic.resources.messages import (  # pylint: disable=import-outside-toplevel
            AsyncMessages,
            Messages,
        )

        return hasattr(Messages, "parse") and hasattr(AsyncMessages, "parse")
    except ImportError:
        return False


def _is_beta_messages_supported() -> bool:
    """Check if beta Messages classes are available on the anthropic SDK."""
    try:
        from anthropic.resources.beta.messages import (  # pylint: disable=import-outside-toplevel
            AsyncMessages,
            Messages,
        )

        return (
            hasattr(Messages, "create")
            and hasattr(AsyncMessages, "create")
            and hasattr(Messages, "stream")
            and hasattr(AsyncMessages, "stream")
        )
    except (ImportError, AttributeError):
        return False


def _is_beta_parse_supported() -> bool:
    """Check if parse() is available on the beta Messages classes."""
    try:
        from anthropic.resources.beta.messages import (  # pylint: disable=import-outside-toplevel
            AsyncMessages,
            Messages,
        )

        return hasattr(Messages, "parse") and hasattr(AsyncMessages, "parse")
    except (ImportError, AttributeError):
        return False


class AnthropicInstrumentor(BaseInstrumentor):
    """An instrumentor for the Anthropic Python SDK.

    This instrumentor will automatically trace Anthropic API calls and
    optionally capture message content as events.
    """

    # Class-level, since BaseInstrumentor is a singleton whose __init__ re-runs
    # on every AnthropicInstrumentor() call.
    _wrappers: dict[
        Callable[[TelemetryHandler], Callable[..., Any]], Callable[..., Any]
    ] = {}

    def __init__(self) -> None:
        super().__init__()
        self._tracer = None
        self._logger = None
        self._meter = None
        self._parse_supported = _is_parse_supported()
        self._beta_messages_supported = _is_beta_messages_supported()
        self._beta_parse_supported = _is_beta_parse_supported()

    def _active(
        self, factory: Callable[[TelemetryHandler], Callable[..., Any]]
    ) -> Callable[..., Any]:
        """Look up the current wrapper for ``factory`` at call time.

        The SDK caches ``with_raw_response`` and ``with_streaming_response``
        per client together with the wrapped method, so a patched method can
        outlive ``uninstrument()`` and see a later ``instrument()``.
        """

        def wrapped_if_active(
            wrapped: Callable[..., Any],
            instance: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            wrapper = self._wrappers.get(factory)
            if wrapper is None:
                return wrapped(*args, **kwargs)
            return wrapper(wrapped, instance, args, kwargs)

        return wrapped_if_active

    # pylint: disable=no-self-use
    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        """Enable Anthropic instrumentation.

        Args:
            **kwargs: Optional arguments
                - tracer_provider: TracerProvider instance
                - meter_provider: MeterProvider instance
                - logger_provider: LoggerProvider instance
        """
        # Get providers from kwargs
        tracer_provider = kwargs.get("tracer_provider")
        meter_provider = kwargs.get("meter_provider")
        logger_provider = kwargs.get("logger_provider")

        self._parse_supported = _is_parse_supported()
        self._beta_messages_supported = _is_beta_messages_supported()
        self._beta_parse_supported = _is_beta_parse_supported()

        handler = TelemetryHandler(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            completion_hook=kwargs.get("completion_hook")
            or load_completion_hook(),
            instrumentation_scope_name=__package__,
            instrumentation_scope_version=__version__,
            content_capturing_mode=kwargs.get("content_capturing_mode"),
        )
        self._wrappers = {
            factory: factory(handler)
            for factory in (
                messages_create,
                async_messages_create,
                messages_stream,
                async_messages_stream,
            )
        }

        wrap_function_wrapper(
            "anthropic.resources.messages",
            "Messages.create",
            self._active(messages_create),
        )
        wrap_function_wrapper(
            "anthropic.resources.messages",
            "AsyncMessages.create",
            self._active(async_messages_create),
        )
        wrap_function_wrapper(
            "anthropic.resources.messages",
            "Messages.stream",
            self._active(messages_stream),
        )
        wrap_function_wrapper(
            "anthropic.resources.messages",
            "AsyncMessages.stream",
            self._active(async_messages_stream),
        )
        wrap_function_wrapper(
            "anthropic._response",
            "ResponseContextManager.__exit__",
            response_context_manager_exit,
        )
        wrap_function_wrapper(
            "anthropic._response",
            "AsyncResponseContextManager.__aexit__",
            async_response_context_manager_exit,
        )

        if self._beta_messages_supported:
            wrap_function_wrapper(
                "anthropic.resources.beta.messages",
                "Messages.create",
                self._active(messages_create),
            )
            wrap_function_wrapper(
                "anthropic.resources.beta.messages",
                "AsyncMessages.create",
                self._active(async_messages_create),
            )
            wrap_function_wrapper(
                "anthropic.resources.beta.messages",
                "Messages.stream",
                self._active(messages_stream),
            )
            wrap_function_wrapper(
                "anthropic.resources.beta.messages",
                "AsyncMessages.stream",
                self._active(async_messages_stream),
            )
            if self._beta_parse_supported:
                wrap_function_wrapper(
                    "anthropic.resources.beta.messages",
                    "Messages.parse",
                    self._active(messages_create),
                )
                wrap_function_wrapper(
                    "anthropic.resources.beta.messages",
                    "AsyncMessages.parse",
                    self._active(async_messages_create),
                )

        # parse() wraps create() internally in the Anthropic SDK and returns a
        # parsed message whose telemetry-relevant fields match Message, so the
        # existing create() wrappers handle it correctly. It was added in a
        # newer SDK release, so only wrap it when present.
        if self._parse_supported:
            wrap_function_wrapper(
                "anthropic.resources.messages",
                "Messages.parse",
                self._active(messages_create),
            )
            wrap_function_wrapper(
                "anthropic.resources.messages",
                "AsyncMessages.parse",
                self._active(async_messages_create),
            )

    def _uninstrument(self, **kwargs: Any) -> None:
        """Disable Anthropic instrumentation.

        This removes all patches applied during instrumentation.
        """
        self._wrappers = {}

        from anthropic._response import (  # pylint: disable=import-outside-toplevel
            AsyncResponseContextManager,
            ResponseContextManager,
        )
        from anthropic.resources.messages import (  # pylint: disable=import-outside-toplevel
            AsyncMessages,
            Messages,
        )

        unwrap(Messages, "create")
        unwrap(AsyncMessages, "create")
        unwrap(Messages, "stream")
        unwrap(AsyncMessages, "stream")
        unwrap(ResponseContextManager, "__exit__")
        unwrap(AsyncResponseContextManager, "__aexit__")
        if self._beta_messages_supported:
            from anthropic.resources.beta.messages import (  # pylint: disable=import-outside-toplevel
                AsyncMessages as AsyncBetaMessages,
            )
            from anthropic.resources.beta.messages import (
                Messages as BetaMessages,
            )

            unwrap(BetaMessages, "create")
            unwrap(AsyncBetaMessages, "create")
            unwrap(BetaMessages, "stream")
            unwrap(AsyncBetaMessages, "stream")
            if self._beta_parse_supported:
                unwrap(BetaMessages, "parse")
                unwrap(AsyncBetaMessages, "parse")
        if self._parse_supported:
            unwrap(Messages, "parse")
            unwrap(AsyncMessages, "parse")
