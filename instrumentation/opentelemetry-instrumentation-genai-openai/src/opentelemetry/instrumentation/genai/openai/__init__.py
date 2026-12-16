# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""
OpenAI client instrumentation supporting `openai`_, it can be enabled by
using ``OpenAIInstrumentor``.

.. _openai: https://pypi.org/project/openai/

Usage
-----

.. code:: python

    from openai import OpenAI
    from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor

    OpenAIInstrumentor().instrument()

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Write a short poem on open telemetry."},
        ],
    )

Configuration
-------------

This instrumentation emits telemetry using the latest GenAI semantic
conventions and does not capture prompt or completion content by default.
Behavior is controlled via environment variables:

- ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`` - enable capture of
    prompts, completions, tool arguments, and return values. Supported values
    are ``span_only``, ``event_only``, and ``span_and_event``.
- ``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK=upload`` together with
  ``OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH=<fsspec-uri>`` - upload
  prompts and completions to an ``fsspec``-compatible destination
  (local filesystem, ``gs://``, ``s3://``, etc.) and record reference URIs as
  ``gen_ai.input.messages.ref`` / ``gen_ai.output.messages.ref`` attributes.
  Inline content is not captured unless
  ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`` is also set.

See the `opentelemetry-util-genai README
<https://github.com/open-telemetry/opentelemetry-python-contrib/blob/main/util/opentelemetry-util-genai/README.rst>`_
for the full list of GenAI configuration variables.

A custom ``CompletionHook`` implementation can also be passed programmatically::

    OpenAIInstrumentor().instrument(completion_hook=my_hook)

When provided, this takes precedence over the hook resolved from
``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK``.

API
---
"""

from collections.abc import Callable, Collection
from importlib import import_module
from typing import Any

from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.openai.package import _instruments
from opentelemetry.instrumentation.genai.openai.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import (
    TelemetryHandler,
)

from .patch import (
    async_chat_completions_create_v_new,
    async_chat_completions_stream,
    async_completions_create,
    async_embeddings_create,
    chat_completions_create_v_new,
    chat_completions_stream,
    completions_create,
    embeddings_create,
)
from .patch_responses import (
    async_responses_create,
    async_responses_retrieve,
    async_responses_stream,
    responses_create,
    responses_retrieve,
    responses_stream,
)
from .realtime_wrappers import (
    async_realtime_connect,
    realtime_connect,
)


def _is_parse_supported():
    """Check if the parse() method is available on the Completions class.

    The parse() method for structured outputs was added in openai >= 1.40.0.
    """
    try:
        from openai.resources.chat.completions import (  # pylint: disable=import-outside-toplevel
            Completions,
        )

        return hasattr(Completions, "parse")
    except ImportError:
        return False


def _is_stream_supported() -> bool:
    """Check if the stream() helper is available on the Completions class."""
    try:
        from openai.resources.chat.completions import (  # pylint: disable=import-outside-toplevel
            Completions,
        )

        return hasattr(Completions, "stream")
    except ImportError:
        return False


def _is_responses_parse_supported() -> bool:
    """Check if parse() is available on the Responses class."""
    try:
        from openai.resources.responses.responses import (  # pylint: disable=import-outside-toplevel
            Responses,
        )

        return hasattr(Responses, "parse")
    except ImportError:
        return False


class OpenAIInstrumentor(BaseInstrumentor):
    # BaseInstrumentor is a singleton and __init__ re-runs on the existing
    # instance, so these defaults live on the class instead of in __init__.
    _parse_supported: bool = False
    _responses_parse_supported: bool = False
    _wrappers: dict[Callable[..., Any], Callable[..., Any]] = {}

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _active(self, key: Callable[..., Any]) -> Callable[..., Any]:
        """Look up the current wrapper for ``key`` at call time.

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
            wrapper = self._wrappers.get(key)
            if wrapper is None:
                return wrapped(*args, **kwargs)
            return wrapper(wrapped, instance, args, kwargs)

        return wrapped_if_active

    def _instrument(self, **kwargs):
        """Enable OpenAI instrumentation."""

        tracer_provider = kwargs.get("tracer_provider")
        logger_provider = kwargs.get("logger_provider")
        meter_provider = kwargs.get("meter_provider")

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
                chat_completions_create_v_new,
                async_chat_completions_create_v_new,
                completions_create,
                async_completions_create,
                embeddings_create,
                async_embeddings_create,
                responses_create,
                async_responses_create,
                responses_stream,
                async_responses_stream,
                responses_retrieve,
                async_responses_retrieve,
                realtime_connect,
                async_realtime_connect,
            )
        }
        # The chat stream() wrappers take no handler.
        self._wrappers[chat_completions_stream] = chat_completions_stream
        self._wrappers[async_chat_completions_stream] = (
            async_chat_completions_stream
        )

        wrap_function_wrapper(
            "openai.resources.chat.completions",
            "Completions.create",
            self._active(chat_completions_create_v_new),
        )

        wrap_function_wrapper(
            "openai.resources.chat.completions",
            "AsyncCompletions.create",
            self._active(async_chat_completions_create_v_new),
        )

        wrap_function_wrapper(
            "openai.resources.completions",
            "Completions.create",
            self._active(completions_create),
        )

        wrap_function_wrapper(
            "openai.resources.completions",
            "AsyncCompletions.create",
            self._active(async_completions_create),
        )

        # Add instrumentation for the embeddings API
        wrap_function_wrapper(
            "openai.resources.embeddings",
            "Embeddings.create",
            self._active(embeddings_create),
        )

        wrap_function_wrapper(
            "openai.resources.embeddings",
            "AsyncEmbeddings.create",
            self._active(async_embeddings_create),
        )

        # parse() wraps create() internally in the OpenAI SDK and returns a
        # ParsedChatCompletion. The telemetry-relevant fields (model, usage,
        # choices, finish_reason) are identical to ChatCompletion, so the
        # existing create() wrappers handle it correctly.
        self._parse_supported = _is_parse_supported()
        if self._parse_supported:
            wrap_function_wrapper(
                "openai.resources.chat.completions",
                "Completions.parse",
                self._active(chat_completions_create_v_new),
            )

            wrap_function_wrapper(
                "openai.resources.chat.completions",
                "AsyncCompletions.parse",
                self._active(async_chat_completions_create_v_new),
            )

        # stream() enters by calling the instrumented create(), which owns
        # the span; these only forward caller exceptions to it.
        self._stream_supported = _is_stream_supported()
        if self._stream_supported:
            wrap_function_wrapper(
                "openai.resources.chat.completions",
                "Completions.stream",
                self._active(chat_completions_stream),
            )
            wrap_function_wrapper(
                "openai.resources.chat.completions",
                "AsyncCompletions.stream",
                self._active(async_chat_completions_stream),
            )

        responses_module = _get_responses_module()
        if responses_module is not None:
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "Responses.create",
                self._active(responses_create),
            )
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "Responses.stream",
                self._active(responses_stream),
            )
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "AsyncResponses.create",
                self._active(async_responses_create),
            )
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "AsyncResponses.stream",
                self._active(async_responses_stream),
            )

            # retrieve() fetches a stored response by id. No inference happens
            # and no tokens are consumed, so it is traced as a fetch_response
            # operation rather than through the create wrappers.
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "Responses.retrieve",
                self._active(responses_retrieve),
            )
            wrap_function_wrapper(
                "openai.resources.responses.responses",
                "AsyncResponses.retrieve",
                self._active(async_responses_retrieve),
            )

            # parse() does not go through the instrumented create().
            self._responses_parse_supported = _is_responses_parse_supported()
            if self._responses_parse_supported:
                wrap_function_wrapper(
                    "openai.resources.responses.responses",
                    "Responses.parse",
                    self._active(responses_create),
                )
                wrap_function_wrapper(
                    "openai.resources.responses.responses",
                    "AsyncResponses.parse",
                    self._active(async_responses_create),
                )

        realtime_module = _get_realtime_module()
        if realtime_module is not None:
            if hasattr(realtime_module, "Realtime") and hasattr(
                realtime_module.Realtime, "connect"
            ):
                wrap_function_wrapper(
                    "openai.resources.realtime.realtime",
                    "Realtime.connect",
                    self._active(realtime_connect),
                )
            if hasattr(realtime_module, "AsyncRealtime") and hasattr(
                realtime_module.AsyncRealtime, "connect"
            ):
                wrap_function_wrapper(
                    "openai.resources.realtime.realtime",
                    "AsyncRealtime.connect",
                    self._active(async_realtime_connect),
                )

    def _uninstrument(self, **kwargs):
        self._wrappers = {}

        import openai  # pylint: disable=import-outside-toplevel

        unwrap(openai.resources.chat.completions.Completions, "create")
        unwrap(openai.resources.chat.completions.AsyncCompletions, "create")
        unwrap(openai.resources.completions.Completions, "create")
        unwrap(openai.resources.completions.AsyncCompletions, "create")
        unwrap(openai.resources.embeddings.Embeddings, "create")
        unwrap(openai.resources.embeddings.AsyncEmbeddings, "create")
        if self._parse_supported:
            unwrap(openai.resources.chat.completions.Completions, "parse")
            unwrap(openai.resources.chat.completions.AsyncCompletions, "parse")
        if self._stream_supported:
            unwrap(openai.resources.chat.completions.Completions, "stream")
            unwrap(
                openai.resources.chat.completions.AsyncCompletions, "stream"
            )
        responses_module = _get_responses_module()
        if responses_module is not None:
            unwrap(responses_module.Responses, "create")
            unwrap(responses_module.Responses, "stream")
            unwrap(responses_module.AsyncResponses, "create")
            unwrap(responses_module.AsyncResponses, "stream")
            unwrap(responses_module.Responses, "retrieve")
            unwrap(responses_module.AsyncResponses, "retrieve")
            if self._responses_parse_supported:
                unwrap(responses_module.Responses, "parse")
                unwrap(responses_module.AsyncResponses, "parse")
        realtime_module = _get_realtime_module()
        if realtime_module is not None:
            if hasattr(realtime_module, "Realtime") and hasattr(
                realtime_module.Realtime, "connect"
            ):
                unwrap(realtime_module.Realtime, "connect")
            if hasattr(realtime_module, "AsyncRealtime") and hasattr(
                realtime_module.AsyncRealtime, "connect"
            ):
                unwrap(realtime_module.AsyncRealtime, "connect")


def _get_responses_module():
    try:
        return import_module("openai.resources.responses.responses")
    except ImportError:
        return None


def _get_realtime_module():
    try:
        return import_module("openai.resources.realtime.realtime")
    except ImportError:
        return None
