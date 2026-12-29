# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenAI Agents instrumentation for OpenTelemetry.

Registers a :class:`GenAITracingProcessor` with the agents library's
public ``add_trace_processor`` extension API. The processor reacts
synchronously to the agents library's own ``Trace`` / ``AgentSpan`` /
``FunctionSpan`` start/end callbacks and turns them
into ``invoke_workflow`` / ``invoke_agent`` / ``execute_tool`` spans via
``opentelemetry-util-genai``.

LLM-level spans (``chat`` / ``embeddings``) are produced
by ``opentelemetry-instrumentation-genai-openai`` when both packages are
installed; this instrumentation does not emit them.

SDK lifecycle hooks populate each agent invocation's inference and client-side
tool call counters. Inference counters represent logical model calls, not
individual retry attempts. ``opentelemetry-util-genai`` records these as histogram
metrics, not span attributes. Counters remain unset for SDK spans that end
before any agent-start or call-start hook is observed.

The same hooks sum the token usage of each agent's own model calls into
``gen_ai.usage.input_tokens`` and ``gen_ai.usage.output_tokens`` on its
``invoke_agent`` span. Both stay unset once a model call reports no usage.

Usage
-----

.. code:: python

    from opentelemetry.instrumentation.genai.openai_agents import (
        OpenAIAgentsInstrumentor,
    )

    # Default: keep the OpenAI native trace exporter; add our OTel emission.
    OpenAIAgentsInstrumentor().instrument()

    # Replace the default exporter so traces are only sent via OTel.
    OpenAIAgentsInstrumentor().instrument(disable_openai_trace_export=True)
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable, Collection
from typing import Any, cast

from agents import Runner
from agents.lifecycle import RunHooksBase
from agents.tracing import (
    TracingProcessor,
    add_trace_processor,
    get_trace_provider,
    set_trace_processors,
)
from wrapt import wrap_function_wrapper

try:
    from agents.tracing import (
        get_trace_processors as _get_sdk_trace_processors,
    )
    from agents.tracing import (
        remove_trace_processor as _remove_sdk_trace_processor,
    )
except ImportError:  # openai-agents < 0.28.0
    _get_sdk_trace_processors = None
    _remove_sdk_trace_processor = None

from opentelemetry.instrumentation.genai.openai_agents.version import (
    __version__,
)
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import TelemetryHandler

from .environment_variables import (
    OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT,
)
from .package import _instruments
from .processor import GenAIRunHooks, GenAITracingProcessor

__all__ = ["OpenAIAgentsInstrumentor"]

logger = logging.getLogger(__name__)


def _fallback_get_trace_processors() -> tuple[TracingProcessor, ...] | None:
    trace_provider = get_trace_provider()
    current = getattr(
        getattr(trace_provider, "_multi_processor", None), "_processors", None
    )
    if current is None:
        return None
    return tuple(current)


def _get_trace_processors() -> tuple[TracingProcessor, ...] | None:
    if _get_sdk_trace_processors is not None:
        try:
            return _get_sdk_trace_processors()
        except NotImplementedError:
            pass
    return _fallback_get_trace_processors()


def _remove_trace_processor(
    processor: TracingProcessor,
    previous_processors: tuple[TracingProcessor, ...] | None,
) -> None:
    if previous_processors is None and _remove_sdk_trace_processor is not None:
        try:
            _remove_sdk_trace_processor(processor)
            return
        except NotImplementedError:
            pass
    current = _get_trace_processors()
    if current is None:
        logger.debug(
            "Skipping trace processor reset on uninstrument because the "
            "active trace provider does not expose registered processors."
        )
        return
    remaining = [p for p in current if p is not processor]
    if len(remaining) == len(current):
        # The application has already removed our processor or replaced the list.
        return
    if previous_processors:
        saved_counts: dict[int, int] = {}
        for saved_processor in previous_processors:
            key = id(saved_processor)
            saved_counts[key] = saved_counts.get(key, 0) + 1
        restored = list(previous_processors)
        for live_processor in remaining:
            key = id(live_processor)
            if saved_counts.get(key, 0):
                saved_counts[key] -= 1
            else:
                restored.append(live_processor)
        remaining = restored
    set_trace_processors(remaining)


def _get_openai_agents_disable_trace_export() -> bool:
    """Gets whether OpenAI Agents native trace export is disabled from the associated envvar. Defaulting to ``False``."""
    envvar = (
        os.environ.get(OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT, "")
        .strip()
        .lower()
    )
    if envvar == "true":
        return True
    if envvar and envvar != "false":
        logger.warning(
            "%s is not a valid option for `%s` environment variable. Must be one of true, false. Defaulting to `false`.",
            envvar,
            OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT,
        )
    return False


class OpenAIAgentsInstrumentor(BaseInstrumentor):
    """Instrument the openai-agents library.

    Constructor takes no arguments. Configure behavior via ``instrument()``:

    ``disable_openai_trace_export`` (default ``False``)
        When ``False`` (default), the agents library's built-in trace
        exporter (which sends traces to OpenAI's hosted tracing backend
        when ``OPENAI_API_KEY`` is set) remains active alongside our OTel
        emission.

        When ``True``, OpenTelemetry replaces the SDK's trace processors.
        If the trace provider exposes its processor list, ``uninstrument()``
        restores the saved processors ahead of any processors added later,
        unless the application has already removed the OpenTelemetry processor.
        Re-registering the same instance counts toward its saved registrations.
        Do not change trace processors while ``uninstrument()`` is running.
        Concurrent changes can be lost.

        When omitted, this option follows
        ``OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT``.
    """

    # BaseInstrumentor is a singleton: __init__ re-runs on the existing
    # instance, so state needed for uninstrumentation lives on the class.
    _processor: GenAITracingProcessor | None = None
    _previous_processors: tuple[TracingProcessor, ...] | None = None
    _original_runner_methods: dict[str, Any] = {}

    def __init__(self) -> None:
        super().__init__()

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        if self._processor is not None:
            return

        completion_hook = (
            kwargs.get("completion_hook") or load_completion_hook()
        )
        handler = TelemetryHandler(
            tracer_provider=kwargs.get("tracer_provider"),
            meter_provider=kwargs.get("meter_provider"),
            logger_provider=kwargs.get("logger_provider"),
            completion_hook=completion_hook,
            instrumentation_scope_name=__package__,
            instrumentation_scope_version=__version__,
            content_capturing_mode=kwargs.get("content_capturing_mode"),
        )
        provider = GenAI.GenAiProviderNameValues.OPENAI.value
        processor = GenAITracingProcessor(handler, provider)

        disable_openai_trace_export = kwargs.get("disable_openai_trace_export")
        if disable_openai_trace_export is None:
            disable_openai_trace_export = (
                _get_openai_agents_disable_trace_export()
            )

        previous_processors: tuple[TracingProcessor, ...] | None = None
        if disable_openai_trace_export:
            previous_processors = _get_trace_processors()
            if previous_processors is None:
                logger.debug(
                    "Active trace provider does not expose registered "
                    "processors; previous processors cannot be restored on "
                    "uninstrument."
                )
            set_trace_processors([processor])
        else:
            add_trace_processor(processor)

        self._processor = processor
        self._previous_processors = previous_processors

        self._original_runner_methods = {
            name: Runner.__dict__[name]
            for name in ("run", "run_sync", "run_streamed")
        }
        for name in self._original_runner_methods:
            wrap_function_wrapper(
                "agents", f"Runner.{name}", self._wrap_runner
            )

    def _wrap_runner(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        bound = inspect.signature(wrapped).bind(*args, **kwargs)
        processor = self._processor
        hooks = bound.arguments.get("hooks")
        # Anything that is not a RunHooks is passed through unchanged so that
        # the SDK can reject it as it would without instrumentation.
        if (
            processor is not None
            and (
                hooks is None or isinstance(cast(object, hooks), RunHooksBase)
            )
            and not isinstance(hooks, GenAIRunHooks)
        ):
            bound.arguments["hooks"] = GenAIRunHooks(hooks, processor)
        return wrapped(*bound.args, **bound.kwargs)

    def _uninstrument(self, **kwargs: Any) -> None:
        processor = self._processor
        if processor is None:
            return

        previous_processors = self._previous_processors
        original_runner_methods = self._original_runner_methods
        try:
            try:
                _remove_trace_processor(processor, previous_processors)
            finally:
                for name, method in original_runner_methods.items():
                    setattr(Runner, name, method)
                processor.shutdown()
        finally:
            self._processor = None
            self._previous_processors = None
            self._original_runner_methods = {}
