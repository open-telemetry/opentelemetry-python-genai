# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenTelemetry DSPy instrumentation."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from opentelemetry.instrumentation.genai.dspy.package import _instruments
from opentelemetry.instrumentation.genai.dspy.patch import (
    patch_dspy,
    unpatch_dspy,
)
from opentelemetry.instrumentation.genai.dspy.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import TelemetryHandler

if TYPE_CHECKING:
    from dspy.utils.callback import BaseCallback

__all__ = ["DSPyInstrumentor", "__version__"]


class DSPyInstrumentor(BaseInstrumentor):
    """An instrumentor for DSPy."""

    # BaseInstrumentor is a singleton: __init__ re-runs on the existing
    # instance, so state needed for uninstrumentation lives on the class.
    _callback: BaseCallback | None = None

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        """Enable DSPy instrumentation."""
        if self._callback is not None:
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
        self._callback = patch_dspy(handler)

    def _uninstrument(self, **kwargs: Any) -> None:
        """Disable DSPy instrumentation."""
        callback, self._callback = self._callback, None
        if callback is None:
            return
        unpatch_dspy(callback)
