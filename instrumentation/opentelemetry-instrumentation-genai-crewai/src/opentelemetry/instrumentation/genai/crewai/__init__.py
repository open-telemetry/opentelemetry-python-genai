# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenTelemetry CrewAI instrumentation."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Collection
from typing import Any

from crewai import Agent, Crew, Flow
from crewai.tools.base_tool import BaseTool, Tool
from crewai.tools.structured_tool import CrewStructuredTool
from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.crewai.package import _instruments
from opentelemetry.instrumentation.genai.crewai.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.handler import TelemetryHandler

from . import patch

__all__ = ["CrewAIInstrumentor"]


def _resolve(module_name: str, class_name: str) -> type | None:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    cls = getattr(module, class_name, None)
    return cls if isinstance(cls, type) else None


def _agent_executor_class() -> type | None:
    return _resolve("crewai.agents.agent_executor", "AgentExecutor") or (
        _resolve("crewai.experimental.agent_executor", "AgentExecutor")
    )


def _tool_usage_class() -> type | None:
    return _resolve("crewai.tools.tool_usage", "ToolUsage")


def _internal_flow_classes() -> tuple[type, ...]:
    executor = _agent_executor_class()
    return (executor,) if executor is not None else ()


def _defining_class(cls: type, method: str) -> type | None:
    """Return the class in ``cls``'s MRO that defines ``method``."""
    return next((c for c in cls.__mro__ if method in c.__dict__), None)


class CrewAIInstrumentor(BaseInstrumentor):
    """An instrumentor for CrewAI."""

    _wrapped: list[tuple[type, str]] = []

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        """Enable CrewAI instrumentation."""
        handler = TelemetryHandler(
            tracer_provider=kwargs.get("tracer_provider"),
            meter_provider=kwargs.get("meter_provider"),
            logger_provider=kwargs.get("logger_provider"),
            completion_hook=kwargs.get("completion_hook")
            or load_completion_hook(),
            instrumentation_scope_name=__package__,
            instrumentation_scope_version=__version__,
            content_capturing_mode=kwargs.get("content_capturing_mode"),
        )

        patches: list[tuple[type | None, str, Callable[..., Any]]] = [
            (Crew, "kickoff", patch.crew_kickoff(handler)),
            (Crew, "akickoff", patch.crew_akickoff(handler)),
            (
                _defining_class(Flow, "kickoff_async"),
                "kickoff_async",
                patch.flow_kickoff_async(handler, _internal_flow_classes()),
            ),
            (Agent, "execute_task", patch.agent_execute_task(handler)),
            (Agent, "aexecute_task", patch.agent_aexecute_task(handler)),
            (Agent, "kickoff", patch.agent_kickoff(handler)),
            (Agent, "kickoff_async", patch.agent_kickoff_async(handler)),
            (BaseTool, "run", patch.tool_run(handler)),
            (BaseTool, "arun", patch.tool_arun(handler)),
            (Tool, "run", patch.tool_run(handler)),
            (Tool, "arun", patch.tool_arun(handler)),
            (
                CrewStructuredTool,
                "invoke",
                patch.structured_tool_invoke(handler),
            ),
            (
                CrewStructuredTool,
                "ainvoke",
                patch.structured_tool_ainvoke(handler),
            ),
            (_tool_usage_class(), "_use", patch.tool_usage_use),
            (_tool_usage_class(), "_ause", patch.tool_usage_ause),
            (
                _agent_executor_class(),
                "_execute_single_native_tool_call",
                patch.native_tool_call,
            ),
            (
                _resolve(
                    "crewai.agents.crew_agent_executor", "CrewAgentExecutor"
                ),
                "_execute_single_native_tool_call",
                patch.crew_native_tool_call,
            ),
        ]

        self._wrapped = []
        try:
            for cls, method, wrapper in patches:
                if cls is None or method not in cls.__dict__:
                    continue
                wrap_function_wrapper(cls, method, wrapper)
                self._wrapped.append((cls, method))
        except BaseException:
            self._uninstrument()
            raise

    def _uninstrument(self, **kwargs: Any) -> None:
        """Disable CrewAI instrumentation."""
        for cls, method in reversed(self._wrapped):
            unwrap(cls, method)
        self._wrapped = []
