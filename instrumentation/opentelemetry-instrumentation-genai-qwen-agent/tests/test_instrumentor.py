# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the QwenAgentInstrumentor lifecycle."""
# pylint: disable=redefined-outer-name

import subprocess
import sys
from unittest.mock import patch

from qwen_agent.agent import Agent
from qwen_agent.llm.schema import Message

from opentelemetry.instrumentation.genai.qwen_agent import (
    QwenAgentInstrumentor,
)


class _StubAgent(Agent):
    @classmethod
    def create(cls):
        obj = cls.__new__(cls)
        obj.name = "LifecycleBot"
        obj.description = ""
        obj.system_message = ""
        obj.llm = None
        obj.function_map = {}
        obj.extra_generate_cfg = {}
        return obj

    def _run(self, messages, **kwargs):
        raise NotImplementedError


def _run_agent_once():
    agent = _StubAgent.create()

    def fake_run(messages, **kwargs):
        yield [Message(role="assistant", content="ok")]

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        list(agent.run([Message(role="user", content="Hi")]))


def test_instrumentation_dependencies():
    instrumentor = QwenAgentInstrumentor()
    dependencies = instrumentor.instrumentation_dependencies()
    assert dependencies == ("qwen-agent >= 0.0.20, < 1",)


def test_import_without_qwen_agent_installed():
    """Importing QwenAgentInstrumentor succeeds when qwen-agent is absent."""
    code = """
import importlib.abc
import sys

class _BlockQwenAgent(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "qwen_agent" or fullname.startswith("qwen_agent."):
            raise ModuleNotFoundError("No module named 'qwen_agent'")
        return None

sys.meta_path.insert(0, _BlockQwenAgent())
from opentelemetry.instrumentation.genai.qwen_agent import QwenAgentInstrumentor
assert QwenAgentInstrumentor().instrumentation_dependencies() == (
    "qwen-agent >= 0.0.20, < 1",
)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_uninstrument_restores_wrapped_methods(
    tracer_provider, logger_provider, meter_provider
):
    """Every wrapped SDK method is unwrapped again by uninstrument()."""
    wrapped_methods = (
        ("run",),
        ("_call_tool",),
        ("_call_llm",),
    )
    instrumentor = QwenAgentInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        for (name,) in wrapped_methods:
            assert hasattr(getattr(Agent, name), "__wrapped__")
    finally:
        instrumentor.uninstrument()

    for (name,) in wrapped_methods:
        assert not hasattr(getattr(Agent, name), "__wrapped__")


def test_uninstrument_stops_span_creation(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    instrumentor = QwenAgentInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        _run_agent_once()
        assert len(span_exporter.get_finished_spans()) == 1
    finally:
        instrumentor.uninstrument()

    span_exporter.clear()
    _run_agent_once()
    assert span_exporter.get_finished_spans() == ()
