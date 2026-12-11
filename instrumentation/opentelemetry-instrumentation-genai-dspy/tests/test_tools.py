# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for DSPy Tool instrumentation."""

from __future__ import annotations

from typing import Any
from unittest import mock

import dspy
import pytest
from tests.test_react import collect_metric_attributes

from opentelemetry import trace
from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.types import AttributeValue


def add(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y


async def async_multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


def failing_tool(x: int) -> int:
    """Always fails."""
    raise ValueError("Calculation error")


async def async_failing_tool(x: int) -> int:
    """Always fails asynchronously."""
    raise RuntimeError("Async calculation error")


def test_sync_tool_execution(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        tool = dspy.Tool(add, name="add", desc="Add two numbers.")
        res = tool(x=3, y=4)
        assert res == 7

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "execute_tool add"
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "execute_tool"
    assert attrs.get(GenAI.GEN_AI_TOOL_NAME) == "add"
    assert attrs.get(GenAI.GEN_AI_TOOL_TYPE) == "function"
    assert attrs.get(GenAI.GEN_AI_TOOL_DESCRIPTION) == "Add two numbers."
    assert GenAI.GEN_AI_AGENT_NAME not in attrs

    args_attr = attrs.get(GenAI.GEN_AI_TOOL_CALL_ARGUMENTS)
    assert args_attr == {"x": 3, "y": 4}
    assert attrs.get(GenAI.GEN_AI_TOOL_CALL_RESULT) == 7


def test_sync_tool_positional_and_mixed_args_extraction(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    from opentelemetry.instrumentation.genai.dspy.patch import (
        _extract_tool_arguments,
    )

    tool = dspy.Tool(add, name="add", desc="Add two numbers.")
    extracted = _extract_tool_arguments(tool, (5,), {"y": 10})
    assert extracted == {"x": 5, "y": 10}

    extracted_pos = _extract_tool_arguments(tool, (5, 10), {})
    assert extracted_pos == {"x": 5, "y": 10}

    extracted_partial = _extract_tool_arguments(tool, (5,), {})
    assert extracted_partial == {"x": 5}


def test_tool_arguments_fallback_when_signature_unavailable() -> None:
    from opentelemetry.instrumentation.genai.dspy.patch import (
        _extract_tool_arguments,
    )

    class DummyTool:
        func = None

    tool: Any = DummyTool()

    # Keyword-only arguments map parameter names to argument values
    assert _extract_tool_arguments(tool, (), {"foo": "bar"}) == {"foo": "bar"}

    # Positional arguments cannot be mapped to parameter names; skip
    assert _extract_tool_arguments(tool, ("bar",), {}) is None
    assert _extract_tool_arguments(tool, ("bar",), {"foo": "baz"}) is None

    # Callable without inspectable signature falls back similarly
    class BuiltinTool:
        func = dir

    builtin_tool: Any = BuiltinTool()
    assert _extract_tool_arguments(builtin_tool, (), {"foo": "bar"}) == {
        "foo": "bar"
    }
    assert _extract_tool_arguments(builtin_tool, ("bar",), {}) is None
    assert (
        _extract_tool_arguments(builtin_tool, ("bar",), {"foo": "baz"}) is None
    )


@pytest.mark.anyio
async def test_async_tool_execution(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        tool = dspy.Tool(
            async_multiply, name="multiply", desc="Multiply numbers."
        )
        res = await tool.acall(a=5, b=6)
        assert res == 30

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "execute_tool multiply"
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "execute_tool"
    assert attrs.get(GenAI.GEN_AI_TOOL_NAME) == "multiply"
    assert attrs.get(GenAI.GEN_AI_TOOL_TYPE) == "function"
    assert attrs.get(GenAI.GEN_AI_TOOL_DESCRIPTION) == "Multiply numbers."

    args_attr = attrs.get(GenAI.GEN_AI_TOOL_CALL_ARGUMENTS)
    assert args_attr == {"a": 5, "b": 6}
    assert attrs.get(GenAI.GEN_AI_TOOL_CALL_RESULT) == 30


def test_sync_tool_error(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        tool = dspy.Tool(failing_tool, name="failing_tool")
        with pytest.raises(ValueError, match="Calculation error"):
            tool(x=10)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "ValueError"
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "execute_tool"
    assert attrs.get(GenAI.GEN_AI_TOOL_NAME) == "failing_tool"


@pytest.mark.anyio
async def test_async_tool_error(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        tool = dspy.Tool(async_failing_tool, name="async_failing_tool")
        with pytest.raises(RuntimeError, match="Async calculation error"):
            await tool.acall(x=10)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "RuntimeError"
    assert attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "execute_tool"


def test_tool_content_capture_disabled(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with mock.patch(
        "opentelemetry.instrumentation.genai.dspy.patch._extract_tool_arguments"
    ) as mock_extract:
        with instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
        ):
            tool = dspy.Tool(add, name="add")
            res = tool(x=1, y=2)
            assert res == 3
        mock_extract.assert_not_called()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    attrs = span.attributes or {}
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attrs
    assert attrs.get(GenAI.GEN_AI_TOOL_NAME) == "add"


def test_tool_kwargs_not_mutated_by_caller(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    def greet(msg: str) -> str:
        return f"Hello, {msg}"

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        tool = dspy.Tool(greet, name="greet")
        kwargs = {"msg": "world"}
        tool(**kwargs)
        kwargs["msg"] = "mutated"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes or {}
    args_dict = attrs.get(GenAI.GEN_AI_TOOL_CALL_ARGUMENTS)
    assert isinstance(args_dict, dict)
    assert args_dict.get("msg") == "world"


@pytest.mark.parametrize("sentinel_name", ["finish", "submit"])
def test_sentinel_tool_skips_span_creation_sync(
    sentinel_name: str,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    def sentinel_fn() -> str:
        return "done"

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        tool = dspy.Tool(sentinel_fn, name=sentinel_name)
        result = tool()
        assert result == "done"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 0


@pytest.mark.anyio
@pytest.mark.parametrize("sentinel_name", ["finish", "submit"])
async def test_sentinel_tool_skips_span_creation_async(
    sentinel_name: str,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    async def async_sentinel_fn() -> str:
        return "done"

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        tool = dspy.Tool(async_sentinel_fn, name=sentinel_name)
        result = await tool.acall()
        assert result == "done"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 0


def test_nested_tool_spans_keep_parent_and_do_not_leak(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    inner = dspy.Tool(add, name="inner")

    def outer_fn(x: int) -> int:
        return inner(x=x, y=1)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        outer = dspy.Tool(outer_fn, name="outer")
        with tracer_provider.get_tracer("test").start_as_current_span(
            "caller"
        ) as caller:
            assert outer(x=1) == 2
            assert trace.get_current_span() is caller

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    caller_span = spans["caller"]
    outer_span = spans["execute_tool outer"]
    inner_span = spans["execute_tool inner"]
    assert outer_span.parent is not None
    assert outer_span.parent.span_id == caller_span.context.span_id
    assert inner_span.parent is not None
    assert inner_span.parent.span_id == outer_span.context.span_id


@pytest.mark.anyio
async def test_async_nested_tool_spans_keep_parent_and_do_not_leak(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    inner = dspy.Tool(async_multiply, name="inner")

    async def outer_fn(a: int) -> int:
        return await inner.acall(a=a, b=2)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        outer = dspy.Tool(outer_fn, name="outer")
        assert await outer.acall(a=3) == 6
        assert not trace.get_current_span().get_span_context().is_valid

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    outer_span = spans["execute_tool outer"]
    inner_span = spans["execute_tool inner"]
    assert outer_span.parent is None
    assert inner_span.parent is not None
    assert inner_span.parent.span_id == outer_span.context.span_id


def _assert_tool_inherits_agent_name(
    captured_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    *,
    tool_name: str,
    expected_agent_name: str = "outer",
) -> None:
    outer_span_name = f"invoke_agent {expected_agent_name}"
    tool_span_name = f"execute_tool {tool_name}"

    assert [name for name, _ in captured_spans] == [
        outer_span_name,
        tool_span_name,
    ]
    start_by_name = dict(captured_spans)
    assert (
        start_by_name[tool_span_name][GenAI.GEN_AI_AGENT_NAME]
        == expected_agent_name
    )
    assert isinstance(
        start_by_name[tool_span_name][GenAI.GEN_AI_AGENT_NAME], str
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    spans_by_name = {span.name: span for span in spans}
    outer_span = spans_by_name[outer_span_name]
    tool_span = spans_by_name[tool_span_name]
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == outer_span.context.span_id

    tool_attrs = tool_span.attributes or {}
    assert tool_attrs[GenAI.GEN_AI_AGENT_NAME] == expected_agent_name
    assert isinstance(tool_attrs[GenAI.GEN_AI_AGENT_NAME], str)

    metrics = collect_metric_attributes(metric_reader)
    agent_points = metrics["gen_ai.invoke_agent.duration"]
    assert len(agent_points) == 1
    _, agent_metric_attrs = agent_points[0]
    assert agent_metric_attrs[GenAI.GEN_AI_AGENT_NAME] == expected_agent_name
    assert isinstance(agent_metric_attrs[GenAI.GEN_AI_AGENT_NAME], str)

    tool_points = metrics["gen_ai.execute_tool.duration"]
    assert len(tool_points) == 1
    tool_scope, tool_metric_attrs = tool_points[0]
    assert tool_scope == "opentelemetry.instrumentation.genai.dspy"
    assert tool_metric_attrs[GenAI.GEN_AI_TOOL_NAME] == tool_name
    assert tool_metric_attrs[GenAI.GEN_AI_AGENT_NAME] == expected_agent_name
    assert isinstance(tool_metric_attrs[GenAI.GEN_AI_AGENT_NAME], str)


def test_sync_tool_inherits_enclosing_agent_name(
    sampling_tracer_provider: tuple[
        list[tuple[str, dict[str, AttributeValue]]],
        InMemorySpanExporter,
        TracerProvider,
    ],
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    metric_reader: InMemoryMetricReader,
) -> None:
    captured_spans, span_exporter, provider = sampling_tracer_provider
    handler = TelemetryHandler(
        tracer_provider=provider, meter_provider=meter_provider
    )
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        tool = dspy.Tool(add, name="add", desc="Add two numbers.")
        with handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        ):
            assert tool(x=3, y=4) == 7

    _assert_tool_inherits_agent_name(
        captured_spans, span_exporter, metric_reader, tool_name="add"
    )


@pytest.mark.anyio
async def test_async_tool_inherits_enclosing_agent_name(
    sampling_tracer_provider: tuple[
        list[tuple[str, dict[str, AttributeValue]]],
        InMemorySpanExporter,
        TracerProvider,
    ],
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    metric_reader: InMemoryMetricReader,
) -> None:
    captured_spans, span_exporter, provider = sampling_tracer_provider
    handler = TelemetryHandler(
        tracer_provider=provider, meter_provider=meter_provider
    )
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        tool = dspy.Tool(
            async_multiply, name="multiply", desc="Multiply numbers."
        )
        with handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        ):
            assert await tool.acall(a=5, b=6) == 30

    _assert_tool_inherits_agent_name(
        captured_spans, span_exporter, metric_reader, tool_name="multiply"
    )
