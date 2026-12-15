# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for DSPy ReAct (v1) agent instrumentation."""

from __future__ import annotations

from typing import Any
from unittest import mock

import dspy
import pytest

from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.instrumentation.genai.dspy.patch import (
    _react_finish_reason,
)
from opentelemetry.instrumentation.genai.dspy.utils import (
    extract_output_content,
)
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

_REACT_IS_V2 = hasattr(dspy.ReAct, "_make_submit_tool")


def add(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y


async def async_multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


def _make_v2_tool_pred(
    thought: str,
    tool_name: str,
    tool_args: dict[str, Any],
    call_id: str = "call_1",
) -> object:
    from dspy.adapters.types.tool import ToolCalls

    class Pred:
        next_thought = thought
        tool_calls = ToolCalls(
            tool_calls=[
                ToolCalls.ToolCall(id=call_id, name=tool_name, args=tool_args)
            ]
        )

    return Pred()


class MockSyncPredict:
    signature = dspy.Signature({})

    def __init__(
        self,
        tool_name: str = "add",
        tool_args: dict[str, Any] | None = None,
        answer: str = "4",
    ) -> None:
        self.count = 0
        self.tool_name = tool_name
        self.tool_args = (
            tool_args if tool_args is not None else {"x": 2, "y": 2}
        )
        self.answer = answer

    def __call__(self, **kwargs: object) -> object:
        self.count += 1
        if _REACT_IS_V2:
            if self.count == 1 and "config" not in kwargs:
                return _make_v2_tool_pred(
                    f"Need to calculate {self.tool_name}",
                    self.tool_name,
                    self.tool_args,
                    call_id="call_1",
                )
            return _make_v2_tool_pred(
                "Done calculation",
                "submit",
                {"answer": self.answer},
                call_id="call_2",
            )

        class Pred:
            next_thought = f"Need to calculate {self.tool_name}"
            next_tool_name = self.tool_name
            next_tool_args = self.tool_args

        class FinishPred:
            next_thought = "Done calculation"
            next_tool_name = "finish"
            next_tool_args = {}

        return Pred() if self.count == 1 else FinishPred()


class MockAsyncPredict:
    signature = dspy.Signature({})

    def __init__(self) -> None:
        self.count = 0

    async def acall(self, **kwargs: object) -> object:
        self.count += 1
        if _REACT_IS_V2:
            if self.count == 1 and "config" not in kwargs:
                return _make_v2_tool_pred(
                    "Need to multiply 3 and 5",
                    "multiply",
                    {"a": 3, "b": 5},
                    call_id="call_1",
                )
            return _make_v2_tool_pred(
                "Done calculation",
                "submit",
                {"answer": "15"},
                call_id="call_2",
            )

        class Pred:
            next_thought = "Need to multiply 3 and 5"
            next_tool_name = "multiply"
            next_tool_args = {"a": 3, "b": 5}

        class FinishPred:
            next_thought = "Done calculation"
            next_tool_name = "finish"
            next_tool_args = {}

        return Pred() if self.count == 1 else FinishPred()


class MockExtract:
    def __call__(self, **kwargs: object) -> dict[str, str]:
        return {"answer": "4"}

    async def acall(self, **kwargs: object) -> dict[str, str]:
        return {"answer": "15"}


class InvalidToolPredict:
    """Fails tool selection, which makes ReAct end its loop early."""

    signature = dspy.Signature({})

    def __call__(self, **kwargs: object) -> object:
        if _REACT_IS_V2 and "config" in kwargs:
            return _make_v2_tool_pred(
                "Forced submit", "submit", {"answer": "4"}, call_id="call_1"
            )
        raise ValueError("Agent selected an unknown tool")

    async def acall(self, **kwargs: object) -> object:
        if _REACT_IS_V2 and "config" in kwargs:
            return _make_v2_tool_pred(
                "Forced submit", "submit", {"answer": "15"}, call_id="call_1"
            )
        raise ValueError("Agent selected an unknown tool")


def assert_agent_finish_reason(
    span_exporter: InMemorySpanExporter,
    finish_reason: str,
    content_capture: str,
) -> None:
    agent_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "invoke_agent"
    ]
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code == StatusCode.UNSET

    attrs = agent_spans[0].attributes or {}
    assert attrs.get(GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == (finish_reason,)

    output_msgs = attrs.get(GenAI.GEN_AI_OUTPUT_MESSAGES)
    if content_capture == "NO_CONTENT":
        assert output_msgs is None
    else:
        assert output_msgs is not None
        assert output_msgs[0].get("finish_reason") is None


def collect_metric_attributes(
    metric_reader: InMemoryMetricReader,
) -> dict[str, list[tuple[str, dict[str, AttributeValue]]]]:
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    by_name: dict[str, list[tuple[str, dict[str, AttributeValue]]]] = {}
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            scope_name = scope_metrics.scope.name
            for metric in scope_metrics.metrics:
                points = by_name.setdefault(metric.name, [])
                for point in metric.data.data_points:
                    points.append((scope_name, dict(point.attributes or {})))
    return by_name


def assert_react_omits_outer_agent_name(
    captured_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    *,
    tool_name: str,
    outer_agent_name: str = "outer",
) -> None:
    dspy_scope = "opentelemetry.instrumentation.genai.dspy"
    outer_span_name = f"invoke_agent {outer_agent_name}"
    tool_span_name = f"execute_tool {tool_name}"

    assert [name for name, _ in captured_spans] == [
        outer_span_name,
        "invoke_agent",
        tool_span_name,
    ]
    start_by_name = dict(captured_spans)
    assert (
        start_by_name[outer_span_name][GenAI.GEN_AI_AGENT_NAME]
        == outer_agent_name
    )
    assert isinstance(
        start_by_name[outer_span_name][GenAI.GEN_AI_AGENT_NAME], str
    )
    assert GenAI.GEN_AI_AGENT_NAME not in start_by_name["invoke_agent"]
    assert GenAI.GEN_AI_AGENT_NAME not in start_by_name[tool_span_name]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    spans_by_name = {span.name: span for span in spans}
    outer_span = spans_by_name[outer_span_name]
    agent_span = spans_by_name["invoke_agent"]
    tool_span = spans_by_name[tool_span_name]

    assert agent_span.parent is not None
    assert agent_span.parent.span_id == outer_span.context.span_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id

    outer_attrs = outer_span.attributes or {}
    assert outer_attrs[GenAI.GEN_AI_AGENT_NAME] == outer_agent_name
    assert isinstance(outer_attrs[GenAI.GEN_AI_AGENT_NAME], str)
    assert GenAI.GEN_AI_AGENT_NAME not in (agent_span.attributes or {})
    assert GenAI.GEN_AI_AGENT_NAME not in (tool_span.attributes or {})

    metrics = collect_metric_attributes(metric_reader)
    agent_points = metrics["gen_ai.invoke_agent.duration"]
    assert len(agent_points) == 2
    dspy_agent_points = [
        attrs for scope, attrs in agent_points if scope == dspy_scope
    ]
    outer_agent_points = [
        attrs for scope, attrs in agent_points if scope != dspy_scope
    ]
    assert len(dspy_agent_points) == 1
    assert GenAI.GEN_AI_AGENT_NAME not in dspy_agent_points[0]
    assert len(outer_agent_points) == 1
    assert outer_agent_points[0][GenAI.GEN_AI_AGENT_NAME] == outer_agent_name
    assert isinstance(outer_agent_points[0][GenAI.GEN_AI_AGENT_NAME], str)

    tool_points = metrics["gen_ai.execute_tool.duration"]
    assert len(tool_points) == 1
    tool_scope, tool_metric_attrs = tool_points[0]
    assert tool_scope == dspy_scope
    assert tool_metric_attrs[GenAI.GEN_AI_TOOL_NAME] == tool_name
    assert GenAI.GEN_AI_AGENT_NAME not in tool_metric_attrs


def test_react_sync_execution(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = MockSyncPredict()
        react.extract = MockExtract()

        res = react(question="What is 2 + 2?")
        assert res.answer == "4"

    spans = span_exporter.get_finished_spans()
    # Expect 1 execute_tool add, 1 invoke_agent (finish sentinel skipped)
    assert len(spans) == 2

    agent_spans = [s for s in spans if s.name == "invoke_agent"]
    tool_spans = [s for s in spans if s.name.startswith("execute_tool")]

    assert len(agent_spans) == 1
    agent_span = agent_spans[0]
    assert agent_span.status.status_code == StatusCode.UNSET

    agent_attrs = agent_span.attributes or {}
    assert agent_attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "invoke_agent"
    assert GenAI.GEN_AI_AGENT_NAME not in agent_attrs

    # Verify input messages
    input_msgs = agent_attrs.get(GenAI.GEN_AI_INPUT_MESSAGES)
    assert input_msgs is not None
    assert input_msgs[0]["parts"][0]["content"] == "What is 2 + 2?"

    # Verify output messages
    output_msgs = agent_attrs.get(GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output_msgs is not None
    assert output_msgs[0]["parts"][0]["content"] == "4"

    # Verify tool definitions
    tool_defs = agent_attrs.get(GenAI.GEN_AI_TOOL_DEFINITIONS)
    assert tool_defs is not None
    assert any(t["name"] == "add" for t in tool_defs)

    # Verify child tool spans reference agent span and finish is skipped
    assert len(tool_spans) == 1
    assert tool_spans[0].name == "execute_tool add"
    assert not any(s.name == "execute_tool finish" for s in spans)
    assert tool_spans[0].parent is not None
    assert tool_spans[0].parent.span_id == agent_span.context.span_id
    tool_attrs = tool_spans[0].attributes or {}
    assert GenAI.GEN_AI_AGENT_NAME not in tool_attrs


@pytest.mark.anyio
async def test_react_async_execution(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        async_predict = MockAsyncPredict()
        react.react = async_predict
        react.extract = MockExtract()

        res = await react.aforward(question="What is 3 * 5?")
        assert res.answer == "15"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    agent_spans = [s for s in spans if s.name == "invoke_agent"]
    assert len(agent_spans) == 1
    agent_span = agent_spans[0]

    tool_spans = [s for s in spans if s.name.startswith("execute_tool")]
    assert len(tool_spans) == 1
    assert tool_spans[0].name == "execute_tool multiply"
    assert not any(s.name == "execute_tool finish" for s in spans)
    tool_attrs = tool_spans[0].attributes or {}
    assert GenAI.GEN_AI_AGENT_NAME not in tool_attrs

    agent_attrs = agent_span.attributes or {}
    assert agent_attrs.get(GenAI.GEN_AI_OPERATION_NAME) == "invoke_agent"
    assert GenAI.GEN_AI_AGENT_NAME not in agent_attrs


def test_react_sync_omits_enclosing_agent_name(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = MockSyncPredict()
        react.extract = MockExtract()

        with handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        ):
            res = react(question="What is 2 + 2?")
            assert res.answer == "4"

    assert_react_omits_outer_agent_name(
        captured_spans, span_exporter, metric_reader, tool_name="add"
    )


@pytest.mark.anyio
async def test_react_async_omits_enclosing_agent_name(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = MockAsyncPredict()
        react.extract = MockExtract()

        with handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        ):
            res = await react.aforward(question="What is 3 * 5?")
            assert res.answer == "15"

    assert_react_omits_outer_agent_name(
        captured_spans, span_exporter, metric_reader, tool_name="multiply"
    )


def test_react_no_content_capture(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    with (
        mock.patch(
            "opentelemetry.instrumentation.genai.dspy.patch.extract_input_content"
        ) as mock_input_extract,
        mock.patch(
            "opentelemetry.instrumentation.genai.dspy.patch.extract_output_content"
        ) as mock_output_extract,
    ):
        with instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
        ):
            tool = dspy.Tool(add, name="add", desc="Add two numbers.")
            react = dspy.ReAct("question -> answer", tools=[tool])
            react.react = MockSyncPredict()
            react.extract = MockExtract()

            res = react(question="What is 2 + 2?")
            assert res.answer == "4"
        mock_input_extract.assert_not_called()
        mock_output_extract.assert_not_called()

    spans = span_exporter.get_finished_spans()
    agent_spans = [s for s in spans if s.name == "invoke_agent"]
    assert len(agent_spans) == 1
    agent_span = agent_spans[0]

    attrs = agent_span.attributes or {}
    assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs
    assert GenAI.GEN_AI_AGENT_NAME not in attrs


def test_react_error_handling(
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
        react = dspy.ReAct("question -> answer", tools=[tool])

        class FailingPredict:
            signature = dspy.Signature({})

            def __call__(self, **kwargs: object) -> object:
                raise RuntimeError("Predict model failure")

        react.react = FailingPredict()

        with pytest.raises(RuntimeError, match="Predict model failure"):
            react(question="What is 2 + 2?")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent"
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "RuntimeError"


@pytest.mark.anyio
async def test_react_async_error_handling(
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
        react = dspy.ReAct("question -> answer", tools=[tool])

        class FailingAsyncPredict:
            signature = dspy.Signature({})

            async def acall(self, **kwargs: object) -> object:
                raise RuntimeError("Async predict model failure")

        react.react = FailingAsyncPredict()

        with pytest.raises(RuntimeError, match="Async predict model failure"):
            await react.aforward(question="What is 3 * 5?")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent"
    assert span.status.status_code == StatusCode.ERROR
    attrs = span.attributes or {}
    assert attrs.get(error_attributes.ERROR_TYPE) == "RuntimeError"


def test_agent_output_respects_signature() -> None:
    signature = dspy.Signature("question -> answer")
    result = dspy.Prediction(
        answer="Paris",
        reasoning="The capital is Paris.",
        trajectory={},
    )

    assert extract_output_content(result, signature) == "Paris"


@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", "NO_CONTENT"])
@pytest.mark.parametrize(
    ("call_kwargs", "finish_reason"),
    [({}, "stop"), ({"max_iters": 1}, "error")],
    ids=["finish", "max_iters"],
)
def test_react_finish_reasons(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: str,
    call_kwargs: dict[str, Any],
    finish_reason: str,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        tool = dspy.Tool(add, name="add", desc="Add two numbers.")
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = MockSyncPredict()
        react.extract = MockExtract()

        res = react(question="What is 2 + 2?", **call_kwargs)
        assert res.answer == "4"

    assert_agent_finish_reason(span_exporter, finish_reason, content_capture)


@pytest.mark.anyio
@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", "NO_CONTENT"])
@pytest.mark.parametrize(
    ("max_iters", "finish_reason"),
    [(20, "stop"), (1, "error")],
    ids=["finish", "max_iters"],
)
async def test_react_async_finish_reasons(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    content_capture: str,
    max_iters: int,
    finish_reason: str,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        tool = dspy.Tool(
            async_multiply, name="multiply", desc="Multiply numbers."
        )
        react = dspy.ReAct(
            "question -> answer", tools=[tool], max_iters=max_iters
        )
        react.react = MockAsyncPredict()
        react.extract = MockExtract()

        res = await react.aforward(question="What is 3 * 5?")
        assert res.answer == "15"

    assert_agent_finish_reason(span_exporter, finish_reason, content_capture)


def test_react_finish_reason_when_loop_ends_early(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = InvalidToolPredict()
        react.extract = MockExtract()

        res = react(question="What is 2 + 2?")
        assert res.answer == "4"

    assert_agent_finish_reason(span_exporter, "error", "SPAN_ONLY")


@pytest.mark.anyio
async def test_react_async_finish_reason_when_loop_ends_early(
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
        react = dspy.ReAct("question -> answer", tools=[tool])
        react.react = InvalidToolPredict()
        react.extract = MockExtract()

        res = await react.aforward(question="What is 3 * 5?")
        assert res.answer == "15"

    assert_agent_finish_reason(span_exporter, "error", "SPAN_ONLY")


@pytest.mark.parametrize(
    ("trajectory", "finish_reason"),
    [
        (None, "error"),
        ({"tool_name_0": "add"}, "error"),
        ({"tool_name_0": "add", "tool_name_1": "finish"}, "stop"),
    ],
    ids=["no_trajectory", "no_finish", "finish"],
)
def test_react_finish_reason_from_trajectory(
    trajectory: dict[str, str] | None, finish_reason: str
) -> None:
    result = dspy.Prediction(answer="4", trajectory=trajectory)
    assert _react_finish_reason(result) == finish_reason


@pytest.mark.skipif(not _REACT_IS_V2, reason="requires DSPy 3.5+ ReAct")
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("termination_reason", "finish_reason"),
    [
        ("submit", "stop"),
        ("forced_submit", "error"),
        ("parse_error", "error"),
        ("context_window_exceeded", "context_window_exceeded"),
        (None, None),
    ],
)
async def test_react_termination_reason_exported_finish_reasons(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
    termination_reason: str | None,
    finish_reason: str | None,
) -> None:
    from dspy.adapters.types.tool import ToolCalls

    class EmptyToolsPredict:
        signature = dspy.Signature({})

        def __call__(self, **kwargs: object) -> object:
            class Pred:
                next_thought = "Stop loop"
                tool_calls = ToolCalls(tool_calls=[])

            return Pred()

        async def acall(self, **kwargs: object) -> object:
            return self(**kwargs)

    def _sync_forced(*args: object, **kwargs: object) -> dspy.Prediction:
        return dspy.Prediction(
            answer="4", termination_reason=termination_reason
        )

    async def _async_forced(
        *args: object, **kwargs: object
    ) -> dspy.Prediction:
        return dspy.Prediction(
            answer="4", termination_reason=termination_reason
        )

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ):
        tool = dspy.Tool(
            async_multiply if use_async else add,
            name="multiply" if use_async else "add",
            desc="Math helper.",
        )
        react = dspy.ReAct("question -> answer", tools=[tool], max_iters=1)
        react.react = EmptyToolsPredict()
        monkeypatch.setattr(react, "_forced_submit", _sync_forced)
        monkeypatch.setattr(react, "_aforced_submit", _async_forced)

        if use_async:
            res = await react.aforward(question="What is 2 + 2?")
        else:
            res = react(question="What is 2 + 2?")
        assert res.answer == "4"

    agent_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "invoke_agent"
    ]
    assert len(agent_spans) == 1
    attrs = agent_spans[0].attributes or {}
    assert GenAI.GEN_AI_AGENT_NAME not in attrs
    if finish_reason is None:
        assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in attrs
    else:
        assert attrs.get(GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == (
            finish_reason,
        )


@pytest.mark.skipif(not _REACT_IS_V2, reason="requires DSPy 3.5+ ReAct")
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("forced_submit_succeeds", [True, False])
@pytest.mark.parametrize(
    "error_kind", ["parse_error", "context_window_exceeded"]
)
async def test_react_parse_error_and_context_window_exceeded(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    forced_submit_succeeds: bool,
    error_kind: str,
) -> None:
    from dspy.utils.exceptions import (
        AdapterParseError,
        ContextWindowExceededError,
    )

    def _make_error() -> Exception:
        if error_kind == "parse_error":
            return AdapterParseError(
                "ChatAdapter", dspy.Signature({}), "malformed"
            )
        return ContextWindowExceededError(
            model="openai/gpt-4o", message="Context window exceeded"
        )

    expected_exc = (
        AdapterParseError
        if error_kind == "parse_error"
        else ContextWindowExceededError
    )
    expected_error_type = (
        f"{expected_exc.__module__}.{expected_exc.__qualname__}"
    )

    class ErrorThenSubmitPredict:
        signature = dspy.Signature({})

        def __call__(self, **kwargs: object) -> object:
            if forced_submit_succeeds and "config" in kwargs:
                return _make_v2_tool_pred(
                    "Forced submit",
                    "submit",
                    {"answer": "4"},
                    call_id="call_1",
                )
            raise _make_error()

        async def acall(self, **kwargs: object) -> object:
            return self(**kwargs)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ):
        tool = dspy.Tool(
            async_multiply if use_async else add,
            name="multiply" if use_async else "add",
            desc="Math helper.",
        )
        react = dspy.ReAct("question -> answer", tools=[tool], max_iters=1)
        react.react = ErrorThenSubmitPredict()

        if forced_submit_succeeds:
            if use_async:
                res = await react.aforward(question="What is 2 + 2?")
            else:
                res = react(question="What is 2 + 2?")
            assert res.answer == "4"
            assert res.termination_reason == "forced_submit"
        else:
            with pytest.raises(expected_exc):
                if use_async:
                    await react.aforward(question="What is 2 + 2?")
                else:
                    react(question="What is 2 + 2?")

    if forced_submit_succeeds:
        assert_agent_finish_reason(span_exporter, "error", "NO_CONTENT")
        return

    agent_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "invoke_agent"
    ]
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code == StatusCode.ERROR
    attrs = agent_spans[0].attributes or {}
    assert GenAI.GEN_AI_AGENT_NAME not in attrs
    assert attrs.get(error_attributes.ERROR_TYPE) == expected_error_type
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in attrs


@pytest.mark.skipif(_REACT_IS_V2, reason="requires legacy DSPy <3.5 ReAct")
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_react_legacy_termination_reason_output_field_not_leaked(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    use_async: bool,
) -> None:
    class TerminationReasonExtract:
        def __call__(self, **kwargs: object) -> dict[str, str]:
            return {"termination_reason": "sensitive user output"}

        async def acall(self, **kwargs: object) -> dict[str, str]:
            return {"termination_reason": "sensitive user output"}

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ):
        tool = dspy.Tool(
            async_multiply if use_async else add,
            name="multiply" if use_async else "add",
            desc="Math helper.",
        )
        react = dspy.ReAct("question -> termination_reason", tools=[tool])
        react.react = MockAsyncPredict() if use_async else MockSyncPredict()
        react.extract = TerminationReasonExtract()

        if use_async:
            res = await react.aforward(question="Why did it stop?")
        else:
            res = react(question="Why did it stop?")
        assert res.termination_reason == "sensitive user output"

    assert_agent_finish_reason(span_exporter, "stop", "NO_CONTENT")
    agent_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "invoke_agent"
    )
    assert "sensitive user output" not in str(agent_span.attributes)
