# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from agents import RunHooks
from agents.tracing.span_data import (
    AgentSpanData,
    FunctionSpanData,
    GenerationSpanData,
    HandoffSpanData,
    ResponseSpanData,
)

from opentelemetry.context import Context
from opentelemetry.instrumentation.genai.openai_agents.processor import (
    GenAIRunHooks,
    GenAITracingProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import Decision, SamplingResult
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.trace import Link, SpanKind, StatusCode
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    LocalAgentInvocation,
    ToolInvocation,
)
from opentelemetry.util.types import Attributes, AttributeValue


class _Span:
    """Minimal stand-in for agents-library Span (must be weakref-able)."""

    def __init__(self, span_data: Any, parent_id: str | None = None) -> None:
        self.span_data = span_data
        self.span_id = f"span-{id(self)}"
        self.parent_id = parent_id


class _Trace:
    """Minimal stand-in for agents-library Trace."""

    def __init__(
        self,
        trace_id: str,
        name: str,
        group_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.name = name
        self.group_id = group_id


def _build_handler() -> MagicMock:
    return MagicMock()


def test_trace_start_end_creates_and_stops_workflow() -> None:
    handler = _build_handler()
    handler.workflow.return_value = MagicMock(attributes={})
    processor = GenAITracingProcessor(handler, provider="openai")
    trace = _Trace("trace-1", "Agent workflow")

    processor.on_trace_start(trace)
    handler.workflow.assert_called_once_with(
        name="Agent workflow", conversation_id=None
    )
    workflow_invocation = handler.workflow.return_value

    processor.on_trace_end(trace)
    workflow_invocation.stop.assert_called_once_with()


def test_trace_group_id_is_passed_as_conversation_id() -> None:
    handler = _build_handler()
    handler.workflow.return_value = MagicMock(attributes={})
    processor = GenAITracingProcessor(handler, provider="openai")
    trace = _Trace("trace-1", "Agent workflow", group_id="chat-thread-42")

    processor.on_trace_start(trace)

    handler.workflow.assert_called_once_with(
        name="Agent workflow", conversation_id="chat-thread-42"
    )


def test_agent_span_creates_invoke_local_agent() -> None:
    handler = _build_handler()
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(AgentSpanData(name="triage"))

    processor.on_span_start(span)
    handler.invoke_local_agent.assert_called_once_with(agent_name="triage")

    processor.on_span_end(span)
    handler.invoke_local_agent.return_value.stop.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "args", "kwargs"),
    [
        ("on_agent_end", (None, None), {"output": "done"}),
        ("on_llm_end", (None, None), {"response": None}),
        ("on_tool_end", (None, None, None), {"result": "done"}),
        ("on_handoff", (None, None), {"to_agent": None}),
    ],
)
async def test_run_hooks_forward_callbacks(
    event: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    application_hooks = AsyncMock()
    processor = GenAITracingProcessor(_build_handler(), provider="openai")
    hooks = GenAIRunHooks(application_hooks, processor)

    await getattr(hooks, event)(*args, **kwargs)

    getattr(application_hooks, event).assert_awaited_once_with(*args, **kwargs)


def test_run_hooks_implement_sdk_callbacks() -> None:
    processor = GenAITracingProcessor(_build_handler(), provider="openai")
    hooks = GenAIRunHooks(None, processor)
    assert isinstance(hooks, type(RunHooks()))
    callbacks = {name for name in dir(RunHooks()) if name.startswith("on_")}
    assert all(callable(getattr(hooks, name)) for name in callbacks)


@pytest.mark.asyncio
async def test_run_hooks_forward_future_sdk_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_callback = AsyncMock()
    monkeypatch.setattr(
        type(RunHooks()), "on_new_event", sdk_callback, raising=False
    )
    application_hooks = AsyncMock()
    processor = GenAITracingProcessor(_build_handler(), provider="openai")
    hooks = GenAIRunHooks(application_hooks, processor)

    await getattr(hooks, "on_new_event")(None, event="new SDK event")

    application_hooks.on_new_event.assert_awaited_once_with(
        None, event="new SDK event"
    )
    sdk_callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["on_llm_start", "on_tool_start"])
@pytest.mark.parametrize("calls", [0, 1, 2])
async def test_agent_call_counts(
    event: str,
    calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = _build_handler()
    invocation = MagicMock(
        spec=LocalAgentInvocation, inference_calls=None, tool_calls=None
    )
    handler.invoke_local_agent.return_value = invocation
    processor = GenAITracingProcessor(handler, provider="openai")
    agent_span = _Span(AgentSpanData(name="agent"))
    tool_span = _Span(
        FunctionSpanData(name="lookup", input=None, output=None),
        parent_id=agent_span.span_id,
    )
    processor.on_span_start(agent_span)
    processor.on_span_start(tool_span)
    monkeypatch.setattr(
        "opentelemetry.instrumentation.genai.openai_agents.processor.get_current_span",
        lambda: tool_span,
    )
    application_hooks = AsyncMock()
    hooks = GenAIRunHooks(application_hooks, processor)
    await hooks.on_agent_start(None, None)
    for _ in range(calls):
        await getattr(hooks, event)(None, None, None)

    assert invocation.inference_calls == (
        calls if event == "on_llm_start" else 0
    )
    assert invocation.tool_calls == (calls if event == "on_tool_start" else 0)
    assert getattr(application_hooks, event).await_count == calls
    application_hooks.on_agent_start.assert_awaited_once_with(None, None)
    processor.on_span_end(tool_span)
    processor.on_span_end(agent_span)
    invocation.stop.assert_called_once_with()
    assert not processor._agent_spans


@pytest.mark.asyncio
async def test_call_counts_follow_agent_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = _build_handler()
    invocations = [
        MagicMock(
            spec=LocalAgentInvocation, inference_calls=None, tool_calls=None
        )
        for _ in range(3)
    ]
    handler.invoke_local_agent.side_effect = invocations
    processor = GenAITracingProcessor(handler, provider="openai")
    parent = _Span(AgentSpanData(name="parent"))
    child = _Span(AgentSpanData(name="child"), parent_id=parent.span_id)
    sibling = _Span(AgentSpanData(name="sibling"))
    intermediate = _Span(
        HandoffSpanData(from_agent="parent", to_agent="child"),
        parent_id=child.span_id,
    )
    hooks = GenAIRunHooks(AsyncMock(), processor)
    for span in (parent, child, sibling):
        processor.on_span_start(span)
        monkeypatch.setattr(
            "opentelemetry.instrumentation.genai.openai_agents.processor.get_current_span",
            lambda: span,
        )
        await hooks.on_agent_start(None, None)
    processor.on_span_start(intermediate)
    for span, event in (
        (parent, hooks.on_llm_start),
        (intermediate, hooks.on_tool_start),
    ):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.genai.openai_agents.processor.get_current_span",
            lambda: span,
        )
        await event(None, None, None)

    assert [(i.inference_calls, i.tool_calls) for i in invocations] == [
        (1, 0),
        (0, 1),
        (0, 0),
    ]
    for span in (intermediate, sibling, child, parent):
        processor.on_span_end(span)
    assert not processor._agent_spans


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["on_llm_start", "on_tool_start"])
async def test_failed_call_hooks_preserve_counts(
    event: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = _build_handler()
    invocation = MagicMock(
        spec=LocalAgentInvocation, inference_calls=None, tool_calls=None
    )
    handler.invoke_local_agent.return_value = invocation
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(AgentSpanData(name="agent"))
    processor.on_span_start(span)
    monkeypatch.setattr(
        "opentelemetry.instrumentation.genai.openai_agents.processor.get_current_span",
        lambda: span,
    )
    application_hooks = AsyncMock()
    getattr(application_hooks, event).side_effect = ValueError("hook failed")
    hooks = GenAIRunHooks(application_hooks, processor)
    with pytest.raises(ValueError, match="hook failed"):
        await getattr(hooks, event)(None, None, None)
    assert invocation.inference_calls == (1 if event == "on_llm_start" else 0)
    assert invocation.tool_calls == (1 if event == "on_tool_start" else 0)


def test_function_span_creates_tool_invocation() -> None:
    handler = _build_handler()
    handler.tool.return_value = MagicMock(
        spec=ToolInvocation,
        metric_attributes={},
        should_capture_content=True,
    )
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(
        FunctionSpanData(
            name="get_weather",
            input=None,
            output=None,
        )
    )

    processor.on_span_start(span)
    handler.tool.assert_called_once_with(
        name="get_weather",
        tool_type="function",
        agent_name=None,
    )
    tool_invocation = handler.tool.return_value
    assert "gen_ai.provider.name" not in tool_invocation.metric_attributes

    # Input and output both get populated on the agents library span_data
    # while the tool runs, i.e. after on_span_start; our on_span_end reads
    # them.
    span.span_data.input = '{"city":"BCN"}'
    span.span_data.output = "sunny"
    processor.on_span_end(span)
    assert tool_invocation.arguments == {"city": "BCN"}
    assert tool_invocation.tool_result == "sunny"
    tool_invocation.stop.assert_called_once_with()


def test_function_span_skips_content_when_capture_disabled() -> None:
    handler = _build_handler()
    original_arguments = object()
    original_result = object()
    handler.tool.return_value = MagicMock(
        spec=ToolInvocation,
        metric_attributes={},
        should_capture_content=False,
        arguments=original_arguments,
        tool_result=original_result,
    )
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="get_weather", input=None, output=None))

    processor.on_span_start(span)
    span.span_data.input = '{"city":"BCN"}'
    span.span_data.output = "sunny"
    processor.on_span_end(span)

    tool_invocation = handler.tool.return_value
    assert tool_invocation.arguments is original_arguments
    assert tool_invocation.tool_result is original_result
    tool_invocation.stop.assert_called_once_with()


def test_function_span_without_output_still_stops() -> None:
    handler = _build_handler()
    handler.tool.return_value = MagicMock(
        spec=ToolInvocation,
        metric_attributes={},
        should_capture_content=True,
    )
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="noop", input=None, output=None))

    processor.on_span_start(span)
    processor.on_span_end(span)
    tool_invocation = handler.tool.return_value
    # tool_result stays as whatever MagicMock default; what matters is
    # we didn't crash and we stopped.
    tool_invocation.stop.assert_called_once_with()


def test_generation_and_response_spans_ignored() -> None:
    handler = _build_handler()
    processor = GenAITracingProcessor(handler, provider="openai")

    for span_data in (
        GenerationSpanData(model="gpt-4o-mini"),
        ResponseSpanData(),
    ):
        span = _Span(span_data)
        processor.on_span_start(span)
        processor.on_span_end(span)

    handler.invoke_local_agent.assert_not_called()
    handler.tool.assert_not_called()
    handler.inference.assert_not_called()


def test_handoff_emits_raw_span() -> None:
    handler = _build_handler()
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(
        HandoffSpanData(from_agent="triage", to_agent="weather_specialist")
    )
    # Doesn't raise; the actual OTel span emission is verified end-to-end
    # by the conformance scenario.
    processor.on_span_start(span)
    processor.on_span_end(span)


def test_shutdown_stops_open_invocations() -> None:
    handler = _build_handler()
    handler.tool.return_value = MagicMock(
        spec=ToolInvocation, metric_attributes={}
    )
    processor = GenAITracingProcessor(handler, provider="openai")
    # Hold strong references to the trace / span objects so the
    # WeakKeyDictionary entries survive until shutdown runs.
    trace = _Trace("t", "wf")
    agent_span = _Span(AgentSpanData(name="agent"))
    tool_span = _Span(
        FunctionSpanData(name="get_weather", input=None, output=None)
    )
    processor.on_trace_start(trace)
    processor.on_span_start(agent_span)
    processor.on_span_start(tool_span)
    assert len(processor._invocations) == 3

    processor.shutdown()

    handler.workflow.return_value.stop.assert_called_once_with()
    handler.invoke_local_agent.return_value.stop.assert_called_once_with()
    handler.tool.return_value.stop.assert_called_once_with()
    assert len(processor._invocations) == 0
    assert not processor._agent_spans


def test_tool_content_captured_from_span_end(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arguments the agents library fills in mid-span still land on the span."""
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="get_weather", input=None, output=None))

    processor.on_span_start(span)
    span.span_data.input = '{"city":"Barcelona"}'
    span.span_data.output = "sunny"
    processor.on_span_end(span)

    (tool_span,) = span_exporter.get_finished_spans()
    assert tool_span.attributes is not None
    assert tool_span.attributes["gen_ai.tool.call.arguments"] == {
        "city": "Barcelona"
    }
    assert tool_span.attributes["gen_ai.tool.call.result"] == "sunny"


@pytest.mark.parametrize(
    ("span_data_input", "expected"),
    [
        # The spacing LiteLLM produces for Anthropic normalizes to the same
        # value as the compact JSON the OpenAI APIs forward.
        ('{"city": "Barcelona"}', {"city": "Barcelona"}),
        ('{"city":"Barcelona"}', {"city": "Barcelona"}),
        # Invalid JSON is kept as a string; any valid JSON round-trips.
        ("city=Barcelona", "city=Barcelona"),
        ("[1,2]", (1, 2)),
        ("[1, 2]", (1, 2)),
        ("42", 42),
        ("null", None),
        # No arguments to record: `trace_include_sensitive_data=False` leaves
        # `input` None, and tool types without arguments leave it empty.
        (None, None),
        ("", None),
    ],
)
def test_tool_arguments_value_shapes(
    span_data_input: str | None,
    expected: str | None,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="get_weather", input=None, output=None))

    processor.on_span_start(span)
    span.span_data.input = span_data_input
    processor.on_span_end(span)

    (tool_span,) = span_exporter.get_finished_spans()
    assert tool_span.attributes is not None
    if expected is None:
        assert "gen_ai.tool.call.arguments" not in tool_span.attributes
    else:
        assert tool_span.attributes["gen_ai.tool.call.arguments"] == expected


def test_no_content_captured_when_capture_env_unset(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, raising=False
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="get_weather", input=None, output=None))

    processor.on_span_start(span)
    span.span_data.input = '{"city":"Barcelona"}'
    span.span_data.output = "sunny"
    processor.on_span_end(span)

    (tool_span,) = span_exporter.get_finished_spans()
    assert tool_span.attributes is not None
    assert "gen_ai.tool.call.arguments" not in tool_span.attributes
    assert "gen_ai.tool.call.result" not in tool_span.attributes
    # The non-content tool attributes are still present.
    assert tool_span.attributes["gen_ai.tool.name"] == "get_weather"


def test_tool_span_error_sets_error_status_and_type(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    """A tool the agents library recorded as failed must not look successful.

    The agents library reports tool failures on ``Span.error``. If the
    processor ignores it the exported span is byte-identical to a
    successful one, and a backend cannot filter or count failed tool
    calls.
    """
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(FunctionSpanData(name="get_weather", input=None, output=None))
    span.error = {"message": "Error running tool", "data": {}}

    processor.on_span_start(span)
    processor.on_span_end(span)

    (tool_span,) = span_exporter.get_finished_spans()
    assert tool_span.status.status_code is StatusCode.ERROR
    assert tool_span.attributes is not None
    assert tool_span.attributes["error.type"] == "_OTHER"


def test_agent_span_error_sets_error_status_and_type(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    """A fatal tool also ends the surrounding agent span with an error."""
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    span = _Span(AgentSpanData(name="weather_agent"))
    span.error = {"message": "Error in agent run", "data": {}}

    processor.on_span_start(span)
    processor.on_span_end(span)

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.status.status_code is StatusCode.ERROR
    assert agent_span.attributes is not None
    assert agent_span.attributes["error.type"] == "_OTHER"


def test_state_uses_weakref_so_dropped_spans_are_collected() -> None:
    handler = _build_handler()
    processor = GenAITracingProcessor(handler, provider="openai")
    span: _Span | None = _Span(AgentSpanData(name="triage"))
    processor.on_span_start(span)
    assert len(processor._invocations) == 1
    assert len(processor._agent_spans) == 1

    span = None  # drop the only strong reference
    gc.collect()

    assert len(processor._invocations) == 0
    assert not processor._agent_spans


def _make_sampling_processor() -> tuple[
    list[tuple[str, dict[str, AttributeValue]]],
    InMemorySpanExporter,
    GenAITracingProcessor,
]:
    captured_spans: list[tuple[str, dict[str, AttributeValue]]] = []

    class _CapturingSampler:
        def should_sample(
            self,
            parent_context: Context | None,
            trace_id: int,
            name: str,
            kind: SpanKind | None = None,
            attributes: Attributes = None,
            links: Sequence[Link] | None = None,
        ) -> SamplingResult:
            captured_spans.append((name, dict(attributes or {})))
            return SamplingResult(Decision.RECORD_AND_SAMPLE, attributes)

        def get_description(self) -> str:
            return "_CapturingSampler"

    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=_CapturingSampler())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    handler = TelemetryHandler(tracer_provider=provider)
    return (
        captured_spans,
        exporter,
        GenAITracingProcessor(handler, provider="openai"),
    )


@pytest.mark.parametrize("via_intermediate", [False, True])
def test_function_span_under_agent_sets_agent_name_at_span_start(
    via_intermediate: bool,
) -> None:
    captured_spans, exporter, processor = _make_sampling_processor()

    agent_span = _Span(AgentSpanData(name="weather_specialist"))
    processor.on_span_start(agent_span)
    parent_id = agent_span.span_id
    intermediate = None
    if via_intermediate:
        intermediate = _Span(
            HandoffSpanData(
                from_agent="triage", to_agent="weather_specialist"
            ),
            parent_id=agent_span.span_id,
        )
        processor.on_span_start(intermediate)
        parent_id = intermediate.span_id

    fn_span = _Span(
        FunctionSpanData(name="get_weather", input=None, output=None),
        parent_id=parent_id,
    )
    processor.on_span_start(fn_span)
    processor.on_span_end(fn_span)
    if intermediate is not None:
        processor.on_span_end(intermediate)
    processor.on_span_end(agent_span)

    tool_start_attrs = dict(captured_spans)["execute_tool get_weather"]
    assert tool_start_attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_specialist"
    assert isinstance(tool_start_attrs[GenAI.GEN_AI_AGENT_NAME], str)

    tool_span = next(
        s
        for s in exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    assert (
        tool_span.attributes[GenAI.GEN_AI_AGENT_NAME] == "weather_specialist"
    )
    assert isinstance(tool_span.attributes[GenAI.GEN_AI_AGENT_NAME], str)


@pytest.mark.parametrize("nested_under_named_agent", [False, True])
def test_function_span_under_unnamed_agent_omits_agent_name(
    nested_under_named_agent: bool,
) -> None:
    captured_spans, exporter, processor = _make_sampling_processor()

    outer = None
    parent_id = None
    if nested_under_named_agent:
        outer = _Span(AgentSpanData(name="outer_agent"))
        processor.on_span_start(outer)
        parent_id = outer.span_id

    unnamed = _Span(AgentSpanData(name=""), parent_id=parent_id)
    processor.on_span_start(unnamed)

    fn_span = _Span(
        FunctionSpanData(name="get_weather", input=None, output=None),
        parent_id=unnamed.span_id,
    )
    processor.on_span_start(fn_span)
    processor.on_span_end(fn_span)
    processor.on_span_end(unnamed)
    if outer is not None:
        processor.on_span_end(outer)

    tool_start_attrs = dict(captured_spans)["execute_tool get_weather"]
    assert GenAI.GEN_AI_AGENT_NAME not in tool_start_attrs

    tool_span = next(
        s
        for s in exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    assert GenAI.GEN_AI_AGENT_NAME not in tool_span.attributes
