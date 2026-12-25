# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
from agents import RunHooks
from agents.tracing.span_data import (
    AgentSpanData,
    FunctionSpanData,
    GenerationSpanData,
    HandoffSpanData,
    ResponseSpanData,
)
from openai.types.responses import FunctionTool, Response, WebSearchTool

from opentelemetry.instrumentation.genai.openai_agents.processor import (
    GenAIRunHooks,
    GenAITracingProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT,
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    LocalAgentInvocation,
    ToolInvocation,
)

if TYPE_CHECKING:
    from openai.types.responses import Tool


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


_WEATHER_PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}


def _weather_tool() -> FunctionTool:
    return FunctionTool(
        type="function",
        name="get_weather",
        description="Return the forecast for a city.",
        parameters=_WEATHER_PARAMETERS,
        strict=True,
    )


def _lookup_tool() -> FunctionTool:
    return FunctionTool(
        type="function", name="lookup", parameters={"type": "object"}
    )


def _response(*tools: Tool | dict[str, object]) -> Response:
    return Response.model_construct(tools=list(tools))


def _billing_namespace(*members: str | dict[str, object]) -> dict[str, object]:
    return {
        "type": "namespace",
        "name": "billing",
        "tools": [
            {"type": "function", "name": member}
            if isinstance(member, str)
            else member
            for member in members
        ],
    }


def _docs_mcp(**config: object) -> dict[str, object]:
    return {"type": "mcp", "server_label": "docs", **config}


def _run_agent(
    processor: GenAITracingProcessor, *responses: Response | None
) -> None:
    agent_span = _Span(AgentSpanData(name="weather_agent"))
    processor.on_span_start(agent_span)
    for response in responses:
        response_span = _Span(
            ResponseSpanData(response=response), parent_id=agent_span.span_id
        )
        processor.on_span_start(response_span)
        processor.on_span_end(response_span)
    processor.on_span_end(agent_span)


@pytest.mark.parametrize(
    ("trace_name", "expected_name"),
    [("Agent workflow", None), ("weather-triage", "weather-triage")],
    ids=["default", "custom"],
)
def test_trace_start_end_creates_and_stops_workflow(
    trace_name: str, expected_name: str | None
) -> None:
    handler = _build_handler()
    handler.workflow.return_value = MagicMock(attributes={})
    processor = GenAITracingProcessor(handler, provider="openai")
    trace = _Trace("trace-1", trace_name)

    processor.on_trace_start(trace)
    handler.workflow.assert_called_once_with(
        name=expected_name, conversation_id=None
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
        name=None, conversation_id="chat-thread-42"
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

    processor.on_trace_start(_Trace("t2", "wf2"))
    processor.on_span_start(_Span(AgentSpanData(name="agent2")))
    assert handler.workflow.call_count == 1
    assert handler.invoke_local_agent.call_count == 1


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
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT, raising=False
    )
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


def test_response_tools_recorded_as_agent_tool_definitions(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")

    _run_agent(
        processor,
        _response(
            _weather_tool(),
            WebSearchTool(type="web_search"),
            {"type": "custom", "name": "grammar"},
        ),
    )

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert agent_span.attributes["gen_ai.tool.definitions"] == (
        {
            "name": "get_weather",
            "description": "Return the forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ("city",),
                "additionalProperties": False,
            },
            "type": "function",
        },
        {"name": "web_search", "type": "web_search"},
        {"name": "grammar", "type": "custom"},
    )


def test_tool_definitions_recorded_when_every_turn_matches(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")

    _run_agent(
        processor,
        _response(_weather_tool(), _lookup_tool()),
        _response(_weather_tool(), _lookup_tool()),
    )

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert agent_span.attributes["gen_ai.tool.definitions"] == (
        {
            "name": "get_weather",
            "description": "Return the forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ("city",),
                "additionalProperties": False,
            },
            "type": "function",
        },
        {
            "name": "lookup",
            "parameters": {"type": "object"},
            "type": "function",
        },
    )


@pytest.mark.parametrize(
    "responses",
    [
        pytest.param((None,), id="no-response"),
        pytest.param((_response(),), id="no-tools"),
        pytest.param((), id="no-response-span"),
        pytest.param(
            (
                _response(_weather_tool(), _lookup_tool()),
                _response(_weather_tool()),
            ),
            id="tool-removed",
        ),
        pytest.param(
            (
                _response(_weather_tool()),
                _response(_weather_tool(), _lookup_tool()),
            ),
            id="tool-added",
        ),
        pytest.param(
            (_response(), _response(_weather_tool())), id="first-turn-empty"
        ),
        pytest.param(
            (
                _response(_weather_tool()),
                _response(_lookup_tool()),
                _response(_weather_tool()),
            ),
            id="changes-back",
        ),
        pytest.param(
            (_response(_weather_tool()), None),
            id="later-turn-no-response",
        ),
        pytest.param(
            (None, _response(_weather_tool())),
            id="first-turn-no-response",
        ),
        pytest.param(
            (_response(_weather_tool()), None, _response(_weather_tool())),
            id="no-response-between-matching-turns",
        ),
        pytest.param((None, None), id="every-turn-no-response"),
        pytest.param(
            (
                _response(_billing_namespace("refund", "invoice")),
                _response(_billing_namespace("invoice")),
            ),
            id="namespace-member-disabled",
            marks=pytest.mark.skipif(
                not hasattr(openai.types.responses, "NamespaceTool"),
                reason="This openai version has no namespace tools",
            ),
        ),
        pytest.param(
            (
                _response(_docs_mcp(allowed_tools=["read"])),
                _response(_docs_mcp(allowed_tools=["read", "write"])),
            ),
            id="mcp-allowed-tools-changed",
        ),
        pytest.param(
            (
                _response(_docs_mcp(allowed_tools={"read_only": True})),
                _response(_docs_mcp(allowed_tools={"read_only": False})),
            ),
            id="mcp-tool-filter-changed",
        ),
        pytest.param(
            (
                _response(_docs_mcp(allowed_tools={"tool_names": ["read"]})),
                _response(
                    _docs_mcp(
                        allowed_tools={
                            "tool_names": ["read"],
                            "read_only": False,
                        }
                    )
                ),
            ),
            id="mcp-read-only-unset-vs-false",
        ),
        pytest.param(
            (
                _response(
                    _billing_namespace(
                        {
                            "type": "function",
                            "name": "refund",
                            "parameters": {},
                        }
                    )
                ),
                _response(
                    _billing_namespace(
                        {
                            "type": "function",
                            "name": "refund",
                            "parameters": {"type": "object"},
                        }
                    )
                ),
            ),
            id="namespace-member-schema-changed",
            marks=pytest.mark.skipif(
                not hasattr(openai.types.responses, "NamespaceTool"),
                reason="This openai version has no namespace tools",
            ),
        ),
    ],
)
def test_tool_definitions_omitted(
    responses: tuple[Response | None, ...],
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    hook = MagicMock(spec=CompletionHook)
    handler = TelemetryHandler(
        tracer_provider=tracer_provider, completion_hook=hook
    )
    processor = GenAITracingProcessor(handler, provider="openai")

    _run_agent(processor, *responses)

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert "gen_ai.tool.definitions" not in agent_span.attributes
    (call,) = hook.on_completion.call_args_list
    assert call.kwargs["tool_definitions"] is None


@pytest.mark.parametrize(
    ("first", "later"),
    [
        pytest.param(
            _docs_mcp(authorization="t1"),
            _docs_mcp(authorization="t2"),
            id="mcp-token-refreshed",
        ),
        pytest.param(
            _docs_mcp(require_approval="always"),
            _docs_mcp(require_approval="never"),
            id="mcp-require-approval-changed",
        ),
        pytest.param(
            _docs_mcp(allowed_tools=["read"]),
            _docs_mcp(allowed_tools={"tool_names": ["read"]}),
            id="mcp-allowed-tools-list-vs-filter",
        ),
    ],
)
def test_tool_settings_changes_keep_tool_definitions(
    first: dict[str, object],
    later: dict[str, object],
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings, credentials, and equivalent ``allowed_tools`` forms don't
    change which tools are available."""
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")

    _run_agent(processor, _response(first), _response(later))

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert agent_span.attributes["gen_ai.tool.definitions"] == (
        {"name": "docs", "type": "mcp"},
    )


def test_model_call_inside_tool_is_not_an_agent_turn(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    agent = _Span(AgentSpanData(name="weather_agent"))
    first_turn, last_turn = (
        _Span(
            ResponseSpanData(response=_response(_weather_tool())),
            parent_id=agent.span_id,
        )
        for _ in range(2)
    )
    tool = _Span(
        FunctionSpanData(name="lookup", input=None, output=None),
        parent_id=agent.span_id,
    )
    tool_call = _Span(
        ResponseSpanData(response=_response()), parent_id=tool.span_id
    )

    for event, span in [
        ("start", agent),
        ("start", first_turn),
        ("end", first_turn),
        ("start", tool),
        ("start", tool_call),
        ("end", tool_call),
        ("end", tool),
        ("start", last_turn),
        ("end", last_turn),
        ("end", agent),
    ]:
        getattr(processor, f"on_span_{event}")(span)

    (agent_span,) = [
        span
        for span in span_exporter.get_finished_spans()
        if span.name.startswith("invoke_agent")
    ]
    assert agent_span.attributes is not None
    assert [
        definition["name"]
        for definition in agent_span.attributes["gen_ai.tool.definitions"]
    ] == ["get_weather"]


@pytest.mark.parametrize("generation_first", [False, True])
def test_non_responses_turn_omits_tool_definitions(
    generation_first: bool,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat Completions and similar turns don't expose the tools sent."""
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    turns: list[Any] = [
        ResponseSpanData(response=_response(_weather_tool())),
        GenerationSpanData(),
    ]
    if generation_first:
        turns.reverse()

    agent = _Span(AgentSpanData(name="weather_agent"))
    processor.on_span_start(agent)
    for span_data in turns:
        turn = _Span(span_data, parent_id=agent.span_id)
        processor.on_span_start(turn)
        processor.on_span_end(turn)
    processor.on_span_end(agent)

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert "gen_ai.tool.definitions" not in agent_span.attributes


class _TurnSpanData:
    """Stand-in for ``TurnSpanData``, which older SDKs don't have."""

    type = "turn"


_FAILED = None  # an attempt that errors before returning a response


@pytest.mark.parametrize(
    ("turns", "recorded"),
    [
        pytest.param([[_FAILED, "ok"]], True, id="retry-succeeds"),
        pytest.param(
            [["ok"], [_FAILED, "ok"]], True, id="later-retry-succeeds"
        ),
        pytest.param(
            [["ok"], [_FAILED, _FAILED]], False, id="every-retry-fails"
        ),
    ],
)
def test_retried_attempts_are_one_turn(
    turns: list[list[str | None]],
    recorded: bool,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attempts under one turn span (newer SDKs) are compared as one turn."""
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")

    agent = _Span(AgentSpanData(name="weather_agent"))
    processor.on_span_start(agent)
    for attempts in turns:
        turn = _Span(_TurnSpanData(), parent_id=agent.span_id)
        processor.on_span_start(turn)
        for attempt in attempts:
            response = (
                None if attempt is _FAILED else _response(_weather_tool())
            )
            call = _Span(
                ResponseSpanData(response=response), parent_id=turn.span_id
            )
            if attempt is _FAILED:
                call.error = {"message": "model failed", "data": None}
            processor.on_span_start(call)
            processor.on_span_end(call)
        processor.on_span_end(turn)
    processor.on_span_end(agent)

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert ("gen_ai.tool.definitions" in agent_span.attributes) is recorded


def test_tool_definitions_only_reach_hook_when_capture_disabled(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, raising=False
    )
    hook = MagicMock(spec=CompletionHook)
    handler = TelemetryHandler(
        tracer_provider=tracer_provider, completion_hook=hook
    )
    processor = GenAITracingProcessor(handler, provider="openai")

    _run_agent(processor, _response(_weather_tool()))

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert "gen_ai.tool.definitions" not in agent_span.attributes
    (call,) = hook.on_completion.call_args_list
    assert [
        definition.name for definition in call.kwargs["tool_definitions"]
    ] == ["get_weather"]


def test_handoffs_recorded_as_function_tools(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    handoff = FunctionTool(
        type="function",
        name="transfer_to_specialist",
        parameters={"type": "object"},
    )

    _run_agent(processor, _response(_weather_tool(), handoff))

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert [
        definition["name"]
        for definition in agent_span.attributes["gen_ai.tool.definitions"]
    ] == ["get_weather", "transfer_to_specialist"]


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        pytest.param(
            [
                {"type": "mcp", "server_label": "github"},
                {"type": "mcp", "server_label": "jira"},
            ],
            (
                {"name": "github", "type": "mcp"},
                {"name": "jira", "type": "mcp"},
            ),
            id="mcp-server-label",
        ),
        pytest.param(
            [{"type": "namespace", "name": "billing", "tools": []}],
            ({"name": "billing", "type": "namespace"},),
            id="namespace-name",
        ),
        pytest.param(
            [{"type": "brand_new_tool"}],
            ({"name": "brand_new_tool", "type": "brand_new_tool"},),
            id="unknown-type",
        ),
    ],
)
def test_hosted_tools_recorded_as_generic_definitions(
    tools: list[dict[str, object]],
    expected: tuple[dict[str, str], ...],
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    processor = GenAITracingProcessor(handler, provider="openai")
    turn = _response(*tools)

    _run_agent(processor, turn, turn)

    (agent_span,) = span_exporter.get_finished_spans()
    assert agent_span.attributes is not None
    assert agent_span.attributes["gen_ai.tool.definitions"] == expected
