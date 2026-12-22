# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ToolCallRequestPart and ToolInvocation inheritance structure"""

import os
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import Decision, SamplingResult
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import (
    SpanKind,
    StatusCode,
    get_current_span,
    set_span_in_context,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._tool_invocation import ToolData
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    GenAIInvocation,
    ToolInvocation,
)
from opentelemetry.util.genai.types import (
    CompactionPart,
    Error,
    InputMessage,
    ServerToolCall,
    ServerToolCallPart,
    ServerToolCallResponse,
    ServerToolCallResponsePart,
    ToolCallRequest,
    ToolCallRequestPart,
    ToolCallResponse,
    ToolCallResponsePart,
)
from opentelemetry.util.types import AttributeValue


def _make_handler() -> TelemetryHandler:
    return TelemetryHandler(tracer_provider=TracerProvider())


def test_toolcallrequest_is_message_part():
    """ToolCallRequestPart is for message parts only"""
    tcr = ToolCallRequestPart(
        arguments={"location": "Paris"}, name="get_weather", id="call_123"
    )
    msg = InputMessage(role="user", parts=[tcr])
    assert len(msg.parts) == 1


def test_toolcall_inherits_from_genaiinvocation():
    """ToolInvocation inherits from GenAIInvocation for lifecycle management"""
    handler = _make_handler()
    tc = handler.tool("get_weather")
    tc.arguments = {"city": "Paris"}
    assert isinstance(tc, GenAIInvocation)
    assert not isinstance(tc, ToolCallRequestPart)
    tc.stop()


def test_toolcall_has_attributes_dict():
    """ToolInvocation inherits attributes dict from GenAIInvocation"""
    handler = _make_handler()
    tc = handler.tool("test")
    tc.attributes["custom.key"] = "value"
    assert tc.attributes["custom.key"] == "value"
    tc.stop()


def test_toolcallrequest_in_message_part_union():
    """ToolCallRequestPart (not ToolInvocation) is the correct type for message parts"""
    tc = ToolCallRequestPart(
        name="get_weather", arguments={"city": "Paris"}, id="call_123"
    )
    msg = InputMessage(role="assistant", parts=[tc])
    assert len(msg.parts) == 1
    assert isinstance(msg.parts[0], ToolCallRequestPart)
    assert not isinstance(msg.parts[0], GenAIInvocation)


def test_toolcall_operation_name():
    """ToolInvocation operation_name is fixed to execute_tool"""
    handler = _make_handler()
    tc = handler.tool("my_tool")
    assert tc._operation_name == "execute_tool"
    tc.stop()


def test_server_tool_call_basic():
    """ServerToolCallPart can be created with required fields"""
    stc = ServerToolCallPart(
        name="code_interpreter",
        server_tool_call={"type": "code_interpreter", "code": "print(1)"},
    )
    assert stc.name == "code_interpreter"
    assert stc.server_tool_call == {
        "type": "code_interpreter",
        "code": "print(1)",
    }
    assert stc.id is None
    assert stc.type == "server_tool_call"


def test_server_tool_call_with_id():
    """ServerToolCallPart can have an optional id"""
    stc = ServerToolCallPart(
        name="web_search",
        server_tool_call={"type": "web_search", "query": "weather"},
        id="stc_001",
    )
    assert stc.id == "stc_001"


def test_server_tool_call_response_basic():
    """ServerToolCallResponsePart can be created with required fields"""
    stcr = ServerToolCallResponsePart(
        server_tool_call_response={
            "type": "code_interpreter",
            "output": "1\n",
        },
    )
    assert stcr.server_tool_call_response == {
        "type": "code_interpreter",
        "output": "1\n",
    }
    assert stcr.id is None
    assert stcr.type == "server_tool_call_response"


def test_server_tool_call_in_message():
    """ServerToolCallPart and ServerToolCallResponsePart work as MessageParts"""
    stc = ServerToolCallPart(
        name="code_interpreter",
        server_tool_call={"type": "code_interpreter", "code": "x = 1"},
    )
    stcr = ServerToolCallResponsePart(
        server_tool_call_response={"type": "code_interpreter", "output": ""},
        id="stc_001",
    )
    msg = InputMessage(role="assistant", parts=[stc, stcr])
    assert len(msg.parts) == 2
    assert isinstance(msg.parts[0], ServerToolCallPart)
    assert isinstance(msg.parts[1], ServerToolCallResponsePart)


def test_compactionpart_is_message_part():
    """CompactionPart works as a MessagePart alongside other part types."""
    part = CompactionPart(
        id="compact_001", content="Summary of earlier turns."
    )
    assert part.id == "compact_001"
    assert part.content == "Summary of earlier turns."
    assert part.type == "compaction"

    msg = InputMessage(role="assistant", parts=[part])
    assert len(msg.parts) == 1
    assert isinstance(msg.parts[0], CompactionPart)


def test_deprecated_tool_call_names_are_aliases():
    """The pre-*Part tool call names are aliases of their replacements."""
    assert ToolCallRequest is ToolCallRequestPart
    assert ToolCallResponse is ToolCallResponsePart
    assert ServerToolCall is ServerToolCallPart
    assert ServerToolCallResponse is ServerToolCallResponsePart


def test_deprecated_tool_call_names_build_message_parts():
    """Parts built through the deprecated names are still valid MessageParts."""
    tcr = ToolCallRequest(
        arguments={"location": "Paris"}, name="get_weather", id="call_123"
    )
    stc = ServerToolCall(
        name="code_interpreter",
        server_tool_call={"type": "code_interpreter", "code": "x = 1"},
    )
    msg = InputMessage(role="assistant", parts=[tcr, stc])

    assert isinstance(msg.parts[0], ToolCallRequestPart)
    assert msg.parts[0].type == "tool_call"
    assert isinstance(msg.parts[1], ServerToolCallPart)
    assert msg.parts[1].type == "server_tool_call"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_tool_span_is_internal_kind():
    """execute_tool runs in-process, so its span must be INTERNAL, not CLIENT."""
    span_exporter, handler = _make_span_exporter_and_handler()
    handler.tool("get_weather").stop()

    assert span_exporter.get_finished_spans()[0].kind == SpanKind.INTERNAL


def _make_sampling_handler(
    meter_provider=None, decision: Decision = Decision.RECORD_AND_SAMPLE
):
    captured_spans: list[tuple[str, dict[str, AttributeValue]]] = []

    class AttributeCapturingSampler:  # pylint: disable=no-self-use
        def should_sample(
            self,
            parent_context,
            trace_id,
            name,
            kind=None,
            attributes=None,
            links=None,
        ):
            captured_spans.append((name, dict(attributes or {})))
            return SamplingResult(decision, attributes)

        def get_description(self):
            return "AttributeCapturingSampler"

    span_exporter = InMemorySpanExporter()
    sampler_provider = TracerProvider(sampler=AttributeCapturingSampler())
    sampler_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(
        tracer_provider=sampler_provider, meter_provider=meter_provider
    )
    return captured_spans, span_exporter, handler


def test_tool_passes_sampling_attributes_at_span_creation():
    """Verify that only sampling-relevant attributes are available at start_span() time for tools."""
    captured_spans, span_exporter, handler = _make_sampling_handler()

    invocation = handler.tool(
        "get_weather",
        tool_call_id="call_123",
        tool_type="function",
        tool_description="Gets weather for a location",
        agent_name="weather_agent",
    )
    invocation.stop()

    assert len(captured_spans) == 1
    _, captured_attributes = captured_spans[0]
    assert captured_attributes[GenAI.GEN_AI_OPERATION_NAME] == "execute_tool"
    assert captured_attributes[GenAI.GEN_AI_TOOL_NAME] == "get_weather"
    assert captured_attributes[GenAI.GEN_AI_TOOL_TYPE] == "function"
    assert captured_attributes[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert isinstance(captured_attributes[GenAI.GEN_AI_AGENT_NAME], str)
    assert GenAI.GEN_AI_TOOL_CALL_ID not in captured_attributes
    assert GenAI.GEN_AI_TOOL_DESCRIPTION not in captured_attributes

    finished_attrs = span_exporter.get_finished_spans()[0].attributes
    assert finished_attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert finished_attrs[GenAI.GEN_AI_TOOL_CALL_ID] == "call_123"
    assert (
        finished_attrs[GenAI.GEN_AI_TOOL_DESCRIPTION]
        == "Gets weather for a location"
    )


def test_tool_call_id_and_description_on_invocation_instance():
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("get_weather", tool_type="function")
    invocation.tool_call_id = "call_456"
    invocation.tool_description = "Weather info"
    invocation.stop()

    finished_attrs = span_exporter.get_finished_spans()[0].attributes
    assert finished_attrs[GenAI.GEN_AI_TOOL_CALL_ID] == "call_456"
    assert finished_attrs[GenAI.GEN_AI_TOOL_DESCRIPTION] == "Weather info"


# ---------------------------------------------------------------------------
# _any_value_to_attribute_value — tested via the public ToolInvocation API
# ---------------------------------------------------------------------------


def _make_span_exporter_and_handler():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    return span_exporter, handler


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_arguments_dict_serialized_to_json():
    """dict arguments are recorded as structured AnyValue onto the span attribute."""
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("get_weather")
    invocation.arguments = {"location": "Paris", "unit": "celsius"}
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS in attrs
    assert attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {
        "location": "Paris",
        "unit": "celsius",
    }


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_arguments_str_passed_through():
    """str arguments are recorded as-is, without JSON quoting."""
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("echo")
    invocation.arguments = "hello"
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == "hello"


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_arguments_int_serialized_to_json():
    """int arguments are recorded directly."""
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("counter")
    invocation.arguments = 42
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == 42


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_unconverted_objects_serialized():
    class Model:
        def model_dump(self):
            return {"k": "v"}

    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("echo")
    invocation.arguments = Model()
    invocation.tool_result = Decimal("1.5")
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {"k": "v"}
    assert attrs[GenAI.GEN_AI_TOOL_CALL_RESULT] == "1.5"


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_non_finite_floats_not_recorded_as_invalid_json():
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("echo")
    invocation.arguments = {"a": 1, "b": float("nan")}
    invocation.tool_result = float("inf")
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {"a": 1}
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attrs


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_arguments_none_omits_attribute():
    """None arguments must not produce the attribute on the span."""
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("noop")
    invocation.arguments = None
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs


def test_arguments_omitted_when_content_capture_disabled():
    """arguments must not appear on the span when content capture is off."""
    span_exporter, handler = _make_span_exporter_and_handler()
    invocation = handler.tool("get_weather")
    invocation.arguments = {"location": "Paris"}
    invocation.stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs


# ---------------------------------------------------------------------------
# agent_name propagation onto execute_tool spans (semconv Conditionally
# Required "When applicable")
# ---------------------------------------------------------------------------


def test_tool_span_carries_agent_name_when_set():
    """When agent_name is passed, `gen_ai.agent.name` is on the execute_tool span."""
    span_exporter, handler = _make_span_exporter_and_handler()
    handler.tool("get_weather", agent_name="weather_agent").stop()

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert isinstance(attrs[GenAI.GEN_AI_AGENT_NAME], str)


def test_tool_span_carries_agent_name_on_failure():
    """`gen_ai.agent.name` is present at span start and on finished spans when a tool fails."""
    captured_spans, span_exporter, handler = _make_sampling_handler()
    handler.tool("get_weather", agent_name="weather_agent").fail(
        RuntimeError("boom")
    )

    _, captured_attributes = captured_spans[0]
    assert captured_attributes[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert isinstance(captured_attributes[GenAI.GEN_AI_AGENT_NAME], str)
    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert attrs[error_attributes.ERROR_TYPE] == "RuntimeError"


def test_tool_span_omits_agent_name_when_absent():
    """`gen_ai.agent.name` must not appear on the span at start or finish when unset."""
    captured_spans, span_exporter, handler = _make_sampling_handler()
    handler.tool("get_weather").stop()

    _, captured_attributes = captured_spans[0]
    assert GenAI.GEN_AI_AGENT_NAME not in captured_attributes
    attrs = span_exporter.get_finished_spans()[0].attributes
    assert GenAI.GEN_AI_AGENT_NAME not in attrs


def test_tool_inherits_agent_name_from_enclosing_agent_at_span_start():
    """Nested execute_tool spans inherit gen_ai.agent.name from invoke_agent at sampling time and on metrics."""
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    captured_spans, span_exporter, handler = _make_sampling_handler(
        meter_provider=meter_provider
    )

    with handler.invoke_local_agent(agent_name="weather_agent"):
        with handler.tool("get_weather", tool_type="function") as tool:
            assert tool.agent_name == "weather_agent"

    tool_start_attrs = dict(captured_spans)["execute_tool get_weather"]
    assert tool_start_attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"
    assert isinstance(tool_start_attrs[GenAI.GEN_AI_AGENT_NAME], str)

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes[GenAI.GEN_AI_AGENT_NAME] == "weather_agent"

    metrics_data = metric_reader.get_metrics_data()
    tool_metric = next(
        metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.execute_tool.duration"
    )
    assert (
        tool_metric.data.data_points[0].attributes[GenAI.GEN_AI_AGENT_NAME]
        == "weather_agent"
    )


def test_tool_inherits_agent_name_with_activate_and_explicit_context():
    """Ambient agent_name works with _attach_to_context=False + activate() and explicit context=."""
    captured_spans, span_exporter, handler = _make_sampling_handler()

    agent = handler.invoke_local_agent(
        agent_name="activated_agent", _attach_to_context=False
    )
    with agent.activate():
        handler.tool("via_activate").stop()
    handler.tool("via_context", context=agent.context).stop()
    agent.stop()
    handler.tool("outside_agent").stop()

    start_by_name = dict(captured_spans)
    assert (
        start_by_name["execute_tool via_activate"][GenAI.GEN_AI_AGENT_NAME]
        == "activated_agent"
    )
    assert (
        start_by_name["execute_tool via_context"][GenAI.GEN_AI_AGENT_NAME]
        == "activated_agent"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in start_by_name["execute_tool outside_agent"]
    )

    finished_by_name = {
        s.name: s.attributes for s in span_exporter.get_finished_spans()
    }
    assert (
        finished_by_name["execute_tool via_activate"][GenAI.GEN_AI_AGENT_NAME]
        == "activated_agent"
    )
    assert (
        finished_by_name["execute_tool via_context"][GenAI.GEN_AI_AGENT_NAME]
        == "activated_agent"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in finished_by_name["execute_tool outside_agent"]
    )


def test_tool_explicit_agent_name_overrides_ambient_and_nested_agents():
    """Explicit agent_name wins, nested agents override and restore, and unnamed inner agents clear it."""
    captured_spans, span_exporter, handler = _make_sampling_handler()

    with handler.invoke_local_agent(agent_name="outer_agent"):
        handler.tool("override_tool", agent_name="explicit_agent").stop()
        with handler.invoke_local_agent(agent_name="inner_agent"):
            handler.tool("inner_tool").stop()
        with handler.invoke_local_agent():
            handler.tool("unnamed_inner_tool").stop()
        handler.tool("outer_after_tool").stop()

    start_by_name = dict(captured_spans)
    assert (
        start_by_name["execute_tool override_tool"][GenAI.GEN_AI_AGENT_NAME]
        == "explicit_agent"
    )
    assert (
        start_by_name["execute_tool inner_tool"][GenAI.GEN_AI_AGENT_NAME]
        == "inner_agent"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in start_by_name["execute_tool unnamed_inner_tool"]
    )
    assert (
        start_by_name["execute_tool outer_after_tool"][GenAI.GEN_AI_AGENT_NAME]
        == "outer_agent"
    )

    finished_by_name = {
        s.name: s.attributes for s in span_exporter.get_finished_spans()
    }
    assert (
        finished_by_name["execute_tool override_tool"][GenAI.GEN_AI_AGENT_NAME]
        == "explicit_agent"
    )
    assert (
        finished_by_name["execute_tool inner_tool"][GenAI.GEN_AI_AGENT_NAME]
        == "inner_agent"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in finished_by_name["execute_tool unnamed_inner_tool"]
    )
    assert (
        finished_by_name["execute_tool outer_after_tool"][
            GenAI.GEN_AI_AGENT_NAME
        ]
        == "outer_agent"
    )


def test_tool_explicit_empty_agent_name_omits_attribute_and_suppresses_ambient():
    """Explicit agent_name='' omits gen_ai.agent.name on spans/metrics and blocks inheritance."""
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    captured_spans, span_exporter, handler = _make_sampling_handler(
        meter_provider=meter_provider
    )

    with handler.invoke_local_agent(agent_name="outer_agent"):
        with handler.tool("unnamed_tool", agent_name="") as tool:
            assert tool.agent_name is None

    tool_start_attrs = dict(captured_spans)["execute_tool unnamed_tool"]
    assert GenAI.GEN_AI_AGENT_NAME not in tool_start_attrs

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool unnamed_tool"
    )
    assert GenAI.GEN_AI_AGENT_NAME not in tool_span.attributes

    metrics_data = metric_reader.get_metrics_data()
    tool_metric = next(
        metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.execute_tool.duration"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in tool_metric.data.data_points[0].attributes
    )


def test_tool_records_ambient_agent_name_on_metrics_when_span_dropped():
    """Dropped tool spans still record inherited gen_ai.agent.name on metrics."""
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    captured_spans, span_exporter, handler = _make_sampling_handler(
        meter_provider=meter_provider, decision=Decision.DROP
    )

    with handler.invoke_local_agent(agent_name="dropped_agent"):
        with handler.tool("get_weather", tool_type="function"):
            pass

    assert span_exporter.get_finished_spans() == ()
    tool_start_attrs = dict(captured_spans)["execute_tool get_weather"]
    assert tool_start_attrs[GenAI.GEN_AI_AGENT_NAME] == "dropped_agent"

    metrics_data = metric_reader.get_metrics_data()
    tool_metric = next(
        metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.execute_tool.duration"
    )
    assert (
        tool_metric.data.data_points[0].attributes[GenAI.GEN_AI_AGENT_NAME]
        == "dropped_agent"
    )


def test_tool_agent_name_propagation_with_remote_agent():
    """Remote agent invocations propagate their agent_name and unnamed ones clear outer names."""
    captured_spans, span_exporter, handler = _make_sampling_handler()

    with handler.invoke_local_agent(agent_name="local_outer"):
        with handler.invoke_remote_agent(
            provider="openai", agent_name="remote_named"
        ):
            handler.tool("tool_in_named_remote").stop()
        with handler.invoke_remote_agent(provider="openai"):
            handler.tool("tool_in_unnamed_remote").stop()

    start_by_name = dict(captured_spans)
    assert (
        start_by_name["execute_tool tool_in_named_remote"][
            GenAI.GEN_AI_AGENT_NAME
        ]
        == "remote_named"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in start_by_name["execute_tool tool_in_unnamed_remote"]
    )

    finished_by_name = {
        s.name: s.attributes for s in span_exporter.get_finished_spans()
    }
    assert (
        finished_by_name["execute_tool tool_in_named_remote"][
            GenAI.GEN_AI_AGENT_NAME
        ]
        == "remote_named"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in finished_by_name["execute_tool tool_in_unnamed_remote"]
    )


def test_tool_agent_name_propagation_with_workflow():
    """Workflow invocations propagate their name as gen_ai.agent.name and unnamed ones clear outer names."""
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    captured_spans, span_exporter, handler = _make_sampling_handler(
        meter_provider=meter_provider
    )

    with handler.invoke_local_agent(agent_name="local_outer"):
        with handler.workflow(name="named_workflow"):
            handler.tool("tool_in_named_workflow", tool_type="function").stop()
        with handler.workflow():
            handler.tool(
                "tool_in_unnamed_workflow", tool_type="function"
            ).stop()

    start_by_name = dict(captured_spans)
    assert (
        start_by_name["execute_tool tool_in_named_workflow"][
            GenAI.GEN_AI_AGENT_NAME
        ]
        == "named_workflow"
    )
    assert isinstance(
        start_by_name["execute_tool tool_in_named_workflow"][
            GenAI.GEN_AI_AGENT_NAME
        ],
        str,
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in start_by_name["execute_tool tool_in_unnamed_workflow"]
    )

    finished_by_name = {
        s.name: s.attributes for s in span_exporter.get_finished_spans()
    }
    assert (
        finished_by_name["execute_tool tool_in_named_workflow"][
            GenAI.GEN_AI_AGENT_NAME
        ]
        == "named_workflow"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in finished_by_name["execute_tool tool_in_unnamed_workflow"]
    )

    metrics_data = metric_reader.get_metrics_data()
    tool_metric = next(
        metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.execute_tool.duration"
    )
    points_by_tool = {
        point.attributes[GenAI.GEN_AI_TOOL_NAME]: point.attributes
        for point in tool_metric.data.data_points
    }
    assert (
        points_by_tool["tool_in_named_workflow"][GenAI.GEN_AI_AGENT_NAME]
        == "named_workflow"
    )
    assert (
        GenAI.GEN_AI_AGENT_NAME
        not in points_by_tool["tool_in_unnamed_workflow"]
    )


def test_tool_should_capture_content_defaults_to_false():
    handler = _make_handler()
    invocation = handler.tool("get_weather")
    assert invocation.should_capture_content is False
    invocation.stop()


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_tool_should_capture_content_enabled():
    handler = _make_handler()
    invocation = handler.tool("get_weather")
    assert invocation.should_capture_content is True
    invocation.stop()


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "EVENT_ONLY"},
)
def test_tool_content_not_on_span_in_event_only_mode():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.tool("get_weather")
    assert invocation.should_capture_content is True
    invocation.arguments = {"city": "Paris"}
    invocation.tool_result = "sunny"
    invocation.stop()

    finished = span_exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = finished[0].attributes or {}
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attrs


def test_tool_content_not_on_span_with_completion_hook():
    mock_hook = MagicMock(spec=CompletionHook)
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(
        tracer_provider=tracer_provider, completion_hook=mock_hook
    )
    invocation = handler.tool("get_weather")
    assert invocation.should_capture_content is False
    invocation.arguments = {"city": "Paris"}
    invocation.tool_result = "sunny"
    invocation.stop()

    finished = span_exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = finished[0].attributes or {}
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attrs
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attrs
    mock_hook.on_completion.assert_not_called()


@patch.dict(
    os.environ,
    {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
)
def test_direct_invocation_instantiation_falls_back_to_env():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    tracer = tracer_provider.get_tracer(__name__)
    meter_provider = MeterProvider()
    meter = meter_provider.get_meter(__name__)
    mock_logger = MagicMock()

    invocation = ToolInvocation(
        tracer=tracer,
        instruments=_Instruments(meter),
        logger=mock_logger,
        name="direct_tool",
    )
    assert invocation.should_capture_content is True
    invocation.arguments = {"arg": "val"}
    invocation.stop()

    finished = span_exporter.get_finished_spans()
    assert len(finished) == 1
    attrs = finished[0].attributes or {}
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS in attrs


def _invocation_with_exporter():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    invocation = ToolInvocation(
        tracer=tracer_provider.get_tracer(__name__),
        instruments=_Instruments(MeterProvider().get_meter(__name__)),
        logger=MagicMock(),
        name="ctx_tool",
    )
    return invocation, span_exporter


def test_suspend_restores_caller_context_and_activate_reinstates_it():
    caller_span = get_current_span()
    invocation, span_exporter = _invocation_with_exporter()
    assert get_current_span() is invocation.span

    invocation.suspend()
    assert get_current_span() is caller_span

    with invocation.activate():
        assert get_current_span() is invocation.span
    assert get_current_span() is caller_span

    # Suspending does not finish the invocation.
    assert not span_exporter.get_finished_spans()
    invocation.stop()
    assert len(span_exporter.get_finished_spans()) == 1


def test_suspend_is_idempotent():
    caller_span = get_current_span()
    invocation, _ = _invocation_with_exporter()

    invocation.suspend()
    invocation.suspend()

    assert get_current_span() is caller_span


def test_activate_is_reentrant():
    caller_span = get_current_span()
    invocation, _ = _invocation_with_exporter()
    invocation.suspend()

    with invocation.activate():
        with invocation.activate():
            assert get_current_span() is invocation.span
        # The inner block leaves restoring to the outer one.
        assert get_current_span() is invocation.span
    assert get_current_span() is caller_span


def test_stop_inside_activate_restores_caller_context():
    caller_span = get_current_span()
    invocation, span_exporter = _invocation_with_exporter()
    invocation.suspend()

    with invocation.activate():
        invocation.stop()

    assert get_current_span() is caller_span
    assert len(span_exporter.get_finished_spans()) == 1


def test_activate_is_noop_after_finish():
    invocation, _ = _invocation_with_exporter()
    invocation.stop()
    caller_span = get_current_span()

    with invocation.activate():
        assert get_current_span() is caller_span


def test_suspended_invocation_still_finishes():
    invocation, span_exporter = _invocation_with_exporter()
    invocation.suspend()

    invocation.stop()

    assert len(span_exporter.get_finished_spans()) == 1


def test_suspended_invocation_still_fails():
    invocation, span_exporter = _invocation_with_exporter()
    invocation.suspend()

    invocation.fail(ValueError("boom"))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[error_attributes.ERROR_TYPE] == "ValueError"


def test_tool_invocation_context_property():
    handler = _make_handler()
    invocation = handler.tool("test_tool")
    try:
        assert invocation.context is not None
        span = get_current_span(invocation.context)
        assert span == invocation.span
        assert span.is_recording()
    finally:
        invocation.stop()


def test_tool_invocation_explicit_context():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)

    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("parent_span") as parent_span:
        parent_context = set_span_in_context(parent_span)

    with tracer.start_as_current_span("ambient_span"):
        tool_invocation = handler.tool("child_tool", context=parent_context)
        tool_invocation.stop()

    spans = span_exporter.get_finished_spans()
    tool_span = [s for s in spans if s.name == "execute_tool child_tool"][0]
    assert (
        tool_span.context.trace_id == parent_span.get_span_context().trace_id
    )
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == parent_span.get_span_context().span_id


def test_tool_invocation_attach_to_context_false():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)

    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("ambient_span") as ambient_span:
        tool_invocation = handler.tool(
            "detached_tool", _attach_to_context=False
        )
        assert get_current_span() == ambient_span
        tool_invocation.stop()
        assert get_current_span() == ambient_span

    spans = span_exporter.get_finished_spans()
    tool_span = next(
        s for s in spans if s.name == "execute_tool detached_tool"
    )
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == ambient_span.get_span_context().span_id


def test_property_delegation_to_data():
    handler = _make_handler()
    inv = handler.tool(
        "calculator",
        tool_type="function",
        agent_name="MathAgent",
    )
    assert isinstance(inv._data, ToolData)
    assert inv.name == "calculator"
    assert inv._data.tool_name == "calculator"
    assert inv.tool_type == "function"
    assert inv._data.tool_type == "function"
    assert inv.agent_name == "MathAgent"
    assert inv._data.agent_name == "MathAgent"

    inv.tool_call_id = "call-abc"
    assert inv._data.tool_call_id == "call-abc"
    assert inv.tool_call_id == "call-abc"

    inv.tool_description = "A math tool"
    assert inv._data.tool_description == "A math tool"
    assert inv.tool_description == "A math tool"

    inv.arguments = {"expr": "1+1"}
    assert inv._data.tool_call_arguments == {"expr": "1+1"}
    assert inv.arguments == {"expr": "1+1"}

    inv.tool_result = 2
    assert inv._data.tool_call_result == 2
    assert inv.tool_result == 2
    inv.stop()


def test_nested_tool_invocations_not_suppressed():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)

    with handler.tool("outer-tool") as outer:
        assert isinstance(outer, ToolInvocation)
        with handler.tool("outer-tool") as inner:
            assert isinstance(inner, ToolInvocation)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    inner_span, outer_span = spans
    assert inner_span.name == "execute_tool outer-tool"
    assert outer_span.name == "execute_tool outer-tool"
    assert inner_span.parent is not None
    assert inner_span.parent.span_id == outer_span.context.span_id


def test_nested_tool_inside_local_agent_not_suppressed():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    handler = TelemetryHandler(tracer_provider=tracer_provider)

    with handler.tool("search"):
        with handler.invoke_local_agent(agent_name="search-agent"):
            with handler.tool("search") as inner_tool:
                assert isinstance(inner_tool, ToolInvocation)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    inner_tool_span, agent_span, outer_tool_span = spans
    assert inner_tool_span.name == "execute_tool search"
    assert agent_span.name == "invoke_agent search-agent"
    assert outer_tool_span.name == "execute_tool search"
    assert inner_tool_span.parent is not None
    assert agent_span.parent is not None
    assert inner_tool_span.parent.span_id == agent_span.context.span_id
    assert agent_span.parent.span_id == outer_tool_span.context.span_id


@pytest.mark.parametrize("capture_mode", ["NO_CONTENT", "SPAN_ONLY"])
def test_tool_result_error_records_status_metric_and_result_without_exception_event(
    capture_mode: str,
):
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    log_exporter = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(
        SimpleLogRecordProcessor(log_exporter)
    )

    with patch.dict(
        os.environ,
        {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: capture_mode},
    ):
        handler = TelemetryHandler(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        )
        inv = handler.tool("get_forecast", tool_type="function")
        inv.tool_result = "Forecast unavailable"
        inv.fail(
            Error(
                type=error_attributes.ErrorTypeValues.OTHER.value,
                message=None,
            )
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description is None
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == error_attributes.ErrorTypeValues.OTHER.value
    )
    assert isinstance(span.attributes[error_attributes.ERROR_TYPE], str)
    if capture_mode == "SPAN_ONLY":
        assert (
            span.attributes[GenAI.GEN_AI_TOOL_CALL_RESULT]
            == "Forecast unavailable"
        )
    else:
        assert GenAI.GEN_AI_TOOL_CALL_RESULT not in span.attributes

    metrics_data = metric_reader.get_metrics_data()
    tool_metric = next(
        metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.execute_tool.duration"
    )
    assert (
        tool_metric.data.data_points[0].attributes[error_attributes.ERROR_TYPE]
        == error_attributes.ErrorTypeValues.OTHER.value
    )
    assert log_exporter.get_finished_logs() == ()
