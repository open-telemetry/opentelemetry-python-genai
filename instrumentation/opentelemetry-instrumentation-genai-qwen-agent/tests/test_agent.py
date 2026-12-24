# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Agent.run() instrumentation (invoke_agent spans)."""
# pylint: disable=redefined-outer-name

from __future__ import annotations

import gc
import inspect
import json
from collections import UserList
from contextlib import nullcontext
from enum import Enum
from unittest.mock import MagicMock, patch

import pytest
import requests
from qwen_agent.agent import Agent
from qwen_agent.agents import Assistant
from qwen_agent.agents.dialogue_simulator import DialogueSimulator
from qwen_agent.agents.doc_qa import ParallelDocQA
from qwen_agent.llm import base as qwen_llm_base
from qwen_agent.llm import function_calling as qwen_fn_call
from qwen_agent.llm.base import ModelServiceError
from qwen_agent.llm.schema import ContentItem, FunctionCall, Message
from qwen_agent.tools.base import (
    TOOL_REGISTRY,
    BaseTool,
    ToolServiceError,
    register_tool,
)

from opentelemetry import trace
from opentelemetry.instrumentation.genai.qwen_agent import (
    QwenAgentInstrumentor,
)
from opentelemetry.instrumentation.genai.qwen_agent.utils import (
    convert_to_input_messages,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.test_util_genai.metrics import collect_metric_attributes
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.types import AttributeValue

# The tool-call cassette was recorded through the DashScope raw API
# (``use_raw_api``); older qwen-agent versions without it emulate function
# calling via prompt templates and cannot parse the recorded response.
_SUPPORTS_RAW_API = "use_raw_api" in inspect.getsource(qwen_llm_base)


class _StubAgent(Agent):
    """A minimal Agent subclass that skips the heavy Agent.__init__."""

    @classmethod
    def create(cls, name="TestAgent", llm=None):
        obj = cls.__new__(cls)
        obj.name = name
        obj.description = "A test agent"
        obj.system_message = "You are a helpful assistant."
        obj.llm = llm
        obj.function_map = {}
        obj.extra_generate_cfg = {}
        return obj

    def _run(self, messages, **kwargs):
        raise NotImplementedError


class _StubLLM:
    model = "qwen-max"
    model_type = "qwen_dashscope"


class _ToolOnlyAgent(Agent):
    """Normally initialized Agent whose run path executes only a tool."""

    def __init__(self):
        super().__init__(
            llm=_StubLLM(),
            name="ToolOnlyBot",
            function_list=["echo_text_test"],
        )

    def _run(self, messages, **kwargs):
        del messages, kwargs

        class ToolName(str, Enum):
            ECHO = "echo_text_test"

        self._call_tool("missing_tool", "{}")
        self._call_tool(ToolName.ECHO, '{"text": "hello"}')
        yield [Message(role="assistant", content="done")]


def _spans_named(span_exporter, name):
    return [s for s in span_exporter.get_finished_spans() if s.name == name]


@pytest.mark.vcr()
def test_agent_run(span_exporter, instrument_with_content):
    """Assistant.run() produces an invoke_agent span."""
    bot = Assistant(
        llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
        name="TestAssistant",
        description="A test assistant.",
        system_message="You are a helpful assistant.",
    )
    responses = list(
        bot.run([{"role": "user", "content": "Hello, what is 1+1?"}])
    )
    assert responses

    agent_spans = _spans_named(span_exporter, "invoke_agent TestAssistant")
    assert len(agent_spans) == 1
    agent_span = agent_spans[0]
    assert agent_span.kind == SpanKind.INTERNAL
    assert agent_span.status.status_code != StatusCode.ERROR

    attrs = dict(agent_span.attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "invoke_agent"
    assert attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "TestAssistant"
    assert (
        attrs[GenAIAttributes.GEN_AI_AGENT_DESCRIPTION] == "A test assistant."
    )
    # invoke_local_agent() produces INTERNAL spans without a provider.
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in attrs
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "qwen-max"

    input_messages = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert input_messages[-1]["role"] == "user"
    output_messages = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_messages[0]["role"] == "assistant"
    system_instructions = attrs[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS]
    assert list(system_instructions) == [
        {"content": "You are a helpful assistant.", "type": "text"}
    ]


@pytest.mark.vcr()
def test_agent_run_nonstream(
    span_exporter, metric_reader, instrument_with_content
):
    """run_nonstream() calls run() internally; one invoke_agent span and observation."""
    bot = Assistant(
        llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
        name="NonStreamAssistant",
    )
    result = bot.run_nonstream(
        [{"role": "user", "content": "Say 'OK' and nothing else."}]
    )
    assert result

    agent_spans = _spans_named(
        span_exporter, "invoke_agent NonStreamAssistant"
    )
    assert len(agent_spans) == 1
    span_attrs = dict(agent_spans[0].attributes or {})
    assert INFERENCE_CALLS_METRIC not in span_attrs
    assert TOOL_CALLS_METRIC not in span_attrs

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "NonStreamAssistant": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "NonStreamAssistant": (1, 0),
    }


@pytest.mark.vcr()
def test_multi_turn_conversation(span_exporter, instrument_with_content):
    """History messages are all captured on the invoke_agent span input."""
    bot = Assistant(
        llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
        name="MultiTurnAssistant",
    )
    messages = [
        {"role": "user", "content": "My name is Alice."},
        {"role": "assistant", "content": "Nice to meet you, Alice!"},
        {"role": "user", "content": "What is my name?"},
    ]
    list(bot.run(messages))

    agent_spans = _spans_named(
        span_exporter, "invoke_agent MultiTurnAssistant"
    )
    assert len(agent_spans) == 1
    attrs = dict(agent_spans[0].attributes or {})
    input_messages = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    roles = [message["role"] for message in input_messages]
    assert roles == ["user", "assistant", "user"]


def _register_weather_tool(
    nested_handler: TelemetryHandler | None = None,
) -> str:
    tool_name = "get_current_weather_test"

    @register_tool(tool_name, allow_overwrite=True)
    class _GetCurrentWeatherTool(BaseTool):
        description = "Get the current weather for a given city."
        parameters = [
            {
                "name": "city",
                "type": "string",
                "description": "The city name to get weather for.",
                "required": True,
            }
        ]

        def call(self, params, **kwargs):
            if nested_handler is not None:
                with nested_handler.tool(
                    "nested_lookup", _attach_to_context=False
                ):
                    pass
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except ValueError:
                    params = {"city": params}
            city = (
                params.get("city", "unknown")
                if isinstance(params, dict)
                else "unknown"
            )
            return f"The weather in {city} is sunny and 22 degrees Celsius."

    return tool_name


@pytest.mark.skipif(
    not _SUPPORTS_RAW_API,
    reason="cassette recorded via the DashScope raw API, which this"
    " qwen-agent version does not support",
)
@pytest.mark.vcr()
def test_agent_run_with_tool_call(
    span_exporter, metric_reader, instrument_with_content
):
    """A tool-calling agent run nests execute_tool spans."""
    tool_name = _register_weather_tool()

    bot = Assistant(
        llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
        name="WeatherAgent",
        function_list=[tool_name],
    )
    list(
        bot.run(
            [
                {
                    "role": "user",
                    "content": "What is the weather in Beijing right now?",
                }
            ]
        )
    )

    agent_spans = _spans_named(span_exporter, "invoke_agent WeatherAgent")
    assert len(agent_spans) == 1
    agent_span = agent_spans[0]

    tool_spans = _spans_named(span_exporter, f"execute_tool {tool_name}")
    # The recorded run has the model requesting the tool twice before
    # producing the final answer.
    assert len(tool_spans) == 2
    tool_span = tool_spans[0]
    tool_attrs = dict(tool_span.attributes or {})
    assert tool_attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "execute_tool"
    assert tool_attrs[GenAIAttributes.GEN_AI_TOOL_NAME] == tool_name
    assert tool_attrs[GenAIAttributes.GEN_AI_TOOL_TYPE] == "function"
    assert tool_attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "WeatherAgent"
    assert isinstance(tool_attrs[GenAIAttributes.GEN_AI_AGENT_NAME], str)
    assert (
        tool_attrs[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION]
        == "Get the current weather for a given city."
    )
    arguments = tool_attrs[GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS]
    assert arguments == {"city": "Beijing"} or (
        isinstance(arguments, str) and "Beijing" in arguments
    )
    result = tool_attrs[GenAIAttributes.GEN_AI_TOOL_CALL_RESULT]
    assert isinstance(result, str)
    assert "sunny" in result

    # The tool span is nested (transitively) under the invoke_agent span.
    assert tool_span.context.trace_id == agent_span.context.trace_id
    assert tool_span.parent is not None

    # Two model turns request the tool, the third produces the final answer.
    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "WeatherAgent": (1, 3),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "WeatherAgent": (1, 2),
    }


@pytest.mark.skipif(
    not _SUPPORTS_RAW_API,
    reason="cassette recorded via the DashScope raw API, which this"
    " qwen-agent version does not support",
)
@pytest.mark.vcr()
@pytest.mark.cassette("test_agent_run_with_tool_call")
@pytest.mark.parametrize("nested_under_named_agent", [False, True])
def test_unnamed_agent_run_with_tool_call_omits_agent_name(
    nested_under_named_agent: bool,
    sampled_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    sampling_tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    metric_reader: InMemoryMetricReader,
) -> None:
    """An unnamed Assistant omits gen_ai.agent.name on spans, metrics, and nested tools."""
    qwen_scope = "opentelemetry.instrumentation.genai.qwen_agent"
    handler = TelemetryHandler(
        tracer_provider=sampling_tracer_provider,
        meter_provider=meter_provider,
    )
    tool_name = _register_weather_tool(nested_handler=handler)
    with instrument(
        QwenAgentInstrumentor(),
        tracer_provider=sampling_tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ):
        bot = Assistant(
            llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
            function_list=[tool_name],
        )
        assert bot.name is None
        outer_ctx = (
            handler.invoke_local_agent(
                agent_name="outer", _attach_to_context=False
            )
            if nested_under_named_agent
            else nullcontext()
        )
        with outer_ctx:
            list(
                bot.run(
                    [
                        {
                            "role": "user",
                            "content": (
                                "What is the weather in Beijing right now?"
                            ),
                        }
                    ]
                )
            )

    outer_spans = _spans_named(span_exporter, "invoke_agent outer")
    if nested_under_named_agent:
        assert len(outer_spans) == 1
        outer_span = outer_spans[0]
        outer_attrs = dict(outer_span.attributes or {})
        assert outer_attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "outer"
        assert isinstance(outer_attrs[GenAIAttributes.GEN_AI_AGENT_NAME], str)
        expected_parent_id: int | None = outer_span.context.span_id
    else:
        assert outer_spans == []
        expected_parent_id = None

    expected_span_count = 7 if nested_under_named_agent else 6
    assert len(span_exporter.get_finished_spans()) == expected_span_count
    assert _spans_named(span_exporter, "invoke_agent Assistant") == []
    # Assistant also runs its internal Memory sub-agent (also unnamed).
    agent_spans = _spans_named(span_exporter, "invoke_agent")
    assert len(agent_spans) == 2
    for span in agent_spans:
        assert GenAIAttributes.GEN_AI_AGENT_NAME not in (span.attributes or {})
    assistant_spans = [
        span
        for span in agent_spans
        if (span.parent.span_id if span.parent is not None else None)
        == expected_parent_id
    ]
    assert len(assistant_spans) == 1
    agent_span = assistant_spans[0]

    tool_spans = _spans_named(span_exporter, f"execute_tool {tool_name}")
    assert len(tool_spans) == 2
    for tool_span in tool_spans:
        tool_attrs = dict(tool_span.attributes or {})
        assert GenAIAttributes.GEN_AI_AGENT_NAME not in tool_attrs
        assert tool_span.context.trace_id == agent_span.context.trace_id
        assert tool_span.parent is not None

    nested_tool_spans = _spans_named(
        span_exporter, "execute_tool nested_lookup"
    )
    assert len(nested_tool_spans) == 2
    tool_span_ids = {span.context.span_id for span in tool_spans}
    for nested_span in nested_tool_spans:
        assert GenAIAttributes.GEN_AI_AGENT_NAME not in (
            nested_span.attributes or {}
        )
        assert nested_span.context.trace_id == agent_span.context.trace_id
        assert nested_span.parent is not None
        assert nested_span.parent.span_id in tool_span_ids

    sampled_names = [name for name, _ in sampled_spans]
    assert len(sampled_names) == expected_span_count
    assert sampled_names.count("invoke_agent") == 2
    assert sampled_names.count(f"execute_tool {tool_name}") == 2
    assert sampled_names.count("execute_tool nested_lookup") == 2
    for name, start_attrs in sampled_spans:
        if name == "invoke_agent outer":
            assert start_attrs[GenAIAttributes.GEN_AI_AGENT_NAME] == "outer"
            assert isinstance(
                start_attrs[GenAIAttributes.GEN_AI_AGENT_NAME], str
            )
        else:
            assert GenAIAttributes.GEN_AI_AGENT_NAME not in start_attrs

    metrics = collect_metric_attributes(metric_reader)
    agent_points = metrics["gen_ai.invoke_agent.duration"]
    qwen_agent_points = [
        attrs for scope, attrs in agent_points if scope == qwen_scope
    ]
    outer_agent_points = [
        attrs for scope, attrs in agent_points if scope != qwen_scope
    ]
    assert qwen_agent_points
    for attrs in qwen_agent_points:
        assert GenAIAttributes.GEN_AI_AGENT_NAME not in attrs
    if nested_under_named_agent:
        assert len(outer_agent_points) == 1
        assert (
            outer_agent_points[0][GenAIAttributes.GEN_AI_AGENT_NAME] == "outer"
        )
        assert isinstance(
            outer_agent_points[0][GenAIAttributes.GEN_AI_AGENT_NAME], str
        )
    else:
        assert outer_agent_points == []

    tool_points = metrics["gen_ai.execute_tool.duration"]
    assert len(tool_points) == 2
    tool_attrs_by_name = {
        attrs[GenAIAttributes.GEN_AI_TOOL_NAME]: attrs
        for _, attrs in tool_points
    }
    assert set(tool_attrs_by_name) == {tool_name, "nested_lookup"}
    for attrs in tool_attrs_by_name.values():
        assert GenAIAttributes.GEN_AI_AGENT_NAME not in attrs


def test_agent_run_error(span_exporter, instrument_no_content):
    """An exception during the run re-raises and fails the invoke_agent span."""
    agent = _StubAgent.create(name="FailBot", llm=_StubLLM())

    def fake_run(messages, **kwargs):
        if False:  # pylint: disable=using-constant-test
            yield
        raise ValueError("Agent processing failed")

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        with pytest.raises(ValueError, match="Agent processing failed"):
            list(agent.run([Message(role="user", content="Go")]))

    agent_spans = _spans_named(span_exporter, "invoke_agent FailBot")
    assert len(agent_spans) == 1
    span = agent_spans[0]
    assert span.status.status_code == StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert attrs[ErrorAttributes.ERROR_TYPE] == "ValueError"


def test_agent_run_early_close_finalizes_span(
    span_exporter, instrument_no_content
):
    """Closing the run generator before draining still ends the span."""
    agent = _StubAgent.create(name="EarlyCloseBot", llm=_StubLLM())

    def fake_run(messages, **kwargs):
        yield [Message(role="assistant", content="chunk 1")]
        yield [Message(role="assistant", content="chunk 2")]

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        run_iter = agent.run([Message(role="user", content="Go")])
        next(run_iter)
        run_iter.close()

    agent_spans = _spans_named(span_exporter, "invoke_agent EarlyCloseBot")
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code != StatusCode.ERROR


class _CallerError(Exception):
    pass


@pytest.mark.parametrize("raise_error", [True, False])
def test_agent_run_dropped_generator_ends_span_as_abandoned(
    span_exporter, tracer_provider, instrument_no_content, raise_error
):
    agent = _StubAgent.create(name="DroppedBot", llm=_StubLLM())

    def fake_run(messages, **kwargs):
        yield [Message(role="assistant", content="chunk 1")]
        yield [Message(role="assistant", content="chunk 2")]

    tracer = tracer_provider.get_tracer("test")
    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        with tracer.start_as_current_span("caller") as caller:
            run_iter = agent.run([Message(role="user", content="Go")])
            error = _CallerError("caller failed")
            try:
                for _ in run_iter:
                    if raise_error:
                        raise error
                    break
            except _CallerError as caught:
                assert caught is error
            else:
                assert not raise_error
            del run_iter, _
            gc.collect()
            assert trace.get_current_span() is caller

    (span,) = _spans_named(span_exporter, "invoke_agent DroppedBot")
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "_OTHER"


def test_agent_run_multiple_yields_single_span(
    span_exporter, instrument_no_content
):
    """A run yielding multiple times produces exactly one invoke_agent span."""
    agent = _StubAgent.create(name="MultiYieldBot", llm=_StubLLM())

    def fake_run(messages, **kwargs):
        yield [Message(role="assistant", content="Thinking...")]
        yield [Message(role="assistant", content="Done!")]

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        results = list(agent.run([Message(role="user", content="Go")]))

    assert len(results) == 2
    agent_spans = _spans_named(span_exporter, "invoke_agent MultiYieldBot")
    assert len(agent_spans) == 1


def test_agent_run_records_only_final_output_message(
    span_exporter, instrument_with_content
):
    """Agent output keeps the final answer, not tool calls/results."""
    agent = _StubAgent.create(name="ToolHistoryBot", llm=_StubLLM())

    response_msgs = [
        Message(
            role="assistant",
            content="",
            function_call=FunctionCall(
                name="get_snapshot", arguments='{"incident_id": "INC-1"}'
            ),
        ),
        Message(
            role="function",
            name="get_snapshot",
            content='{"p95_latency_ms": 1840}',
        ),
        Message(role="assistant", content="Final verdict: continue."),
    ]

    def fake_run(messages, **kwargs):
        yield response_msgs

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        list(agent.run([Message(role="user", content="diagnose")]))

    agent_spans = _spans_named(span_exporter, "invoke_agent ToolHistoryBot")
    assert len(agent_spans) == 1
    attrs = dict(agent_spans[0].attributes or {})
    output_messages = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["finish_reason"] == "stop"
    assert list(output_messages[0]["parts"]) == [
        {"content": "Final verdict: continue.", "type": "text"}
    ]


def test_agent_run_input_history_records_tool_call_parts(
    span_exporter, instrument_with_content
):
    """Tool-call history in the run input round-trips onto the invoke_agent
    span as ``tool_call`` and ``tool_call_response`` message parts."""
    agent = _StubAgent.create(name="ToolPartsBot", llm=_StubLLM())

    history = [
        Message(role="user", content="What is the weather in Beijing?"),
        Message(
            role="assistant",
            content="",
            function_call=FunctionCall(
                name="get_weather", arguments='{"city": "Beijing"}'
            ),
        ),
        Message(
            role="function",
            name="get_weather",
            content="Sunny, 22 degrees Celsius.",
        ),
    ]

    def fake_run(messages, **kwargs):
        yield [Message(role="assistant", content="It is sunny in Beijing.")]

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        list(agent.run(history))

    agent_spans = _spans_named(span_exporter, "invoke_agent ToolPartsBot")
    assert len(agent_spans) == 1
    attrs = dict(agent_spans[0].attributes or {})
    input_messages = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    parts = [part for message in input_messages for part in message["parts"]]

    tool_calls = [part for part in parts if part["type"] == "tool_call"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "get_weather"
    assert tool_calls[0]["arguments"] == {"city": "Beijing"}

    tool_call_responses = [
        part for part in parts if part["type"] == "tool_call_response"
    ]
    assert len(tool_call_responses) == 1
    assert tool_call_responses[0]["response"] == "Sunny, 22 degrees Celsius."


def test_nested_agent_runs_produce_nested_spans(
    span_exporter, instrument_no_content
):
    """A sub-agent run nests its invoke_agent span under the parent's."""
    parent_agent = _StubAgent.create(name="ParentBot", llm=_StubLLM())
    child_agent = _StubAgent.create(name="ChildBot", llm=_StubLLM())

    def fake_run(self, messages, **kwargs):
        if self is parent_agent:
            yield from child_agent.run(
                [Message(role="user", content="child task")]
            )
            yield [Message(role="assistant", content="parent final")]
        else:
            yield [Message(role="assistant", content="child final")]

    with patch.object(_StubAgent, "_run", autospec=True, side_effect=fake_run):
        list(parent_agent.run([Message(role="user", content="parent task")]))

    parent_spans = _spans_named(span_exporter, "invoke_agent ParentBot")
    child_spans = _spans_named(span_exporter, "invoke_agent ChildBot")
    assert len(parent_spans) == 1
    assert len(child_spans) == 1
    assert child_spans[0].parent is not None
    assert child_spans[0].parent.span_id == parent_spans[0].context.span_id


def test_agent_run_span_is_current_only_inside_the_run(
    span_exporter, instrument_no_content
):
    """Tool spans nest under invoke_agent; caller code between chunks doesn't."""
    agent = _StubAgent.create(name="ScopedBot", llm=_StubLLM())
    tool = MagicMock(
        description="Get weather", call=MagicMock(return_value="ok")
    )
    agent.function_map = {"get_weather": tool}
    seen_in_run: list[int] = []

    def fake_run(self, messages, **kwargs):
        seen_in_run.append(trace.get_current_span().get_span_context().span_id)
        self._call_tool("get_weather", "{}")
        yield [Message(role="assistant", content="chunk 1")]
        self._call_tool("get_weather", "{}")
        yield [Message(role="assistant", content="chunk 2")]

    with patch.object(_StubAgent, "_run", autospec=True, side_effect=fake_run):
        for _ in agent.run([Message(role="user", content="Go")]):
            assert not trace.get_current_span().get_span_context().is_valid

    (agent_span,) = _spans_named(span_exporter, "invoke_agent ScopedBot")
    tool_spans = _spans_named(span_exporter, "execute_tool get_weather")
    assert len(tool_spans) == 2
    assert seen_in_run == [agent_span.context.span_id]
    for tool_span in tool_spans:
        assert tool_span.parent.span_id == agent_span.context.span_id


def test_convert_to_input_messages_handles_tuples():
    """convert_to_input_messages accepts tuples of messages and tuple content items."""
    messages = (
        Message(
            role="user",
            content=(ContentItem(text="Hello"), ContentItem(text="world")),
        ),
        Message(
            role="assistant",
            content="",
            function_call=FunctionCall(
                name="get_weather", arguments='{"city": "Paris"}'
            ),
        ),
        Message(
            role="function",
            name="get_weather",
            content="Sunny, 20C",
            extra={"function_id": "call_1"},
        ),
        {
            "role": "user",
            "content": "Final note",
        },
    )
    result = convert_to_input_messages(messages)
    assert len(result) == 4
    assert result[0].role == "user"
    assert len(result[0].parts) == 1
    assert result[0].parts[0].content == "Hello\nworld"
    assert result[1].role == "assistant"
    assert result[1].parts[0].name == "get_weather"
    assert result[1].parts[0].arguments == {"city": "Paris"}
    assert result[2].role == "function"
    assert result[2].parts[0].response == "Sunny, 20C"
    assert result[3].role == "user"
    assert result[3].parts[0].content == "Final note"


def test_agent_run_with_tuple_messages(span_exporter, instrument_with_content):
    """Agent.run() handles messages and content provided as tuples."""
    agent = _StubAgent.create(name="TupleAgentBot", llm=_StubLLM())

    input_messages = (
        {
            "role": "user",
            "content": (
                {"text": "Hello"},
                {"text": "from tuple"},
            ),
        },
    )
    response_messages = [
        Message(role="assistant", content="Answer from tuple"),
    ]

    def fake_run(messages, **kwargs):
        yield response_messages

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        list(agent.run(input_messages))

    agent_spans = _spans_named(span_exporter, "invoke_agent TupleAgentBot")
    assert len(agent_spans) == 1
    attrs = dict(agent_spans[0].attributes or {})

    input_data = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(input_data) == 1
    assert input_data[0]["role"] == "user"
    assert list(input_data[0]["parts"]) == [
        {"content": "Hello\nfrom tuple", "type": "text"}
    ]

    output_data = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_data) == 1
    assert output_data[0]["role"] == "assistant"
    assert list(output_data[0]["parts"]) == [
        {"content": "Answer from tuple", "type": "text"}
    ]


def test_convert_to_input_messages_handles_raw_dict_tuple_content():
    """convert_to_input_messages extracts text from raw dictionary content items in a tuple."""
    messages = (
        {
            "role": "user",
            "content": ({"text": "Hello"}, {"text": "raw dict world"}),
        },
        Message(role="user", content=({"text": "Second question"},)),
    )
    result = convert_to_input_messages(messages)
    assert len(result) == 2
    assert result[0].role == "user"
    assert result[0].parts[0].content == "Hello\nraw dict world"
    assert result[1].role == "user"
    assert result[1].parts[0].content == "Second question"


def test_convert_to_input_messages_handles_user_list():
    """convert_to_input_messages handles general Sequence implementations like UserList."""
    input_msgs = UserList(
        [
            {
                "role": "user",
                "content": UserList(
                    [{"text": "Hello"}, {"text": "from UserList"}]
                ),
            },
            {
                "role": "assistant",
                "content": "Response text",
            },
        ]
    )
    converted_input = convert_to_input_messages(input_msgs)
    assert len(converted_input) == 2
    assert converted_input[0].role == "user"
    assert converted_input[0].parts[0].content == "Hello\nfrom UserList"
    assert converted_input[1].role == "assistant"
    assert converted_input[1].parts[0].content == "Response text"


def test_agent_run_with_user_list_messages(
    span_exporter, instrument_with_content
):
    """Agent.run() handles messages provided as general Sequence like UserList."""
    agent = _StubAgent.create(name="UserListAgentBot", llm=_StubLLM())

    input_messages = UserList(
        [
            {
                "role": "user",
                "content": UserList([{"text": "Hello UserList"}]),
            },
        ]
    )
    response_messages = [
        Message(role="assistant", content="Answer from UserList"),
    ]

    def fake_run(messages, **kwargs):
        yield response_messages

    with patch.object(_StubAgent, "_run", side_effect=fake_run):
        list(agent.run(input_messages))

    agent_spans = _spans_named(span_exporter, "invoke_agent UserListAgentBot")
    assert len(agent_spans) == 1
    attrs = dict(agent_spans[0].attributes or {})

    input_data = attrs[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(input_data) == 1
    assert list(input_data[0]["parts"]) == [
        {"content": "Hello UserList", "type": "text"}
    ]

    output_data = attrs[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_data) == 1
    assert list(output_data[0]["parts"]) == [
        {"content": "Answer from UserList", "type": "text"}
    ]


# --- agent call-count metrics --------------------------------------------

INFERENCE_CALLS_METRIC = "gen_ai.invoke_agent.inference_calls"
TOOL_CALLS_METRIC = "gen_ai.invoke_agent.tool_calls"
_SUPPORTS_FNCALL_PROMPT_TYPE = "fncall_prompt_type" in inspect.getsource(
    qwen_fn_call
)


def _prompt_llm_cfg(*, max_retries: int = 0) -> dict[str, object]:
    """DashScope config exercising BaseChatModel.chat() across all supported SDKs."""
    generate_cfg: dict[str, object] = {"max_retries": max_retries}
    if _SUPPORTS_RAW_API:
        generate_cfg["use_raw_api"] = False
    if _SUPPORTS_FNCALL_PROMPT_TYPE:
        generate_cfg["fncall_prompt_type"] = "qwen"
    return {
        "model": "qwen-max",
        "model_type": "qwen_dashscope",
        "generate_cfg": generate_cfg,
    }


@register_tool("echo_text_test", allow_overwrite=True)
class _EchoTool(BaseTool):
    description = "Echo the given text back."
    parameters = [
        {
            "name": "text",
            "type": "string",
            "description": "Text to echo.",
            "required": True,
        }
    ]

    def call(self, params, **kwargs):
        return f"echo:{params}"


@register_tool("failing_service_tool_test", allow_overwrite=True)
class _FailingServiceTool(BaseTool):
    description = "Always raises ToolServiceError."
    parameters = []

    def call(self, params, **kwargs):
        raise ToolServiceError(message="backend down")


def _metrics_by_name(metric_reader):
    data = metric_reader.get_metrics_data()
    assert data is not None
    metrics = {}
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                metrics[metric.name] = metric
    return metrics


def _call_observations(metric_reader):
    """Map metric name -> {agent_name: (observation_count, sum)}."""
    metrics = _metrics_by_name(metric_reader)
    observations = {}
    for name in (INFERENCE_CALLS_METRIC, TOOL_CALLS_METRIC):
        observations[name] = {}
        for point in metrics[name].data.data_points:
            observations[name][
                point.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
            ] = (point.count, point.sum)
    return observations


@pytest.mark.vcr()
@pytest.mark.cassette("test_agent_run")
def test_dialogue_simulator_reports_only_child_calls(
    span_exporter, metric_reader, instrument_no_content
):
    """A delegating agent has a span but no call-count observations."""
    child = Assistant(
        llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
        name="TestAssistant",
        system_message="You are a helpful assistant.",
    )
    simulator = DialogueSimulator(
        user_agent=MagicMock(),
        assistant_agent=child,
        max_round=1,
        name="Simulator",
    )
    responses = list(
        simulator.run([{"role": "user", "content": "Hello, what is 1+1?"}])
    )
    assert responses[-1]
    assert len(_spans_named(span_exporter, "invoke_agent Simulator")) == 1
    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {"TestAssistant": (1, 1)}
    assert observations[TOOL_CALLS_METRIC] == {"TestAssistant": (1, 0)}


@pytest.mark.vcr()
def test_assistant_unknown_and_known_tool_calls(
    span_exporter, metric_reader, instrument_no_content
):
    """Executed tools are counted; unknown tools rejected before execution are not."""
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="FnCountBot",
        function_list=["echo_text_test"],
    )
    responses = list(bot.run([{"role": "user", "content": "Run the tools."}]))
    assert responses[-1][-1]["content"] == "Completed with known tool."

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "FnCountBot": (1, 3),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "FnCountBot": (1, 1),
    }


@pytest.mark.vcr()
def test_assistant_failed_tool_execution_is_counted(
    span_exporter, metric_reader, instrument_no_content
):
    """A client-side tool execution that fails still counts toward tool_calls."""
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="FailingToolBot",
        function_list=["failing_service_tool_test"],
    )
    with pytest.raises(ToolServiceError, match="backend down"):
        list(bot.run([{"role": "user", "content": "Call the service."}]))

    (agent_span,) = _spans_named(span_exporter, "invoke_agent FailingToolBot")
    assert agent_span.status.status_code == StatusCode.ERROR
    assert (
        dict(agent_span.attributes or {})[ErrorAttributes.ERROR_TYPE]
        == "qwen_agent.tools.base.ToolServiceError"
    )

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "FailingToolBot": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "FailingToolBot": (1, 1),
    }


class _StubRetrievalTool(BaseTool):
    name = "retrieval"
    description = "Retrieve snippets from local files."
    parameters = []

    def call(self, params, **kwargs):
        return json.dumps(
            [
                {
                    "url": "guide.txt",
                    "text": ["Telemetry counts matter."],
                }
            ]
        )


@pytest.mark.vcr()
def test_assistant_file_run_excludes_memory_from_call_counts(
    tmp_path,
    monkeypatch,
    span_exporter,
    metric_reader,
    instrument_no_content,
):
    """Memory runs do not emit inference_calls or tool_calls observations."""
    calls = []

    class RecordingRetrieval(_StubRetrievalTool):
        def call(self, params, **kwargs):
            calls.append(params)
            return super().call(params, **kwargs)

    monkeypatch.setitem(TOOL_REGISTRY, "retrieval", RecordingRetrieval)
    doc_path = tmp_path / "guide.txt"
    doc_path.write_text("Telemetry counts matter.", encoding="utf-8")

    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="FileAssistant",
        files=[str(doc_path)],
        rag_cfg={"rag_keygen_strategy": "None"},
    )
    responses = list(
        bot.run([{"role": "user", "content": "Summarize the guide."}])
    )
    assert calls
    assert "telemetry counts matter" in responses[-1][-1]["content"].lower()

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "FileAssistant": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "FileAssistant": (1, 0),
    }


@pytest.mark.vcr()
def test_parallel_doc_qa_excludes_orchestrator_from_call_counts(
    tmp_path,
    monkeypatch,
    span_exporter,
    metric_reader,
    instrument_no_content,
):
    """ParallelDocQA delegates to sub-agents and does not emit 0-call counts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(TOOL_REGISTRY, "retrieval", _StubRetrievalTool)
    doc_path = tmp_path / "guide.txt"
    doc_path.write_text("Telemetry counts matter.", encoding="utf-8")

    bot = ParallelDocQA(
        llm=_prompt_llm_cfg(),
        name="ParallelDocQABot",
    )
    responses = list(
        bot.run(
            [
                {
                    "role": "user",
                    "content": [
                        {"file": str(doc_path)},
                        {"text": "Summarize the guide."},
                    ],
                }
            ]
        )
    )
    assert "telemetry counts matter" in responses[-1][-1]["content"].lower()
    assert (
        len(_spans_named(span_exporter, "invoke_agent ParallelDocQABot")) == 1
    )

    observations = _call_observations(metric_reader)
    # The upstream ParallelDocQA children have no agent names, so their
    # observations aggregate under an absent gen_ai.agent.name attribute.
    assert observations[INFERENCE_CALLS_METRIC] == {None: (3, 3)}
    assert observations[TOOL_CALLS_METRIC] == {None: (3, 0)}


@pytest.mark.vcr()
def test_nested_assistant_runs_keep_counts_separate(
    monkeypatch, span_exporter, metric_reader, instrument_no_content
):
    """Nested Assistant.run() invocations keep per-agent counts separate."""
    child = Assistant(
        llm=_prompt_llm_cfg(),
        name="ChildCountBot",
        function_list=["echo_text_test"],
    )

    class _DelegateTool(BaseTool):
        name = "delegate_to_child_test"
        description = "Delegate a task to ChildCountBot."
        parameters = [
            {
                "name": "task",
                "type": "string",
                "description": "Task description.",
                "required": True,
            }
        ]

        def call(self, params, **kwargs):
            child_responses = list(
                child.run([{"role": "user", "content": str(params)}])
            )
            return child_responses[-1][-1]["content"]

    monkeypatch.setitem(TOOL_REGISTRY, "delegate_to_child_test", _DelegateTool)

    parent = Assistant(
        llm=_prompt_llm_cfg(),
        name="ParentCountBot",
        function_list=["delegate_to_child_test"],
    )
    responses = list(
        parent.run([{"role": "user", "content": "Delegate work."}])
    )
    assert responses[-1][-1]["content"] == "Parent finished."

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "ParentCountBot": (1, 2),
        "ChildCountBot": (1, 2),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "ParentCountBot": (1, 1),
        "ChildCountBot": (1, 1),
    }


@pytest.mark.vcr()
def test_assistant_run_counts_on_provider_error(
    span_exporter, metric_reader, instrument_no_content
):
    """Provider failure re-raises unchanged and records exact totals once."""
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="ProviderErrorBot",
        function_list=["echo_text_test"],
    )
    with pytest.raises(ModelServiceError) as exc_info:
        list(
            bot.run([{"role": "user", "content": "Do step one then answer."}])
        )
    assert exc_info.value.message == "Provider unavailable"

    (agent_span,) = _spans_named(
        span_exporter, "invoke_agent ProviderErrorBot"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert (
        dict(agent_span.attributes or {})[ErrorAttributes.ERROR_TYPE]
        == "qwen_agent.llm.base.ModelServiceError"
    )

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "ProviderErrorBot": (1, 2),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "ProviderErrorBot": (1, 1),
    }


@pytest.mark.vcr()
@pytest.mark.cassette("test_assistant_run_counts_on_interrupted_stream")
@pytest.mark.parametrize("disconnect", [False, True])
def test_assistant_run_counts_on_interrupted_stream(
    disconnect,
    monkeypatch,
    span_exporter,
    metric_reader,
    instrument_no_content,
):
    """Mid-stream failure re-raises unchanged after yielding and records counts."""
    error = requests.ConnectionError("transport disconnected")
    if disconnect:
        original = requests.Response.iter_lines

        def interrupted(response, *args, **kwargs):
            for line in original(response, *args, **kwargs):
                if line.startswith(b"event:error"):
                    raise error
                yield line

        monkeypatch.setattr(requests.Response, "iter_lines", interrupted)

    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="InterruptedStreamBot",
    )
    run_iter = bot.run([{"role": "user", "content": "Stream a reply."}])
    first_chunk = next(run_iter)
    assert first_chunk[-1]["content"] == "Partial stream "

    if disconnect:
        with pytest.raises(requests.ConnectionError) as caught:
            list(run_iter)
        assert caught.value is error
        error_type = "requests.exceptions.ConnectionError"
    else:
        with pytest.raises(ModelServiceError) as exc_info:
            list(run_iter)
        assert exc_info.value.message == "Stream connection reset"
        error_type = "qwen_agent.llm.base.ModelServiceError"

    (agent_span,) = _spans_named(
        span_exporter, "invoke_agent InterruptedStreamBot"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert (
        dict(agent_span.attributes or {})[ErrorAttributes.ERROR_TYPE]
        == error_type
    )

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "InterruptedStreamBot": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "InterruptedStreamBot": (1, 0),
    }


@pytest.mark.vcr()
def test_assistant_run_counts_chat_retries_once(
    vcr_cassette, span_exporter, metric_reader, instrument_no_content
):
    """A logical inference call counts once even when BaseChatModel.chat() retries."""
    bot = Assistant(
        llm=_prompt_llm_cfg(max_retries=1),
        name="RetryBot",
    )
    responses = list(bot.run([{"role": "user", "content": "Reply reliably."}]))
    assert responses[-1][-1]["content"] == "Recovered after retry."
    assert vcr_cassette.play_count == 2

    (agent_span,) = _spans_named(span_exporter, "invoke_agent RetryBot")
    assert agent_span.status.status_code != StatusCode.ERROR

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "RetryBot": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "RetryBot": (1, 0),
    }


@pytest.mark.vcr()
def test_assistant_run_early_close_records_counts(
    span_exporter, metric_reader, instrument_no_content
):
    """Closing the public Assistant.run() iterator early still records one observation."""
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="EarlyCloseCountBot",
    )
    run_iter = bot.run([{"role": "user", "content": "Start talking."}])
    first_chunk = next(run_iter)
    assert first_chunk[-1]["content"] == "Chunk one "
    run_iter.close()

    (agent_span,) = _spans_named(
        span_exporter, "invoke_agent EarlyCloseCountBot"
    )
    assert agent_span.status.status_code != StatusCode.ERROR

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "EarlyCloseCountBot": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "EarlyCloseCountBot": (1, 0),
    }


@pytest.mark.vcr()
def test_assistant_run_abandoned_iterator_records_counts(
    tracer_provider,
    span_exporter,
    metric_reader,
    instrument_no_content,
):
    """Dropping a partially consumed Assistant.run() iterator finalizes as error once."""
    tracer = tracer_provider.get_tracer(__name__)
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="AbandonedCountBot",
    )
    with tracer.start_as_current_span("caller") as caller_span:
        run_iter = bot.run([{"role": "user", "content": "Start talking."}])
        first_chunk = next(run_iter)
        assert first_chunk[-1]["content"] == "Chunk one "
        del run_iter
        gc.collect()
        with tracer.start_as_current_span("after") as after_span:
            pass

    assert after_span.parent is not None
    assert after_span.parent.span_id == caller_span.context.span_id

    (agent_span,) = _spans_named(
        span_exporter, "invoke_agent AbandonedCountBot"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert agent_span.status.description == "abandoned stream"

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "AbandonedCountBot": (1, 1),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "AbandonedCountBot": (1, 0),
    }


def test_public_agent_run_tool_only_records_zero_inference_calls(
    span_exporter, metric_reader, instrument_no_content
):
    """A normally initialized Agent.run() with only a registered tool records zero inference calls."""
    agent = _ToolOnlyAgent()
    responses = list(agent.run([{"role": "user", "content": "Use it."}]))

    assert responses[-1][-1]["content"] == "done"
    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {"ToolOnlyBot": (1, 0)}
    assert observations[TOOL_CALLS_METRIC] == {"ToolOnlyBot": (1, 1)}


def test_call_tool_outside_run_is_not_counted(
    span_exporter, metric_reader, instrument_no_content
):
    """A tool call outside any agent run must not emit agent call counts."""
    agent = _StubAgent.create(name="OutsideBot", llm=_StubLLM())
    agent.function_map = {
        "get_weather": MagicMock(
            description="Get weather", call=MagicMock(return_value="ok")
        )
    }

    agent._call_tool("get_weather", "{}")

    metrics = _metrics_by_name(metric_reader)
    assert INFERENCE_CALLS_METRIC not in metrics
    assert TOOL_CALLS_METRIC not in metrics


@pytest.mark.vcr()
@pytest.mark.cassette("test_assistant_unknown_and_known_tool_calls")
def test_assistant_run_nonstream_counts_tools_once(
    span_exporter, metric_reader, instrument_no_content
):
    """run_nonstream() emits exact multi-turn inference and tool totals once."""
    bot = Assistant(
        llm=_prompt_llm_cfg(),
        name="NonStreamFnBot",
        function_list=["echo_text_test"],
    )
    responses = bot.run_nonstream(
        [{"role": "user", "content": "Run the tools."}]
    )
    assert responses[-1]["content"] == "Completed with known tool."

    (agent_span,) = _spans_named(span_exporter, "invoke_agent NonStreamFnBot")
    assert agent_span.status.status_code != StatusCode.ERROR

    observations = _call_observations(metric_reader)
    assert observations[INFERENCE_CALLS_METRIC] == {
        "NonStreamFnBot": (1, 3),
    }
    assert observations[TOOL_CALLS_METRIC] == {
        "NonStreamFnBot": (1, 1),
    }
