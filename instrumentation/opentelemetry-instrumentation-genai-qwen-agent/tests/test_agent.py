# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Agent.run() instrumentation (invoke_agent spans)."""
# pylint: disable=redefined-outer-name

from __future__ import annotations

import inspect
import json
import threading
from collections import UserList
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
from qwen_agent.agent import Agent
from qwen_agent.agents import ArticleAgent, Assistant
from qwen_agent.llm import base as qwen_llm_base
from qwen_agent.llm.base import BaseChatModel
from qwen_agent.llm.schema import ContentItem, FunctionCall, Message
from qwen_agent.memory import Memory
from qwen_agent.tools.base import BaseTool, ToolServiceError, register_tool

from opentelemetry import context as otel_context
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
def test_agent_run_nonstream(span_exporter, instrument_with_content):
    """run_nonstream() calls run() internally; exactly one invoke_agent span."""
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

    # WeatherAgent makes 3 LLM calls and 2 tool calls; its internal Memory
    # sub-agent never calls _call_llm/_call_tool and omits the counts.
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    ) == {"WeatherAgent": (1, 3)}
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    ) == {"WeatherAgent": (1, 2)}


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


def _agent_metric_points(
    metric_reader, metric_name: str
) -> dict[str, tuple[int, float]]:
    """Return {agent_name: (count, sum)} for the given agent metric."""
    metrics_data = metric_reader.get_metrics_data()
    if metrics_data is None:
        return {}
    result: dict[str, tuple[int, float]] = {}
    for resource_metric in metrics_data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name != metric_name:
                    continue
                for dp in metric.data.data_points:
                    attrs = dict(dp.attributes or {})
                    agent_name = str(
                        attrs.get(GenAIAttributes.GEN_AI_AGENT_NAME, "")
                    )
                    prev_count, prev_sum = result.get(agent_name, (0, 0.0))
                    result[agent_name] = (
                        prev_count + dp.count,
                        prev_sum + dp.sum,
                    )
    return result


class _ScriptedChatModel(BaseChatModel):
    """Real BaseChatModel subclass for deterministic public-Assistant tests."""

    def __init__(self, handler=None):
        super().__init__({"model": "qwen-max"})
        self.model_type = "qwen_dashscope"
        self._handler = handler

    def _chat_stream(self, messages, delta_stream, generate_cfg):
        if self._handler is not None:
            return self._handler(messages, None)
        return iter([[Message(role="assistant", content="ok")]])

    def _chat_no_stream(self, messages, generate_cfg):
        last = []
        for chunk in self._chat_stream(messages, False, generate_cfg):
            last = chunk
        return last

    def _chat_with_functions(
        self,
        messages,
        functions,
        stream,
        delta_stream,
        generate_cfg,
        lang="en",
    ):
        if self._handler is not None:
            return self._handler(messages, functions)
        return iter([[Message(role="assistant", content="ok")]])


class _EchoTool(BaseTool):
    name = "echo_test"
    description = "Echo test tool"
    parameters = []

    def call(self, params, **kwargs):
        return "ok"


def test_agent_call_count_metrics_nested_agents_isolated(
    metric_reader, instrument_no_content
):
    """Nested public Assistants attribute inference and tool calls to the innermost agent."""
    child_calls = 0

    def child_handler(_messages, _functions):
        nonlocal child_calls
        child_calls += 1
        if child_calls == 1:
            return iter(
                [
                    [
                        Message(
                            role="assistant",
                            content="",
                            function_call=FunctionCall(
                                name="child_echo_tool", arguments="{}"
                            ),
                            extra={"function_id": "1"},
                        )
                    ]
                ]
            )
        return iter([[Message(role="assistant", content="child done")]])

    @register_tool("child_echo_tool", allow_overwrite=True)
    class _ChildEchoTool(BaseTool):
        description = "Child echo tool"
        parameters = []

        def call(self, params, **kwargs):
            return "child tool ok"

    child = Assistant(
        llm=_ScriptedChatModel(handler=child_handler),
        name="ChildCounter",
        function_list=["child_echo_tool"],
    )

    @register_tool("delegate_to_child_tool", allow_overwrite=True)
    class _DelegateTool(BaseTool):
        description = "Delegates subtask to child agent"
        parameters = []

        def call(self, params, **kwargs):
            responses = list(
                child.run([{"role": "user", "content": "subtask"}])
            )
            last_msg = responses[-1][-1]
            return str(
                last_msg["content"]
                if isinstance(last_msg, dict)
                else last_msg.content
            )

    parent_calls = 0

    def parent_handler(_messages, _functions):
        nonlocal parent_calls
        parent_calls += 1
        if parent_calls == 1:
            return iter(
                [
                    [
                        Message(
                            role="assistant",
                            content="",
                            function_call=FunctionCall(
                                name="delegate_to_child_tool", arguments="{}"
                            ),
                            extra={"function_id": "1"},
                        )
                    ]
                ]
            )
        return iter([[Message(role="assistant", content="parent done")]])

    parent = Assistant(
        llm=_ScriptedChatModel(handler=parent_handler),
        name="ParentCounter",
        function_list=["delegate_to_child_tool"],
    )
    list(parent.run([{"role": "user", "content": "go"}]))

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert inference_pts["ParentCounter"] == (1, 2)
    assert inference_pts["ChildCounter"] == (1, 2)
    assert tool_pts["ParentCounter"] == (1, 1)
    assert tool_pts["ChildCounter"] == (1, 1)


def test_agent_call_count_metrics_ignores_other_instance_direct_calls(
    metric_reader, instrument_no_content
):
    """Direct _call_llm/_call_tool on another agent instance don't increment the active agent."""
    stub_llm = _ScriptedChatModel()
    active_agent = _StubAgent.create(name="ActiveAgent", llm=stub_llm)
    other_agent = _StubAgent.create(name="OtherAgent", llm=stub_llm)
    tool = _EchoTool()
    active_agent.function_map = {"t": tool}
    other_agent.function_map = {"t": tool}

    def fake_run(self, messages, **kwargs):
        list(self._call_llm(messages))
        list(other_agent._call_llm(messages))
        other_agent._call_tool("t", "{}")
        yield [Message(role="assistant", content="done")]

    with patch.object(_StubAgent, "_run", autospec=True, side_effect=fake_run):
        list(active_agent.run([Message(role="user", content="go")]))

    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    ) == {"ActiveAgent": (1, 1)}
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    ) == {"ActiveAgent": (1, 0)}


def test_agent_call_count_metrics_interleaved_generators(
    metric_reader, instrument_no_content
):
    """Interleaved Agent.run() generators attribute calls to their own invocations."""
    stub_llm = _ScriptedChatModel()
    agent_a = _StubAgent.create(name="AgentA", llm=stub_llm)
    agent_b = _StubAgent.create(name="AgentB", llm=stub_llm)
    tool = _EchoTool()
    agent_a.function_map = {"t": tool}
    agent_b.function_map = {"t": tool}

    def fake_run(self, messages, **kwargs):
        list(self._call_llm(messages))
        yield [Message(role="assistant", content="step 1")]
        if self is agent_a:
            list(self._call_llm(messages))
            self._call_tool("t", "{}")
        yield [Message(role="assistant", content="step 2")]

    with patch.object(_StubAgent, "_run", autospec=True, side_effect=fake_run):
        gen_a = agent_a.run([Message(role="user", content="a")])
        gen_b = agent_b.run([Message(role="user", content="b")])
        next(gen_a)
        next(gen_b)
        list(gen_a)
        list(gen_b)

    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    ) == {"AgentA": (1, 2), "AgentB": (1, 1)}
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    ) == {"AgentA": (1, 1), "AgentB": (1, 0)}


def test_agent_call_count_metrics_provider_failure(
    metric_reader, instrument_no_content
):
    """Provider failure records attempted inference_calls and re-raises unchanged."""

    def failing_provider(_messages, _functions):
        raise ConnectionError("provider down")

    bot = Assistant(
        llm=_ScriptedChatModel(handler=failing_provider),
        name="ProviderFailAgent",
    )
    with pytest.raises(ConnectionError, match="provider down"):
        list(bot.run([{"role": "user", "content": "hi"}]))

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert inference_pts["ProviderFailAgent"] == (1, 1)
    assert tool_pts["ProviderFailAgent"] == (1, 0)


def test_agent_call_count_metrics_interrupted_stream(
    metric_reader, instrument_no_content
):
    """Mid-stream provider failure records attempted inference_calls and re-raises unchanged."""

    def interrupted_stream(_messages, _functions):
        def _gen():
            yield [Message(role="assistant", content="partial")]
            raise ConnectionError("stream dropped")

        return _gen()

    bot = Assistant(
        llm=_ScriptedChatModel(handler=interrupted_stream),
        name="InterruptedStreamAgent",
    )
    with pytest.raises(ConnectionError, match="stream dropped"):
        list(bot.run([{"role": "user", "content": "hi"}]))

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert inference_pts["InterruptedStreamAgent"] == (1, 1)
    assert tool_pts["InterruptedStreamAgent"] == (1, 0)


def test_agent_call_count_metrics_propagating_tool_failure(
    metric_reader, instrument_no_content
):
    """Propagating tool failure records attempted inference and tool calls and re-raises unchanged."""

    @register_tool("failing_tool_test", allow_overwrite=True)
    class _FailingTool(BaseTool):
        description = "Tool that raises ToolServiceError"
        parameters = []

        def call(self, params, **kwargs):
            raise ToolServiceError("tool backend unavailable")

    def tool_call_handler(_messages, _functions):
        return iter(
            [
                [
                    Message(
                        role="assistant",
                        content="",
                        function_call=FunctionCall(
                            name="failing_tool_test", arguments="{}"
                        ),
                        extra={"function_id": "1"},
                    )
                ]
            ]
        )

    bot = Assistant(
        llm=_ScriptedChatModel(handler=tool_call_handler),
        name="ToolFailAgent",
        function_list=["failing_tool_test"],
    )
    with pytest.raises(ToolServiceError, match="tool backend unavailable"):
        list(bot.run([{"role": "user", "content": "call tool"}]))

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert inference_pts["ToolFailAgent"] == (1, 1)
    assert tool_pts["ToolFailAgent"] == (1, 1)


def test_agent_call_count_metrics_on_early_close(
    metric_reader, instrument_no_content
):
    """Call counts are still recorded when a public Assistant generator is closed early."""

    def multi_chunk(_messages, _functions):
        def _gen():
            yield [Message(role="assistant", content="first")]
            yield [Message(role="assistant", content="second")]

        return _gen()

    bot = Assistant(
        llm=_ScriptedChatModel(handler=multi_chunk),
        name="EarlyCloseCounter",
    )
    gen = bot.run([{"role": "user", "content": "early"}])
    next(gen)
    gen.close()

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert inference_pts["EarlyCloseCounter"] == (1, 1)
    assert tool_pts["EarlyCloseCounter"] == (1, 0)


def test_agent_call_count_metrics_omitted_for_memory_direct_retrieval(
    metric_reader, instrument_no_content, tmp_path
):
    """Memory invokes retrieval directly bypassing _call_tool and omits call counts."""

    class _LocalRetrievalTool(BaseTool):
        name = "retrieval"
        description = "Local retrieval tool for test files."
        parameters = []

        def __init__(self):
            super().__init__()
            self.calls = 0

        def call(self, params, **kwargs):
            self.calls += 1
            return "OpenTelemetry tracks GenAI agent telemetry."

    doc_path = tmp_path / "notes.txt"
    doc_path.write_text(
        "OpenTelemetry tracks GenAI agent telemetry.", encoding="utf-8"
    )
    retrieval_tool = _LocalRetrievalTool()
    memory = Memory(
        function_list=[retrieval_tool],
        llm=_ScriptedChatModel(),
        rag_cfg={"rag_keygen_strategy": "None"},
    )
    responses = list(
        memory.run(
            [
                {
                    "role": "user",
                    "content": [
                        {"text": "What does OpenTelemetry track?"},
                        {"file": str(doc_path)},
                    ],
                }
            ]
        )
    )
    assert responses
    assert retrieval_tool.calls == 1
    assert "OpenTelemetry" in str(responses[-1][-1]["content"])
    assert (
        _agent_metric_points(
            metric_reader, "gen_ai.invoke_agent.inference_calls"
        )
        == {}
    )
    assert (
        _agent_metric_points(metric_reader, "gen_ai.invoke_agent.tool_calls")
        == {}
    )


def test_agent_call_count_metrics_omitted_for_delegation_only_article_agent(
    metric_reader, instrument_no_content
):
    """Delegation-only agents like ArticleAgent omit call counts while leaf agents record theirs."""
    article_agent = ArticleAgent(
        llm=_ScriptedChatModel(),
        name="DelegatorArticleAgent",
    )
    responses = list(
        article_agent.run([{"role": "user", "content": "Write a short note."}])
    )
    assert responses

    inference_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    )
    tool_pts = _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    )
    assert "DelegatorArticleAgent" not in inference_pts
    assert "DelegatorArticleAgent" not in tool_pts
    # ContinueWriting is unnamed, so its counts are keyed without gen_ai.agent.name.
    assert inference_pts == {"": (1, 1)}
    assert tool_pts == {"": (1, 0)}


def test_agent_call_count_metrics_uninstrument_unwraps_call_llm(
    metric_reader, tracer_provider, logger_provider, meter_provider
):
    """Direct _call_llm outside run() is safe and uninstrument() unwraps _call_llm."""
    from opentelemetry.instrumentation.genai.qwen_agent import (
        QwenAgentInstrumentor,
    )

    stub_llm = _ScriptedChatModel()
    agent = _StubAgent.create(name="UnwrapAgent", llm=stub_llm)
    instrumentor = QwenAgentInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        # Direct _call_llm outside Agent.run() must not raise or record metrics.
        assert list(agent._call_llm([Message(role="user", content="direct")]))
        assert (
            _agent_metric_points(
                metric_reader, "gen_ai.invoke_agent.inference_calls"
            )
            == {}
        )
    finally:
        instrumentor.uninstrument()

    assert not hasattr(Agent._call_llm, "__wrapped__")


def test_agent_call_count_metrics_thread_safe_under_shared_context(
    metric_reader, instrument_no_content
):
    """Concurrent worker threads sharing an agent context do not lose call counts."""
    worker_count = 4
    calls_per_worker = 25
    barrier = threading.Barrier(worker_count * 2)
    errors: list[BaseException] = []

    class _ConcurrentAgent(Agent):
        def _run(self, messages, **kwargs):
            ctx = otel_context.get_current()

            def _run_llm_worker():
                token = otel_context.attach(ctx)
                try:
                    barrier.wait()
                    for _ in range(calls_per_worker):
                        list(self._call_llm(messages))
                except (
                    BaseException
                ) as exc:  # pragma: no cover - assertion path
                    errors.append(exc)
                finally:
                    otel_context.detach(token)

            def _run_tool_worker():
                token = otel_context.attach(ctx)
                try:
                    barrier.wait()
                    for _ in range(calls_per_worker):
                        self._call_tool("echo_test", "{}")
                except (
                    BaseException
                ) as exc:  # pragma: no cover - assertion path
                    errors.append(exc)
                finally:
                    otel_context.detach(token)

            threads = [
                threading.Thread(target=_run_llm_worker)
                for _ in range(worker_count)
            ] + [
                threading.Thread(target=_run_tool_worker)
                for _ in range(worker_count)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            yield [Message(role="assistant", content="done")]

    agent = _ConcurrentAgent(
        function_list=[_EchoTool()],
        llm=_ScriptedChatModel(),
        name="ConcurrentCounter",
    )
    list(agent.run([{"role": "user", "content": "go"}]))

    assert errors == []
    expected_total = worker_count * calls_per_worker
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.inference_calls"
    ) == {"ConcurrentCounter": (1, expected_total)}
    assert _agent_metric_points(
        metric_reader, "gen_ai.invoke_agent.tool_calls"
    ) == {"ConcurrentCounter": (1, expected_total)}
