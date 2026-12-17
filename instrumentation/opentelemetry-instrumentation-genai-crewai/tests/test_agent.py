# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``invoke_agent`` spans for ``Agent.execute_task`` and ``Agent.kickoff``."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from importlib.metadata import version
from typing import Any, cast

import pytest
from crewai import Agent, Crew, Task
from crewai.lite_agent_output import LiteAgentOutput
from packaging.version import Version

from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import SpanKind, StatusCode

from .scripted import (
    FINAL_ANSWER,
    REACT_ADD,
    AddTool,
    FlakyAddTool,
    ReportingTool,
    ScriptedLLM,
    native_add_call,
)

PROMPT = "What is 2 + 3?"
TASK_ANSWER = FINAL_ANSWER.format("5")
REACT_REPORT = REACT_ADD.replace("Action: add", "Action: report")


def _agent(llm: ScriptedLLM, **kwargs: Any) -> Agent:
    kwargs.setdefault("max_retry_limit", 0)
    return Agent(
        role="Calculator",
        goal="Add numbers",
        backstory="You add numbers.",
        llm=llm,
        **kwargs,
    )


def _task(agent: Agent) -> Task:
    return Task(description=PROMPT, expected_output="The sum.", agent=agent)


def _spans(
    exporter: InMemorySpanExporter, operation: str
) -> list[ReadableSpan]:
    return [
        span
        for span in exporter.get_finished_spans()
        if span.attributes
        and span.attributes.get(GenAI.GEN_AI_OPERATION_NAME) == operation
    ]


def _only(exporter: InMemorySpanExporter, operation: str) -> ReadableSpan:
    spans = _spans(exporter, operation)
    assert len(spans) == 1, [span.name for span in spans]
    return spans[0]


def _json(span: ReadableSpan, attribute: str) -> Any:
    assert span.attributes is not None
    return json.loads(json.dumps(span.attributes[attribute]))


def _assert_child_of(child: ReadableSpan, parent: ReadableSpan) -> None:
    assert child.parent is not None
    assert parent.context is not None
    assert child.parent.span_id == parent.context.span_id


def _execute_task(agent: Agent) -> str:
    return agent.execute_task(_task(agent))


def _aexecute_task(agent: Agent) -> str:
    return asyncio.run(agent.aexecute_task(_task(agent)))


def _kickoff(agent: Agent) -> str:
    output = agent.kickoff(PROMPT)
    assert isinstance(output, LiteAgentOutput)
    return output.raw


def _kickoff_async(agent: Agent) -> str:
    return asyncio.run(agent.kickoff_async(PROMPT)).raw


def _akickoff(agent: Agent) -> str:
    return asyncio.run(agent.akickoff(PROMPT)).raw


Run = Callable[[Agent], str]


@pytest.mark.usefixtures("instrument_crewai")
def test_execute_task_span(span_exporter: InMemorySpanExporter) -> None:
    agent = _agent(ScriptedLLM(responses=[TASK_ANSWER]))

    assert agent.execute_task(_task(agent), tools=[AddTool()]) == "5"

    span = _only(span_exporter, "invoke_agent")
    assert span.name == "invoke_agent Calculator"
    assert span.kind is SpanKind.INTERNAL
    assert span.status.status_code is StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert attributes[GenAI.GEN_AI_AGENT_NAME] == "Calculator"
    assert attributes[GenAI.GEN_AI_AGENT_DESCRIPTION] == "Add numbers"
    assert attributes[GenAI.GEN_AI_REQUEST_MODEL] == "scripted-model"
    assert GenAI.GEN_AI_AGENT_ID not in attributes
    assert GenAI.GEN_AI_INPUT_MESSAGES not in attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attributes
    assert GenAI.GEN_AI_TOOL_DEFINITIONS not in attributes


@pytest.mark.usefixtures("instrument_crewai_with_content")
def test_execute_task_content(span_exporter: InMemorySpanExporter) -> None:
    agent = _agent(ScriptedLLM(responses=[TASK_ANSWER]))

    agent.execute_task(
        _task(agent), context="Earlier output", tools=[AddTool()]
    )

    span = _only(span_exporter, "invoke_agent")
    assert _json(span, GenAI.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": PROMPT},
                {"type": "text", "content": "The sum."},
                {"type": "text", "content": "Earlier output"},
            ],
        }
    ]
    assert _json(span, GenAI.GEN_AI_OUTPUT_MESSAGES) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "5"}]}
    ]
    definitions = cast(
        "list[dict[str, Any]]", _json(span, GenAI.GEN_AI_TOOL_DEFINITIONS)
    )
    assert [(d["type"], d["name"], d["description"]) for d in definitions] == [
        ("function", "add", "Add two integers.")
    ]
    assert definitions[0]["parameters"]["required"] == ["left", "right"]


@pytest.mark.usefixtures("instrument_crewai")
def test_execute_task_retry_is_one_span(
    span_exporter: InMemorySpanExporter,
) -> None:
    llm = ScriptedLLM(responses=[RuntimeError("flaky"), TASK_ANSWER])
    agent = _agent(llm, max_retry_limit=1)

    assert agent.execute_task(_task(agent)) == "5"

    span = _only(span_exporter, "invoke_agent")
    assert span.status.status_code is StatusCode.UNSET


ASYNC_ENTRY_POINTS = [
    pytest.param(_aexecute_task, TASK_ANSWER, id="aexecute_task"),
    pytest.param(_kickoff_async, "5", id="kickoff_async"),
    pytest.param(_akickoff, "5", id="akickoff"),
]


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize(("run", "response"), ASYNC_ENTRY_POINTS)
def test_async_span(
    span_exporter: InMemorySpanExporter, run: Run, response: str
) -> None:
    agent = _agent(ScriptedLLM(responses=[response]), tools=[AddTool()])

    assert run(agent) == "5"

    span = _only(span_exporter, "invoke_agent")
    assert span.name == "invoke_agent Calculator"
    assert span.status.status_code is StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert GenAI.GEN_AI_INPUT_MESSAGES not in attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attributes
    assert GenAI.GEN_AI_TOOL_DEFINITIONS not in attributes


@pytest.mark.usefixtures("instrument_crewai_with_content")
@pytest.mark.parametrize(("run", "response"), ASYNC_ENTRY_POINTS)
def test_async_content(
    span_exporter: InMemorySpanExporter, run: Run, response: str
) -> None:
    agent = _agent(ScriptedLLM(responses=[response]), tools=[AddTool()])

    run(agent)

    span = _only(span_exporter, "invoke_agent")
    texts = [PROMPT, "The sum."] if run is _aexecute_task else [PROMPT]
    assert _json(span, GenAI.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": text} for text in texts],
        }
    ]
    assert _json(span, GenAI.GEN_AI_OUTPUT_MESSAGES) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "5"}]}
    ]
    definitions = cast(
        "list[dict[str, Any]]", _json(span, GenAI.GEN_AI_TOOL_DEFINITIONS)
    )
    assert [d["name"] for d in definitions] == ["add"]


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_execute_task, id="execute_task"),
        pytest.param(_aexecute_task, id="aexecute_task"),
        pytest.param(_kickoff, id="kickoff"),
        pytest.param(_kickoff_async, id="kickoff_async"),
        pytest.param(_akickoff, id="akickoff"),
    ],
)
def test_failure(span_exporter: InMemorySpanExporter, run: Run) -> None:
    error = RuntimeError("model failed")
    agent = _agent(ScriptedLLM(responses=[error]))

    with pytest.raises(RuntimeError) as raised:
        run(agent)

    assert raised.value is error
    span = _only(span_exporter, "invoke_agent")
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})[
        error_attributes.ERROR_TYPE
    ] == "RuntimeError"


@pytest.mark.usefixtures("instrument_crewai")
def test_crew_tool_spans_nest_under_agent(
    span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent(
        ScriptedLLM(responses=[REACT_ADD, TASK_ANSWER]), tools=[AddTool()]
    )

    Crew(agents=[agent], tasks=[_task(agent)]).kickoff()

    agent_span = _only(span_exporter, "invoke_agent")
    tool_span = _only(span_exporter, "execute_tool")
    _assert_child_of(tool_span, agent_span)
    assert (tool_span.attributes or {})[GenAI.GEN_AI_AGENT_NAME] == (
        "Calculator"
    )


@pytest.mark.usefixtures("instrument_crewai")
def test_delegated_agent_nests_under_delegate_tool(
    span_exporter: InMemorySpanExporter,
) -> None:
    delegate = (
        "Thought: I should delegate.\nAction: Delegate work to coworker\n"
        'Action Input: {"task": "Add 2 and 3", "context": "", '
        '"coworker": "Adder"}'
    )
    manager = Agent(
        role="Manager",
        goal="Delegate",
        backstory="You delegate.",
        llm=ScriptedLLM(responses=[delegate, TASK_ANSWER]),
        allow_delegation=True,
        max_retry_limit=0,
    )
    adder = Agent(
        role="Adder",
        goal="Add numbers",
        backstory="You add numbers.",
        llm=ScriptedLLM(responses=[REACT_ADD, TASK_ANSWER]),
        tools=[AddTool()],
        max_retry_limit=0,
    )

    Crew(agents=[manager, adder], tasks=[_task(manager)]).kickoff()

    agents = {
        (s.attributes or {})[GenAI.GEN_AI_AGENT_NAME]: s
        for s in _spans(span_exporter, "invoke_agent")
    }
    tools = {
        (s.attributes or {})[GenAI.GEN_AI_TOOL_NAME]: s
        for s in _spans(span_exporter, "execute_tool")
    }
    assert agents.keys() == {"Manager", "Adder"}
    delegate_tool = tools["delegate_work_to_coworker"]
    _assert_child_of(delegate_tool, agents["Manager"])
    _assert_child_of(agents["Adder"], delegate_tool)
    _assert_child_of(tools["add"], agents["Adder"])
    assert (tools["add"].attributes or {})[GenAI.GEN_AI_AGENT_NAME] == "Adder"


def _react_tool_span(
    span_exporter: InMemorySpanExporter, tool: FlakyAddTool, *, run_async: bool
) -> ReadableSpan:
    agent = _agent(
        ScriptedLLM(responses=[REACT_ADD, TASK_ANSWER]), tools=[tool]
    )
    if run_async:
        _aexecute_task(agent)
    else:
        _execute_task(agent)
    tool_span = _only(span_exporter, "execute_tool")
    _assert_child_of(tool_span, _only(span_exporter, "invoke_agent"))
    return tool_span


@pytest.mark.usefixtures("instrument_crewai_with_content")
@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_react_tool_retry_is_one_span(
    span_exporter: InMemorySpanExporter, run_async: bool
) -> None:
    tool = FlakyAddTool(failures=1)

    span = _react_tool_span(span_exporter, tool, run_async=run_async)

    # CrewAI retried the failed run itself; one logical call, one span.
    assert tool.runs == 2
    assert span.status.status_code is StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert error_attributes.ERROR_TYPE not in attributes
    assert attributes[GenAI.GEN_AI_TOOL_CALL_RESULT] == 5
    assert _json(span, GenAI.GEN_AI_TOOL_CALL_ARGUMENTS) == {
        "left": 2,
        "right": 3,
    }


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_react_tool_failure_is_one_span(
    span_exporter: InMemorySpanExporter, run_async: bool
) -> None:
    tool = FlakyAddTool(failures=100)

    span = _react_tool_span(span_exporter, tool, run_async=run_async)

    assert tool.runs > 1
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})[
        error_attributes.ERROR_TYPE
    ] == "RuntimeError"


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_react_tool_reported_failure(
    span_exporter: InMemorySpanExporter, run_async: bool
) -> None:
    agent = _agent(
        ScriptedLLM(responses=[REACT_REPORT, TASK_ANSWER]),
        tools=[ReportingTool()],
    )
    if run_async:
        _aexecute_task(agent)
    else:
        _execute_task(agent)

    span = _only(span_exporter, "execute_tool")
    _assert_child_of(span, _only(span_exporter, "invoke_agent"))
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description is None
    assert (span.attributes or {})[
        error_attributes.ERROR_TYPE
    ] == "tool_reported"


@pytest.mark.usefixtures("instrument_crewai_with_content")
def test_kickoff_span(span_exporter: InMemorySpanExporter) -> None:
    agent = _agent(ScriptedLLM(responses=["5"]))

    assert _kickoff(agent) == "5"

    span = _only(span_exporter, "invoke_agent")
    assert span.name == "invoke_agent Calculator"
    assert _json(span, GenAI.GEN_AI_INPUT_MESSAGES) == [
        {"role": "user", "parts": [{"type": "text", "content": PROMPT}]}
    ]
    assert _json(span, GenAI.GEN_AI_OUTPUT_MESSAGES) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "5"}]}
    ]


@pytest.mark.skipif(
    Version(version("crewai")) < Version("1.15.18"),
    reason="CrewAI < 1.15.18 rejects content-block kickoff messages",
)
@pytest.mark.usefixtures("instrument_crewai_with_content")
def test_kickoff_multimodal_messages(
    span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent(ScriptedLLM(responses=["A cat."]))

    agent.kickoff(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    },
                ],
            }
        ]
    )

    span = _only(span_exporter, "invoke_agent")
    assert _json(span, GenAI.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Describe this."},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/cat.png",
                },
            ],
        }
    ]


@pytest.mark.usefixtures("instrument_crewai")
def test_kickoff_inside_event_loop_is_one_span(
    span_exporter: InMemorySpanExporter,
) -> None:
    agent = _agent(ScriptedLLM(responses=["5"]))

    async def run() -> str:
        result = agent.kickoff(PROMPT)
        assert not isinstance(result, LiteAgentOutput)
        return (await result).raw

    assert asyncio.run(run()) == "5"
    _only(span_exporter, "invoke_agent")


@pytest.mark.usefixtures("instrument_crewai")
def test_native_tool_call_id(span_exporter: InMemorySpanExporter) -> None:
    llm = ScriptedLLM(
        responses=[[native_add_call("call_add_1")], "5"], native=True
    )
    agent = _agent(llm, tools=[AddTool()])

    _kickoff(agent)

    tool_span = _only(span_exporter, "execute_tool")
    attributes = dict(tool_span.attributes or {})
    assert attributes[GenAI.GEN_AI_TOOL_NAME] == "add"
    assert attributes[GenAI.GEN_AI_TOOL_CALL_ID] == "call_add_1"
    _assert_child_of(tool_span, _only(span_exporter, "invoke_agent"))


@pytest.mark.usefixtures("instrument_crewai")
def test_native_tool_call_without_provider_id(
    span_exporter: InMemorySpanExporter,
) -> None:
    tool_call = native_add_call(None)
    llm = ScriptedLLM(responses=[[tool_call], "5"], native=True)
    agent = _agent(llm, tools=[AddTool()])

    _kickoff(agent)

    attributes = dict(_only(span_exporter, "execute_tool").attributes or {})
    if "id" in tool_call:
        assert attributes[GenAI.GEN_AI_TOOL_CALL_ID] == tool_call["id"]
    else:
        assert GenAI.GEN_AI_TOOL_CALL_ID not in attributes


def test_uninstrument_removes_spans(
    span_exporter: InMemorySpanExporter,
    instrument_crewai: CrewAIInstrumentor,
) -> None:
    instrument_crewai.uninstrument()
    agent = _agent(ScriptedLLM(responses=["5"]))

    _kickoff(agent)

    assert not _spans(span_exporter, "invoke_agent")
