# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for gen_ai.invoke_agent.inference_calls and tool_calls metrics in Agno."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest
from agno.agent import Agent
from agno.knowledge.document.base import Document
from agno.knowledge.knowledge import Knowledge
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.team import Team
from agno.tools.function import Function, FunctionCall
from agno.workflow.workflow import Workflow
from tests.mock_model import MockModel

from opentelemetry.sdk.metrics.export import InMemoryMetricReader


def _agent_call_counts(
    metric_reader: InMemoryMetricReader,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    metrics_data = metric_reader.get_metrics_data()
    inferences: dict[str, list[float]] = {}
    tools: dict[str, list[float]] = {}
    if metrics_data is None:
        return inferences, tools
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name not in (
                    "gen_ai.invoke_agent.inference_calls",
                    "gen_ai.invoke_agent.tool_calls",
                ):
                    continue
                target = (
                    inferences
                    if metric.name == "gen_ai.invoke_agent.inference_calls"
                    else tools
                )
                for dp in metric.data.data_points:
                    attrs = dict(dp.attributes or {})
                    assert attrs.get("gen_ai.operation.name") == "invoke_agent"
                    name = str(attrs.get("gen_ai.agent.name") or "<unnamed>")
                    target.setdefault(name, []).append(dp.sum)
    return inferences, tools


def _tool_call(
    call_id: str, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class _ScriptedModel(MockModel):
    """Model returning scripted responses across sync, async, and streaming turns."""

    def __init__(
        self,
        turns: list[
            ModelResponse | BaseException | Callable[[], ModelResponse]
        ],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._turns = list(turns)
        self._index = 0

    def _next_turn(self) -> ModelResponse:
        turn = self._turns[min(self._index, len(self._turns) - 1)]
        self._index += 1
        if isinstance(turn, BaseException):
            raise turn
        if callable(turn):
            return turn()
        return turn

    def _parse_provider_response(
        self, response: Any, **kwargs: Any
    ) -> ModelResponse:
        return response

    def _parse_provider_response_delta(
        self, response_delta: Any, **kwargs: Any
    ) -> ModelResponse:
        return response_delta

    def invoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return self._next_turn()

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return self._next_turn()

    def invoke_stream(
        self, *args: Any, **kwargs: Any
    ) -> Iterator[ModelResponse]:
        yield self._next_turn()

    async def ainvoke_stream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ModelResponse]:
        yield self._next_turn()


def _double(x: int) -> int:
    """Double an integer."""
    return x * 2


async def _async_double(x: int) -> int:
    """Double an integer asynchronously."""
    await asyncio.sleep(0)
    return x * 2


def test_sync_agent_counts_multi_turn_inferences_and_tools(
    instrument_agno,
    metric_reader,
) -> None:
    model = _ScriptedModel(
        id="mock-sync",
        turns=[
            ModelResponse(tool_calls=[_tool_call("c1", "_double", {"x": 3})]),
            ModelResponse(content="Result is 6."),
        ],
    )
    agent = Agent(name="sync-agent", model=model, tools=[_double])
    agent.run("Double 3")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"sync-agent": [2]}
    assert tools == {"sync-agent": [1]}


@pytest.mark.asyncio
async def test_async_agent_counts_parallel_tools_and_inferences(
    instrument_agno,
    metric_reader,
) -> None:
    model = _ScriptedModel(
        id="mock-async",
        turns=[
            ModelResponse(
                tool_calls=[
                    _tool_call("c1", "_async_double", {"x": 2}),
                    _tool_call("c2", "_async_double", {"x": 4}),
                ]
            ),
            ModelResponse(content="4 and 8."),
        ],
    )
    agent = Agent(name="async-agent", model=model, tools=[_async_double])
    await agent.arun("Double 2 and 4")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"async-agent": [2]}
    assert tools == {"async-agent": [2]}


def test_sync_streaming_agent_counts_and_excludes_caller_interleaved_calls(
    instrument_agno,
    metric_reader,
) -> None:
    model = _ScriptedModel(
        id="mock-stream",
        turns=[
            ModelResponse(tool_calls=[_tool_call("c1", "_double", {"x": 5})]),
            ModelResponse(content="10"),
        ],
    )
    side_model = _ScriptedModel(
        id="side-model",
        turns=[ModelResponse(content="side")],
    )
    side_call = FunctionCall(
        function=Function.from_callable(_double),
        arguments={"x": 1},
        call_id="side-tool",
    )

    agent = Agent(name="stream-sync-agent", model=model, tools=[_double])
    ran_side_calls = False
    for _chunk in agent.run("Double 5", stream=True):
        if not ran_side_calls:
            ran_side_calls = True
            side_model.response(
                messages=[Message(role="user", content="side")]
            )
            side_call.execute()

    assert ran_side_calls
    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"stream-sync-agent": [2]}
    assert tools == {"stream-sync-agent": [1]}


@pytest.mark.asyncio
async def test_async_streaming_agent_counts_and_excludes_caller_interleaved_calls(
    instrument_agno,
    metric_reader,
) -> None:
    model = _ScriptedModel(
        id="mock-astream",
        turns=[
            ModelResponse(
                tool_calls=[_tool_call("c1", "_async_double", {"x": 6})]
            ),
            ModelResponse(content="12"),
        ],
    )
    side_model = _ScriptedModel(
        id="side-async-model",
        turns=[ModelResponse(content="side")],
    )
    side_call = FunctionCall(
        function=Function.from_callable(_async_double),
        arguments={"x": 1},
        call_id="side-async-tool",
    )

    agent = Agent(
        name="stream-async-agent", model=model, tools=[_async_double]
    )
    ran_side_calls = False
    async for _chunk in agent.arun("Double 6", stream=True):
        if not ran_side_calls:
            ran_side_calls = True
            await side_model.aresponse(
                messages=[Message(role="user", content="side")]
            )
            await side_call.aexecute()

    assert ran_side_calls
    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"stream-async-agent": [2]}
    assert tools == {"stream-async-agent": [1]}


def test_nested_agents_keep_call_counts_separate(
    instrument_agno,
    metric_reader,
) -> None:
    inner_model = _ScriptedModel(
        id="inner-model",
        turns=[
            ModelResponse(tool_calls=[_tool_call("ic1", "_double", {"x": 7})]),
            ModelResponse(content="Inner result 14."),
        ],
    )
    inner_agent = Agent(name="inner-agent", model=inner_model, tools=[_double])

    def ask_inner(question: str) -> str:
        """Delegate to the inner agent."""
        resp = inner_agent.run(question)
        return str(getattr(resp, "content", ""))

    outer_model = _ScriptedModel(
        id="outer-model",
        turns=[
            ModelResponse(
                tool_calls=[
                    _tool_call("oc1", "ask_inner", {"question": "Double 7"})
                ]
            ),
            ModelResponse(content="Outer saw 14."),
        ],
    )
    outer_agent = Agent(
        name="outer-agent", model=outer_model, tools=[ask_inner]
    )
    outer_agent.run("Ask inner to double 7")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"outer-agent": [2], "inner-agent": [2]}
    assert tools == {"outer-agent": [1], "inner-agent": [1]}


def test_team_and_member_agent_counts_stay_separate(
    instrument_agno,
    metric_reader,
) -> None:
    member_model = _ScriptedModel(
        id="member-model",
        turns=[
            ModelResponse(tool_calls=[_tool_call("mc1", "_double", {"x": 9})]),
            ModelResponse(content="Member got 18."),
        ],
    )
    member = Agent(
        name="math-member",
        id="math-member",
        model=member_model,
        tools=[_double],
    )

    team_model = _ScriptedModel(
        id="team-model",
        turns=[
            ModelResponse(
                tool_calls=[
                    _tool_call(
                        "tc1",
                        "delegate_task_to_member",
                        {"member_id": "math-member", "task": "Double 9"},
                    )
                ]
            ),
            ModelResponse(content="Team got 18 from member."),
        ],
    )
    team = Team(name="lead-team", model=team_model, members=[member])
    team.run("Ask math-member to double 9")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"lead-team": [2], "math-member": [2]}
    assert tools == {"lead-team": [1], "math-member": [1]}


@pytest.mark.asyncio
async def test_team_async_and_streaming_counts_stay_separate(
    instrument_agno,
    metric_reader,
) -> None:
    # Sync streaming Team.run
    sync_member = Agent(
        name="stream-member",
        id="stream-member",
        model=_ScriptedModel(
            id="stream-member-model",
            turns=[
                ModelResponse(
                    tool_calls=[_tool_call("sm1", "_double", {"x": 3})]
                ),
                ModelResponse(content="Member got 6."),
            ],
        ),
        tools=[_double],
    )
    sync_team = Team(
        name="stream-sync-team",
        model=_ScriptedModel(
            id="stream-team-model",
            turns=[
                ModelResponse(
                    tool_calls=[
                        _tool_call(
                            "st1",
                            "delegate_task_to_member",
                            {"member_id": "stream-member", "task": "Double 3"},
                        )
                    ]
                ),
                ModelResponse(content="Team streamed 6."),
            ],
        ),
        members=[sync_member],
    )
    for _ in sync_team.run("Delegate sync stream", stream=True):
        pass

    # Async non-streaming Team.arun
    async_member = Agent(
        name="async-member",
        id="async-member",
        model=_ScriptedModel(
            id="async-member-model",
            turns=[
                ModelResponse(
                    tool_calls=[_tool_call("am1", "_async_double", {"x": 4})]
                ),
                ModelResponse(content="Member got 8."),
            ],
        ),
        tools=[_async_double],
    )
    async_team = Team(
        name="async-team",
        model=_ScriptedModel(
            id="async-team-model",
            turns=[
                ModelResponse(
                    tool_calls=[
                        _tool_call(
                            "at1",
                            "delegate_task_to_member",
                            {"member_id": "async-member", "task": "Double 4"},
                        )
                    ]
                ),
                ModelResponse(content="Team async 8."),
            ],
        ),
        members=[async_member],
    )
    await async_team.arun("Delegate async")

    # Async streaming Team.arun
    astream_member = Agent(
        name="astream-member",
        id="astream-member",
        model=_ScriptedModel(
            id="astream-member-model",
            turns=[
                ModelResponse(
                    tool_calls=[_tool_call("asm1", "_async_double", {"x": 5})]
                ),
                ModelResponse(content="Member got 10."),
            ],
        ),
        tools=[_async_double],
    )
    astream_team = Team(
        name="stream-async-team",
        model=_ScriptedModel(
            id="astream-team-model",
            turns=[
                ModelResponse(
                    tool_calls=[
                        _tool_call(
                            "ast1",
                            "delegate_task_to_member",
                            {
                                "member_id": "astream-member",
                                "task": "Double 5",
                            },
                        )
                    ]
                ),
                ModelResponse(content="Team async streamed 10."),
            ],
        ),
        members=[astream_member],
    )
    async for _ in astream_team.arun("Delegate async stream", stream=True):
        pass

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {
        "stream-sync-team": [2],
        "stream-member": [2],
        "async-team": [2],
        "async-member": [2],
        "stream-async-team": [2],
        "astream-member": [2],
    }
    assert tools == {
        "stream-sync-team": [1],
        "stream-member": [1],
        "async-team": [1],
        "async-member": [1],
        "stream-async-team": [1],
        "astream-member": [1],
    }


def _agent_call_count_samples(
    metric_reader: InMemoryMetricReader,
) -> tuple[
    dict[str, tuple[int, float, float, float]],
    dict[str, tuple[int, float, float, float]],
]:
    metrics_data = metric_reader.get_metrics_data()
    inferences: dict[str, tuple[int, float, float, float]] = {}
    tools: dict[str, tuple[int, float, float, float]] = {}
    if metrics_data is None:
        return inferences, tools
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name not in (
                    "gen_ai.invoke_agent.inference_calls",
                    "gen_ai.invoke_agent.tool_calls",
                ):
                    continue
                target = (
                    inferences
                    if metric.name == "gen_ai.invoke_agent.inference_calls"
                    else tools
                )
                for dp in metric.data.data_points:
                    attrs = dict(dp.attributes or {})
                    assert attrs.get("gen_ai.operation.name") == "invoke_agent"
                    name = str(attrs.get("gen_ai.agent.name") or "<unnamed>")
                    target[name] = (dp.count, dp.sum, dp.min, dp.max)
    return inferences, tools


@pytest.mark.asyncio
async def test_agent_and_team_continuation_runs_start_fresh_counts(
    instrument_agno,
    metric_reader,
) -> None:
    sync_agent = Agent(
        name="cont-sync-agent",
        model=_ScriptedModel(
            id="cont-sync-model",
            turns=[
                ModelResponse(
                    tool_calls=[_tool_call("cs1", "_double", {"x": 2})]
                ),
                ModelResponse(content="First run done."),
                ModelResponse(content="Continued run done."),
                ModelResponse(content="Streamed continuation done."),
            ],
        ),
        tools=[_double],
        session_id="cont-sync-session",
    )
    first_res = sync_agent.run("Initial")
    cont_kwargs = (
        {"input": "Continue"}
        if "input" in inspect.signature(Agent.continue_run).parameters
        else {}
    )
    sync_agent.continue_run(first_res, **cont_kwargs)
    for _ in sync_agent.continue_run(first_res, stream=True, **cont_kwargs):
        pass

    async_agent = Agent(
        name="cont-async-agent",
        model=_ScriptedModel(
            id="cont-async-model",
            turns=[
                ModelResponse(
                    tool_calls=[_tool_call("ca1", "_async_double", {"x": 3})]
                ),
                ModelResponse(content="First async run done."),
                ModelResponse(content="Continued async run done."),
                ModelResponse(content="Streamed async continuation done."),
            ],
        ),
        tools=[_async_double],
        session_id="cont-async-session",
    )
    first_async_res = await async_agent.arun("Initial async")
    acont_kwargs = (
        {"input": "Continue async"}
        if "input" in inspect.signature(Agent.acontinue_run).parameters
        else {}
    )
    await async_agent.acontinue_run(first_async_res, **acont_kwargs)
    async for _ in async_agent.acontinue_run(
        first_async_res, stream=True, **acont_kwargs
    ):
        pass

    expected_inf: dict[str, tuple[int, float, float, float]] = {
        "cont-sync-agent": (3, 4, 1, 2),
        "cont-async-agent": (3, 4, 1, 2),
    }
    expected_tools: dict[str, tuple[int, float, float, float]] = {
        "cont-sync-agent": (3, 1, 0, 1),
        "cont-async-agent": (3, 1, 0, 1),
    }

    if hasattr(Team, "continue_run"):
        cont_member = Agent(
            name="cont-team-member",
            id="cont-team-member",
            model=_ScriptedModel(
                id="cont-member-model",
                turns=[ModelResponse(content="Member sync cont.")],
            ),
        )
        sync_team = Team(
            name="cont-sync-team",
            model=_ScriptedModel(
                id="cont-sync-team-model",
                turns=[
                    ModelResponse(
                        tool_calls=[
                            _tool_call(
                                "ct1",
                                "delegate_task_to_member",
                                {
                                    "member_id": "cont-team-member",
                                    "task": "First",
                                },
                            )
                        ]
                    ),
                    ModelResponse(content="Team first done."),
                    ModelResponse(content="Team continued done."),
                    ModelResponse(content="Team streamed continuation done."),
                ],
            ),
            members=[cont_member],
            session_id="cont-sync-team-session",
        )
        team_first = sync_team.run("Team initial")
        team_cont_kwargs = (
            {"input": "Team continue"}
            if "input" in inspect.signature(Team.continue_run).parameters
            else {}
        )
        sync_team.continue_run(team_first, **team_cont_kwargs)
        for _ in sync_team.continue_run(
            team_first, stream=True, **team_cont_kwargs
        ):
            pass
        expected_inf["cont-sync-team"] = (3, 4, 1, 2)
        expected_tools["cont-sync-team"] = (3, 1, 0, 1)
        expected_inf["cont-team-member"] = (1, 1, 1, 1)
        expected_tools["cont-team-member"] = (1, 0, 0, 0)

    if hasattr(Team, "acontinue_run"):
        acont_member = Agent(
            name="acont-team-member",
            id="acont-team-member",
            model=_ScriptedModel(
                id="acont-member-model",
                turns=[ModelResponse(content="Member async cont.")],
            ),
        )
        async_team = Team(
            name="cont-async-team",
            model=_ScriptedModel(
                id="cont-async-team-model",
                turns=[
                    ModelResponse(
                        tool_calls=[
                            _tool_call(
                                "cat1",
                                "delegate_task_to_member",
                                {
                                    "member_id": "acont-team-member",
                                    "task": "First async",
                                },
                            )
                        ]
                    ),
                    ModelResponse(content="Team async first done."),
                    ModelResponse(content="Team async continued done."),
                    ModelResponse(
                        content="Team async streamed continuation done."
                    ),
                ],
            ),
            members=[acont_member],
            session_id="cont-async-team-session",
        )
        team_afirst = await async_team.arun("Team async initial")
        team_acont_kwargs = (
            {"input": "Team async continue"}
            if "input" in inspect.signature(Team.acontinue_run).parameters
            else {}
        )
        await async_team.acontinue_run(team_afirst, **team_acont_kwargs)
        async for _ in async_team.acontinue_run(
            team_afirst, stream=True, **team_acont_kwargs
        ):
            pass
        expected_inf["cont-async-team"] = (3, 4, 1, 2)
        expected_tools["cont-async-team"] = (3, 1, 0, 1)
        expected_inf["acont-team-member"] = (1, 1, 1, 1)
        expected_tools["acont-team-member"] = (1, 0, 0, 0)

    inferences, tools = _agent_call_count_samples(metric_reader)
    assert inferences == expected_inf
    assert tools == expected_tools


def test_tool_and_streaming_tool_internal_calls_excluded_from_outer_agent(
    instrument_agno,
    metric_reader,
) -> None:
    internal_model = _ScriptedModel(
        id="internal-model",
        turns=[ModelResponse(content="internal")],
    )

    def tool_with_internal_llm(x: int) -> str:
        """Tool that calls an Agno model and nested FunctionCall internally."""
        internal_model.response(messages=[Message(role="user", content="sub")])
        FunctionCall(
            function=Function.from_callable(_double),
            arguments={"x": x},
            call_id="nested-tool",
        ).execute()
        return f"done-{x}"

    def streaming_tool_with_internal_llm(x: int) -> Iterator[str]:
        """Streaming tool that invokes a model while yielding."""
        yield f"chunk-{x}"
        for _ in internal_model.response_stream(
            messages=[Message(role="user", content="stream-sub")]
        ):
            pass

    outer_model = _ScriptedModel(
        id="outer-tool-isolation",
        turns=[
            ModelResponse(
                tool_calls=[
                    _tool_call("t1", "tool_with_internal_llm", {"x": 2}),
                    _tool_call(
                        "t2", "streaming_tool_with_internal_llm", {"x": 3}
                    ),
                ]
            ),
            ModelResponse(content="All tools finished."),
        ],
    )
    agent = Agent(
        name="tool-isolation-agent",
        model=outer_model,
        tools=[tool_with_internal_llm, streaming_tool_with_internal_llm],
    )
    agent.run("Run both tools")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"tool-isolation-agent": [2]}
    assert tools == {"tool-isolation-agent": [2]}


@pytest.mark.asyncio
async def test_async_streaming_tool_internal_calls_excluded(
    instrument_agno,
    metric_reader,
) -> None:
    internal_model = _ScriptedModel(
        id="internal-async-model",
        turns=[ModelResponse(content="internal")],
    )

    async def async_streaming_tool(x: int) -> AsyncIterator[str]:
        """Async streaming tool invoking an Agno model during iteration."""
        yield f"part-{x}"
        await internal_model.aresponse(
            messages=[Message(role="user", content="inside-async-tool")]
        )

    outer_model = _ScriptedModel(
        id="outer-async-stream-tool-model",
        turns=[
            ModelResponse(
                tool_calls=[
                    _tool_call("at1", "async_streaming_tool", {"x": 1})
                ]
            ),
            ModelResponse(content="Done"),
        ],
    )
    agent = Agent(
        name="async-stream-tool-agent",
        model=outer_model,
        tools=[async_streaming_tool],
    )
    await agent.arun("Stream tool")

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {"async-stream-tool-agent": [2]}
    assert tools == {"async-stream-tool-agent": [1]}


@pytest.mark.asyncio
async def test_retrieval_internal_calls_excluded(
    instrument_agno,
    metric_reader,
) -> None:
    internal_model = _ScriptedModel(
        id="internal-rag-model",
        turns=[ModelResponse(content="internal")],
    )

    class _LLMVectorDb:
        name = "llm-vdb"

        def exists(self) -> bool:
            return True

        def search(
            self, query: str, limit: int = 5, **kwargs: Any
        ) -> list[Document]:
            internal_model.response(
                messages=[Message(role="user", content=query)]
            )
            return [Document(content="doc")]

        async def async_search(
            self, query: str, limit: int = 5, **kwargs: Any
        ) -> list[Document]:
            await internal_model.aresponse(
                messages=[Message(role="user", content=query)]
            )
            return [Document(content="doc")]

    knowledge = Knowledge(name="rag-kb", vector_db=_LLMVectorDb())  # type: ignore[arg-type]

    sync_model = _ScriptedModel(
        id="outer-rag-sync-model",
        turns=[ModelResponse(content="Sync RAG done")],
    )
    Agent(
        name="rag-sync-agent",
        model=sync_model,
        knowledge=knowledge,
        add_knowledge_to_context=True,
        search_knowledge=False,
    ).run("Search sync")

    expected_inferences: dict[str, list[float]] = {"rag-sync-agent": [1]}
    expected_tools: dict[str, list[float]] = {"rag-sync-agent": [0]}

    if hasattr(Knowledge, "asearch"):
        async_model = _ScriptedModel(
            id="outer-rag-async-model",
            turns=[ModelResponse(content="Async RAG done")],
        )
        await Agent(
            name="rag-async-agent",
            model=async_model,
            knowledge=knowledge,
            add_knowledge_to_context=True,
            search_knowledge=False,
        ).arun("Search async")
        expected_inferences["rag-async-agent"] = [1]
        expected_tools["rag-async-agent"] = [0]

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == expected_inferences
    assert tools == expected_tools


@pytest.mark.asyncio
async def test_workflow_does_not_emit_or_leak_agent_call_counts(
    instrument_agno,
    metric_reader,
) -> None:
    step_model = _ScriptedModel(
        id="step-model",
        turns=[ModelResponse(content="step done")],
    )
    step_agent = Agent(name="wf-step-agent", model=step_model)

    def direct_step(step_input: Any) -> str:
        step_model.response(messages=[Message(role="user", content="wf-only")])
        return "ok"

    wf = Workflow(
        name="plain-workflow",
        steps=[direct_step, step_agent],
    )
    wf.run("Start workflow")

    def run_workflow_pre_hook(*args: Any, **kwargs: Any) -> None:
        wf.run("Direct sync workflow")

    outer_wf_model = _ScriptedModel(
        id="outer-wf-model",
        turns=[
            ModelResponse(tool_calls=[_tool_call("wf1", "_double", {"x": 3})]),
            ModelResponse(content="Outer done"),
        ],
    )
    Agent(
        name="outer-wf-agent",
        model=outer_wf_model,
        tools=[_double],
        pre_hooks=[run_workflow_pre_hook],
    ).run("Run sync workflow in pre-hook")

    async def arun_workflow_pre_hook(*args: Any, **kwargs: Any) -> None:
        await wf.arun("Direct async workflow")

    outer_async_wf_model = _ScriptedModel(
        id="outer-async-wf-model",
        turns=[
            ModelResponse(
                tool_calls=[_tool_call("wf2", "_async_double", {"x": 4})]
            ),
            ModelResponse(content="Outer async done"),
        ],
    )
    await Agent(
        name="outer-wf-async-agent",
        model=outer_async_wf_model,
        tools=[_async_double],
        pre_hooks=[arun_workflow_pre_hook],
    ).arun("Run async workflow in pre-hook")

    inferences, tools = _agent_call_counts(metric_reader)
    assert "plain-workflow" not in inferences
    assert "plain-workflow" not in tools
    assert inferences["wf-step-agent"] == [3]
    assert tools["wf-step-agent"] == [0]
    assert inferences["outer-wf-agent"] == [2]
    assert tools["outer-wf-agent"] == [1]
    assert inferences["outer-wf-async-agent"] == [2]
    assert tools["outer-wf-async-agent"] == [1]


@pytest.mark.asyncio
async def test_errors_failed_tools_and_stream_termination_record_exact_counts(
    instrument_agno,
    metric_reader,
) -> None:
    def failing_tool() -> str:
        """Always fails."""
        raise ValueError("tool boom")

    # Agno 2.x raises provider errors while 3.x returns an error RunOutput.
    err_model = _ScriptedModel(
        id="err-model",
        turns=[RuntimeError("provider down")],
    )
    with contextlib.suppress(RuntimeError):
        Agent(name="err-agent", model=err_model).run("hi")

    tool_err_model = _ScriptedModel(
        id="tool-err-model",
        turns=[
            ModelResponse(tool_calls=[_tool_call("ft1", "failing_tool", {})]),
            ModelResponse(content="Recovered"),
        ],
    )
    Agent(
        name="tool-err-agent", model=tool_err_model, tools=[failing_tool]
    ).run("call failing tool")

    class _TwoChunkStreamModel(_ScriptedModel):
        def __init__(
            self,
            *,
            fail_second: bool = False,
            cancel_started: asyncio.Event | None = None,
            cancel_gate: asyncio.Event | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(turns=[], **kwargs)
            self._fail_second = fail_second
            self._cancel_started = cancel_started
            self._cancel_gate = cancel_gate

        def invoke_stream(
            self, *args: Any, **kwargs: Any
        ) -> Iterator[ModelResponse]:
            yield ModelResponse(content="chunk-1")
            if self._fail_second:
                raise RuntimeError("mid-stream boom")
            yield ModelResponse(content="chunk-2")

        async def ainvoke_stream(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[ModelResponse]:
            yield ModelResponse(content="chunk-1")
            if (
                self._cancel_started is not None
                and self._cancel_gate is not None
            ):
                self._cancel_started.set()
                await self._cancel_gate.wait()
            if self._fail_second:
                raise RuntimeError("mid-stream boom")
            yield ModelResponse(content="chunk-2")

    def _consume_until_content(stream: Any) -> None:
        for chunk in stream:
            if getattr(chunk, "content", None) == "chunk-1":
                return

    async def _aconsume_until_content(stream: Any) -> None:
        async for chunk in stream:
            if getattr(chunk, "content", None) == "chunk-1":
                return

    sync_close_stream = Agent(
        name="sync-early-close-agent",
        model=_TwoChunkStreamModel(id="sync-close-model"),
    ).run("stream", stream=True)
    _consume_until_content(sync_close_stream)
    sync_close_stream.close()

    async_close_stream = Agent(
        name="async-early-close-agent",
        model=_TwoChunkStreamModel(id="async-close-model"),
    ).arun("stream", stream=True)
    await _aconsume_until_content(async_close_stream)
    await async_close_stream.aclose()

    with contextlib.suppress(RuntimeError):
        for _ in Agent(
            name="mid-stream-error-agent",
            model=_TwoChunkStreamModel(id="mid-err-model", fail_second=True),
        ).run("stream", stream=True):
            pass

    cancel_started = asyncio.Event()
    cancel_gate = asyncio.Event()

    async def _run_cancelled() -> None:
        async for _ in Agent(
            name="cancelled-stream-agent",
            model=_TwoChunkStreamModel(
                id="cancel-model",
                cancel_started=cancel_started,
                cancel_gate=cancel_gate,
            ),
        ).arun("stream", stream=True):
            pass

    cancel_task = asyncio.create_task(_run_cancelled())
    await cancel_started.wait()
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    def _abandon_stream() -> None:
        abandoned = Agent(
            name="abandoned-stream-agent",
            model=_TwoChunkStreamModel(id="abandoned-model"),
        ).run("stream", stream=True)
        _consume_until_content(abandoned)

    _abandon_stream()
    gc.collect()

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences["err-agent"] == [1]
    assert tools["err-agent"] == [0]
    assert inferences["tool-err-agent"] == [2]
    assert tools["tool-err-agent"] == [1]
    assert inferences["sync-early-close-agent"] == [1]
    assert tools["sync-early-close-agent"] == [0]
    assert inferences["async-early-close-agent"] == [1]
    assert tools["async-early-close-agent"] == [0]
    assert inferences["mid-stream-error-agent"] == [1]
    assert tools["mid-stream-error-agent"] == [0]
    assert inferences["cancelled-stream-agent"] == [1]
    assert tools["cancelled-stream-agent"] == [0]
    assert inferences["abandoned-stream-agent"] == [1]
    assert tools["abandoned-stream-agent"] == [0]


def test_standalone_model_and_tool_do_not_emit_agent_call_metrics(
    instrument_agno,
    metric_reader,
) -> None:
    model = _ScriptedModel(
        id="standalone",
        turns=[ModelResponse(content="solo")],
    )
    model.response(messages=[Message(role="user", content="hello")])
    FunctionCall(
        function=Function.from_callable(_double),
        arguments={"x": 4},
        call_id="solo-tool",
    ).execute()

    inferences, tools = _agent_call_counts(metric_reader)
    assert inferences == {}
    assert tools == {}
