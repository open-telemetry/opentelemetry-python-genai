# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
"""Focused regressions for the current review findings on Agno token usage."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from agno.agent import Agent
from agno.models.response import ModelResponse
from tests.mock_model import MockModel

from opentelemetry.instrumentation.genai.agno.utils import _run_metrics_cls


def _agent_spans(spans: Any) -> list[Any]:
    return [span for span in spans if span.name.startswith("invoke_agent ")]


def _patch_run(return_value: Any) -> Any:
    try:
        import agno.agent._run  # noqa: F401

        return patch("agno.agent._run.run_dispatch", return_value=return_value)
    except (ImportError, AttributeError):
        return patch.object(Agent, "_run", return_value=return_value)


def test_implicit_fork_by_run_id_records_its_own_usage(
    instrument_agno, span_exporter
) -> None:
    """Continuing a completed run by id auto-forks with fresh metrics."""
    import agno.agent

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "implicit fork on continue_run(run_id=...) is Agno 3.x only"
        )
    from agno.db.in_memory import InMemoryDb
    from tests.mock_model import ScriptedModel, message_metrics_cls

    metrics_cls = message_metrics_cls()
    session_id = "implicit-fork-session"
    agent = Agent(
        name="implicit-fork-agent",
        model=ScriptedModel(
            [
                ModelResponse(
                    content="first",
                    response_usage=metrics_cls(
                        input_tokens=6, output_tokens=2, total_tokens=8
                    ),
                ),
                ModelResponse(
                    content="second",
                    response_usage=metrics_cls(
                        input_tokens=9, output_tokens=1, total_tokens=10
                    ),
                ),
            ]
        ),
        db=InMemoryDb(),
        session_id=session_id,
    )

    first = agent.run("hello", session_id=session_id)
    second = agent.continue_run(run_id=first.run_id, session_id=session_id)

    assert second.forked_from_run_id == first.run_id
    spans = _agent_spans(span_exporter.get_finished_spans())
    assert len(spans) == 2
    assert (
        spans[0].attributes.get("gen_ai.usage.input_tokens"),
        spans[0].attributes.get("gen_ai.usage.output_tokens"),
    ) == (6, 2)
    assert (
        spans[1].attributes.get("gen_ai.usage.input_tokens"),
        spans[1].attributes.get("gen_ai.usage.output_tokens"),
    ) == (9, 1)


@pytest.mark.parametrize("use_async", [False, True])
def test_implicit_fork_by_run_id_records_its_own_usage_async(
    instrument_agno, span_exporter, use_async: bool
) -> None:
    """The async dispatch path clears the sentinel for a forked result too."""
    import agno.agent
    from agno.agent import RunOutput

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "implicit fork on continue_run(run_id=...) is Agno 3.x only"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="implicit-fork-dispatch-agent", model=MockModel(id="mock-model")
    )
    resumed = RunOutput(
        run_id="run-2",
        session_id="sess-1",
        model_provider="Anthropic",
        metrics=RunMetrics(input_tokens=9, output_tokens=1),
        forked_from_run_id="run-1",
    )
    if use_async:
        with patch(
            "agno.agent._run.acontinue_run_dispatch",
            new=AsyncMock(return_value=resumed),
        ):
            asyncio.run(
                agent.acontinue_run(run_id="run-1", session_id="sess-1")
            )
    else:
        with patch(
            "agno.agent._run.continue_run_dispatch", return_value=resumed
        ):
            agent.continue_run(run_id="run-1", session_id="sess-1")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    ) == (9, 1)


def test_implicit_fork_stream_records_its_own_usage(
    instrument_agno, span_exporter
) -> None:
    """The owning stream event with a new run id clears the sentinel."""
    import agno.agent
    from agno.db.in_memory import InMemoryDb
    from tests.mock_model import ScriptedModel, message_metrics_cls

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "implicit fork on continue_run(run_id=...) is Agno 3.x only"
        )
    metrics_cls = message_metrics_cls()
    session_id = "implicit-fork-stream-session"
    agent = Agent(
        name="implicit-fork-stream-agent",
        model=ScriptedModel(
            [
                ModelResponse(
                    content="first",
                    response_usage=metrics_cls(
                        input_tokens=6, output_tokens=2, total_tokens=8
                    ),
                ),
                ModelResponse(
                    content="second",
                    response_usage=metrics_cls(
                        input_tokens=9, output_tokens=1, total_tokens=10
                    ),
                ),
            ]
        ),
        db=InMemoryDb(),
        session_id=session_id,
    )
    first = agent.run("hello", session_id=session_id)
    list(
        agent.continue_run(
            run_id=first.run_id,
            session_id=session_id,
            stream=True,
            stream_events=True,
        )
    )
    spans = _agent_spans(span_exporter.get_finished_spans())
    assert len(spans) == 2
    assert (
        spans[1].attributes.get("gen_ai.usage.input_tokens"),
        spans[1].attributes.get("gen_ai.usage.output_tokens"),
    ) == (9, 1)


def test_deferred_async_continuations_capture_baseline_when_awaited(
    instrument_agno, span_exporter
) -> None:
    """Two continuations created before awaiting must each see their own baseline."""
    import agno.agent
    from agno.agent import RunOutput
    from agno.run.base import RunStatus

    if not hasattr(agno.agent, "_run"):
        pytest.skip("async continuation dispatch is Agno 3.x only")
    RunMetrics = _run_metrics_cls()
    paused = RunOutput(
        run_id="run-1",
        session_id="sess-1",
        status=RunStatus.paused,
        model_provider="Anthropic",
        metrics=RunMetrics(input_tokens=6, output_tokens=2),
    )
    agent = Agent(name="deferred-cont-agent", model=MockModel(id="mock-model"))

    async def resume(*_args: Any, **_kwargs: Any) -> Any:
        paused.metrics.input_tokens += 9
        paused.metrics.output_tokens += 1
        return paused

    with patch(
        "agno.agent._run.acontinue_run_dispatch",
        new=AsyncMock(side_effect=resume),
    ):

        async def drive() -> None:
            first = agent.acontinue_run(run_response=paused)
            second = agent.acontinue_run(run_response=paused)
            await first
            await second

        asyncio.run(drive())

    spans = _agent_spans(span_exporter.get_finished_spans())
    assert [
        (
            span.attributes.get("gen_ai.usage.input_tokens"),
            span.attributes.get("gen_ai.usage.output_tokens"),
        )
        for span in spans
    ] == [(9, 1), (9, 1)]


@pytest.mark.parametrize(
    "provider,details,cached,reasoning,expected",
    [
        ("Anthropic", False, 100, 0, (112, 8)),
        ("Anthropic", True, 100, 0, (112, 8)),
        ("Google", False, 0, 20, (112, 8)),
        ("Google", True, 0, 20, (112, 8)),
    ],
)
def test_openai_like_provider_override_uses_openai_usage_schema(
    instrument_agno,
    span_exporter,
    provider: str,
    details: bool,
    cached: int,
    reasoning: int,
    expected: tuple[int, int],
) -> None:
    """OpenAILike follows the OpenAI usage schema whatever its provider label."""
    from agno.agent import RunOutput
    from agno.models.openai.like import OpenAILike

    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="openai-like-provider-agent",
        model=OpenAILike(
            id="claude-compatible",
            provider=provider,
            base_url="http://localhost:1",
        ),
    )
    metrics = RunMetrics(
        input_tokens=112,
        output_tokens=8,
        total_tokens=120,
        cache_read_tokens=cached,
        reasoning_tokens=reasoning,
    )
    if details and hasattr(metrics, "details"):
        from agno.metrics import ModelMetrics

        metrics.details = {
            "model": [
                ModelMetrics(
                    id="claude-compatible",
                    provider=provider,
                    input_tokens=112,
                    output_tokens=8,
                    total_tokens=120,
                    cache_read_tokens=cached,
                    reasoning_tokens=reasoning,
                )
            ]
        }
    output = RunOutput(
        content="done", model_provider=provider, metrics=metrics
    )

    with _patch_run(output):
        agent.run("hello")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    ) == expected


def test_resuming_existing_fork_by_run_id_keeps_usage_unobservable(
    instrument_agno, span_exporter
) -> None:
    """Persistent fork lineage must not clear the baseline on resume by id."""
    import agno.agent
    from agno.agent import Agent
    from agno.db.in_memory import InMemoryDb
    from agno.models.response import ModelResponse, ToolExecution
    from agno.tools import tool
    from tests.mock_model import ScriptedModel, message_metrics_cls

    if not hasattr(agno.agent, "_run") or not hasattr(
        ToolExecution, "external_execution_required"
    ):
        pytest.skip("forked paused runs are Agno 3.x only")

    @tool(external_execution=True)
    def pause_tool(value: str) -> str:
        """Pause the run for an external caller."""
        raise AssertionError("external")

    metrics_cls = message_metrics_cls()

    def paused(call_id: str, input_tokens: int, output_tokens: int) -> Any:
        return ModelResponse(
            tool_executions=[
                ToolExecution(
                    tool_call_id=call_id,
                    tool_name="pause_tool",
                    tool_args={"value": call_id},
                    external_execution_required=True,
                )
            ],
            response_usage=metrics_cls(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    session_id = "forked-paused-session"
    agent = Agent(
        name="forked-paused-agent",
        model=ScriptedModel(
            [
                paused("call_1", 6, 2),
                paused("call_2", 9, 1),
                ModelResponse(
                    content="finished",
                    response_usage=metrics_cls(
                        input_tokens=4, output_tokens=3, total_tokens=7
                    ),
                ),
            ]
        ),
        tools=[pause_tool],
        db=InMemoryDb(),
        session_id=session_id,
    )
    first = agent.run("start", session_id=session_id)
    assert first.is_paused
    first.tools_awaiting_external_execution[0].result = "done"
    forked = agent.continue_run(
        run_response=first, fork=True, session_id=session_id
    )
    assert forked.is_paused
    assert forked.forked_from_run_id == first.run_id
    forked.tools_awaiting_external_execution[0].result = "done"
    agent.db.upsert_run(forked, session_id=session_id)
    span_exporter.clear()

    agent.continue_run(run_id=forked.run_id, session_id=session_id)

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get("gen_ai.usage.input_tokens") is None
    assert span.attributes.get("gen_ai.usage.output_tokens") is None


def _usage_details(**details: Any) -> Any:
    run_metrics_cls = _run_metrics_cls()
    metrics = run_metrics_cls()
    if not hasattr(metrics, "details"):
        pytest.skip("per-model metrics details are Agno 3.x only")
    from agno.metrics import ModelMetrics

    return run_metrics_cls, {
        role: [
            ModelMetrics(
                id=entry["id"],
                provider=entry["provider"],
                input_tokens=entry["input"],
                output_tokens=entry["output"],
                total_tokens=entry["input"] + entry["output"],
                cache_read_tokens=entry.get("cache", 0),
            )
            for entry in entries
        ]
        for role, entries in details.items()
    }


@pytest.mark.parametrize(
    "fallback_provider",
    ["OpenAI", "Anthropic"],
)
def test_fallback_model_usage_uses_fallback_adapter_policy(
    instrument_agno,
    span_exporter,
    fallback_provider: str,
) -> None:
    """Fallback models share the ``model`` role but not the primary class."""
    from agno.agent import RunOutput
    from agno.models.openai.like import OpenAILike
    from tests.mock_model import ScriptedModel

    class Claude(ScriptedModel):
        """Test double named like Agno's Anthropic adapter."""

    RunMetrics, details = _usage_details(
        model=[
            {
                "id": "claude-sonnet",
                "provider": "Anthropic",
                "input": 10,
                "output": 1,
            },
            {
                "id": "fallback-model",
                "provider": fallback_provider,
                "input": 1000,
                "output": 10,
                "cache": 800,
            },
        ]
    )
    fallback = OpenAILike(
        id="fallback-model",
        provider=fallback_provider,
        base_url="http://localhost:1",
    )
    agent = Agent(
        name="fallback-usage-agent",
        model=Claude([], provider="Anthropic", model_id="claude-sonnet"),
        fallback_models=[fallback],
    )
    metrics = RunMetrics(
        input_tokens=1010, output_tokens=11, total_tokens=1021
    )
    metrics.details = details
    output = RunOutput(
        content="done", model_provider="Anthropic", metrics=metrics
    )

    with _patch_run(output):
        agent.run("hello")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    ) == (1010, 11)


def test_parser_model_usage_uses_parser_adapter_policy(
    instrument_agno, span_exporter
) -> None:
    """A parser model with an overridden label keeps its OpenAI schema."""
    from agno.agent import RunOutput
    from agno.models.openai.like import OpenAILike

    RunMetrics, details = _usage_details(
        model=[
            {
                "id": "primary-openai",
                "provider": "OpenAI",
                "input": 20,
                "output": 2,
            }
        ],
        parser_model=[
            {
                "id": "parser-claude-compatible",
                "provider": "Anthropic",
                "input": 112,
                "output": 8,
                "cache": 100,
            }
        ],
    )
    agent = Agent(
        name="parser-usage-agent",
        model=OpenAILike(
            id="primary-openai",
            provider="OpenAI",
            base_url="http://localhost:1",
        ),
        parser_model=OpenAILike(
            id="parser-claude-compatible",
            provider="Anthropic",
            base_url="http://localhost:1",
        ),
    )
    metrics = RunMetrics(
        input_tokens=132,
        output_tokens=10,
        total_tokens=142,
        cache_read_tokens=100,
    )
    metrics.details = details
    output = RunOutput(
        content="done", model_provider="OpenAI", metrics=metrics
    )

    with _patch_run(output):
        agent.run("hello")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    ) == (132, 10)


def test_stream_parser_model_usage_uses_parser_adapter_policy(
    instrument_agno, span_exporter
) -> None:
    """The stream wrapper also resolves the parser adapter by provider and id."""
    from agno.agent import RunCompletedEvent, RunStartedEvent
    from agno.models.openai.like import OpenAILike

    RunMetrics, details = _usage_details(
        model=[
            {
                "id": "primary-openai",
                "provider": "OpenAI",
                "input": 20,
                "output": 2,
            }
        ],
        parser_model=[
            {
                "id": "parser-claude-compatible",
                "provider": "Anthropic",
                "input": 112,
                "output": 8,
                "cache": 100,
            }
        ],
    )
    metrics = RunMetrics(
        input_tokens=132,
        output_tokens=10,
        total_tokens=142,
        cache_read_tokens=100,
    )
    metrics.details = details
    agent = Agent(
        name="parser-stream-usage-agent",
        model=OpenAILike(
            id="primary-openai",
            provider="OpenAI",
            base_url="http://localhost:1",
        ),
        parser_model=OpenAILike(
            id="parser-claude-compatible",
            provider="Anthropic",
            base_url="http://localhost:1",
        ),
    )

    def fake_stream(*args: Any, **kwargs: Any) -> Any:
        yield RunStartedEvent(run_id="run-1", model_provider="OpenAI")
        yield RunCompletedEvent(run_id="run-1", metrics=metrics)

    try:
        import agno.agent._run  # noqa: F401

        stream_patch = patch(
            "agno.agent._run.run_dispatch", side_effect=fake_stream
        )
    except (ImportError, AttributeError):
        stream_patch = patch.object(
            Agent, "_run_stream", side_effect=fake_stream
        )
    with stream_patch:
        list(agent.run("hello", stream=True))

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    ) == (132, 10)
