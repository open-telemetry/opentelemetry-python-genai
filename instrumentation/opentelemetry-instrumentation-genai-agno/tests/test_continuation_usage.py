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


@pytest.mark.parametrize("secondary_role", ["output_model", "parser_model"])
@pytest.mark.parametrize("use_async", [False, True])
def test_shared_provider_and_model_id_resolves_usage_by_role(
    instrument_agno, span_exporter, secondary_role: str, use_async: bool
) -> None:
    """Different adapter classes may deliberately share a provider and ID."""
    from agno.agent import RunOutput
    from agno.models.openai.like import OpenAILike
    from tests.mock_model import ScriptedModel

    RunMetrics, details = _usage_details(
        **{
            "model": [
                dict(
                    id="same-model",
                    provider="Anthropic",
                    input=12,
                    output=3,
                    cache=1000,
                )
            ],
            secondary_role: [
                dict(
                    id="same-model",
                    provider="Anthropic",
                    input=112,
                    output=8,
                    cache=100,
                )
            ],
        }
    )
    primary = ScriptedModel([], provider="Anthropic", model_id="same-model")
    secondary = OpenAILike(
        id="same-model", provider="Anthropic", base_url="http://localhost:1"
    )
    agent = Agent(
        name="shared-role-usage-agent",
        model=primary,
        **{secondary_role: secondary},
    )
    metrics = RunMetrics(
        input_tokens=124, output_tokens=11, cache_read_tokens=1100
    )
    metrics.details = details
    output = RunOutput(
        content="done", model_provider="Anthropic", metrics=metrics
    )
    if use_async:
        with patch(
            "agno.agent._run.arun_dispatch", new=AsyncMock(return_value=output)
        ):
            asyncio.run(agent.arun("hello"))
    else:
        with _patch_run(output):
            agent.run("hello")
    span = _agent_spans(span_exporter.get_finished_spans())[0]
    attrs = span.attributes
    assert type(attrs.get("gen_ai.usage.input_tokens")) is int
    assert type(attrs.get("gen_ai.usage.output_tokens")) is int
    assert (
        attrs.get("gen_ai.usage.input_tokens"),
        attrs.get("gen_ai.usage.output_tokens"),
    ) == (1124, 11)


@pytest.mark.parametrize("output_tokens", [0, 8])
def test_ambiguous_same_role_fallback_usage_omits_uncertain_input(
    instrument_agno, span_exporter, output_tokens: int
) -> None:
    """Identical metadata cannot identify which fallback adapter ran."""
    from agno.agent import RunOutput
    from agno.models.openai.like import OpenAILike
    from tests.mock_model import ScriptedModel

    RunMetrics, details = _usage_details(
        model=[
            dict(
                id="same-model",
                provider="Anthropic",
                input=112,
                output=output_tokens,
                cache=100,
            )
        ]
    )
    agent = Agent(
        name="ambiguous-fallback-usage",
        model=ScriptedModel([], provider="Anthropic", model_id="same-model"),
        fallback_models=[
            OpenAILike(
                id="same-model",
                provider="Anthropic",
                base_url="http://localhost:1",
            )
        ],
    )
    metrics = RunMetrics(
        input_tokens=112, output_tokens=output_tokens, cache_read_tokens=100
    )
    metrics.details = details
    with _patch_run(
        RunOutput(content="done", model_provider="Anthropic", metrics=metrics)
    ):
        agent.run("hello")
    attrs = _agent_spans(span_exporter.get_finished_spans())[0].attributes
    assert "gen_ai.usage.input_tokens" not in attrs
    assert attrs.get("gen_ai.usage.output_tokens") == output_tokens
    assert type(attrs.get("gen_ai.usage.output_tokens")) is int


@pytest.mark.parametrize("is_team", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("content_mode", ["NO_CONTENT", "SPAN_ONLY"])
def test_usage_across_public_run_paths_and_capture_modes(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    is_team: bool,
    use_async: bool,
    stream: bool,
    content_mode: str,
) -> None:
    """Public Agent and Team APIs report exact counts independent of capture."""
    from agno.team import Team
    from tests.mock_model import ScriptedModel, message_metrics_cls

    from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor
    from opentelemetry.test_util_genai.instrumentor import instrument

    model = ScriptedModel(
        [
            ModelResponse(
                content="answer",
                response_usage=message_metrics_cls()(
                    input_tokens=12,
                    output_tokens=8,
                    cache_read_tokens=1000,
                    total_tokens=1020,
                ),
            )
        ]
    )
    subject = (
        Team(
            name="usage-path",
            members=[Agent(name="member", model=MockModel(id="member-model"))],
            model=model,
        )
        if is_team
        else Agent(name="usage-path", model=model)
    )

    async def run_async() -> None:
        if stream:
            async for _ in subject.arun(
                "hello", stream=True, stream_events=True
            ):
                pass
        else:
            await subject.arun("hello")

    with instrument(
        AgnoInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=content_mode,
    ):
        if use_async:
            asyncio.run(run_async())
        elif stream:
            list(subject.run("hello", stream=True, stream_events=True))
        else:
            subject.run("hello")
    attrs = _agent_spans(span_exporter.get_finished_spans())[0].attributes
    assert type(attrs.get("gen_ai.usage.input_tokens")) is int
    assert type(attrs.get("gen_ai.usage.output_tokens")) is int
    assert (
        attrs.get("gen_ai.usage.input_tokens"),
        attrs.get("gen_ai.usage.output_tokens"),
    ) == (1012, 8)
    if content_mode == "NO_CONTENT":
        assert "gen_ai.input.messages" not in attrs
        assert "gen_ai.output.messages" not in attrs
    else:
        assert "gen_ai.output.messages" in attrs


@pytest.mark.parametrize(
    "role,manager_name",
    [
        ("memory_model", "memory_manager"),
        ("session_summary_model", "session_summary_manager"),
        ("compression_model", "compression_manager"),
        ("compaction_model", "compaction"),
        ("learning_model", "learning"),
    ],
)
def test_nested_manager_usage_uses_configured_adapter_policy(
    instrument_agno,
    span_exporter,
    role: str,
    manager_name: str,
) -> None:
    """Use actual Agno managers and metrics recorded by Agno's accumulator."""
    pytest.importorskip("agno.metrics")
    from agno.agent import RunOutput
    from agno.compaction.compaction import Compaction
    from agno.compression.manager import CompressionManager
    from agno.learn.machine import LearningMachine
    from agno.memory.manager import MemoryManager
    from agno.metrics import ModelType, accumulate_model_metrics
    from agno.models.openai.like import OpenAILike
    from agno.session.summary import SessionSummaryManager
    from tests.mock_model import message_metrics_cls

    adapter = OpenAILike(
        id="manager-model", provider="Anthropic", base_url="http://localhost:1"
    )
    factory = {
        "memory_manager": MemoryManager,
        "session_summary_manager": SessionSummaryManager,
        "compression_manager": CompressionManager,
        "compaction": Compaction,
        "learning": LearningMachine,
    }[manager_name]
    agent = Agent(
        name="nested-manager-usage",
        model=MockModel(id="primary"),
        **{manager_name: factory(model=adapter)},
    )
    metrics = _run_metrics_cls()()
    model_response = ModelResponse(
        response_usage=message_metrics_cls()(
            input_tokens=112,
            output_tokens=8,
            cache_read_tokens=100,
            total_tokens=120,
        )
    )
    accumulate_model_metrics(model_response, adapter, ModelType(role), metrics)
    assert role in metrics.details
    with _patch_run(
        RunOutput(content="done", model_provider="OpenAI", metrics=metrics)
    ):
        agent.run("hello")
    attrs = _agent_spans(span_exporter.get_finished_spans())[0].attributes
    assert type(attrs.get("gen_ai.usage.input_tokens")) is int
    assert attrs.get("gen_ai.usage.input_tokens") == 112
    assert attrs.get("gen_ai.usage.output_tokens") == 8


@pytest.mark.parametrize("store_form", ["config", "store", "custom"])
def test_learning_store_adapter_policy(
    instrument_agno, span_exporter, store_form
):
    """Store-specific models override the learning machine's default adapter."""
    pytest.importorskip("agno.metrics")
    from agno.agent import RunOutput
    from agno.learn.config import UserProfileConfig
    from agno.learn.machine import LearningMachine
    from agno.learn.stores import UserProfileStore
    from agno.metrics import ModelType, accumulate_model_metrics
    from agno.models.openai.like import OpenAILike
    from tests.mock_model import message_metrics_cls

    adapter = OpenAILike(
        id="profile-model", provider="Anthropic", base_url="http://localhost:1"
    )
    default = OpenAILike(
        id="default-learning", provider="OpenAI", base_url="http://localhost:1"
    )
    config = UserProfileConfig(model=adapter)
    store = UserProfileStore(config=config)
    kwargs = (
        {"user_profile": config if store_form == "config" else store}
        if store_form != "custom"
        else {"custom_stores": {"profile": store}}
    )
    learning = LearningMachine(model=default, **kwargs)
    agent = Agent(
        name="profile-usage", model=MockModel(id="primary"), learning=learning
    )
    metrics = _run_metrics_cls()()
    response = ModelResponse(
        response_usage=message_metrics_cls()(
            input_tokens=112,
            output_tokens=8,
            cache_read_tokens=100,
            total_tokens=120,
        )
    )
    accumulate_model_metrics(
        response, adapter, ModelType.LEARNING_MODEL, metrics
    )
    with _patch_run(
        RunOutput(content="done", model_provider="OpenAI", metrics=metrics)
    ):
        agent.run("hello")
    attrs = _agent_spans(span_exporter.get_finished_spans())[0].attributes
    assert attrs.get("gen_ai.usage.input_tokens") == 112
    assert attrs.get("gen_ai.usage.output_tokens") == 8


def test_gemini_overridden_provider_cache_usage(
    instrument_agno, span_exporter
):
    """Actual Gemini usage parser reports inclusive prompt tokens."""
    pytest.importorskip("agno.metrics")
    from agno.agent import RunOutput
    from agno.metrics import ModelType, accumulate_model_metrics
    from agno.models.google.gemini import Gemini
    from google.genai.types import GenerateContentResponseUsageMetadata

    adapter = Gemini(id="gemini-2.5-flash", provider="Anthropic")
    usage = adapter._get_metrics(
        GenerateContentResponseUsageMetadata(
            prompt_token_count=1000,
            cached_content_token_count=800,
            candidates_token_count=8,
            thoughts_token_count=3,
        )
    )
    metrics = _run_metrics_cls()()
    accumulate_model_metrics(
        ModelResponse(response_usage=usage), adapter, ModelType.MODEL, metrics
    )
    agent = Agent(name="gemini-override", model=adapter)
    with _patch_run(
        RunOutput(content="done", model_provider="Anthropic", metrics=metrics)
    ):
        agent.run("hello")
    attrs = _agent_spans(span_exporter.get_finished_spans())[0].attributes
    assert attrs.get("gen_ai.usage.input_tokens") == 1000
    assert attrs.get("gen_ai.usage.output_tokens") == 11


@pytest.mark.parametrize("workflow", [False, True])
def test_run_metrics_are_only_recorded_on_agent_invocations(
    tracer_provider, span_exporter, workflow
) -> None:
    from opentelemetry.instrumentation.genai.agno.utils import (
        record_token_usage,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = (
        handler.workflow(name="workflow")
        if workflow
        else handler.invoke_local_agent(agent_name="agent")
    )
    record_token_usage(
        invocation, _run_metrics_cls()(input_tokens=7, output_tokens=3)
    )
    invocation.stop()

    span = span_exporter.get_finished_spans()[0]
    if workflow:
        assert "gen_ai.usage.input_tokens" not in span.attributes
        assert "gen_ai.usage.output_tokens" not in span.attributes
    else:
        assert span.attributes["gen_ai.usage.input_tokens"] == 7
        assert span.attributes["gen_ai.usage.output_tokens"] == 3
