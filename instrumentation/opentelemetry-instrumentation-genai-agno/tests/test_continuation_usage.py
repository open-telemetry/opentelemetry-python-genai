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
