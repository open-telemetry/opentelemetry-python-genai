# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Agno streaming instrumentation."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from agno.agent import Agent
from agno.models.response import ModelResponse
from agno.team import Team
from agno.tools.function import Function, FunctionCall
from tests.mock_model import MockModel, ScriptedModel

from opentelemetry.instrumentation.genai.agno.utils import _run_metrics_cls
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ErrorTypeValues
from opentelemetry.trace import INVALID_SPAN, get_current_span
from opentelemetry.trace.status import StatusCode


class LeaderModel(ScriptedModel):
    """A leader that runs out of responses, i.e. dies mid-delegation."""

    def _next(self) -> Any:
        if not self.responses:
            raise RuntimeError("the leader failed after delegating")
        return self.responses.pop(0)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._next()

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        yield self._next()


def _patch_agent_stream(side_effect):
    try:
        import agno.agent._run  # noqa: F401

        return patch("agno.agent._run.run_dispatch", side_effect=side_effect)
    except (ImportError, AttributeError):
        return patch.object(Agent, "_run_stream", side_effect=side_effect)


def _patch_agent_astream(side_effect):
    try:
        import agno.agent._run  # noqa: F401

        return patch("agno.agent._run.arun_dispatch", side_effect=side_effect)
    except (ImportError, AttributeError):
        return patch.object(Agent, "_arun_stream", side_effect=side_effect)


@contextlib.contextmanager
def _propagates(error: BaseException | None) -> Iterator[None]:
    if error is None:
        yield
        return
    with pytest.raises(type(error)) as excinfo:
        yield
    assert excinfo.value is error


def _assert_abandoned(span_exporter, name: str) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert span.name == name
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes.get(ErrorAttributes.ERROR_TYPE)
        == ErrorTypeValues.OTHER.value
    )


_RAISE_OR_BREAK = pytest.mark.parametrize(
    "caller_error", [True, False], ids=["raise", "break"]
)


def test_agent_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.run with stream=True emits an invoke_agent span."""
    agent = Agent(name="test-stream-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="chunk 1 ")
        yield ModelResponse(content="chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = agent.run("hello stream", stream=True)
        assert len(span_exporter.get_finished_spans()) == 0
        chunks = list(stream)
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-stream-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-stream-agent"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert output_messages[0]["parts"][0]["content"] == "chunk 1 chunk 2"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "mock-model"
    )


def test_agent_run_stream_does_not_extract_model_from_chunk(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that model from stream chunks is not used as a fallback."""
    from agno.agent import RunOutput

    agent = Agent(name="test-stream-model-agent", model=MockModel(id=None))

    def fake_stream(*args, **kwargs):
        yield RunOutput(content="chunk 1", model="streamed-chunk-model")
        yield RunOutput(content="chunk 2", model="streamed-chunk-model")

    with _patch_agent_stream(fake_stream):
        stream = agent.run("hello stream", stream=True)
        chunks = list(stream)
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL not in span.attributes


def test_agent_run_stream_content_capture_disabled(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.run with stream=True omits output content when content capture is off."""
    agent = Agent(
        name="test-stream-agent-no-content", model=MockModel(id="mock-model")
    )

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="chunk 1 ")
        yield ModelResponse(content="chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        chunks = list(agent.run("hello stream", stream=True))
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-stream-agent-no-content"
    assert span.status.status_code != StatusCode.ERROR
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_agent_run_stream_error_mid_iteration(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a stream-side error raised mid-iteration re-raises and marks span error."""
    agent = Agent(
        name="test-stream-agent-error", model=MockModel(id="mock-model")
    )

    def failing_stream(*args, **kwargs):
        yield "chunk 1"
        raise ConnectionError("stream connection dropped")

    with (
        _patch_agent_stream(failing_stream),
        pytest.raises(ConnectionError, match="stream connection dropped"),
    ):
        list(agent.run("hello stream", stream=True))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-stream-agent-error"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "ConnectionError"


def test_agent_run_stream_caller_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a caller error inside 'with closing(stream):' re-raises and ends the span without error."""
    agent = Agent(
        name="test-stream-agent-caller-error", model=MockModel(id="mock-model")
    )

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="chunk 1")
        yield ModelResponse(content="chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = agent.run("hello stream", stream=True)
        with (
            pytest.raises(RuntimeError, match="caller aborted stream"),
            contextlib.closing(stream),
        ):
            for _ in stream:
                raise RuntimeError("caller aborted stream")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-stream-agent-caller-error"
    assert span.status.status_code != StatusCode.ERROR
    assert "error.type" not in span.attributes


@_RAISE_OR_BREAK
def test_agent_run_stream_dropped_without_close(
    instrument_agno,
    span_exporter,
    caller_error: bool,
) -> None:
    agent = Agent(name="test-stream-agent-dropped", model=MockModel(id="m"))
    error = RuntimeError("caller abort") if caller_error else None

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="chunk 1")
        yield ModelResponse(content="chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = agent.run("hello stream", stream=True)
        with _propagates(error):
            for _ in stream:
                if error is not None:
                    raise error
                break

    assert not span_exporter.get_finished_spans()
    del stream
    gc.collect()

    _assert_abandoned(span_exporter, "invoke_agent test-stream-agent-dropped")
    assert get_current_span() is INVALID_SPAN


def test_agent_arun_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.arun with stream=True returns an AsyncIterator and emits invoke_agent span."""
    agent = Agent(
        name="test-async-stream-agent", model=MockModel(id="mock-model")
    )

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="async chunk 1 ")
        yield ModelResponse(content="async chunk 2")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = agent.arun("hello async stream", stream=True)
            assert len(span_exporter.get_finished_spans()) == 0
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert len(chunks) == 2

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-stream-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-async-stream-agent"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert (
        output_messages[0]["parts"][0]["content"]
        == "async chunk 1 async chunk 2"
    )


def test_agent_arun_stream_content_capture_disabled(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.arun with stream=True omits output content when content capture is off."""
    agent = Agent(
        name="test-async-stream-agent-no-content",
        model=MockModel(id="mock-model"),
    )

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="async chunk 1 ")
        yield ModelResponse(content="async chunk 2")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            async for _ in agent.arun("hello async stream", stream=True):
                pass

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-stream-agent-no-content"
    assert span.status.status_code != StatusCode.ERROR
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_agent_arun_stream_error_mid_iteration(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an async stream-side error mid-iteration re-raises and marks span error."""
    agent = Agent(
        name="test-async-stream-error", model=MockModel(id="mock-model")
    )

    async def failing_astream(*args, **kwargs):
        yield "chunk 1"
        raise ConnectionError("async stream dropped")

    async def _run() -> None:
        with (
            _patch_agent_astream(failing_astream),
            pytest.raises(ConnectionError, match="async stream dropped"),
        ):
            async for _ in agent.arun("hello async stream", stream=True):
                pass

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-stream-error"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "ConnectionError"


def test_agent_arun_stream_caller_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a caller error inside 'async with aclosing(stream):' re-raises and ends the span without error."""
    agent = Agent(
        name="test-async-stream-caller-error",
        model=MockModel(id="mock-model"),
    )

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="chunk 1")
        yield ModelResponse(content="chunk 2")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = agent.arun("hello async stream", stream=True)
            with (
                pytest.raises(RuntimeError, match="async caller abort"),
            ):
                async with contextlib.aclosing(stream):
                    async for _ in stream:
                        raise RuntimeError("async caller abort")

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-stream-caller-error"
    assert span.status.status_code != StatusCode.ERROR
    assert "error.type" not in span.attributes


@_RAISE_OR_BREAK
def test_agent_arun_stream_dropped_without_close(
    instrument_agno,
    span_exporter,
    caller_error: bool,
) -> None:
    agent = Agent(name="test-astream-agent-dropped", model=MockModel(id="m"))
    error = RuntimeError("caller abort") if caller_error else None

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="chunk 1")
        yield ModelResponse(content="chunk 2")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = agent.arun("hello async stream", stream=True)
            with _propagates(error):
                async for _ in stream:
                    if error is not None:
                        raise error
                    break

        assert not span_exporter.get_finished_spans()
        del stream
        gc.collect()
        assert get_current_span() is INVALID_SPAN

    asyncio.run(_run())

    _assert_abandoned(span_exporter, "invoke_agent test-astream-agent-dropped")


def test_team_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Team.run with stream=True emits an invoke_agent span."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-stream-team",
        members=[member],
        model=MockModel(id="mock-model"),
    )

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="team chunk 1 ")
        yield ModelResponse(content="team chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = team.run("hello team stream", stream=True)
        assert len(span_exporter.get_finished_spans()) == 0
        chunks = list(stream)
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-stream-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-stream-team"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert (
        output_messages[0]["parts"][0]["content"]
        == "team chunk 1 team chunk 2"
    )


def test_team_arun_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Team.arun with stream=True emits an invoke_agent span."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-async-stream-team",
        members=[member],
        model=MockModel(id="mock-model"),
    )

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="async team chunk 1 ")
        yield ModelResponse(content="async team chunk 2")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = team.arun("hello async team stream", stream=True)
            assert len(span_exporter.get_finished_spans()) == 0
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert len(chunks) == 2

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-stream-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-async-stream-team"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert (
        output_messages[0]["parts"][0]["content"]
        == "async team chunk 1 async team chunk 2"
    )


def test_workflow_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.run with stream=True emits an invoke_workflow span."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "step1 stream output"

    workflow = Workflow(name="test-stream-workflow", steps=[step1])

    stream = workflow.run("test input", stream=True)
    assert len(span_exporter.get_finished_spans()) == 0
    chunks = list(stream)
    assert len(chunks) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-stream-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-stream-workflow"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert output_messages[0]["parts"][0]["content"] == "step1 stream output"


def test_workflow_run_stream_caller_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a Workflow caller error inside 'with closing(stream):' re-raises and ends the span without error."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "step1 output"

    workflow = Workflow(name="test-stream-wf-caller-error", steps=[step1])
    stream = workflow.run("test input", stream=True)

    with (
        pytest.raises(RuntimeError, match="wf caller abort"),
        contextlib.closing(stream),
    ):
        for _ in stream:
            raise RuntimeError("wf caller abort")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-stream-wf-caller-error"
    assert span.status.status_code != StatusCode.ERROR
    assert "error.type" not in span.attributes


@_RAISE_OR_BREAK
def test_workflow_run_stream_dropped_without_close(
    instrument_agno,
    span_exporter,
    caller_error: bool,
) -> None:
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "step1 output"

    workflow = Workflow(name="test-stream-wf-dropped", steps=[step1])
    error = RuntimeError("wf caller abort") if caller_error else None

    stream = workflow.run("test input", stream=True)
    with _propagates(error):
        for _ in stream:
            if error is not None:
                raise error
            break

    assert not span_exporter.get_finished_spans()
    del stream
    gc.collect()

    _assert_abandoned(span_exporter, "invoke_workflow test-stream-wf-dropped")
    assert get_current_span() is INVALID_SPAN


def test_workflow_run_stream_error_mid_iteration(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that stream-side error mid-iteration for Workflow re-raises and marks error."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def failing_stream(*args, **kwargs):
        yield "wf chunk 1"
        raise ConnectionError("wf step connection dropped")

    workflow = Workflow(name="test-stream-wf-error", steps=[])

    with (
        patch.object(Workflow, "_execute_stream", side_effect=failing_stream),
        pytest.raises(ConnectionError, match="wf step connection dropped"),
    ):
        list(workflow.run("test input", stream=True))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-stream-wf-error"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "ConnectionError"


def test_workflow_arun_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.arun with stream=True emits an invoke_workflow span."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "async step1 output"

    workflow = Workflow(name="test-async-stream-workflow", steps=[step1])

    async def _run() -> None:
        stream = workflow.arun("test input", stream=True)
        if inspect.isawaitable(stream):
            stream = await stream
        assert len(span_exporter.get_finished_spans()) == 0
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        assert len(chunks) > 0

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-stream-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-async-stream-workflow"
    )
    assert span.status.status_code != StatusCode.ERROR

    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert output_messages[0]["parts"][0]["content"] == "async step1 output"


def test_workflow_arun_stream_caller_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a Workflow caller error inside 'async with aclosing(stream):' re-raises and ends the span without error."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "async step1 output"

    workflow = Workflow(
        name="test-async-stream-wf-caller-error", steps=[step1]
    )

    async def _run() -> None:
        stream = workflow.arun("test input", stream=True)
        if inspect.isawaitable(stream):
            stream = await stream
        with pytest.raises(RuntimeError, match="async wf caller abort"):
            async with contextlib.aclosing(stream):
                async for _ in stream:
                    raise RuntimeError("async wf caller abort")

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-stream-wf-caller-error"
    assert span.status.status_code != StatusCode.ERROR
    assert "error.type" not in span.attributes


@_RAISE_OR_BREAK
def test_workflow_arun_stream_dropped_without_close(
    instrument_agno,
    span_exporter,
    caller_error: bool,
) -> None:
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    def step1(step_input):
        return "async step1 output"

    workflow = Workflow(name="test-astream-wf-dropped", steps=[step1])
    error = RuntimeError("async wf caller abort") if caller_error else None

    async def _run() -> None:
        stream = workflow.arun("test input", stream=True)
        if inspect.isawaitable(stream):
            stream = await stream
        with _propagates(error):
            async for _ in stream:
                if error is not None:
                    raise error
                break

        assert not span_exporter.get_finished_spans()
        del stream
        gc.collect()
        assert get_current_span() is INVALID_SPAN

    asyncio.run(_run())

    _assert_abandoned(span_exporter, "invoke_workflow test-astream-wf-dropped")


def test_workflow_arun_stream_error_mid_iteration(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that async stream-side error for Workflow re-raises and marks error."""
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    async def failing_astream(*args, **kwargs):
        yield "async wf chunk 1"
        raise ConnectionError("async wf connection dropped")

    workflow = Workflow(name="test-async-stream-wf-error", steps=[])

    async def _run() -> None:
        with (
            patch.object(
                Workflow, "_aexecute_stream", side_effect=failing_astream
            ),
            pytest.raises(
                ConnectionError, match="async wf connection dropped"
            ),
        ):
            stream = workflow.arun("test input", stream=True)
            if inspect.isawaitable(stream):
                stream = await stream
            async for _ in stream:
                pass

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-stream-wf-error"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "ConnectionError"


def test_agent_run_stream_structured_pydantic_output(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.run with stream=True serializes Pydantic model chunk content as JSON."""
    import json
    from dataclasses import dataclass

    from pydantic import BaseModel

    class MovieOutput(BaseModel):
        title: str
        year: int

    @dataclass
    class FakeCompletedChunk:
        content: MovieOutput
        event: str = "RunCompletedEvent"

    agent = Agent(
        name="test-stream-pydantic-agent", model=MockModel(id="mock-model")
    )

    def fake_stream(*args, **kwargs):
        yield "chunk delta"
        yield FakeCompletedChunk(
            content=MovieOutput(title="Inception", year=2010)
        )

    with _patch_agent_stream(fake_stream):
        chunks = list(agent.run("tell me about inception", stream=True))
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    content_str = output_messages[0]["parts"][0]["content"]
    assert json.loads(content_str) == {
        "title": "Inception",
        "year": 2010,
    }


def test_agent_stream_tool_completed_event_preserves_final_content(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that intermediate tool completed events do not overwrite final content."""
    from agno.agent import (
        RunCompletedEvent,
        RunContentEvent,
        ToolCallCompletedEvent,
    )

    agent = Agent(name="test-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield ToolCallCompletedEvent(content="tool output")
        yield RunContentEvent(content="final answer")
        yield RunCompletedEvent()

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello", stream=True))

    span = span_exporter.get_finished_spans()[0]
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "final answer"},),
            "finish_reason": "stop",
        },
    )


def test_agent_stream_no_llm_client_metrics(
    instrument_agno, metric_reader
) -> None:
    """Test that agent stream wrappers do not emit client LLM chunk metrics."""
    agent = Agent(name="test-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="chunk 1")
        yield ModelResponse(content="chunk 2")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        list(agent.run("hello", stream=True))

    metric_names = [
        m.name
        for rm in metric_reader.get_metrics_data().resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    ]
    assert "gen_ai.client.inference.time_to_first_chunk" not in metric_names
    assert "gen_ai.client.inference.time_per_output_chunk" not in metric_names


def test_agent_stream_keeps_the_run_provider_for_completion_usage(
    instrument_agno, span_exporter
) -> None:
    """The completion event's usage is normalized with the run's provider.

    ``RunCompletedEvent`` carries the metrics but not ``model_provider``; that
    is on ``RunStartedEvent``, so the wrapper has to carry it across chunks.
    """
    from agno.agent import RunCompletedEvent, RunStartedEvent

    metrics_cls = _run_metrics_cls()
    agent = Agent(name="test-provider-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield RunStartedEvent(model_provider="Anthropic")
        yield RunCompletedEvent(
            metrics=metrics_cls(
                input_tokens=12, cache_read_tokens=1040, output_tokens=8
            )
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello", stream=True))

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 1052


def test_agent_stream_keeps_the_leader_provider_when_a_member_starts(
    instrument_agno, span_exporter
) -> None:
    """A nested member's start event must not hijack the leader's provider.

    Team streams forward member events; with the provider held as a single
    value, a member starting on a different provider replaced it and the
    leader's completion was then normalized with the wrong one.
    """
    from agno.agent import RunCompletedEvent, RunStartedEvent

    metrics_cls = _run_metrics_cls()
    agent = Agent(name="test-nested-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield RunStartedEvent(run_id="leader", model_provider="Anthropic")
        yield RunStartedEvent(
            run_id="member",
            parent_run_id="leader",
            model_provider="OpenAI",
        )
        yield RunCompletedEvent(
            run_id="leader",
            metrics=metrics_cls(
                input_tokens=12, cache_read_tokens=1000, output_tokens=5
            ),
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello", stream=True))

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 1012


def test_agent_stream_records_a_zero_output_count(
    instrument_agno, span_exporter
) -> None:
    """A run that reports no output tokens reports zero, not nothing."""
    from agno.agent import RunCompletedEvent

    metrics_cls = _run_metrics_cls()
    agent = Agent(name="test-zero-agent", model=MockModel(id="mock-model"))

    def fake_stream(*args, **kwargs):
        yield RunCompletedEvent(
            metrics=metrics_cls(input_tokens=12, output_tokens=0)
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello", stream=True))

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0


def test_agent_stream_normalizes_each_model_in_a_mixed_run(
    instrument_agno, span_exporter
) -> None:
    """Token usage is normalized per model, using each model's own provider.

    ``RunMetrics.input_tokens`` sums every model in the run while
    ``model_provider`` names only the primary one, so folding the aggregate
    with that single provider double counts a cached OpenAI prompt.
    """
    pytest.importorskip("agno.metrics")
    from agno.agent import RunCompletedEvent, RunStartedEvent
    from agno.metrics import ModelMetrics

    metrics_cls = _run_metrics_cls()
    agent = Agent(name="test-mixed-agent", model=MockModel(id="mock-model"))
    details = {
        "model": [
            ModelMetrics(
                provider="Anthropic",
                input_tokens=12,
                cache_read_tokens=1000,
                output_tokens=5,
            ),
            ModelMetrics(
                provider="OpenAI",
                input_tokens=1000,
                cache_read_tokens=800,
                output_tokens=5,
            ),
        ]
    }

    def fake_stream(*args, **kwargs):
        yield RunStartedEvent(model_provider="Anthropic")
        yield RunCompletedEvent(
            metrics=metrics_cls(
                input_tokens=1012,
                cache_read_tokens=1800,
                output_tokens=10,
                details=details,
            )
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello", stream=True))

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 2012
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 10


def test_workflow_stream_step_completed_event_preserves_final_content(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that intermediate step completed events do not overwrite workflow final content."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.run.workflow import StepCompletedEvent, WorkflowCompletedEvent
    from agno.workflow.workflow import Workflow

    workflow = Workflow(name="test-workflow-step-completed", steps=[])

    def fake_stream(*args, **kwargs):
        yield StepCompletedEvent(content="step output")
        yield WorkflowCompletedEvent(content="final workflow output")

    with patch.object(Workflow, "_execute_stream", side_effect=fake_stream):
        list(workflow.run("test", stream=True))

    span = span_exporter.get_finished_spans()[0]
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": "final workflow output"},),
            "finish_reason": "stop",
        },
    )


def test_agent_continue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.continue_run with stream=True emits a properly finalized span."""
    agent = Agent(
        name="test-stream-cont-agent",
        model=MockModel(id="mock-model"),
        session_id="sess-stream-cont",
    )
    mock_run_output = ModelResponse(content="Initial")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = agent.run("initial")

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="continued ")
        yield ModelResponse(content="stream")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        kwargs = (
            {"input": "stream please"}
            if "input" in inspect.signature(Agent.continue_run).parameters
            else {}
        )
        stream = agent.continue_run(run_res, stream=True, **kwargs)
        assert len(span_exporter.get_finished_spans()) == 1
        chunks = list(stream)
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[1]
    assert span.name == "invoke_agent test-stream-cont-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "sess-stream-cont"
    )
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert output_messages[0]["parts"][0]["content"] == "continued stream"


def test_agent_acontinue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.acontinue_run with stream=True emits a properly finalized span."""
    agent = Agent(
        name="test-async-stream-cont-agent",
        model=MockModel(id="mock-model"),
        session_id="sess-async-stream-cont",
    )
    mock_run_output = ModelResponse(content="Initial")

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="async continued ")
        yield ModelResponse(content="stream")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_run_output
        ):
            run_res = await agent.arun("initial async")
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            kwargs = (
                {"input": "stream async please"}
                if "input" in inspect.signature(Agent.acontinue_run).parameters
                else {}
            )
            stream = agent.acontinue_run(run_res, stream=True, **kwargs)
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert len(chunks) == 2

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[1]
    assert span.name == "invoke_agent test-async-stream-cont-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "sess-async-stream-cont"
    )
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert (
        output_messages[0]["parts"][0]["content"] == "async continued stream"
    )


def test_team_continue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Team.continue_run with stream=True emits an invoke_agent span."""
    if not hasattr(Team, "continue_run"):
        pytest.skip(
            "Team.continue_run is not supported in this version of agno"
        )

    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-stream-cont-team",
        members=[member],
        model=MockModel(id="mock-model"),
        session_id="sess-stream-cont-team",
    )
    mock_run_output = ModelResponse(content="Initial")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = team.run("initial")

    def fake_stream(*args, **kwargs):
        yield ModelResponse(content="team cont ")
        yield ModelResponse(content="stream")

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = team.continue_run(run_res, stream=True)
        assert len(span_exporter.get_finished_spans()) == 1
        chunks = list(stream)
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[1]
    assert span.name == "invoke_agent test-stream-cont-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "sess-stream-cont-team"
    )
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert output_messages[0]["parts"][0]["content"] == "team cont stream"


def test_team_acontinue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Team.acontinue_run with stream=True emits an invoke_agent span."""
    if not hasattr(Team, "acontinue_run"):
        pytest.skip(
            "Team.acontinue_run is not supported in this version of agno"
        )

    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-async-stream-cont-team",
        members=[member],
        model=MockModel(id="mock-model"),
        session_id="sess-async-stream-cont-team",
    )
    mock_run_output = ModelResponse(content="Initial")

    async def fake_astream(*args, **kwargs):
        yield ModelResponse(content="async team cont ")
        yield ModelResponse(content="stream")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_run_output
        ):
            run_res = await team.arun("initial async")
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = team.acontinue_run(run_res, stream=True)
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert len(chunks) == 2

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[1]
    assert span.name == "invoke_agent test-async-stream-cont-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "sess-async-stream-cont-team"
    )
    output_messages = span.attributes.get(
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    assert (
        output_messages[0]["parts"][0]["content"] == "async team cont stream"
    )


def test_workflow_continue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.continue_run with stream=True emits a properly finalized span."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "continue_run"):
        pytest.skip(
            "Workflow.continue_run is not supported in this version of agno"
        )

    from unittest.mock import MagicMock

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-cont-stream-workflow",
        steps=[],
        session_id="wf-stream-cont",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-stream-cont",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow continued",
        step_requirements=[],
    )

    def fake_stream(*args, **kwargs):
        yield MagicMock()

    with (
        patch.object(Workflow, "get_session", return_value=MagicMock()),
        patch.object(
            Workflow, "_continue_execute_stream", side_effect=fake_stream
        ),
    ):
        stream = workflow.continue_run(
            run_response=mock_wf_output, stream=True
        )
        assert len(span_exporter.get_finished_spans()) == 0
        chunks = list(stream)
        assert len(chunks) == 1

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-cont-stream-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "wf-stream-cont"
    )


def test_workflow_acontinue_run_stream_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.acontinue_run with stream=True emits a properly finalized span."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "acontinue_run"):
        pytest.skip(
            "Workflow.acontinue_run is not supported in this version of agno"
        )

    from unittest.mock import AsyncMock, MagicMock

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-async-cont-stream-workflow",
        steps=[],
        session_id="wf-async-stream-cont",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-async-stream-cont",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow async continued",
        step_requirements=[],
    )

    async def fake_astream(*args, **kwargs):
        yield MagicMock()

    async def _run() -> None:
        with (
            patch.object(
                Workflow,
                "aget_session",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ),
            patch.object(
                Workflow,
                "_acontinue_execute_stream",
                side_effect=fake_astream,
            ),
        ):
            stream = await workflow.acontinue_run(
                run_response=mock_wf_output, stream=True
            )
            assert len(span_exporter.get_finished_spans()) == 0
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert len(chunks) == 1

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-cont-stream-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "wf-async-stream-cont"
    )


def test_agent_stream_empty_session_id_not_set() -> None:
    """Test that an empty session_id on a stream chunk does not set gen_ai.conversation.id."""
    from unittest.mock import MagicMock

    from opentelemetry.instrumentation.genai.agno.stream import (
        _AgentStreamMixin,
    )

    mixin = _AgentStreamMixin()
    mixin._self_agent_invocation = MagicMock()
    mixin._self_agent_invocation.conversation_id = None
    mixin._self_capture_content = False

    class FakeChunk:
        session_id = ""
        event = ""

    mixin._process_chunk(FakeChunk())
    assert mixin._self_agent_invocation.conversation_id is None

    FakeChunk.session_id = "sess-123"
    mixin._process_chunk(FakeChunk())
    assert mixin._self_agent_invocation.conversation_id == "sess-123"


def test_workflow_stream_empty_session_id_not_set() -> None:
    """Test that an empty session_id on a workflow stream chunk does not set gen_ai.conversation.id."""
    from unittest.mock import MagicMock

    from opentelemetry.instrumentation.genai.agno.stream import (
        _WorkflowStreamMixin,
    )

    mixin = _WorkflowStreamMixin()
    mixin._self_workflow_invocation = MagicMock()
    mixin._self_workflow_invocation.conversation_id = None
    mixin._self_capture_content = False

    class FakeChunk:
        session_id = ""
        event = ""

    mixin._process_chunk(FakeChunk())
    assert mixin._self_workflow_invocation.conversation_id is None

    FakeChunk.session_id = "wf-sess-456"
    mixin._process_chunk(FakeChunk())
    assert mixin._self_workflow_invocation.conversation_id == "wf-sess-456"


def _tool_call() -> FunctionCall:
    def sample_tool(x: int) -> int:
        """Double a number."""
        return x * 2

    return FunctionCall(
        function=Function.from_callable(sample_tool), arguments={"x": 1}
    )


def _assert_scoped(
    span_exporter,
    seen: list[int],
    parent_name: str,
    *,
    expected_agent_name: str | None = None,
) -> None:
    spans = span_exporter.get_finished_spans()
    (parent,) = [s for s in spans if s.name == parent_name]
    tools = [s for s in spans if s.name == "execute_tool sample_tool"]
    assert len(tools) == 2
    assert seen == [parent.context.span_id] * 2
    for tool in tools:
        assert tool.parent.span_id == parent.context.span_id
        if expected_agent_name is None:
            assert GenAIAttributes.GEN_AI_AGENT_NAME not in tool.attributes
        else:
            assert (
                tool.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
                == expected_agent_name
            )
            assert isinstance(
                tool.attributes[GenAIAttributes.GEN_AI_AGENT_NAME], str
            )


def test_agent_run_stream_is_current_only_while_read(
    instrument_agno, span_exporter
) -> None:
    """Tool spans nest under invoke_agent; caller code between chunks doesn't."""
    agent = Agent(name="scoped-agent", model=MockModel(id="mock-model"))
    seen: list[int] = []

    def fake_stream(*args, **kwargs):
        for text in ("chunk 1", "chunk 2"):
            seen.append(get_current_span().get_span_context().span_id)
            _tool_call().execute()
            yield ModelResponse(content=text)

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        stream = agent.run("hello", stream=True)
        assert get_current_span() is INVALID_SPAN
        for _ in stream:
            assert get_current_span() is INVALID_SPAN

    _assert_scoped(
        span_exporter,
        seen,
        "invoke_agent scoped-agent",
        expected_agent_name="scoped-agent",
    )


def test_agent_arun_stream_is_current_only_while_read(
    instrument_agno, span_exporter
) -> None:
    agent = Agent(name="scoped-async-agent", model=MockModel(id="mock-model"))
    seen: list[int] = []

    async def fake_astream(*args, **kwargs):
        for text in ("chunk 1", "chunk 2"):
            seen.append(get_current_span().get_span_context().span_id)
            await _tool_call().aexecute()
            yield ModelResponse(content=text)

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse_stream", side_effect=fake_astream
        ):
            stream = agent.arun("hello", stream=True)
            assert get_current_span() is INVALID_SPAN
            async for _ in stream:
                assert get_current_span() is INVALID_SPAN

    asyncio.run(_run())

    _assert_scoped(
        span_exporter,
        seen,
        "invoke_agent scoped-async-agent",
        expected_agent_name="scoped-async-agent",
    )


def test_unnamed_agent_run_stream_omits_tool_agent_name(
    instrument_agno, span_exporter
) -> None:
    """Unnamed Agent omits gen_ai.agent.name on nested execute_tool spans."""
    agent = Agent(name=None, model=MockModel(id="mock-model"))
    seen: list[int] = []

    def fake_stream(*args, **kwargs):
        for text in ("chunk 1", "chunk 2"):
            seen.append(get_current_span().get_span_context().span_id)
            _tool_call().execute()
            yield ModelResponse(content=text)

    with patch(
        "agno.models.base.Model.response_stream", side_effect=fake_stream
    ):
        for _ in agent.run("hello", stream=True):
            pass

    _assert_scoped(
        span_exporter, seen, "invoke_agent", expected_agent_name=None
    )


def test_workflow_run_stream_is_current_only_while_read(
    instrument_agno, span_exporter
) -> None:
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    seen: list[int] = []

    def step(step_input):
        seen.append(get_current_span().get_span_context().span_id)
        _tool_call().execute()
        return "step output"

    workflow = Workflow(name="scoped-workflow", steps=[step, step])
    stream = workflow.run("hello", stream=True)
    assert get_current_span() is INVALID_SPAN
    for _ in stream:
        assert get_current_span() is INVALID_SPAN

    _assert_scoped(
        span_exporter,
        seen,
        "invoke_workflow scoped-workflow",
        expected_agent_name="scoped-workflow",
    )


class _Pending:
    def __await__(self):
        yield


def test_tool_aexecute_closed_while_tool_is_pending_fails_the_span(
    instrument_agno, span_exporter
) -> None:
    async def sample_tool(x: int) -> int:
        """Double a number."""
        await _Pending()
        return x * 2

    call = FunctionCall(
        function=Function.from_callable(sample_tool), arguments={"x": 1}
    )
    coro = call.aexecute()
    coro.send(None)
    coro.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "GeneratorExit"


def test_agent_run_stream_records_usage_from_completed_event(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that stream usage includes cached prompt tokens (Anthropic)."""
    from dataclasses import dataclass

    RunMetrics = _run_metrics_cls()

    @dataclass
    class FakeCompletedChunk:
        content: str = "done"
        event: str = "RunCompletedEvent"
        metrics: RunMetrics | None = None
        model_provider: str | None = "Anthropic"

    agent = Agent(
        name="test-stream-usage-agent", model=MockModel(id="mock-model")
    )

    def fake_stream(*args, **kwargs):
        yield "chunk delta"
        yield FakeCompletedChunk(
            metrics=RunMetrics(
                input_tokens=12,
                output_tokens=3,
                cache_read_tokens=1000,
                cache_write_tokens=40,
            )
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello stream", stream=True))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 1052
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 3


def test_agent_run_stream_does_not_double_count_openai_cached_tokens(
    instrument_agno,
    span_exporter,
) -> None:
    """OpenAI stream usage already counts the cached part in input_tokens."""
    from dataclasses import dataclass

    RunMetrics = _run_metrics_cls()

    @dataclass
    class FakeCompletedChunk:
        content: str = "done"
        event: str = "RunCompletedEvent"
        metrics: RunMetrics | None = None
        model_provider: str | None = "OpenAI"

    agent = Agent(
        name="test-stream-usage-agent", model=MockModel(id="mock-model")
    )

    def fake_stream(*args, **kwargs):
        yield FakeCompletedChunk(
            metrics=RunMetrics(
                input_tokens=1000,
                output_tokens=3,
                cache_read_tokens=800,
            )
        )

    with _patch_agent_stream(fake_stream):
        list(agent.run("hello stream", stream=True))

    span = span_exporter.get_finished_spans()[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 1000
    )


def test_agent_arun_stream_keeps_the_run_provider(
    instrument_agno,
    span_exporter,
) -> None:
    """The async stream wrapper normalizes usage with the run's provider."""
    from agno.agent import RunCompletedEvent, RunStartedEvent

    metrics_cls = _run_metrics_cls()
    agent = Agent(
        name="test-async-provider-agent", model=MockModel(id="mock-model")
    )

    async def fake_astream(*args, **kwargs):
        yield RunStartedEvent(model_provider="Anthropic")
        yield RunCompletedEvent(
            metrics=metrics_cls(
                input_tokens=12, cache_read_tokens=1040, output_tokens=8
            )
        )

    async def _run() -> None:
        with _patch_agent_astream(fake_astream):
            async for _ in agent.arun("hello", stream=True):
                pass

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    input_tokens = spans[0].attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    assert input_tokens == 1052
    assert isinstance(input_tokens, int)


def _team_with_a_delegating_leader(
    fail_after_delegation: bool = False,
) -> Team:
    """A Team whose leader delegates once, then answers or dies.

    The delegation makes agno forward the member's own events — including the
    member's ``RunCompleted`` and its metrics — on the team's stream.
    """
    from tests.mock_model import message_metrics_cls

    metrics_cls = message_metrics_cls()
    delegate = ModelResponse(
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "delegate_task_to_member",
                    "arguments": json.dumps(
                        {"member_id": "researcher", "task": "find the answer"}
                    ),
                },
            }
        ],
        response_usage=metrics_cls(
            input_tokens=5, output_tokens=1, total_tokens=6
        ),
    )
    answer = ModelResponse(
        content="the team answer",
        response_usage=metrics_cls(
            input_tokens=7, output_tokens=2, total_tokens=9
        ),
    )
    member_answer = ModelResponse(
        content="the member answer",
        response_usage=metrics_cls(
            input_tokens=11, output_tokens=3, total_tokens=14
        ),
    )

    member = Agent(
        name="researcher",
        model=ScriptedModel(
            [member_answer], provider="OpenAI", model_id="gpt-x"
        ),
    )
    leader_responses = (
        [delegate] if fail_after_delegation else [delegate, answer]
    )
    return Team(
        name="crew",
        members=[member],
        model=LeaderModel(leader_responses, provider="Anthropic"),
    )


def _team_usage(spans: Any) -> dict[str, tuple[Any, Any]]:
    return {
        span.name: (
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS),
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS),
        )
        for span in spans
    }


def test_team_stream_keeps_member_usage_on_the_member_span(
    instrument_agno,
    span_exporter,
) -> None:
    """A Team stream forwards member events; their usage is the member's own."""
    team = _team_with_a_delegating_leader()
    try:
        list(team.run("do the task", stream=True, stream_events=True))
    except AttributeError:
        pytest.skip("this agno does not expose delegate_task_to_member")

    usage = _team_usage(span_exporter.get_finished_spans())
    # The leader made two calls (5 + 1 and 7 + 2) and the member its own (11 + 3).
    assert usage["invoke_agent crew"] == (12, 3)
    assert usage["invoke_agent researcher"] == (11, 3)


def test_team_stream_without_a_team_completion_records_no_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """A member's completion must not stand in for the team's usage.

    agno forwards member events, so a stream that ends before the team's own
    completion would otherwise leave the member's counts on the team span.
    """
    team = _team_with_a_delegating_leader(fail_after_delegation=True)
    try:
        list(team.run("do the task", stream=True, stream_events=True))
    except AttributeError:
        pytest.skip("this agno does not expose delegate_task_to_member")
    except RuntimeError:
        pass

    usage = _team_usage(span_exporter.get_finished_spans())
    assert usage["invoke_agent researcher"] == (11, 3)
    assert usage["invoke_agent crew"] == (None, None)


def test_continue_run_stream_records_the_added_usage_once(
    instrument_agno,
    span_exporter,
) -> None:
    """A resumed stream records what the continuation used, with its cache."""
    from tests.mock_model import ScriptedModel, message_metrics_cls

    metrics_cls = message_metrics_cls()
    paused = ModelResponse(
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "arguments": json.dumps({"order_id": "1"}),
                },
            }
        ],
        response_usage=metrics_cls(
            input_tokens=6,
            output_tokens=2,
            total_tokens=8,
            cache_read_tokens=1000,
        ),
    )
    resumed = ModelResponse(
        content="delivered yesterday",
        response_usage=metrics_cls(
            input_tokens=12,
            output_tokens=1,
            total_tokens=13,
            cache_read_tokens=1000,
        ),
    )
    agent = Agent(
        name="stream-support",
        model=ScriptedModel([paused, resumed]),
        tools=[_external_lookup_tool()],
        session_id="stream-session",
    )

    first = agent.run("where is order 1?")
    awaiting = list(getattr(first, "tools_awaiting_external_execution", ()))
    if not awaiting:
        pytest.skip("this agno does not pause the run on an external tool")
    awaiting[0].result = "delivered yesterday"
    list(
        agent.continue_run(run_response=first, stream=True, stream_events=True)
    )

    finished = span_exporter.get_finished_spans()
    spans = [
        span for span in finished if span.name.startswith("invoke_agent ")
    ]
    assert len(spans) == 2
    resumed_input = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ]
    resumed_output = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ]
    # 12 uncached + 1,000 cached prompt tokens, 1 output: the continuation's own.
    assert (resumed_input, resumed_output) == (1012, 1)


def test_resumed_stream_without_a_provider_uses_the_runs_provider(
    instrument_agno,
    span_exporter,
) -> None:
    """A resumed stream that names no provider still counts cached tokens.

    agno 2.3.9 reports ``RunContinued`` on a resumed stream and neither that
    event nor ``RunCompleted`` carries a provider, so the wrapper has to supply
    the run's own.
    """
    from agno.agent import RunCompletedEvent, RunContinuedEvent
    from tests.mock_model import ScriptedModel

    metrics_cls = _run_metrics_cls()
    agent = Agent(
        name="resumed-stream",
        model=ScriptedModel([], provider="Anthropic"),
        session_id="resumed-session",
    )

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        yield RunContinuedEvent(run_id="run-continued")
        yield RunCompletedEvent(
            run_id="run-continued",
            metrics=metrics_cls(
                input_tokens=12, output_tokens=1, cache_read_tokens=1000
            ),
        )

    import agno.agent

    dispatch_target = (
        "agno.agent._run.continue_run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.Agent._continue_run_stream"
    )
    from agno.agent import RunOutput

    # The paused run is handed over, so the wrapper has a baseline; this one
    # carries no metrics, so the continuation's own counts are recorded as the
    # stream reports them and the provider is what the assertion is about.
    paused = RunOutput(run_id="run-continued", session_id="resumed-session")
    with patch(dispatch_target, side_effect=dispatch):
        list(
            agent.continue_run(
                run_response=paused,
                stream=True,
                stream_events=True,
                session_id="resumed-session",
            )
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    input_tokens = spans[0].attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    assert input_tokens == 1012


def _external_lookup_tool() -> Any:
    """A tool agno cannot run itself, so the run pauses for the caller."""
    from agno.tools import tool

    @tool(external_execution=True)
    def lookup_order(order_id: str) -> str:
        """Look up the delivery status of an order."""
        raise AssertionError("the caller runs this tool outside agno")

    return lookup_order


def _nested_team_that_fails_before_its_own_completion() -> Team:
    """An outer Team that delegates to an inner Team, then dies.

    The inner team completes and its ``TeamRunCompleted`` is forwarded on the
    outer stream with the inner team's run id; the outer team's own completion
    never arrives.
    """
    from tests.mock_model import message_metrics_cls

    metrics_cls = message_metrics_cls()

    def answer(content: str, input_tokens: int, output_tokens: int) -> Any:
        return ModelResponse(
            content=content,
            response_usage=metrics_cls(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    def delegate(member_id: str, call_id: str, input_tokens: int) -> Any:
        return ModelResponse(
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "delegate_task_to_member",
                        "arguments": json.dumps(
                            {"member_id": member_id, "task": "do the task"}
                        ),
                    },
                }
            ],
            response_usage=metrics_cls(
                input_tokens=input_tokens, output_tokens=1, total_tokens=1
            ),
        )

    worker = Agent(
        name="researcher",
        model=ScriptedModel(
            [answer("the answer", 11, 3)], provider="OpenAI", model_id="gpt-x"
        ),
    )
    inner = Team(
        name="subteam",
        members=[worker],
        model=LeaderModel(
            [delegate("researcher", "call_2", 5), answer("inner", 7, 2)],
            provider="Anthropic",
        ),
    )
    return Team(
        name="crew",
        members=[inner],
        model=LeaderModel(
            [delegate("subteam", "call_1", 3)], provider="Anthropic"
        ),
    )


def test_resumed_team_stream_keeps_ownership_with_a_nested_team(
    instrument_agno,
    span_exporter,
) -> None:
    """A resumed Team stream names its run before a nested team starts."""
    if not hasattr(Team, "continue_run"):
        pytest.skip(
            "Team.continue_run is not supported in this version of agno"
        )
    team_run_mod = pytest.importorskip("agno.run.team")
    if not hasattr(team_run_mod, "RunContinuedEvent"):
        pytest.skip("this agno does not report a continued team stream")
    import agno.team._run  # noqa: F401
    from agno.run.team import (
        RunCompletedEvent,
        RunContinuedEvent,
        RunStartedEvent,
        TeamRunOutput,
    )
    from tests.mock_model import MockModel

    metrics_cls = _run_metrics_cls()
    team = Team(
        name="crew",
        members=[Agent(name="member", model=MockModel(id="member-model"))],
        model=MockModel(id="leader-model"),
        session_id="crew-session",
    )

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        yield RunContinuedEvent(run_id="crew-run")
        yield RunStartedEvent(run_id="inner-run", model_provider="Anthropic")
        yield RunCompletedEvent(
            run_id="inner-run",
            metrics=metrics_cls(input_tokens=11, output_tokens=3),
        )
        yield RunCompletedEvent(
            run_id="crew-run",
            metrics=metrics_cls(input_tokens=5, output_tokens=1),
        )

    paused = TeamRunOutput(run_id="crew-run", session_id="crew-session")
    with patch("agno.team._run.continue_run_dispatch", side_effect=dispatch):
        list(
            team.continue_run(
                run_response=paused, stream=True, stream_events=True
            )
        )

    span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.name.startswith("invoke_agent ")
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 5
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 1


def test_team_stream_does_not_take_a_nested_teams_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """A nested team's TeamRunCompleted is not the outer team's usage.

    Both carry the ``Team`` event prefix, so ownership has to follow the run
    id: the inner team's 12 input and 3 output tokens belong to its own span,
    and the outer span, which never completed, records none.
    """
    team = _nested_team_that_fails_before_its_own_completion()
    try:
        list(team.run("do the task", stream=True, stream_events=True))
    except AttributeError:
        pytest.skip("this agno does not expose delegate_task_to_member")
    except TypeError:
        pytest.skip("this agno does not accept a Team as a member")
    except RuntimeError:
        pass

    usage = _team_usage(span_exporter.get_finished_spans())
    assert usage["invoke_agent subteam"] == (12, 3)
    assert usage["invoke_agent crew"] == (None, None)


@pytest.mark.parametrize("use_async", [False, True])
def test_team_stream_compaction_events_ignored_for_output(
    instrument_agno_content_capture,
    span_exporter,
    use_async: bool,
) -> None:
    """Test TeamCompactionStarted/Completed events (Agno 3.3+) do not pollute output."""
    team_run_mod = pytest.importorskip("agno.run.team")
    if not hasattr(team_run_mod, "CompactionStartedEvent"):
        pytest.skip("Team compaction events require Agno >= 3.3.0")

    CompactionStartedEvent = team_run_mod.CompactionStartedEvent
    CompactionCompletedEvent = team_run_mod.CompactionCompletedEvent
    RunContentEvent = team_run_mod.RunContentEvent

    events = [
        CompactionStartedEvent(content="compaction noise"),
        CompactionCompletedEvent(
            content="compaction summary noise",
            messages_compacted=4,
            tokens_before=1000,
            tokens_after=250,
            archived=True,
        ),
        RunContentEvent(content="final team answer"),
    ]

    team = Team(
        name="compaction-team",
        members=[Agent(name="member", model=MockModel(id="mock-model"))],
        model=MockModel(id="mock-model"),
    )

    if use_async:

        async def _fake_astream(*args, **kwargs):
            for ev in events:
                yield ev

        async def _run() -> None:
            with patch(
                "agno.team._run.arun_dispatch", side_effect=_fake_astream
            ):
                received = [ev async for ev in team.arun("hi", stream=True)]
                assert len(received) == 3

        asyncio.run(_run())
    else:

        def _fake_stream(*args, **kwargs):
            yield from events

        with patch("agno.team._run.run_dispatch", side_effect=_fake_stream):
            received = list(team.run("hi", stream=True))
            assert len(received) == 3

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "invoke_agent compaction-team"
    assert span.status.status_code != StatusCode.ERROR
    output_messages = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_messages[0]["parts"][0]["content"] == "final team answer"
