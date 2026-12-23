# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Agno streaming instrumentation."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
from collections.abc import Iterator
from unittest.mock import patch

import pytest
from agno.agent import Agent
from agno.models.response import ModelResponse
from agno.team import Team
from agno.tools.function import Function, FunctionCall
from tests.mock_model import MockModel

from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ErrorTypeValues
from opentelemetry.trace import INVALID_SPAN, get_current_span
from opentelemetry.trace.status import StatusCode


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


def _agno_metric_points(metric_reader):
    data = metric_reader.get_metrics_data()
    if data is None:
        return {}
    return {
        metric.name: list(metric.data.data_points)
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


def test_model_stream_excludes_metadata_chunks_from_ttfc_and_tpoc(
    instrument_agno, span_exporter, metric_reader
) -> None:
    from agno.media import Audio
    from agno.models.base import MessageData
    from agno.models.message import Message
    from agno.models.response import ModelResponseEvent

    try:
        from agno.models.message import MessageMetrics
    except ImportError:
        from agno.models.message import Metrics as MessageMetrics

    model = MockModel(id="mock-model")
    responses = [
        ModelResponse(content="", role="assistant"),
        ModelResponse(
            event=ModelResponseEvent.tool_call_started.value,
            content="ignored",
        ),
        ModelResponse(audio=Audio.model_construct(id="audio-1")),
        ModelResponse(
            tool_calls=[{"index": 0, "id": "call-1", "type": "function"}]
        ),
        ModelResponse(redacted_reasoning_content="opaque-reasoning"),
        ModelResponse(
            response_usage=MessageMetrics(input_tokens=5, output_tokens=1)
        ),
        ModelResponse(content="Hello"),
        ModelResponse(
            tool_calls=[
                {"index": 0, "function": {"name": "lookup", "arguments": ""}}
            ]
        ),
        ModelResponse(
            content="",
            response_usage=MessageMetrics(input_tokens=5, output_tokens=3),
        ),
    ]

    def fake_invoke_stream(*args, **kwargs):
        yield from responses

    def fake_parse_delta(delta, response_data=None):
        return delta

    model.invoke_stream = fake_invoke_stream
    model.parse_provider_response_delta = fake_parse_delta

    # start=100.0; 9 chunks at +0.1 each -> qualifying outputs at idx 4 (100.5),
    # idx 6 (100.7), idx 7 (100.8); stop=102.0.
    clock = iter([100.0 + 0.1 * i for i in range(10)] + [102.0])
    with patch("timeit.default_timer", side_effect=clock):
        stream = model.process_response_stream(
            messages=[Message(role="user", content="Hi")],
            assistant_message=Message(role="assistant"),
            stream_data=MessageData(),
        )
        assert len(list(stream)) == len(responses)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.5)

    points = _agno_metric_points(metric_reader)
    (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.5)
    (tpoc,) = points["gen_ai.client.inference.time_per_output_chunk"]
    # Gaps: 0.2 (100.7 - 100.5) and 0.1 (100.8 - 100.7) -> count=2, sum=0.3.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.3)


def test_async_model_stream_metadata_only_omits_ttfc_and_tpoc(
    instrument_agno, span_exporter, metric_reader
) -> None:
    from agno.models.base import MessageData
    from agno.models.message import Message

    try:
        from agno.models.message import MessageMetrics
    except ImportError:
        from agno.models.message import Metrics as MessageMetrics

    model = MockModel(id="mock-model")
    responses = [
        ModelResponse(content="", role="assistant"),
        ModelResponse(
            response_usage=MessageMetrics(input_tokens=4, output_tokens=0)
        ),
    ]

    async def fake_ainvoke_stream(*args, **kwargs):
        for r in responses:
            yield r

    model.ainvoke_stream = fake_ainvoke_stream
    model.parse_provider_response_delta = lambda delta, response_data=None: (
        delta
    )

    async def drain():
        stream = model.aprocess_response_stream(
            messages=[Message(role="user", content="Hi")],
            assistant_message=Message(role="assistant"),
            stream_data=MessageData(),
        )
        return [chunk async for chunk in stream]

    assert len(asyncio.run(drain())) == 2

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    points = _agno_metric_points(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in points
    assert "gen_ai.client.inference.time_per_output_chunk" not in points


def test_model_stream_counts_reference_backed_media_and_excludes_bare_ids(
    instrument_agno, span_exporter, metric_reader
) -> None:
    from types import SimpleNamespace

    from agno.media import File, Image
    from agno.models.base import MessageData
    from agno.models.message import Message

    responses = [
        ModelResponse(files=[File.model_construct(id="file-bare")]),
        ModelResponse(files=[File(external={"mime_type": "application/pdf"})]),
        ModelResponse(files=[File(external={"uri": ""})]),
        ModelResponse(
            files=[File(external=SimpleNamespace(uri="gs://bucket/doc.pdf"))]
        ),
        ModelResponse(files=[File(external={"url": "https://example.com/a"})]),
        ModelResponse(files=[File(external={"id": "file-ext-1"})]),
        ModelResponse(files=[File(external={"name": "files/ext-2"})]),
    ]
    expected_tpoc_count = 3
    expected_tpoc_sum = 0.3

    try:
        from agno.media.reference import MediaReference
    except ImportError:
        MediaReference = None

    if MediaReference is not None:
        responses.extend(
            [
                ModelResponse(
                    images=[
                        Image(
                            media_reference=MediaReference(
                                media_id="m0",
                                storage_key="k0",
                                storage_backend="s3",
                            )
                        )
                    ]
                ),
                ModelResponse(
                    images=[
                        Image(
                            media_reference=MediaReference(
                                media_id="m1",
                                storage_key="k1",
                                storage_backend="s3",
                                url="https://example.com/img.png",
                            )
                        )
                    ]
                ),
            ]
        )
        expected_tpoc_count = 4
        expected_tpoc_sum = 0.5

    model = MockModel(id="mock-model")
    model.invoke_stream = lambda *args, **kwargs: iter(responses)
    model.parse_provider_response_delta = lambda delta, response_data=None: (
        delta
    )

    # start=100.0; chunks at +0.1 each -> qualifying outputs at idx 3 (100.4),
    # 4 (100.5), 5 (100.6), 6 (100.7), and (when MediaReference exists) idx 8
    # (100.9); stop=102.0.
    clock = iter(
        [100.0 + 0.1 * i for i in range(len(responses) + 1)] + [102.0]
    )
    with patch("timeit.default_timer", side_effect=clock):
        stream = model.process_response_stream(
            messages=[Message(role="user", content="Hi")],
            assistant_message=Message(role="assistant"),
            stream_data=MessageData(),
        )
        assert len(list(stream)) == len(responses)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)

    points = _agno_metric_points(metric_reader)
    (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)
    (tpoc,) = points["gen_ai.client.inference.time_per_output_chunk"]
    assert tpoc.count == expected_tpoc_count
    assert tpoc.sum == pytest.approx(expected_tpoc_sum)
