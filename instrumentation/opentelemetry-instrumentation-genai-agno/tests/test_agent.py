# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Agno Agent instrumentation."""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agno.agent import Agent
from agno.models.response import ModelResponse
from agno.team import Team
from agno.tools.function import Function, FunctionCall
from tests.mock_model import MockModel

from opentelemetry.instrumentation.genai.agno.patch import (
    _fail_tool_invocation,
    _set_tool_invocation_output,
)
from opentelemetry.instrumentation.genai.agno.utils import _run_metrics_cls
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes.error_attributes import (
    ErrorTypeValues,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai._conversation_context import (
    get_ambient_conversation_id,
)


def _patch_agent_run(return_value):
    try:
        import agno.agent._run  # noqa: F401

        return patch("agno.agent._run.run_dispatch", return_value=return_value)
    except (ImportError, AttributeError):
        return patch.object(Agent, "_run", return_value=return_value)


def test_agent_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.run emits an invoke_agent span."""
    agent = Agent(name="test-sync-agent", model=MockModel(id="mock-model"))
    mock_output = ModelResponse(content="Hello back!")

    with (
        patch.object(Agent, "run", wraps=agent.run),
        patch("agno.models.base.Model.response", return_value=mock_output),
    ):
        res = agent.run("hello world")
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-sync-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-sync-agent"
    )


def test_agent_run_captures_keyword_input(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Agent.run captures input when passed as keyword argument."""
    agent = Agent(name="test-kw-agent", model=MockModel(id="mock-model"))
    mock_output = ModelResponse(content="Hello back!")

    with (
        patch.object(Agent, "run", wraps=agent.run),
        patch("agno.models.base.Model.response", return_value=mock_output),
    ):
        res = agent.run(input="hello keyword")
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    input_messages = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert input_messages is not None
    assert input_messages[0]["parts"][0]["content"] == "hello keyword"


def test_agent_arun_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.arun emits an invoke_agent span."""
    agent = Agent(name="test-async-agent", model=MockModel(id="mock-model"))
    mock_output = ModelResponse(content="Async hello back!")

    async def _run_async() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_output
        ):
            res = await agent.arun("hello async world")
            assert res is not None

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-async-agent"
    )


def test_agent_arun_concurrent(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that concurrent Agent.arun calls emit unnested spans without context errors."""
    agent = Agent(name="test-agent", model=MockModel(id="mock-model"))
    mock_output = ModelResponse(content="output")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_output
        ):
            coro1 = agent.arun("input 1")
            coro2 = agent.arun("input 2")
            await asyncio.gather(coro1, coro2)

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].parent is None
    assert spans[1].parent is None


def test_tool_call_execute_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that FunctionCall.execute emits an execute_tool span."""

    def sample_tool(x: int) -> int:
        """Double a number."""
        return x * 2

    func = Function.from_callable(sample_tool)
    func_call = FunctionCall(
        function=func,
        arguments={"x": 5},
        call_id="call-123",
    )
    res = func_call.execute()
    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "execute_tool sample_tool"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "execute_tool"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_TOOL_NAME) == "sample_tool"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_TOOL_CALL_ID) == "call-123"
    )


def test_tool_call_aexecute_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that FunctionCall.aexecute emits an execute_tool span."""

    def sample_tool(x: int) -> int:
        """Double a number."""
        return x * 2

    func = Function.from_callable(sample_tool)
    func_call = FunctionCall(
        function=func,
        arguments={"x": 5},
        call_id="call-456",
    )

    async def _run_async() -> None:
        res = await func_call.aexecute()
        assert res is not None

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "execute_tool sample_tool"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "execute_tool"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_TOOL_NAME) == "sample_tool"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_TOOL_CALL_ID) == "call-456"
    )


@pytest.mark.parametrize("async_execute", [False, True])
def test_tool_call_failure_spans(
    instrument_agno,
    span_exporter,
    async_execute: bool,
) -> None:
    def failing_tool() -> None:
        raise ValueError("tool failed")

    func_call = FunctionCall(
        function=Function.from_callable(failing_tool), arguments={}
    )
    result = (
        asyncio.run(func_call.aexecute())
        if async_execute
        else func_call.execute()
    )

    assert result.status == "failure"
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "tool failed"
    assert (
        span.attributes.get(ErrorAttributes.ERROR_TYPE)
        == ErrorTypeValues.OTHER.value
    )


def test_failed_tool_result_is_not_captured() -> None:
    invocation = MagicMock()
    invocation.tool_result = None
    invocation.should_capture_content = True

    result = SimpleNamespace(status="failure", error="tool failed")
    _fail_tool_invocation(invocation, result)
    _set_tool_invocation_output(invocation, result)

    assert invocation.tool_result is None
    invocation.fail.assert_called_once()


def test_team_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.run emits an invoke_agent span."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-sync-team",
        members=[member],
        model=MockModel(id="mock-model"),
    )
    mock_output = ModelResponse(content="Hello back from team!")

    with patch("agno.models.base.Model.response", return_value=mock_output):
        res = team.run("hello team world")
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-sync-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-sync-team"
    )


def test_team_run_error_path(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.run records error.type and re-raises on failure."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-sync-team",
        members=[member],
        model=MockModel(id="mock-model"),
        session_id="instance-session",
    )

    def fail_team_initialization(*args: Any, **kwargs: Any) -> None:
        assert get_ambient_conversation_id() == "call-session"
        raise RuntimeError("team failure")

    with (
        patch.object(
            Team,
            "initialize_team",
            side_effect=fail_team_initialization,
        ),
        pytest.raises(RuntimeError, match="team failure"),
    ):
        team.run("hello team world", session_id="call-session")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-sync-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "call-session"
    )
    assert span.attributes.get("error.type") == "RuntimeError"
    assert span.status.status_code == StatusCode.ERROR


def test_team_arun_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.arun emits an invoke_agent span."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-async-team",
        members=[member],
        model=MockModel(id="mock-model"),
    )
    mock_output = ModelResponse(content="Async hello back from team!")

    async def _run_async() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_output
        ):
            res = await team.arun("hello async team world")
            assert res is not None

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-async-team"
    )


def test_team_arun_error_path(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.arun records error.type and re-raises on failure."""
    member = Agent(name="member-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="test-async-team",
        members=[member],
        model=MockModel(id="mock-model"),
        session_id="async-instance-session",
    )

    async def _run_async() -> None:
        with (
            patch.object(
                Team,
                "initialize_team",
                side_effect=RuntimeError("async team failure"),
            ),
            pytest.raises(RuntimeError, match="async team failure"),
        ):
            await team.arun("hello async team world")

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent test-async-team"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-instance-session"
    )
    assert span.attributes.get("error.type") == "RuntimeError"
    assert span.status.status_code == StatusCode.ERROR


def test_workflow_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Workflow.run emits an invoke_workflow span."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    workflow = Workflow(name="test-workflow", steps=[])
    workflow.run("test input")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-workflow"
    )


def test_workflow_run_error_path(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Workflow.run records error.type and re-raises on failure."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    workflow = Workflow(
        name="test-workflow", steps=[], session_id="workflow-instance-session"
    )

    def fail_workflow_execution(*args: Any, **kwargs: Any) -> None:
        assert get_ambient_conversation_id() == "workflow-instance-session"
        raise RuntimeError("workflow failure")

    with (
        patch.object(
            Workflow, "_execute", side_effect=fail_workflow_execution
        ),
        pytest.raises(RuntimeError, match="workflow failure"),
    ):
        workflow.run("test input")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "workflow-instance-session"
    )
    assert span.attributes.get("error.type") == "RuntimeError"
    assert span.status.status_code == StatusCode.ERROR


def test_workflow_arun_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Workflow.arun emits an invoke_workflow span."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    workflow = Workflow(name="test-workflow-async", steps=[])

    async def _run_async() -> None:
        await workflow.arun("test input")

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-workflow-async"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-workflow-async"
    )


def test_workflow_arun_error_path(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Workflow.arun records error.type and re-raises on failure."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    workflow = Workflow(
        name="test-workflow-async",
        steps=[],
        session_id="workflow-instance-session",
    )

    async def _run_async() -> None:
        with (
            patch.object(
                Workflow,
                "_aexecute",
                side_effect=RuntimeError("async workflow failure"),
            ),
            pytest.raises(RuntimeError, match="async workflow failure"),
        ):
            await workflow.arun(
                "test input", session_id="workflow-call-session"
            )

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-workflow-async"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "workflow-call-session"
    )
    assert span.attributes.get("error.type") == "RuntimeError"
    assert span.status.status_code == StatusCode.ERROR


def test_workflow_arun_concurrent(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that concurrent Workflow.arun calls emit unnested spans without context errors."""
    pytest.importorskip("fastapi")
    pytest.importorskip("agno.workflow.workflow")
    from agno.workflow.workflow import Workflow

    workflow = Workflow(name="test-workflow-concurrent", steps=[])

    async def _run() -> None:
        coro1 = workflow.arun("input 1")
        coro2 = workflow.arun("input 2")
        await asyncio.gather(coro1, coro2)

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].parent is None
    assert spans[1].parent is None


def test_none_role_becomes_assistant_and_finish_reason_stop(
    tracer_provider,
) -> None:
    from dataclasses import dataclass

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    @dataclass
    class _Result:
        content: str = "hi"
        role: str | None = None
        finish_reason: str | None = None
        session_id: str | None = None

    invocation = TelemetryHandler(tracer_provider=tracer_provider).workflow(
        name="wf"
    )
    _set_invocation_output(invocation, _Result(), capture_content=True)
    invocation.stop()
    msg = invocation.output_messages[0]
    assert msg.role == "assistant"
    assert msg.finish_reason == "stop"


def test_status_error_becomes_finish_reason_error(
    tracer_provider,
) -> None:
    from dataclasses import dataclass

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    @dataclass
    class _StatusResult:
        content: str = "failed"
        role: str | None = None
        finish_reason: str | None = None
        status: str = "error"
        session_id: str | None = None

    invocation = TelemetryHandler(tracer_provider=tracer_provider).workflow(
        name="wf"
    )
    _set_invocation_output(invocation, _StatusResult(), capture_content=True)
    invocation.stop()
    msg = invocation.output_messages[0]
    assert msg.role == "assistant"
    assert msg.finish_reason == "error"


def test_agno_run_status_handling(
    tracer_provider,
) -> None:
    from dataclasses import dataclass

    from agno.run.base import RunStatus

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    @dataclass
    class _AgnoRunResult:
        content: str = "completed run"
        status: RunStatus = RunStatus.completed
        session_id: str = "session-abc"

    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.invoke_local_agent(agent_name="agent")
    _set_invocation_output(invocation, _AgnoRunResult(), capture_content=True)
    invocation.stop()
    msg = invocation.output_messages[0]
    assert msg.role == "assistant"
    assert msg.finish_reason == "stop"
    assert invocation.conversation_id == "session-abc"

    @dataclass
    class _AgnoErrorResult:
        content: str = "errored run"
        status: RunStatus = RunStatus.error
        session_id: str | None = None

    invocation_err = handler.invoke_local_agent(agent_name="agent")
    _set_invocation_output(
        invocation_err, _AgnoErrorResult(), capture_content=True
    )
    invocation_err.stop()
    msg_err = invocation_err.output_messages[0]
    assert msg_err.role == "assistant"
    assert msg_err.finish_reason == "error"
    assert invocation_err.conversation_id is None


def test_workflow_session_id_sets_conversation_id(
    tracer_provider,
) -> None:
    from dataclasses import dataclass

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    @dataclass
    class _WorkflowResult:
        content: str = "workflow finished"
        session_id: str = "wf-session-456"

    invocation = TelemetryHandler(tracer_provider=tracer_provider).workflow(
        name="wf"
    )
    _set_invocation_output(invocation, _WorkflowResult(), capture_content=True)
    invocation.stop()
    assert invocation.conversation_id == "wf-session-456"


def test_format_content_structured_types() -> None:
    from dataclasses import dataclass

    from pydantic import BaseModel

    from opentelemetry.instrumentation.genai.agno.utils import format_content

    class MyModel(BaseModel):
        name: str
        count: int

    @dataclass
    class MyDataClass:
        item: str

    assert format_content("plain text") == "plain text"
    assert format_content(42) == "42"
    assert json.loads(format_content(MyModel(name="test", count=5))) == {
        "name": "test",
        "count": 5,
    }
    assert json.loads(format_content(MyDataClass(item="val"))) == {
        "item": "val"
    }
    assert json.loads(format_content({"a": 1, "b": "c"})) == {"a": 1, "b": "c"}
    assert json.loads(format_content([1, "x"])) == [1, "x"]
    assert json.loads(
        format_content({"nested": MyModel(name="sub", count=1)})
    ) == {"nested": {"name": "sub", "count": 1}}

    class MockV1Model:
        def __init__(self, key: str) -> None:
            self.key = key

        def dict(self) -> dict[str, Any]:
            return {"key": self.key}

    assert json.loads(format_content(MockV1Model("v1"))) == {"key": "v1"}
    assert json.loads(
        format_content({"nested_v1": MockV1Model("v1_nested")})
    ) == {"nested_v1": {"key": "v1_nested"}}
    assert json.loads(format_content([MockV1Model("v1_list")])) == [
        {"key": "v1_list"}
    ]
    assert format_content(MockV1Model) == str(MockV1Model)


def test_set_invocation_output_pydantic_structured_content(
    tracer_provider,
) -> None:

    from pydantic import BaseModel

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    class Movie(BaseModel):
        title: str
        year: int

    class _OutputResult:
        def __init__(self, content: object) -> None:
            self.content = content
            self.session_id = "sess-123"

    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.invoke_local_agent(agent_name="agent")
    _set_invocation_output(
        invocation,
        _OutputResult(content=Movie(title="Inception", year=2010)),
        capture_content=True,
    )
    invocation.stop()
    msg = invocation.output_messages[0]
    assert json.loads(msg.parts[0].content) == {
        "title": "Inception",
        "year": 2010,
    }


def test_set_tool_invocation_output_structured_result(
    tracer_provider,
    monkeypatch,
) -> None:
    from pydantic import BaseModel

    from opentelemetry.instrumentation.genai.agno.patch import (
        _set_tool_invocation_output,
    )
    from opentelemetry.util.genai.handler import TelemetryHandler

    class ToolOutput(BaseModel):
        status: str
        code: int

    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.tool(name="sample_tool")
    _set_tool_invocation_output(
        invocation,
        ToolOutput(status="ok", code=200),
    )
    invocation.stop()
    assert invocation.tool_result == {
        "status": "ok",
        "code": 200,
    }


def test_agent_run_attributes(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.run extracts description and model attributes."""
    agent = Agent(
        id="agent-custom-id",
        name="attribute-agent",
        description="Custom agent description",
        model=MockModel(id="custom-model", provider="custom_provider"),
    )

    def mock_response(*args: Any, **kwargs: Any) -> ModelResponse:
        return ModelResponse(content="Response")

    with (
        patch("agno.models.base.Model.response", side_effect=mock_response),
    ):
        res = agent.run("hello")
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "attribute-agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_DESCRIPTION)
        == "Custom agent description"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "custom-model"
    )
    assert GenAIAttributes.GEN_AI_AGENT_ID not in span.attributes
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes


def test_agent_arun_attributes(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.arun extracts description and model attributes."""
    agent = Agent(
        id="async-agent-id",
        name="async-attribute-agent",
        description="Async description",
        model=MockModel(id="custom-async-model", provider="custom_provider"),
    )

    async def mock_aresponse(*args: Any, **kwargs: Any) -> ModelResponse:
        return ModelResponse(content="Async response")

    async def _run_async() -> None:
        with patch(
            "agno.models.base.Model.aresponse", side_effect=mock_aresponse
        ):
            res = await agent.arun("async hello")
            assert res is not None

    asyncio.run(_run_async())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "async-attribute-agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_DESCRIPTION)
        == "Async description"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "custom-async-model"
    )
    assert GenAIAttributes.GEN_AI_AGENT_ID not in span.attributes
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in span.attributes


def test_agent_run_attributes_model_from_kwargs(
    instrument_agno,
    span_exporter,
) -> None:
    """Test capturing model passed via kwargs at invocation start."""
    import agno.agent
    from agno.agent import RunOutput

    agent = Agent(name="kwargs-agent", model=MockModel(id=None))

    mock_run_output = RunOutput(
        agent_id="extracted-agent-id",
        content="Hello output",
    )

    dispatch_target = (
        "agno.agent._run.run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.Agent._run"
    )

    with patch(dispatch_target, return_value=mock_run_output):
        res = agent.run("test", model=MockModel(id="kwargs-model"))
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "kwargs-model"
    )
    assert GenAIAttributes.GEN_AI_AGENT_ID not in span.attributes
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in span.attributes


def test_agent_run_does_not_extract_model_from_run_output(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that model from RunOutput is not used as a fallback."""
    import agno.agent
    from agno.agent import RunOutput

    agent = Agent(name="unconfigured-agent", model=MockModel(id=None))

    mock_run_output = RunOutput(
        agent_id="extracted-agent-id",
        model="extracted-model",
        content="Hello output",
    )

    dispatch_target = (
        "agno.agent._run.run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.Agent._run"
    )

    with patch(dispatch_target, return_value=mock_run_output):
        res = agent.run("test")
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL not in span.attributes
    assert GenAIAttributes.GEN_AI_AGENT_ID not in span.attributes
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME not in span.attributes


def test_agent_continue_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.continue_run emits an invoke_agent span correlated by conversation ID."""
    agent = Agent(
        name="test-continue-agent",
        model=MockModel(id="mock-model"),
        session_id="session-cont-123",
    )
    mock_run_output = ModelResponse(content="Initial output")
    mock_cont_output = ModelResponse(content="Continued output")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = agent.run("hello")
        assert run_res is not None

    with patch(
        "agno.models.base.Model.response", return_value=mock_cont_output
    ):
        kwargs = (
            {"input": "continue instruction"}
            if "input" in inspect.signature(Agent.continue_run).parameters
            else {}
        )
        cont_res = agent.continue_run(run_res, **kwargs)
        assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    # First run span
    span1 = spans[0]
    assert span1.name == "invoke_agent test-continue-agent"
    assert (
        span1.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span1.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-cont-123"
    )

    # Continue run span
    span2 = spans[1]
    assert span2.name == "invoke_agent test-continue-agent"
    assert (
        span2.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_agent"
    )
    assert (
        span2.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-cont-123"
    )


def test_agent_acontinue_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.acontinue_run emits an invoke_agent span."""
    agent = Agent(
        name="test-async-continue-agent",
        model=MockModel(id="mock-model"),
        session_id="async-cont-session",
    )
    mock_run_output = ModelResponse(content="Initial async output")
    mock_cont_output = ModelResponse(content="Continued async output")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_run_output
        ):
            run_res = await agent.arun("hello async")
            assert run_res is not None
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_cont_output
        ):
            kwargs = (
                {"input": "continue async"}
                if "input" in inspect.signature(Agent.acontinue_run).parameters
                else {}
            )
            cont_res = await agent.acontinue_run(run_res, **kwargs)
            assert cont_res is not None

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.name == "invoke_agent test-async-continue-agent"
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
            == "invoke_agent"
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
            == "async-cont-session"
        )


def test_team_continue_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.continue_run emits an invoke_agent span."""
    if not hasattr(Team, "continue_run"):
        pytest.skip(
            "Team.continue_run is not supported in this version of agno"
        )

    agent1 = Agent(name="m1", model=MockModel(id="mock-model"))
    agent2 = Agent(name="m2", model=MockModel(id="mock-model"))
    team = Team(
        name="test-continue-team",
        members=[agent1, agent2],
        model=MockModel(id="mock-model"),
        session_id="team-cont-session",
    )
    mock_run_output = ModelResponse(content="Team initial output")
    mock_cont_output = ModelResponse(content="Team continued output")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = team.run("team run")
        assert run_res is not None

    with patch(
        "agno.models.base.Model.response", return_value=mock_cont_output
    ):
        cont_res = team.continue_run(run_res, input="team continue")
        assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    # At least team run and team continue_run spans
    team_spans = [
        s for s in spans if s.name == "invoke_agent test-continue-team"
    ]
    assert len(team_spans) == 2
    for span in team_spans:
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
            == "team-cont-session"
        )


def test_team_continue_run_dict_requirement(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that Team.continue_run handles dict-form requirements."""
    if not hasattr(Team, "continue_run"):
        pytest.skip(
            "Team.continue_run is not supported in this version of agno"
        )
    try:
        from agno.run.requirement import RunRequirement
    except ImportError:
        pytest.skip("RunRequirement is not supported in this version of agno")

    req = {
        "id": "req-uuid",
        "tool_execution": {
            "tool_call_id": "call_1",
            "tool_name": "lookup",
            "tool_args": {},
        },
        "external_execution_result": "Delivered",
    }
    if (
        getattr(
            getattr(RunRequirement.from_dict(req), "tool_execution", None),
            "result",
            None,
        )
        != "Delivered"
    ):
        pytest.skip(
            "RunRequirement.from_dict does not support external_execution_result in this version"
        )

    team = Team(name="t", members=[], model=MockModel(id="mock-model"))
    with patch(
        "agno.team._run.continue_run_dispatch",
        return_value=ModelResponse(content="ok"),
    ):
        team.continue_run(run_id="r", session_id="s", requirements=[req])

    span = span_exporter.get_finished_spans()[-1]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert messages[0]["parts"] == (
        {
            "type": "tool_call_response",
            "id": "call_1",
            "response": "Delivered",
        },
    )


def test_team_acontinue_run_spans(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Team.acontinue_run emits an invoke_agent span."""
    if not hasattr(Team, "acontinue_run"):
        pytest.skip(
            "Team.acontinue_run is not supported in this version of agno"
        )

    agent1 = Agent(name="m1", model=MockModel(id="mock-model"))
    agent2 = Agent(name="m2", model=MockModel(id="mock-model"))
    team = Team(
        name="test-async-continue-team",
        members=[agent1, agent2],
        model=MockModel(id="mock-model"),
        session_id="async-team-cont-session",
    )
    mock_run_output = ModelResponse(content="Team initial output")
    mock_cont_output = ModelResponse(content="Team continued output")

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_run_output
        ):
            run_res = await team.arun("team arun")
            assert run_res is not None
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_cont_output
        ):
            cont_res = await team.acontinue_run(
                run_res, input="team acontinue"
            )
            assert cont_res is not None

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    team_spans = [
        s for s in spans if s.name == "invoke_agent test-async-continue-team"
    ]
    assert len(team_spans) == 2
    for span in team_spans:
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
            == "async-team-cont-session"
        )


def test_workflow_continue_run_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.continue_run emits a workflow span without agent inputs."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "continue_run"):
        pytest.skip(
            "Workflow.continue_run is not supported in this version of agno"
        )

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-continue-workflow",
        steps=[],
        session_id="wf-session-cont",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-session-cont",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow continued",
        step_requirements=[],
    )

    with (
        patch.object(Workflow, "get_session", return_value=MagicMock()),
        patch.object(
            Workflow, "_continue_execute", return_value=mock_wf_output
        ),
    ):
        res = workflow.continue_run(
            run_response=mock_wf_output, input="continue wf"
        )
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-continue-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "wf-session-cont"
    )
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_workflow_acontinue_run_spans(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that Workflow.acontinue_run emits a workflow span without agent inputs."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "acontinue_run"):
        pytest.skip(
            "Workflow.acontinue_run is not supported in this version of agno"
        )

    from unittest.mock import AsyncMock

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-async-continue-workflow",
        steps=[],
        session_id="wf-async-session-cont",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-async-session-cont",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow async continued",
        step_requirements=[],
    )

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
                "_acontinue_execute",
                new_callable=AsyncMock,
                return_value=mock_wf_output,
            ),
        ):
            res = await workflow.acontinue_run(
                run_response=mock_wf_output, input="continue wf async"
            )
            assert res is not None

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-continue-workflow"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "wf-async-session-cont"
    )
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_workflow_acontinue_run_without_run_id_or_response_preserves_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Workflow.acontinue_run preserves Agno's validation without run_id or response."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "acontinue_run"):
        pytest.skip(
            "Workflow.acontinue_run is not supported in this version of agno"
        )

    workflow = Workflow(
        name="test-async-continue-no-id",
        steps=[],
    )

    async def _run() -> None:
        with pytest.raises(
            ValueError,
            match=r"Either run_response or \(run_id and session_id\) must be provided",
        ):
            await workflow.acontinue_run(session_id="wf-session-no-id")

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_workflow test-async-continue-no-id"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ValueError"


def test_agent_continue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Agent.continue_run records error telemetry."""
    import agno.agent

    agent = Agent(
        name="error-continue-agent", model=MockModel(id="mock-model")
    )

    if hasattr(agno.agent, "_run"):
        cm = patch(
            "agno.agent._run.continue_run_dispatch",
            side_effect=RuntimeError("continue boom"),
        )
    else:
        cm = patch.object(
            Agent,
            "_initialize_session",
            side_effect=RuntimeError("continue boom"),
        )

    with (
        cm,
        pytest.raises(RuntimeError, match="continue boom"),
    ):
        agent.continue_run(run_id="some-id", session_id="sess-err")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_agent_acontinue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Agent.acontinue_run records error telemetry."""
    import agno.agent

    agent = Agent(
        name="error-async-continue-agent", model=MockModel(id="mock-model")
    )

    if hasattr(agno.agent, "_run"):
        cm = patch(
            "agno.agent._run.acontinue_run_dispatch",
            side_effect=RuntimeError("async continue boom"),
        )
    else:
        cm = patch.object(
            Agent,
            "_initialize_session",
            side_effect=RuntimeError("async continue boom"),
        )

    async def _run() -> None:
        with (
            cm,
            pytest.raises(RuntimeError, match="async continue boom"),
        ):
            await agent.acontinue_run(run_id="some-id", session_id="sess-err")

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_team_continue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Team.continue_run records error telemetry."""
    if not hasattr(Team, "continue_run"):
        pytest.skip(
            "Team.continue_run is not supported in this version of agno"
        )

    agent1 = Agent(name="m1", model=MockModel(id="mock-model"))
    team = Team(
        name="test-err-team",
        members=[agent1],
        model=MockModel(id="mock-model"),
    )
    with (
        patch(
            "agno.team._run.continue_run_dispatch",
            side_effect=RuntimeError("team continue boom"),
        ),
        pytest.raises(RuntimeError, match="team continue boom"),
    ):
        team.continue_run(run_id="some-id")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_team_acontinue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Team.acontinue_run records error telemetry."""
    if not hasattr(Team, "acontinue_run"):
        pytest.skip(
            "Team.acontinue_run is not supported in this version of agno"
        )

    agent1 = Agent(name="m1", model=MockModel(id="mock-model"))
    team = Team(
        name="test-err-async-team",
        members=[agent1],
        model=MockModel(id="mock-model"),
    )

    async def _run() -> None:
        with (
            patch(
                "agno.team._run.acontinue_run_dispatch",
                side_effect=RuntimeError("async team continue boom"),
            ),
            pytest.raises(RuntimeError, match="async team continue boom"),
        ):
            await team.acontinue_run(run_id="some-id")

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_workflow_continue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Workflow.continue_run records error telemetry."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "continue_run"):
        pytest.skip(
            "Workflow.continue_run is not supported in this version of agno"
        )

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-err-workflow",
        steps=[],
        session_id="wf-err-sess",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-err-sess",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow continued",
        step_requirements=[],
    )
    with (
        patch.object(Workflow, "get_session", return_value=MagicMock()),
        patch.object(
            Workflow,
            "_continue_execute",
            side_effect=RuntimeError("workflow continue boom"),
        ),
        pytest.raises(RuntimeError, match="workflow continue boom"),
    ):
        workflow.continue_run(run_response=mock_wf_output)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_workflow_acontinue_run_error(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that an error in Workflow.acontinue_run records error telemetry."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "acontinue_run"):
        pytest.skip(
            "Workflow.acontinue_run is not supported in this version of agno"
        )

    from unittest.mock import AsyncMock

    from agno.run.workflow import RunStatus, WorkflowRunOutput

    workflow = Workflow(
        name="test-err-async-workflow",
        steps=[],
        session_id="wf-async-err-sess",
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-async-err-sess",
        status=RunStatus.paused,
        paused_step_index=0,
        content="Workflow async continued",
        step_requirements=[],
    )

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
                "_acontinue_execute",
                new_callable=AsyncMock,
                side_effect=RuntimeError("async workflow continue boom"),
            ),
            pytest.raises(RuntimeError, match="async workflow continue boom"),
        ):
            await workflow.acontinue_run(run_response=mock_wf_output)

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"


def test_agent_continue_run_with_additional_instructions(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test Agent.continue_run with additional_instructions parameter."""
    if (
        "additional_instructions"
        not in inspect.signature(Agent.continue_run).parameters
    ):
        pytest.skip(
            "Agent.continue_run does not support additional_instructions in this version of agno"
        )

    agent = Agent(name="test-add-inst-agent", model=MockModel(id="mock-model"))
    mock_run_output = ModelResponse(content="Initial response")
    mock_cont_output = ModelResponse(content="Continued response")

    with patch.object(Agent, "run", wraps=agent.run):
        with patch(
            "agno.models.base.Model.response", return_value=mock_run_output
        ):
            run_res = agent.run("hello")
            assert run_res is not None

        with patch(
            "agno.models.base.Model.response", return_value=mock_cont_output
        ):
            cont_res = agent.continue_run(
                run_res, additional_instructions="be more concise"
            )
            assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    cont_span = spans[-1]
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS in cont_span.attributes
    system_instructions = cont_span.attributes[
        GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
    ]
    assert len(system_instructions) == 1
    assert system_instructions[0]["type"] == "text"
    assert system_instructions[0]["content"] == "be more concise"
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in cont_span.attributes


def test_agent_continue_run_with_input_and_additional_instructions(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test Agent.continue_run with both input and additional_instructions parameters."""
    if (
        "additional_instructions"
        not in inspect.signature(Agent.continue_run).parameters
        or "input" not in inspect.signature(Agent.continue_run).parameters
    ):
        pytest.skip(
            "Agent.continue_run does not support additional_instructions or input in this version of agno"
        )

    agent = Agent(
        name="test-both-input-inst-agent", model=MockModel(id="mock-model")
    )
    mock_run_output = ModelResponse(content="Initial response")
    mock_cont_output = ModelResponse(content="Continued response")

    import agno.agent

    if hasattr(agno.agent, "_run"):
        dispatch_patch = patch(
            "agno.agent._run.continue_run_dispatch",
            return_value=mock_cont_output,
        )
    else:
        dispatch_patch = patch(
            "agno.agent.agent.continue_run_dispatch",
            return_value=mock_cont_output,
        )

    with patch.object(Agent, "run", wraps=agent.run):
        with patch(
            "agno.models.base.Model.response", return_value=mock_run_output
        ):
            run_res = agent.run("hello")
            assert run_res is not None

        with dispatch_patch:
            cont_res = agent.continue_run(
                run_res,
                input="user follow-up",
                additional_instructions="be very concise",
            )
            assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    cont_span = spans[-1]
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES in cont_span.attributes
    input_messages = cont_span.attributes[
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ]
    assert len(input_messages) == 1
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "user follow-up"

    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS in cont_span.attributes
    system_instructions = cont_span.attributes[
        GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
    ]
    assert len(system_instructions) == 1
    assert system_instructions[0]["type"] == "text"
    assert system_instructions[0]["content"] == "be very concise"


def test_agent_continue_run_positional_run_id_not_recorded_as_input(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Test that a positional string run ID in continue_run is not captured as user input."""
    import agno.agent

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "Agent.continue_run kwargs not supported in this version of agno"
        )

    agent = Agent(
        name="test-run-id-agent",
        model=MockModel(id="mock-model"),
    )
    mock_run_output = ModelResponse(content="Initial")
    mock_cont_output = ModelResponse(content="Continued")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = agent.run("hello")
        assert run_res is not None

    with patch(
        "agno.agent._run.continue_run_dispatch", return_value=mock_cont_output
    ):
        # Call with positional string run ID without input argument
        cont_res = agent.continue_run("run-123")
        assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    cont_span = spans[-1]
    # "run-123" must not be captured as a user input message
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in cont_span.attributes


def test_continue_run_captures_external_tool_result(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test Agent.continue_run captures resumed tool results from run_response."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution
    from agno.tools import tool

    if not hasattr(agno.agent, "_run") or not hasattr(Agent, "continue_run"):
        pytest.skip(
            "Agent.continue_run is not supported in this version of agno"
        )
    if not hasattr(ToolExecution, "external_execution_required"):
        pytest.skip(
            "ToolExecution.external_execution_required is not supported in this version of agno"
        )

    @tool(external_execution=True)
    def lookup_order(order_id: str) -> str:
        """Look up the delivery status of an order."""
        raise AssertionError("The caller executes this tool outside Agno")

    agent = Agent(
        name="support",
        model=MockModel(id="mock-model"),
        tools=[lookup_order],
        session_id="order-session",
    )
    paused_response = ModelResponse(
        tool_executions=[
            ToolExecution(
                tool_call_id="call_123",
                tool_name="lookup_order",
                tool_args={"order_id": "123"},
                external_execution_required=True,
            )
        ],
    )
    with patch(
        "agno.models.base.Model.response",
        side_effect=[
            paused_response,
            ModelResponse(content="Your order was delivered yesterday."),
        ],
    ):
        response = agent.run("Check order 123.")
        assert response.is_paused
        assert len(response.tools_awaiting_external_execution) == 1

        response.tools_awaiting_external_execution[
            0
        ].result = "Delivered yesterday"
        span_exporter.clear()
        result = agent.continue_run(run_response=response)

    assert result.content == "Your order was delivered yesterday."
    assert not result.is_paused
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent support"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID]
        == "order-session"
    )
    messages = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES, ())
    assert messages == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call_123",
                    "response": "Delivered yesterday",
                },
            ),
        },
    )


def test_acontinue_run_captures_external_tool_result(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test Agent.acontinue_run captures resumed tool results from run_response."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution
    from agno.tools import tool

    if not hasattr(agno.agent, "_run") or not hasattr(Agent, "acontinue_run"):
        pytest.skip(
            "Agent.acontinue_run is not supported in this version of agno"
        )
    if not hasattr(ToolExecution, "external_execution_required"):
        pytest.skip(
            "ToolExecution.external_execution_required is not supported in this version of agno"
        )

    @tool(external_execution=True)
    def lookup_order(order_id: str) -> str:
        """Look up the delivery status of an order."""
        raise AssertionError("The caller executes this tool outside Agno")

    agent = Agent(
        name="support",
        model=MockModel(id="mock-model"),
        tools=[lookup_order],
        session_id="order-session",
    )
    paused_response = ModelResponse(
        tool_executions=[
            ToolExecution(
                tool_call_id="call_123",
                tool_name="lookup_order",
                tool_args={"order_id": "123"},
                external_execution_required=True,
            )
        ],
    )

    async def _run() -> None:
        with patch(
            "agno.models.base.Model.aresponse",
            side_effect=[
                paused_response,
                ModelResponse(content="Your order was delivered yesterday."),
            ],
        ):
            response = await agent.arun("Check order 123.")
            assert response.is_paused
            assert len(response.tools_awaiting_external_execution) == 1

            response.tools_awaiting_external_execution[
                0
            ].result = "Delivered yesterday"
            span_exporter.clear()
            result = await agent.acontinue_run(run_response=response)

        assert result.content == "Your order was delivered yesterday."
        assert not result.is_paused

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "invoke_agent support"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID]
        == "order-session"
    )
    messages = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES, ())
    assert messages == (
        {
            "role": "tool",
            "parts": (
                {
                    "type": "tool_call_response",
                    "id": "call_123",
                    "response": "Delivered yesterday",
                },
            ),
        },
    )


def test_second_continue_run_captures_only_new_tool_result(
    instrument_agno_content_capture, span_exporter
) -> None:
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution
    from agno.tools import tool

    if not hasattr(agno.agent, "_run") or not hasattr(Agent, "continue_run"):
        pytest.skip(
            "Agent.continue_run is not supported in this version of agno"
        )
    if not hasattr(ToolExecution, "external_execution_required"):
        pytest.skip(
            "ToolExecution.external_execution_required is not supported in this version of agno"
        )

    @tool(external_execution=True)
    def lookup_order(order_id: str) -> str:
        """Look up the delivery status of an order."""
        raise AssertionError("external")

    @tool(external_execution=True)
    def refund_order(order_id: str) -> str:
        """Refund an order."""
        raise AssertionError("external")

    agent = Agent(
        name="support",
        model=MockModel(id="mock-model"),
        tools=[lookup_order, refund_order],
        session_id="order-session",
    )

    def paused(call_id: str, name: str) -> ModelResponse:
        return ModelResponse(
            tool_executions=[
                ToolExecution(
                    tool_call_id=call_id,
                    tool_name=name,
                    tool_args={"order_id": "123"},
                    external_execution_required=True,
                )
            ],
        )

    with patch(
        "agno.models.base.Model.response",
        side_effect=[
            paused("call_1", "lookup_order"),
            paused("call_2", "refund_order"),
            ModelResponse(content="Refunded."),
        ],
    ):
        response = agent.run("Refund order 123 if not delivered.")
        response.tools_awaiting_external_execution[0].result = "Not delivered"
        response = agent.continue_run(run_response=response)
        response.tools_awaiting_external_execution[0].result = "Refund issued"
        span_exporter.clear()
        agent.continue_run(run_response=response)

    span = span_exporter.get_finished_spans()[-1]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert [m["parts"][0]["id"] for m in messages] == ["call_2"]


def test_continue_run_prefers_run_response_session_id(
    instrument_agno, span_exporter
) -> None:
    """Test that continue_run prefers run_response.session_id over the session_id argument."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse

    if not hasattr(agno.agent, "_run") or not hasattr(Agent, "continue_run"):
        pytest.skip(
            "Agent.continue_run is not supported in this version of agno"
        )

    agent = Agent(
        name="test-session-pref-agent",
        model=MockModel(id="mock-model"),
        session_id="agent-session",
    )
    mock_run_output = ModelResponse(content="Initial")
    mock_cont_output = ModelResponse(content="Continued")

    with patch(
        "agno.models.base.Model.response", return_value=mock_run_output
    ):
        run_res = agent.run("hello")
        assert run_res is not None

    run_res.session_id = "response-session"

    with patch(
        "agno.models.base.Model.response", return_value=mock_cont_output
    ):
        span_exporter.clear()
        cont_res = agent.continue_run(
            run_response=run_res, session_id="arg-session"
        )
        assert cont_res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "response-session"
    )


def test_extract_session_id_unit() -> None:
    """Unit tests for extract_session_id."""
    from opentelemetry.instrumentation.genai.agno.utils import (
        extract_session_id,
    )

    # Arguments priority
    assert (
        extract_session_id(kwargs={"session_id": "kw-session"}) == "kw-session"
    )
    assert extract_session_id(kwargs={"session_id": 0}) == "0"
    args = ("a", "b", "c", "d", "pos-session")
    assert extract_session_id(args=args) == "pos-session"
    assert extract_session_id(args=("a", "b", "c", "d", 0)) == "0"

    # Instance attribute
    class MockInstance:
        session_id = "inst-session"

    assert extract_session_id(instance=MockInstance()) == "inst-session"

    # Response attribute
    class MockResponse:
        session_id = "resp-session"

    assert extract_session_id(run_response=MockResponse()) == "resp-session"

    # Continue run prioritizes response over kwargs / instance
    assert (
        extract_session_id(
            instance=MockInstance(),
            kwargs={"session_id": "kw-session"},
            run_response=MockResponse(),
            is_continue=True,
        )
        == "resp-session"
    )

    # Continue run with run_response with None session_id falls back to instance, not kwargs
    class MockResponseNoneSession:
        session_id = None

    assert (
        extract_session_id(
            instance=MockInstance(),
            kwargs={"session_id": "kw-session"},
            run_response=MockResponseNoneSession(),
            is_continue=True,
        )
        == "inst-session"
    )

    # Continue run without run_response (e.g. continuing from run_id) uses kwargs
    assert (
        extract_session_id(
            instance=MockInstance(),
            kwargs={"session_id": "kw-session"},
            run_response=None,
            is_continue=True,
        )
        == "kw-session"
    )

    # When not continue, kwargs take precedence over response
    assert (
        extract_session_id(
            instance=MockInstance(),
            kwargs={"session_id": "kw-session"},
            run_response=MockResponse(),
            is_continue=False,
        )
        == "kw-session"
    )

    # Empty
    assert extract_session_id() is None


def test_workflow_nested_hitl_captures_only_active_step_requirement(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that Workflow.continue_run in nested HITL captures only the active (last) step requirement."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "continue_run"):
        pytest.skip(
            "Workflow.continue_run is not supported in this version of agno"
        )

    from agno.run.workflow import RunStatus, WorkflowRunOutput
    from agno.workflow.types import StepRequirement

    workflow = Workflow(
        name="test-nested-hitl-workflow",
        steps=[],
        session_id="wf-session-nested",
    )
    req1 = StepRequirement(
        step_id="step_1",
        step_name="first_step",
        requires_confirmation=True,
        confirmed=True,
    )
    req2 = StepRequirement(
        step_id="step_2",
        step_name="second_step",
        requires_confirmation=True,
        confirmed=True,
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-session-nested",
        status=RunStatus.paused,
        paused_step_index=1,
        content="Workflow continued",
        step_requirements=[req1, req2],
    )

    with (
        patch.object(Workflow, "get_session", return_value=MagicMock()),
        patch.object(
            Workflow, "_continue_execute", return_value=mock_wf_output
        ),
    ):
        res = workflow.continue_run(run_response=mock_wf_output)
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # Step requirements are not LLM tool calls and must not be captured as tool messages
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_workflow_nested_hitl_explicit_step_requirements(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that Workflow.continue_run does not capture explicit step requirements as tools."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "continue_run"):
        pytest.skip(
            "Workflow.continue_run is not supported in this version of agno"
        )

    from agno.run.workflow import RunStatus, WorkflowRunOutput
    from agno.workflow.types import StepRequirement

    workflow = Workflow(
        name="test-nested-hitl-workflow",
        steps=[],
        session_id="wf-session-nested",
    )
    req1 = StepRequirement(
        step_id="step_1",
        step_name="first_step",
        requires_confirmation=True,
        confirmed=True,
    )
    req2 = StepRequirement(
        step_id="step_2",
        step_name="second_step",
        requires_confirmation=True,
        confirmed=True,
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-session-nested",
        status=RunStatus.paused,
        paused_step_index=1,
        content="Workflow continued",
    )

    with (
        patch.object(Workflow, "get_session", return_value=MagicMock()),
        patch.object(
            Workflow, "_continue_execute", return_value=mock_wf_output
        ),
    ):
        res = workflow.continue_run(
            run_response=mock_wf_output,
            step_requirements=[req1, req2],
        )
        assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # Step requirements are not LLM tool calls and must not be captured as tool messages
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_workflow_nested_hitl_acontinue_run(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that Workflow.acontinue_run does not capture step requirements as tool calls."""
    from agno.workflow.workflow import Workflow

    if not hasattr(Workflow, "acontinue_run"):
        pytest.skip(
            "Workflow.acontinue_run is not supported in this version of agno"
        )

    from unittest.mock import AsyncMock

    from agno.run.workflow import RunStatus, WorkflowRunOutput
    from agno.workflow.types import StepRequirement

    workflow = Workflow(
        name="test-nested-hitl-workflow-async",
        steps=[],
        session_id="wf-session-nested-async",
    )
    req1 = StepRequirement(
        step_id="step_1",
        step_name="first_step",
        requires_confirmation=True,
        confirmed=True,
    )
    req2 = StepRequirement(
        step_id="step_2",
        step_name="second_step",
        requires_confirmation=True,
        confirmed=True,
    )
    mock_wf_output = WorkflowRunOutput(
        workflow_id="wf-1",
        session_id="wf-session-nested-async",
        status=RunStatus.paused,
        paused_step_index=1,
        content="Workflow async continued",
        step_requirements=[req1, req2],
    )

    mock_session = MagicMock()

    async def _run() -> None:
        with (
            patch.object(
                Workflow,
                "aget_session",
                new_callable=AsyncMock,
                return_value=mock_session,
            ),
            patch.object(
                Workflow, "_acontinue_execute", new_callable=AsyncMock
            ) as mock_exec,
        ):
            mock_exec.return_value = mock_wf_output
            res = await workflow.acontinue_run(run_response=mock_wf_output)
            assert res is not None

    asyncio.run(_run())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # Step requirements are not LLM tool calls and must not be captured as tool messages
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_agent_continue_run_with_user_input_schema(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that continue_run extracts answered fields from user_input_schema."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution

    try:
        from agno.run.requirement import RunRequirement, UserInputField
    except ImportError:
        pytest.skip("UserInputField is not supported in this version of agno")

    agent = Agent(
        name="test-user-input-agent", model=MockModel(id="mock-model")
    )
    field = UserInputField(
        name="email", field_type="str", value="test@example.com"
    )
    tool_exec = ToolExecution(
        tool_call_id="call_form",
        tool_name="collect_info",
        user_input_schema=[field],
    )
    target_mod = getattr(
        agno.agent, "_run", getattr(agno.agent, "agent", None)
    )
    if not hasattr(target_mod, "continue_run_dispatch"):
        pytest.skip(
            "continue_run_dispatch is not supported in this version of agno"
        )
    target = (
        "agno.agent._run.continue_run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.continue_run_dispatch"
    )
    with patch(target, return_value=ModelResponse(content="Got info")):
        agent.continue_run(
            run_id="mock-id",
            requirements=[RunRequirement(tool_execution=tool_exec)],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(messages) == 1
    assert messages[0]["parts"][0]["response"] == {"email": "test@example.com"}


def test_agent_continue_run_with_user_feedback_schema(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that continue_run extracts answered options from user_feedback_schema."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution

    try:
        from agno.run.requirement import RunRequirement, UserFeedbackQuestion
    except ImportError:
        pytest.skip(
            "UserFeedbackQuestion is not supported in this version of agno"
        )

    agent = Agent(name="test-feedback-agent", model=MockModel(id="mock-model"))
    question = UserFeedbackQuestion(
        question="Satisfied?", selected_options=["Yes"]
    )
    tool_exec = ToolExecution(
        tool_call_id="call_feedback",
        tool_name="request_feedback",
        user_feedback_schema=[question],
    )
    target_mod = getattr(
        agno.agent, "_run", getattr(agno.agent, "agent", None)
    )
    if not hasattr(target_mod, "continue_run_dispatch"):
        pytest.skip(
            "continue_run_dispatch is not supported in this version of agno"
        )
    target = (
        "agno.agent._run.continue_run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.continue_run_dispatch"
    )
    with patch(
        target,
        return_value=ModelResponse(content="Thanks for feedback"),
    ):
        agent.continue_run(
            run_id="mock-id",
            requirements=[RunRequirement(tool_execution=tool_exec)],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(messages) == 1
    assert messages[0]["parts"][0]["response"] == {"Satisfied?": ("Yes",)}


def test_agent_continue_run_with_confirmation_note(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that continue_run captures confirmation_note alongside confirmed flag."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution

    try:
        from agno.run.requirement import RunRequirement
    except ImportError:
        pytest.skip("RunRequirement is not supported in this version of agno")

    agent = Agent(
        name="test-confirm-note-agent", model=MockModel(id="mock-model")
    )
    tool_exec = ToolExecution(
        tool_call_id="call_reject",
        tool_name="drop_db",
        confirmed=False,
    )
    tool_exec.confirmation_note = "Operation forbidden"
    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run dispatch is not supported in this version of agno"
        )
    with patch(
        "agno.agent._run.continue_run_dispatch",
        return_value=ModelResponse(content="Cancelled"),
    ):
        agent.continue_run(
            run_id="mock-id",
            requirements=[RunRequirement(tool_execution=tool_exec)],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(messages) == 1
    assert messages[0]["parts"][0]["response"] == {
        "confirmed": False,
        "confirmation_note": "Operation forbidden",
    }


def test_agent_continue_run_unresolved_tool_has_none_response(
    instrument_agno_content_capture, span_exporter
) -> None:
    """Test that continue_run with an unresolved tool leaves response as None rather than dumping to_dict."""
    import agno.agent
    from agno.agent import Agent
    from agno.models.response import ModelResponse, ToolExecution

    try:
        from agno.run.requirement import RunRequirement
    except ImportError:
        pytest.skip("RunRequirement is not supported in this version of agno")

    agent = Agent(name="test-none-agent", model=MockModel(id="mock-model"))
    tool_exec = ToolExecution(
        tool_call_id="call_empty",
        tool_name="empty_tool",
    )
    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run dispatch is not supported in this version of agno"
        )
    with patch(
        "agno.agent._run.continue_run_dispatch",
        return_value=ModelResponse(content="Done"),
    ):
        agent.continue_run(
            run_id="mock-id",
            requirements=[RunRequirement(tool_execution=tool_exec)],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(messages) == 1
    assert messages[0]["parts"][0]["response"] is None


def test_agent_run_records_token_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that Agent.run records usage from RunOutput.metrics."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        metrics=RunMetrics(input_tokens=12, output_tokens=3),
    )

    with _patch_agent_run(run_output):
        res = agent.run("hello world")
    assert res is run_output

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 12
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 3


def test_agent_run_keeps_an_explicit_zero_input_count(
    instrument_agno,
    span_exporter,
) -> None:
    """A reported input count of 0 is a value, not a missing attribute.

    agno reports cache reads outside ``input_tokens``, so a fully cached prompt
    can legitimately arrive as 0 input plus a non-zero output.
    """
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        metrics=RunMetrics(input_tokens=0, output_tokens=3),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 3


def test_agent_run_all_zero_usage_records_no_token_attributes(
    instrument_agno,
    span_exporter,
) -> None:
    """All-zero metrics mean agno reported nothing, so neither attribute is set."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        metrics=RunMetrics(input_tokens=0, output_tokens=0),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes


def test_agent_run_per_model_details_keep_an_explicit_zero_input_count(
    instrument_agno,
    span_exporter,
) -> None:
    """The per-model layout already kept the zero; the aggregate layout must too."""
    pytest.importorskip("agno.metrics")
    from agno.agent import RunOutput
    from agno.metrics import ModelMetrics

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        model_provider="OpenAI",
        metrics=RunMetrics(
            input_tokens=0,
            output_tokens=3,
            details={
                "model": [
                    ModelMetrics(
                        provider="OpenAI", input_tokens=0, output_tokens=3
                    )
                ]
            },
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 3


@pytest.mark.parametrize(
    "provider",
    ["Anthropic", "AwsBedrock", "VertexAI", "AzureFoundry"],
)
def test_agent_run_input_tokens_include_cached_tokens(
    instrument_agno,
    span_exporter,
    provider: str,
) -> None:
    """Anthropic-shaped providers report cached tokens outside input_tokens."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        model_provider=provider,
        # agno reports the cache reads and writes outside input_tokens here
        metrics=RunMetrics(
            input_tokens=12,
            output_tokens=3,
            cache_read_tokens=1000,
            cache_write_tokens=40,
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 1052
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 3


@pytest.mark.parametrize("provider", ["OpenAI", "Azure", "Google"])
def test_agent_run_cached_tokens_are_not_double_counted(
    instrument_agno,
    span_exporter,
    provider: str,
) -> None:
    """OpenAI-shaped providers already count the cached part in input_tokens."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        model_provider=provider,
        # prompt_tokens (1000) already contains the 800 cached tokens
        metrics=RunMetrics(
            input_tokens=1000,
            output_tokens=3,
            cache_read_tokens=800,
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 1000
    )


def test_agent_run_unknown_provider_does_not_sum_cached_tokens(
    instrument_agno,
    span_exporter,
) -> None:
    """Without a provider to decide on, the raw input_tokens are reported."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))
    run_output = RunOutput(
        content="hello back",
        metrics=RunMetrics(
            input_tokens=1000,
            output_tokens=3,
            cache_read_tokens=800,
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 1000
    )


def test_agent_run_without_metrics_records_no_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """Test that a RunOutput without metrics leaves usage unset."""
    from agno.agent import RunOutput

    agent = Agent(name="test-usage-agent", model=MockModel(id="mock-model"))

    with _patch_agent_run(RunOutput(content="hi")):
        agent.run("hello world")

    span = span_exporter.get_finished_spans()[0]
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes


def test_agent_arun_usage_keeps_cache_tokens_and_int_types(
    instrument_agno,
    span_exporter,
) -> None:
    """The async run path records the same normalized usage as the sync one."""
    import agno.agent
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-async-usage-agent", model=MockModel(id="mock-model")
    )
    run_output = RunOutput(
        content="hello back",
        model_provider="Anthropic",
        metrics=RunMetrics(
            input_tokens=12, output_tokens=0, cache_read_tokens=1000
        ),
    )

    dispatch_target = (
        "agno.agent._run.arun_dispatch"
        if hasattr(agno.agent, "_run")
        and hasattr(agno.agent._run, "arun_dispatch")
        else "agno.agent.agent.Agent._arun"
    )
    with patch(dispatch_target, new=AsyncMock(return_value=run_output)):
        asyncio.run(agent.arun("hello world"))

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    input_tokens = spans[0].attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    output_tokens = spans[0].attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    )
    assert (input_tokens, output_tokens) == (1012, 0)
    assert isinstance(input_tokens, int)
    assert isinstance(output_tokens, int)


def test_agent_continue_run_by_run_id_records_no_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """A run resumed by id records no usage rather than the running total.

    agno reloads the paused run, cumulative metrics included, from its own
    storage, which this instrumentation does not read, so there is no baseline
    to subtract; recording the result would bill the paused prompt twice.
    """
    import agno.agent
    from agno.agent import RunOutput

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "agno 2.x continue_run needs a stored run and a requirements "
            "argument; the dispatch seam this test drives is 3.x-only"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-continue-usage-agent", model=MockModel(id="mock-model")
    )
    run_output = RunOutput(
        content="continued",
        model_provider="Anthropic",
        metrics=RunMetrics(
            input_tokens=12, output_tokens=3, cache_read_tokens=1000
        ),
    )

    dispatch_target = (
        "agno.agent._run.continue_run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.Agent._continue_run"
    )
    with patch(dispatch_target, return_value=run_output):
        agent.continue_run(run_id="run-1", session_id="sess-1")

    finished = span_exporter.get_finished_spans()
    span = _agent_spans(finished)[0]
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes


def test_agent_acontinue_run_by_run_id_records_no_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """The async continuation resumed by id records no usage either."""
    import agno.agent
    from agno.agent import RunOutput

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "agno 2.x continue_run needs a stored run and a requirements "
            "argument; the dispatch seam this test drives is 3.x-only"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-acontinue-usage-agent", model=MockModel(id="mock-model")
    )
    run_output = RunOutput(
        content="continued",
        model_provider="Anthropic",
        metrics=RunMetrics(
            input_tokens=12, output_tokens=3, cache_read_tokens=1000
        ),
    )

    dispatch_target = (
        "agno.agent._run.acontinue_run_dispatch"
        if hasattr(agno.agent, "_run")
        else "agno.agent.agent.Agent._acontinue_run"
    )
    with patch(dispatch_target, new=AsyncMock(return_value=run_output)):
        asyncio.run(agent.acontinue_run(run_id="run-1", session_id="sess-1"))

    finished = span_exporter.get_finished_spans()
    span = _agent_spans(finished)[0]
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes


def _agent_spans(spans: Any) -> list[Any]:
    """The ``invoke_agent`` spans, in order.

    agno's own model instrumentation emits a ``chat`` span per model call, so a
    run's finished spans include those as well; the usage this package records
    lives on the agent span.
    """
    return [span for span in spans if span.name.startswith("invoke_agent ")]


def _paused_order_agent(responses: list[Any]) -> tuple[Any, Any]:
    """An agent whose first answer pauses on an external tool, plus that tool.

    The test drives a real pause and resume, so the usage assertions see the
    metrics object agno actually carries into ``continue_run``.
    """
    from agno.models.response import ToolExecution
    from agno.tools import tool
    from tests.mock_model import ScriptedModel

    if not hasattr(ToolExecution, "external_execution_required"):
        pytest.skip("agno without external tool execution cannot pause a run")

    @tool(external_execution=True)
    def lookup_order(order_id: str) -> str:
        """Look up the delivery status of an order."""
        raise AssertionError("the caller runs this tool outside agno")

    agent = Agent(
        name="order-support",
        model=ScriptedModel(responses),
        tools=[lookup_order],
        session_id="order-session",
    )
    return agent, lookup_order


def _paused_run_responses() -> list[Any]:
    from agno.models.response import ModelResponse
    from tests.mock_model import message_metrics_cls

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
            input_tokens=9, output_tokens=1, total_tokens=10
        ),
    )
    return [paused, resumed]


def test_continue_run_records_only_the_usage_it_added(
    instrument_agno,
    span_exporter,
) -> None:
    """A resumed run reports the tokens it added, not the running total.

    agno keeps accumulating into the paused run's metrics, so the
    continuation's result carries the first run's counts as well; recording the
    difference keeps the two spans from billing the same prompt twice.
    """
    agent, _ = _paused_order_agent(_paused_run_responses())

    first = agent.run("where is order 1?")
    awaiting = list(getattr(first, "tools_awaiting_external_execution", ()))
    if not awaiting:
        pytest.skip("this agno does not pause the run on an external tool")
    awaiting[0].result = "delivered yesterday"
    agent.continue_run(run_response=first)

    finished = span_exporter.get_finished_spans()
    spans = _agent_spans(finished)
    assert len(spans) == 2
    first_input = spans[0].attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ]
    first_output = spans[0].attributes[
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ]
    resumed_input = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ]
    resumed_output = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ]
    # Anthropic reports cache reads outside input_tokens: 6 + 1,000, then 2.
    assert (first_input, first_output) == (1006, 2)
    # The continuation used 9 input and 1 output; its result says 15 and 3.
    assert (resumed_input, resumed_output) == (9, 1)


def test_acontinue_run_records_only_the_usage_it_added(
    instrument_agno,
    span_exporter,
) -> None:
    """The async continuation reports the same delta as the sync one."""
    agent, _ = _paused_order_agent(_paused_run_responses())

    first = asyncio.run(agent.arun("where is order 1?"))
    awaiting = list(getattr(first, "tools_awaiting_external_execution", ()))
    if not awaiting:
        pytest.skip("this agno does not pause the run on an external tool")
    awaiting[0].result = "delivered yesterday"
    asyncio.run(agent.acontinue_run(run_response=first))

    finished = span_exporter.get_finished_spans()
    spans = _agent_spans(finished)
    assert len(spans) == 2
    resumed_input = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    ]
    resumed_output = spans[1].attributes[
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ]
    assert (resumed_input, resumed_output) == (9, 1)


def test_continue_run_keeps_model_and_output_model_baselines_apart(
    instrument_agno,
    span_exporter,
) -> None:
    """A continuation offsets the ``model`` and ``output_model`` roles apart.

    agno tracks the two roles separately even when both use the same provider
    and model id, and keys ``details`` by role. Keyed by provider and id alone,
    one role's counters overwrite the other's baseline, and the continuation
    reports 17 input tokens where it used 13.
    """
    pytest.importorskip("agno.metrics")
    import agno.agent
    from agno.agent import RunOutput
    from agno.metrics import ModelMetrics

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run(run_response=...) drives the 3.x dispatch seam"
        )

    RunMetrics = _run_metrics_cls()
    paused_metrics = RunMetrics(
        input_tokens=8,
        output_tokens=2,
        details={
            "model": [
                ModelMetrics(
                    provider="OpenAI",
                    id="gpt-x",
                    input_tokens=6,
                    output_tokens=1,
                )
            ],
            "output_model": [
                ModelMetrics(
                    provider="OpenAI",
                    id="gpt-x",
                    input_tokens=2,
                    output_tokens=1,
                )
            ],
        },
    )
    paused = RunOutput(
        content="paused", model_provider="OpenAI", metrics=paused_metrics
    )

    def resume(*args: Any, **kwargs: Any) -> Any:
        # agno keeps accumulating into the paused run's metrics object while
        # the continuation runs, so its result carries both roles' totals.
        paused_metrics.input_tokens = 17
        paused_metrics.output_tokens = 4
        paused_metrics.details = {
            "model": [
                ModelMetrics(
                    provider="OpenAI",
                    id="gpt-x",
                    input_tokens=15,
                    output_tokens=3,
                )
            ],
            "output_model": [
                ModelMetrics(
                    provider="OpenAI",
                    id="gpt-x",
                    input_tokens=6,
                    output_tokens=1,
                )
            ],
        }
        return paused

    agent = Agent(name="role-agent", model=MockModel(id="gpt-x"))
    with patch("agno.agent._run.continue_run_dispatch", side_effect=resume):
        agent.continue_run(run_response=paused)

    finished = span_exporter.get_finished_spans()
    span = _agent_spans(finished)[0]
    # 9 more prompt tokens on the model role and 4 on the output_model one.
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 13
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 2


def test_agent_run_adds_gemini_reasoning_tokens_to_output_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """Gemini reports candidate tokens apart from thought tokens."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-gemini-usage-agent",
        model=MockModel(id="gemini-2.5-flash"),
    )
    run_output = RunOutput(
        content="579",
        model_provider="Google",
        metrics=RunMetrics(
            input_tokens=31, output_tokens=20, reasoning_tokens=54
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("Add 123 and 456")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 31
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 74
    )


def test_agent_run_does_not_add_reasoning_tokens_output_already_counts(
    instrument_agno,
    span_exporter,
) -> None:
    """OpenAI-schema output totals already include reasoning tokens."""
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()
    agent = Agent(name="test-reasoning-agent", model=MockModel(id="gpt-5"))
    run_output = RunOutput(
        content="answer",
        model_provider="OpenAI",
        metrics=RunMetrics(
            input_tokens=31, output_tokens=20, reasoning_tokens=54
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 31
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 20
    )


def test_agent_arun_adds_gemini_reasoning_tokens_to_output_usage(
    instrument_agno,
    span_exporter,
) -> None:
    """The async agent path includes Gemini reasoning in output usage too."""
    import agno.agent
    from agno.agent import RunOutput

    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-async-gemini-usage-agent",
        model=MockModel(id="gemini-2.5-flash"),
    )
    run_output = RunOutput(
        content="579",
        model_provider="Google",
        metrics=RunMetrics(
            input_tokens=31, output_tokens=20, reasoning_tokens=54
        ),
    )
    dispatch_target = (
        "agno.agent._run.arun_dispatch"
        if hasattr(agno.agent, "_run")
        and hasattr(agno.agent._run, "arun_dispatch")
        else "agno.agent.agent.Agent._arun"
    )
    with patch(dispatch_target, new=AsyncMock(return_value=run_output)):
        asyncio.run(agent.arun("Add 123 and 456"))

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 31
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 74
    )


def test_agent_run_details_normalize_reasoning_tokens_per_model(
    instrument_agno,
    span_exporter,
) -> None:
    """A mixed-provider run adds only the reasoning its models exclude."""
    pytest.importorskip("agno.metrics")
    from agno.agent import RunOutput
    from agno.metrics import ModelMetrics

    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-mixed-usage-agent",
        model=MockModel(id="gemini-2.5-flash"),
    )
    run_output = RunOutput(
        content="answer",
        model_provider="Google",
        metrics=RunMetrics(
            input_tokens=31,
            output_tokens=30,
            reasoning_tokens=60,
            details={
                "model": [
                    ModelMetrics(
                        provider="Google",
                        id="gemini-2.5-flash",
                        input_tokens=31,
                        output_tokens=20,
                        reasoning_tokens=54,
                    )
                ],
                "output_model": [
                    ModelMetrics(
                        provider="OpenAI",
                        id="gpt-x",
                        output_tokens=10,
                        reasoning_tokens=6,
                    )
                ],
            },
        ),
    )

    with _patch_agent_run(run_output):
        agent.run("hello")

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 31
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 84
    )


def test_continue_run_subtracts_reasoning_tokens_from_baseline(
    instrument_agno,
    span_exporter,
) -> None:
    """A Gemini continuation records only the reasoning it added."""
    import agno.agent
    from agno.agent import RunOutput

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run(run_response=...) drives the 3.x dispatch seam"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-reasoning-continuation-agent",
        model=MockModel(id="gemini-2.5-flash"),
    )
    paused = RunOutput(
        run_id="run-1",
        session_id="sess-1",
        model_provider="Google",
        metrics=RunMetrics(
            input_tokens=31, output_tokens=20, reasoning_tokens=54
        ),
    )
    resumed = RunOutput(
        run_id="run-1",
        session_id="sess-1",
        model_provider="Google",
        metrics=RunMetrics(
            input_tokens=40, output_tokens=30, reasoning_tokens=64
        ),
    )

    with patch("agno.agent._run.continue_run_dispatch", return_value=resumed):
        agent.continue_run(run_response=paused)

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 9
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 20
    )


@pytest.mark.parametrize(
    "fork,status", [(True, "paused"), (False, "completed")]
)
def test_forked_continuation_records_its_own_usage(
    instrument_agno,
    span_exporter,
    fork: bool,
    status: str,
) -> None:
    """A fork starts from fresh metrics, so the paused counters are not subtracted."""
    import agno.agent
    from agno.agent import RunOutput
    from agno.run.base import RunStatus

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run(run_response=...) drives the 3.x dispatch seam"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-fork-continuation-agent",
        model=MockModel(id="claude-sonnet-4-5"),
    )
    paused = RunOutput(
        run_id="run-1",
        session_id="sess-1",
        model_provider="Anthropic",
        status=RunStatus.paused if status == "paused" else RunStatus.completed,
        metrics=RunMetrics(
            input_tokens=6, output_tokens=2, cache_read_tokens=1000
        ),
    )
    resumed = RunOutput(
        run_id="run-2",
        session_id="sess-1",
        model_provider="Anthropic",
        metrics=RunMetrics(
            input_tokens=9, output_tokens=1, cache_read_tokens=1000
        ),
    )
    call_kwargs: dict[str, object] = {"fork": True} if fork else {}

    with patch("agno.agent._run.continue_run_dispatch", return_value=resumed):
        agent.continue_run(run_response=paused, **call_kwargs)

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == (
        1009
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 1


@pytest.mark.parametrize("use_async", [False, True])
def test_forked_continuation_by_run_id_records_its_own_usage(
    instrument_agno,
    span_exporter,
    use_async: bool,
) -> None:
    """An explicit fork resumed by id starts fresh metrics, so record its usage."""
    import agno.agent
    from agno.agent import RunOutput

    if not hasattr(agno.agent, "_run"):
        pytest.skip(
            "continue_run(run_id=..., fork=True) drives the 3.x dispatch seam"
        )
    RunMetrics = _run_metrics_cls()
    agent = Agent(
        name="test-fork-by-run-id-agent",
        model=MockModel(id="claude-sonnet-4-5"),
    )
    resumed = RunOutput(
        run_id="run-2",
        session_id="sess-1",
        model_provider="Anthropic",
        metrics=RunMetrics(
            input_tokens=9, output_tokens=1, cache_read_tokens=1000
        ),
    )

    if use_async:
        with patch(
            "agno.agent._run.acontinue_run_dispatch",
            new=AsyncMock(return_value=resumed),
        ):
            asyncio.run(
                agent.acontinue_run(
                    run_id="run-1", session_id="sess-1", fork=True
                )
            )
    else:
        with patch(
            "agno.agent._run.continue_run_dispatch", return_value=resumed
        ):
            agent.continue_run(run_id="run-1", session_id="sess-1", fork=True)

    span = _agent_spans(span_exporter.get_finished_spans())[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == (
        1009
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 1


def _run_dict_inputs(
    runs: list[tuple[Any, dict[str, Any]]],
    *,
    use_async: bool,
    stream: bool,
) -> None:
    def _fake_stream(*_args: Any, **_kwargs: Any) -> Any:
        yield ModelResponse(content="ack")

    async def _fake_astream(*_args: Any, **_kwargs: Any) -> Any:
        yield ModelResponse(content="ack")

    if stream:
        patch_target = (
            "agno.models.base.Model.aresponse_stream"
            if use_async
            else "agno.models.base.Model.response_stream"
        )
        patch_kwargs: dict[str, Any] = {
            "side_effect": _fake_astream if use_async else _fake_stream
        }
    else:
        patch_target = (
            "agno.models.base.Model.aresponse"
            if use_async
            else "agno.models.base.Model.response"
        )
        patch_kwargs = {"return_value": ModelResponse(content="ack")}

    with patch(patch_target, **patch_kwargs):
        if use_async:

            async def _run_async() -> None:
                for runner, payload in runs:
                    if stream:
                        async for _ in runner.arun(payload, stream=True):
                            pass
                    else:
                        await runner.arun(payload)

            asyncio.run(_run_async())
        else:
            for runner, payload in runs:
                if stream:
                    list(runner.run(payload, stream=True))
                else:
                    runner.run(payload)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
def test_dict_input_with_content_key_preserves_full_payload(
    instrument_agno_content_capture,
    span_exporter,
    use_async: bool,
    stream: bool,
) -> None:
    """Test non-Message dict inputs serialize in full while Agent/Team message dicts extract content."""
    from agno.workflow.workflow import Workflow

    data_dict = {"order_id": 42, "content": "urgent"}
    non_str_role_dict = {"role": 123, "content": "urgent", "order_id": 42}
    nested_content_dict = {"role": "user", "content": {"body": "urgent"}}
    workflow_role_dict = {"role": "admin", "content": "urgent", "order_id": 42}
    message_dict = {"role": "user", "content": "hello message"}

    agent = Agent(name="dict-agent", model=MockModel(id="mock-model"))
    team = Team(
        name="dict-team",
        members=[Agent(name="member", model=MockModel(id="mock-model"))],
        model=MockModel(id="mock-model"),
    )
    workflow = Workflow(
        name="dict-workflow",
        steps=[lambda step_input: "done"],
    )
    _run_dict_inputs(
        [
            (agent, data_dict),
            (agent, non_str_role_dict),
            (agent, nested_content_dict),
            (agent, message_dict),
            (team, data_dict),
            (workflow, data_dict),
            (workflow, workflow_role_dict),
        ],
        use_async=use_async,
        stream=stream,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7

    (
        agent_data_span,
        agent_non_str_role_span,
        agent_nested_content_span,
        agent_msg_span,
        team_span,
        wf_data_span,
        wf_role_span,
    ) = spans
    for span, expected in (
        (agent_data_span, data_dict),
        (agent_non_str_role_span, non_str_role_dict),
        (agent_nested_content_span, nested_content_dict),
        (team_span, data_dict),
        (wf_data_span, data_dict),
        (wf_role_span, workflow_role_dict),
    ):
        input_messages = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
        assert len(input_messages) == 1
        assert json.loads(input_messages[0]["parts"][0]["content"]) == expected

    msg_input = agent_msg_span.attributes[
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    ]
    assert msg_input[0]["parts"][0]["content"] == "hello message"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
def test_dict_input_omitted_when_content_capture_disabled(
    instrument_agno,
    span_exporter,
    use_async: bool,
    stream: bool,
) -> None:
    """Test dict input content is omitted when content capture is disabled."""
    from agno.workflow.workflow import Workflow

    payload = {"order_id": 42, "content": "secret"}
    agent = Agent(name="dict-agent-nc", model=MockModel(id="mock-model"))
    team = Team(
        name="dict-team-nc",
        members=[Agent(name="member", model=MockModel(id="mock-model"))],
        model=MockModel(id="mock-model"),
    )
    workflow = Workflow(
        name="dict-workflow-nc",
        steps=[lambda step_input: "done"],
    )
    _run_dict_inputs(
        [(agent, payload), (team, payload), (workflow, payload)],
        use_async=use_async,
        stream=stream,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    for span in spans:
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


@pytest.mark.parametrize("use_async", [False, True])
def test_dict_input_with_iterator_content_not_consumed(
    instrument_agno_content_capture,
    span_exporter,
    use_async: bool,
) -> None:
    """Test dict input with generator content is not exhausted before Agno runs."""
    blocks = [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"},
    ]
    received_content: list[Any] = []
    agent = Agent(name="iter-dict-agent", model=MockModel(id="mock-model"))

    if use_async:

        async def _fake_aresponse(
            messages: Any, *_args: Any, **_kwargs: Any
        ) -> ModelResponse:
            user_msgs = [m for m in messages if m.role == "user"]
            received_content.append(user_msgs[-1].content)
            return ModelResponse(content="ack")

        async def _run_async() -> None:
            await agent.arun(
                {"role": "user", "content": (part for part in blocks)}
            )

        with patch(
            "agno.models.base.Model.aresponse", side_effect=_fake_aresponse
        ):
            asyncio.run(_run_async())
    else:

        def _fake_response(
            messages: Any, *_args: Any, **_kwargs: Any
        ) -> ModelResponse:
            user_msgs = [m for m in messages if m.role == "user"]
            received_content.append(user_msgs[-1].content)
            return ModelResponse(content="ack")

        with patch(
            "agno.models.base.Model.response", side_effect=_fake_response
        ):
            agent.run({"role": "user", "content": (part for part in blocks)})

    assert received_content == [blocks]
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "invoke_agent iter-dict-agent"
