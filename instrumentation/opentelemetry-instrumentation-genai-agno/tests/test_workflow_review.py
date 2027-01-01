# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Human review answers exported by Agno workflow continuations."""

from __future__ import annotations

import json
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
from agno.workflow.workflow import Workflow

from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.instrumentor import instrument

pytestmark = pytest.mark.skipif(
    not hasattr(Workflow, "continue_run"),
    reason="Agno has no workflow continuation API",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "fields, expected",
    [
        (
            {
                "requires_user_input": True,
                "user_input": {"count": 0, "flag": False, "text": ""},
            },
            {"user_input": {"count": 0, "flag": False, "text": ""}},
        ),
        (
            {
                "requires_user_input": True,
                "user_input_schema": [
                    ("count", 0),
                    ("flag", False),
                    ("text", ""),
                    ("optional", None),
                ],
            },
            {"user_input": {"count": 0, "flag": False, "text": ""}},
        ),
        (
            {
                "requires_user_input": True,
                "user_input": {"count": 1},
                "user_input_schema": [("count", 0)],
            },
            {"user_input": {"count": 1}},
        ),
        (
            {
                "requires_route_selection": True,
                "available_choices": ["a", "b"],
                "selected_choices": ["b"],
            },
            {"selected_choices": ["b"]},
        ),
        (
            {
                "requires_output_review": True,
                "confirmed": True,
                "edited_output": {"text": "new"},
            },
            {"confirmed": True, "edited_output": {"text": "new"}},
        ),
        ({"executor_requirements": [{"result": "private"}]}, None),
        ({"requires_confirmation": True, "user_input": {"partial": 1}}, None),
        (None, None),
    ],
    ids=[
        "input",
        "schema-input",
        "explicit-input-precedence",
        "choices",
        "edit",
        "executor",
        "unresolved",
        "empty",
    ],
)
async def test_explicit_review_answers(
    instrument_agno_content_capture, span_exporter, use_async, fields, expected
):
    from agno.run.workflow import RunStatus, WorkflowRunOutput
    from agno.workflow.types import StepRequirement, UserInputField

    if fields and "user_input_schema" in fields:
        fields = {
            **fields,
            "user_input_schema": [
                UserInputField(
                    name=name,
                    field_type="str",
                    value=value,
                    required=value is not None,
                    description="private prompt",
                    allowed_values=["private choice"],
                )
                for name, value in fields["user_input_schema"]
            ],
        }

    workflow = Workflow(name="review", steps=[])
    previous = StepRequirement(
        step_id="old", requires_confirmation=True, confirmed=True
    )
    response = WorkflowRunOutput(
        workflow_id="review",
        session_id="session",
        status=RunStatus.paused,
        paused_step_index=0,
        step_requirements=[previous],
    )
    requirements = (
        []
        if fields is None
        else [
            previous,
            StepRequirement(
                step_id="private", confirmation_message="internal", **fields
            ),
        ]
    )
    # Stub session storage and execution after Agno validates the review.
    with (
        patch.object(
            Workflow,
            "aget_session" if use_async else "get_session",
            return_value=MagicMock(),
        ),
        patch.object(
            Workflow,
            "_acontinue_execute" if use_async else "_continue_execute",
            return_value=response,
        ),
        pytest.raises(ValueError, match="unresolved step requirements")
        if fields and fields.get("requires_confirmation")
        else nullcontext(),
    ):
        if use_async:
            await workflow.acontinue_run(
                response, step_requirements=requirements
            )
        else:
            workflow.continue_run(response, step_requirements=requirements)

    (span,) = span_exporter.get_finished_spans()
    if expected is None:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    else:
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert message["role"] == "user"
        (part,) = message["parts"]
        assert part["type"] == "text"
        assert json.loads(part["content"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "approved", [False, True], ids=["rejected", "approved-after-rejection"]
)
@pytest.mark.parametrize(
    "mode", ["NO_CONTENT", "EVENT_ONLY", "SPAN_ONLY", "SPAN_AND_EVENT"]
)
async def test_confirmation_capture(
    mode,
    approved,
    stream,
    use_async,
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    log_exporter,
):
    from agno.db.in_memory import InMemoryDb
    from agno.run.workflow import RunStatus
    from agno.workflow.step import Step
    from agno.workflow.types import HumanReview, StepInput, StepOutput

    def execute(step_input: StepInput) -> StepOutput:
        return StepOutput(content=step_input.input)

    workflow = Workflow(
        name="review",
        db=InMemoryDb(),
        steps=[
            Step(
                name="reviewed step",
                executor=execute,
                human_review=HumanReview(requires_confirmation=True),
            )
        ],
    )
    response = workflow.run("workflow input")
    assert response.status == RunStatus.paused
    (requirement,) = response.step_requirements
    requirement.reject("sensitive review")
    if approved:
        requirement.confirm()

    with instrument(
        AgnoInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=mode,
    ):
        if use_async:
            result = await workflow.acontinue_run(response, stream=stream)
            if stream:
                assert [chunk async for chunk in result]
        else:
            result = workflow.continue_run(response, stream=stream)
            if stream:
                assert list(result)

    (span,) = span_exporter.get_finished_spans()
    if mode in ("SPAN_ONLY", "SPAN_AND_EVENT"):
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert message["role"] == "user"
        (part,) = message["parts"]
        assert part["type"] == "text"
        expected = {"confirmed": approved}
        if not approved:
            expected["rejection_feedback"] = "sensitive review"
        assert json.loads(part["content"]) == expected
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert "sensitive review" not in str(span.attributes)
    # Successful WorkflowInvocation spans have no corresponding content event.
    assert not log_exporter.get_finished_logs()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_run_id_does_not_capture_stored_review(
    instrument_agno_content_capture, span_exporter, use_async
):
    from agno.run.workflow import RunStatus, WorkflowRunOutput
    from agno.workflow.types import StepRequirement

    response = WorkflowRunOutput(
        workflow_id="review",
        status=RunStatus.paused,
        paused_step_index=0,
        step_requirements=[
            StepRequirement(
                step_id="stored", requires_confirmation=True, confirmed=False
            )
        ],
    )
    workflow = Workflow(name="review", steps=[])
    with patch.object(
        Workflow,
        "aget_run_output" if use_async else "get_run_output",
        return_value=response,
    ) as fetch:
        if use_async:
            await workflow.acontinue_run(run_id="id", session_id="session")
        else:
            workflow.continue_run(run_id="id", session_id="session")

    fetch.assert_called_once_with(run_id="id", session_id="session")
    (span,) = span_exporter.get_finished_spans()
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
