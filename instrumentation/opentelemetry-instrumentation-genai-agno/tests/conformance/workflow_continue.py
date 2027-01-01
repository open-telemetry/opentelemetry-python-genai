# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume a rejected human review without calling a model or database."""

import argparse

from agno.run.workflow import RunStatus, WorkflowRunOutput
from agno.workflow.types import StepRequirement
from agno.workflow.workflow import Workflow

parser = argparse.ArgumentParser()
parser.add_argument("--stream", action="store_true")
args = parser.parse_args()

response = WorkflowRunOutput(
    workflow_id="review",
    status=RunStatus.paused,
    paused_step_index=0,
    step_requirements=[
        StepRequirement(
            step_id="private",
            requires_confirmation=True,
            confirmed=False,
            rejection_feedback="revise",
        )
    ],
)
workflow = Workflow(name="review", steps=[])
result = workflow.continue_run(run_response=response, stream=args.stream)
if args.stream:
    assert list(result)
