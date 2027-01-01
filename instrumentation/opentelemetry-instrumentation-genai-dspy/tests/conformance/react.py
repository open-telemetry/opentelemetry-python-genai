# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: basic ReAct agent run with tool execution for DSPy."""

from __future__ import annotations

import dspy
from dspy.adapters.types.tool import ToolCalls


def add(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y


class MockSyncPredict:
    signature = dspy.Signature({})

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, **kwargs: object) -> object:
        del kwargs
        self.count += 1

        class CallPred:
            next_thought = "Need to calculate 2 + 2"
            tool_calls = ToolCalls(
                tool_calls=[
                    ToolCalls.ToolCall(
                        id="call_1", name="add", args={"x": 2, "y": 2}
                    )
                ]
            )

        class SubmitPred:
            next_thought = "Done calculation"
            tool_calls = ToolCalls(
                tool_calls=[
                    ToolCalls.ToolCall(
                        id="call_2", name="submit", args={"answer": "4"}
                    )
                ]
            )

        return CallPred() if self.count == 1 else SubmitPred()


tool = dspy.Tool(add, name="add", desc="Add two numbers.")
react = dspy.ReAct("question -> answer", tools=[tool])
react.react = MockSyncPredict()
react(question="What is 2 + 2?")
