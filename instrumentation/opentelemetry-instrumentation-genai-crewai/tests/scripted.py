# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic CrewAI LLM and tools shared by the tests."""

from __future__ import annotations

import json
from typing import Any

from crewai import BaseLLM
from crewai.tools import BaseTool, tool
from crewai.tools.tool_failure import ToolFailure
from pydantic import BaseModel, Field

FINAL_ANSWER = "Thought: I now know the final answer\nFinal Answer: {}"
REACT_ADD = (
    "Thought: I should add the numbers.\nAction: add\n"
    'Action Input: {"left": 2, "right": 3}'
)


def native_add_call(call_id: str | None = "call_add_1") -> dict[str, Any]:
    tool_call: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": "add",
            "arguments": json.dumps({"left": 2, "right": 3}),
        },
    }
    if call_id is not None:
        tool_call["id"] = call_id
    return tool_call


class ScriptedLLM(BaseLLM):
    """A custom LLM returning scripted responses, without provider access."""

    model: str = "scripted-model"
    responses: list[Any] = Field(default_factory=list)
    native: bool = False
    calls: int = 0

    def __init__(
        self,
        model: str = "scripted-model",
        responses: list[Any] | None = None,
        native: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.responses = list(responses or [])
        self.native = native
        self.calls = 0

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> Any:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(response, BaseException):
            raise response
        return response

    async def acall(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> Any:
        return self.call(messages)

    def supports_function_calling(self) -> bool:
        return self.native

    def supports_stop_words(self) -> bool:
        return False


class AddArgs(BaseModel):
    left: int = Field(description="First addend")
    right: int = Field(description="Second addend")


class AddTool(BaseTool):
    name: str = "add"
    description: str = "Add two integers."
    args_schema: type[BaseModel] = AddArgs

    def _run(self, left: int, right: int) -> int:
        return left + right

    async def _arun(self, left: int, right: int) -> int:
        return left + right


class FlakyAddTool(AddTool):
    """Fails its first ``failures`` runs, then adds."""

    failures: int = 1
    runs: int = 0

    def _run(self, left: int, right: int) -> int:
        self.runs += 1
        if self.runs <= self.failures:
            raise RuntimeError(f"flaky run {self.runs}")
        return left + right

    async def _arun(self, left: int, right: int) -> int:
        return self._run(left, right)


TOOL_ERROR = ValueError("boom")


class FailingTool(BaseTool):
    name: str = "explode"
    description: str = "Always fails."
    args_schema: type[BaseModel] = AddArgs

    def _run(self, left: int, right: int) -> int:
        raise TOOL_ERROR

    async def _arun(self, left: int, right: int) -> int:
        raise TOOL_ERROR


TOOL_FAILURE = ToolFailure(
    message="Channel C123 was not found.", code="channel_not_found"
)


class ReportingTool(BaseTool):
    """Returns a ``ToolFailure`` instead of raising."""

    name: str = "report"
    description: str = "Always reports a failure."
    args_schema: type[BaseModel] = AddArgs

    def _run(self, left: int, right: int) -> ToolFailure:
        return TOOL_FAILURE

    async def _arun(self, left: int, right: int) -> ToolFailure:
        return TOOL_FAILURE


@tool("Multiply Numbers")
def multiply(left: int, right: int) -> int:
    """Multiply two integers."""
    return left * right


@tool("Async Multiply")
async def async_multiply(left: int, right: int) -> int:
    """Multiply two integers asynchronously."""
    return left * right
