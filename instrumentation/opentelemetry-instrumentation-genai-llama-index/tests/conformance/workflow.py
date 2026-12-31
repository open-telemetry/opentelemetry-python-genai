# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from llama_index.core.agent.workflow import (
    AgentWorkflow,
    FunctionAgent,
    ReActAgent,
)
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, MockFunctionCallingLLM


async def main() -> None:
    handoff = ToolCallBlock(
        tool_call_id="handoff-call",
        tool_name="handoff",
        tool_kwargs={
            "to_agent": "react-member",
            "reason": "The ReAct agent should answer.",
        },
    )
    function_agent = FunctionAgent(
        name="function-member",
        description="Routes the request.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda *_args, **_kwargs: ChatMessage(
                role="assistant", blocks=[handoff]
            ),
        ),
        streaming=False,
    )
    react_agent = ReActAgent(
        name="react-member",
        description="Answers the request.",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda *_args, **_kwargs: ChatMessage(
                role="assistant",
                content="Thought: I can answer.\nAnswer: complete",
            ),
        ),
        streaming=False,
    )
    workflow = AgentWorkflow(
        agents=[function_agent, react_agent],
        root_agent="function-member",
    )
    # An earlier turn that called a tool, replayed as history.
    chat_history = [
        ChatMessage(role="user", content="What is the weather?"),
        ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="weather-call",
                    tool_name="weather",
                    tool_kwargs={"city": "Paris"},
                )
            ],
        ),
        ChatMessage(
            role="tool",
            content="Sunny in Paris",
            additional_kwargs={"tool_call_id": "weather-call"},
        ),
    ]
    await workflow.run(
        user_msg="Complete the request", chat_history=chat_history
    )


asyncio.run(main())
