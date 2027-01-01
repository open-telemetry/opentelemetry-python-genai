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
    await workflow.run(user_msg="Complete the request")


asyncio.run(main())
