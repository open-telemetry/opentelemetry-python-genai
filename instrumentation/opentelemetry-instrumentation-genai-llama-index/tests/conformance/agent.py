# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from llama_index.core.agent.workflow import FunctionAgent, ReActAgent
from llama_index.core.llms import ChatMessage, MockFunctionCallingLLM
from llama_index.llms.openai import OpenAI


async def weather(city: str = "Paris") -> str:
    """Get the weather for a city."""
    return f"Sunny in {city}"


async def main() -> None:
    agent = FunctionAgent(
        name="weather-agent",
        description="Answers weather questions.",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        tools=[weather],
        streaming=False,
    )
    await agent.run(user_msg="What is the weather?")

    react_agent = ReActAgent(
        name="react-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=lambda *_args, **_kwargs: ChatMessage(
                role="assistant",
                content="Thought: I know the answer.\nAnswer: Four.",
            ),
        ),
        streaming=False,
    )
    await react_agent.run(user_msg="What is two plus two?")

    provider_agent = FunctionAgent(
        name="provider-agent",
        llm=OpenAI(model="gpt-4o-mini", temperature=0.1),
        streaming=False,
    )
    await provider_agent.run(user_msg="Hello!")


asyncio.run(main())
