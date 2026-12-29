# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool, ToolOutput


def fetch_weather(city: str = "Paris") -> str:
    """Fetch weather for a city."""
    return city


async def error_output(city: str) -> ToolOutput:
    return ToolOutput(
        content="Service unavailable",
        tool_name="fetch_weather",
        raw_input={"city": city},
        raw_output=None,
        is_error=True,
    )


async def main() -> None:
    tool = FunctionTool.from_defaults(
        fetch_weather, async_callback=error_output
    )
    agent = FunctionAgent(
        name="weather-agent",
        description="Answers weather questions.",
        llm=MockFunctionCallingLLM(is_chat_model=True),
        tools=[tool],
        streaming=False,
    )
    await agent.run(user_msg="Weather in Paris?")


asyncio.run(main())
