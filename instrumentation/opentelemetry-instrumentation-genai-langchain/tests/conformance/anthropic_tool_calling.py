# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool


@tool
def get_current_weather(location: str) -> str:
    """Get the current weather in a given location."""
    return f"The weather in {location} is sunny."


llm = ChatAnthropic(model="claude-sonnet-5-5", max_tokens=1024).bind_tools(
    [get_current_weather]
)
llm.invoke([HumanMessage(content="What's the weather in Seattle?")])
