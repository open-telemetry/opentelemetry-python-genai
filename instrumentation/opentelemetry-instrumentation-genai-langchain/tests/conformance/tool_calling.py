# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Tool outputs are pinned to the recorded cassette's second request body.
WEATHER_BY_LOCATION: dict[str, str] = {
    "Seattle, WA": "50 degrees and raining",
    "San Francisco, CA": "70 degrees and sunny",
}


@tool(
    args_schema={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city and state, e.g. Boston, MA",
            },
        },
        "required": ["location"],
        "additionalProperties": False,
    }
)
def get_current_weather(location: str) -> str:
    """Get the current weather in a given location"""
    return WEATHER_BY_LOCATION[location]


llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(
    [get_current_weather], tool_choice="auto"
)
messages: list[BaseMessage] = [
    SystemMessage(content="You're a helpful assistant."),
    HumanMessage(
        content="What's the weather in Seattle and San Francisco today?"
    ),
]
response = llm.invoke(messages)
messages.append(response)
for call in response.tool_calls:
    messages.append(get_current_weather.invoke(call))
llm.invoke(messages)
