# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
# Tool outputs are pinned to the recorded cassette's second request body.
WEATHER_BY_LOCATION: dict[str, str] = {
    "Seattle, WA": "50 degrees and raining",
    "San Francisco, CA": "70 degrees and sunny",
}
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. Boston, MA",
                },
            },
            "required": ["location"],
            "additionalProperties": False,
        },
    },
}

client = OpenAI()
messages: list[Any] = [
    {"role": "system", "content": "You're a helpful assistant."},
    {
        "role": "user",
        "content": "What's the weather in Seattle and San Francisco today?",
    },
]
first = client.chat.completions.create(
    messages=messages,
    model=DEFAULT_MODEL,
    tool_choice="auto",
    tools=[WEATHER_TOOL],
)
assistant_message = first.choices[0].message
messages.append(assistant_message.model_dump(exclude_none=True))
for tc in assistant_message.tool_calls or []:
    location = json.loads(tc.function.arguments)["location"]
    messages.append(
        {
            "role": "tool",
            "content": WEATHER_BY_LOCATION[location],
            "tool_call_id": tc.id,
        }
    )
client.chat.completions.create(messages=messages, model=DEFAULT_MODEL)
