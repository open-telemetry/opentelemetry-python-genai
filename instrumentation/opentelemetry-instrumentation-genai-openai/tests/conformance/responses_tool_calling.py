# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
# Tool outputs are pinned to the recorded cassette's second request body.
WEATHER_BY_LOCATION: dict[str, dict[str, Any]] = {
    "Seattle, WA": {
        "location": "Seattle, WA",
        "temperature": 58,
        "unit": "F",
        "conditions": "rain",
    },
    "San Francisco, CA": {
        "location": "San Francisco, CA",
        "temperature": 65,
        "unit": "F",
        "conditions": "fog",
    },
}
TOOLS: list[Any] = [
    {
        "type": "function",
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
        "strict": True,
    }
]

client = OpenAI()
first = client.responses.create(
    model=DEFAULT_MODEL,
    input="What's the weather in Seattle and San Francisco today?",
    tool_choice="auto",
    tools=TOOLS,
)
conversation: list[Any] = [
    item.model_dump(exclude_none=True) for item in first.output
]
conversation += [
    {
        "type": "function_call_output",
        "call_id": item.call_id,
        "output": json.dumps(
            WEATHER_BY_LOCATION[json.loads(item.arguments)["location"]]
        ),
    }
    for item in first.output
    if item.type == "function_call"
]
client.responses.create(
    model=DEFAULT_MODEL,
    input=conversation,
    tool_choice="auto",
    tools=TOOLS,
)
