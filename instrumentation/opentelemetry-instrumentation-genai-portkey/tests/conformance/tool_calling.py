# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Any

from portkey_ai import Portkey

client = Portkey(
    base_url=os.environ["PORTKEY_BASE_URL"],
    provider="google",
    Authorization=os.environ["GEMINI_API_KEY"],
)
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                },
                "required": ["city"],
            },
        },
    }
]
messages: list[dict[str, Any]] = [
    {
        "role": "user",
        "content": "What is the weather in SF?",
    }
]
first = client.chat.completions.create(
    messages=messages,
    model="gemini-3.5-flash",
    tools=tools,
    stream=False,
)
assistant_message = first.choices[0].message
tool_calls = [
    {
        "id": tc.id,
        "type": tc.type,
        "function": {
            "name": tc.function.name,
            "arguments": tc.function.arguments,
        },
    }
    for tc in (assistant_message.tool_calls or [])
]
messages.append(
    {
        "role": "assistant",
        "content": assistant_message.content,
        "tool_calls": tool_calls,
    }
)
for tc in assistant_message.tool_calls or []:
    messages.append(
        {
            "role": "tool",
            "content": "65 degrees and sunny",
            "tool_call_id": tc.id,
        }
    )
client.chat.completions.create(
    messages=messages,
    model="gemini-3.5-flash",
    stream=False,
)
