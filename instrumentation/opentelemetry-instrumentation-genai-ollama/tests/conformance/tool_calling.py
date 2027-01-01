# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

import ollama

ollama.Client(host=os.environ["OLLAMA_HOST"]).chat(
    model="qwen2.5:0.5b",
    messages=[
        {
            "role": "user",
            "content": "What is the weather in Paris? Use the tool.",
        }
    ],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    options={"temperature": 0},
)
