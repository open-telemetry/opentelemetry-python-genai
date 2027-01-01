# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from anthropic import Anthropic

client = Anthropic()
messages = client.beta.messages if "--beta" in sys.argv else client.messages
messages.create(
    model="claude-sonnet-5-5",
    max_tokens=256,
    messages=[{"role": "user", "content": "What is the weather in SF?"}],
    tools=[
        {
            "name": "get_weather",
            "description": "Get weather by city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ],
)
