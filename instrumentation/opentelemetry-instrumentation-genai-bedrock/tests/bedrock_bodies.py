# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""The request bodies and model ids shared by the sync and async tests.

Shared so the sync and async suites send the same bytes and can replay the
same cassette: ``gen_ai.request.*`` comes from the body, so a drift between
the two suites would silently stop testing the same thing.
"""

from __future__ import annotations

import json

#: Anthropic chat request: token and sampling parameters, a system
#: instruction and one user message.
ANTHROPIC_MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"
ANTHROPIC_REQUEST = json.dumps(
    {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 50,
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": 40,
        "system": "You are a helpful assistant.",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello"}],
            }
        ],
    }
).encode()

#: Llama request for the streaming API: a text prompt rather than messages.
LLAMA_MODEL_ID = "meta.llama3-8b-instruct-v1:0"
LLAMA_REQUEST = json.dumps(
    {
        "prompt": "Say this is a test",
        "max_gen_len": 10,
        "temperature": 0.8,
        "top_p": 0.9,
    }
).encode()

#: Titan embedding request. The recorded response carries no vector, so the
#: dimension count can only come from this body.
TITAN_MODEL_ID = "amazon.titan-embed-text-v2:0"
TITAN_REQUEST = json.dumps(
    {
        "inputText": "Hello world",
        "dimensions": 512,
        "normalize": True,
    }
).encode()

#: OpenAI Chat Completions request, which nests each tool under ``function``,
#: and the tool definitions its span should carry.
OPENAI_MODEL_ID = "openai.gpt-oss-20b-1:0"
OPENAI_TOOLS_REQUEST = json.dumps(
    {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"}
        ],
        "max_completion_tokens": 200,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    }
)
OPENAI_TOOL_DEFINITIONS = (
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ("city",),
        },
    },
)
