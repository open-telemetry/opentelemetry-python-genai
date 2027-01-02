# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json

import boto3

WEATHER_TOOL = {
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

response = boto3.client("bedrock-runtime").invoke_model_with_response_stream(
    modelId="openai.gpt-oss-20b-1:0",
    body=json.dumps(
        {
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"}
            ],
            "max_completion_tokens": 200,
            "tools": [WEATHER_TOOL],
        }
    ),
)
for _ in response["body"]:
    pass
