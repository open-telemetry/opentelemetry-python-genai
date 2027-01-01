# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import boto3

WEATHER_TOOL = {
    "toolSpec": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The name of the city",
                    }
                },
                "required": ["location"],
            }
        },
    }
}

boto3.client("bedrock-runtime").converse(
    modelId="amazon.nova-micro-v1:0",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "text": "What is the weather in Seattle and San Francisco today?"
                }
            ],
        }
    ],
    toolConfig={"tools": [WEATHER_TOOL]},
)
