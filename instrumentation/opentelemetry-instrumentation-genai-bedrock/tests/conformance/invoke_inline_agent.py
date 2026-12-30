# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import boto3

response = boto3.client("bedrock-agent-runtime").invoke_inline_agent(
    foundationModel="arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-haiku-20241022-v1:0",
    instruction="You are a helpful inline assistant for testing OpenTelemetry.",
    sessionId="conformance-inline-session-1",
    inputText="What is the capital of France?",
    agentName="test-inline-agent",
    actionGroups=[
        {
            "actionGroupName": "CustomTools",
            "functionSchema": {
                "functions": [
                    {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "city": {"type": "string", "required": True},
                        },
                    }
                ]
            },
        },
    ],
)
for _ in response["completion"]:
    pass
