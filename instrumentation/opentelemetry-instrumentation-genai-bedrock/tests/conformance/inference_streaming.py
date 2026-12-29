# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import boto3

response = boto3.client("bedrock-runtime").converse_stream(
    modelId="amazon.nova-micro-v1:0",
    messages=[
        {
            "role": "user",
            "content": [{"text": "Say this is a test"}],
        }
    ],
    inferenceConfig={
        "maxTokens": 10,
        "temperature": 0.8,
        "topP": 1,
        "stopSequences": ["|"],
    },
)
for _ in response["stream"]:
    pass
