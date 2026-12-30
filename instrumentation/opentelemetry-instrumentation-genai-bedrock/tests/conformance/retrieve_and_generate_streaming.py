# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import boto3

response = boto3.client("bedrock-agent-runtime").retrieve_and_generate_stream(
    input={"text": "What is the capital of France?"},
    retrieveAndGenerateConfiguration={
        "type": "KNOWLEDGE_BASE",
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": "KB1234567890",
            "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
        },
    },
    sessionId="conformance-session-1",
)
for _ in response["stream"]:
    pass
