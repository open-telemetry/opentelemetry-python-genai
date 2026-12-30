# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import boto3

boto3.client("bedrock-agent-runtime").retrieve(
    knowledgeBaseId="KB1234567890",
    retrievalQuery={"text": "What is the capital of France?"},
    retrievalConfiguration={
        "vectorSearchConfiguration": {"numberOfResults": 2}
    },
)
