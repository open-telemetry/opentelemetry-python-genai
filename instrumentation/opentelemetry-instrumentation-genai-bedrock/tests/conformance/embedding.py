# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json

import boto3

response = boto3.client("bedrock-runtime").invoke_model(
    modelId="amazon.titan-embed-text-v1",
    body=json.dumps(
        {"inputText": "The quick brown fox jumps over the lazy dog"}
    ),
)
response["body"].read()
