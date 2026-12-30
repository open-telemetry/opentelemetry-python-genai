# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json

import boto3

response = boto3.client("bedrock-runtime").invoke_model(
    modelId="meta.llama3-8b-instruct-v1:0",
    body=json.dumps(
        {
            "prompt": "Say this is a test",
            "max_gen_len": 10,
            "temperature": 0.8,
            "top_p": 0.9,
        }
    ),
)
response["body"].read()
