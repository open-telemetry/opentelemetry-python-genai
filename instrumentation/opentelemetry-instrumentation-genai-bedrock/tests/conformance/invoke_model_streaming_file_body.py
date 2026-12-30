# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import io
import json

import boto3

response = boto3.client("bedrock-runtime").invoke_model_with_response_stream(
    modelId="meta.llama3-8b-instruct-v1:0",
    body=io.BytesIO(
        json.dumps(
            {
                "prompt": "Say this is a test",
                "max_gen_len": 10,
                "temperature": 0.8,
                "top_p": 0.9,
            }
        ).encode()
    ),
)
for _ in response["body"]:
    pass
