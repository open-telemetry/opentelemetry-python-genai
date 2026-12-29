# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import io
import json

import boto3

# The recorded response carries no vector, so the dimension count on the span
# can only come from this body.
response = boto3.client("bedrock-runtime").invoke_model(
    modelId="amazon.titan-embed-text-v2:0",
    body=io.BytesIO(
        json.dumps({"inputText": "Hello world", "dimensions": 512}).encode()
    ),
)
response["body"].read()
