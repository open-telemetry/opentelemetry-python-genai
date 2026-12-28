# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

client = OpenAI()
client.completions.create(
    model="gpt-3.5-turbo-instruct",
    prompt="Say this is a test",
    max_tokens=16,
)
stream = client.completions.create(
    model="gpt-3.5-turbo-instruct",
    prompt="Say this is a test",
    max_tokens=16,
    stream=True,
    stream_options={"include_usage": True},
)
for _ in stream:
    pass
