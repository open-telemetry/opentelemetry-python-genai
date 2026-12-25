# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

with OpenAI().responses.create(
    model="gpt-4o-mini",
    instructions="You are a helpful assistant.",
    input="Say this is a test",
    stream=True,
) as stream:
    for _ in stream:
        pass
