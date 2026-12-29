# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

client = OpenAI()
first = client.responses.create(
    model="gpt-4o-mini",
    input="Remember that my favorite color is blue.",
)
client.responses.create(
    model="gpt-4o-mini",
    input="What is my favorite color?",
    previous_response_id=first.id,
)
