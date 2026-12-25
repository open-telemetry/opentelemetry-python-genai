# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

stream = OpenAI().responses.retrieve(
    "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890",
    stream=True,
    starting_after=3,
)
for _ in stream:
    pass
