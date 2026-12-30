# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

OpenAI().responses.create(
    model="gpt-4o-mini",
    input="Search for OpenTelemetry.",
    tools=[{"type": "web_search"}],
)
