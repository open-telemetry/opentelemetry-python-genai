# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from anthropic import Anthropic

client = Anthropic()
messages = client.beta.messages if "--beta" in sys.argv else client.messages
messages.create(
    model="claude-sonnet-5-5",
    max_tokens=256,
    messages=[{"role": "user", "content": "Search for OpenTelemetry."}],
    tools=[
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
    ],
)
