# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from anthropic import Anthropic

beta = "--beta" in sys.argv
raw = "--raw" in sys.argv
stream = "--stream" in sys.argv

client = Anthropic()
messages = client.beta.messages if beta else client.messages
if raw:
    messages = messages.with_raw_response

options = {}
if stream:
    options["stream"] = True
if not beta and not raw:
    options["service_tier"] = "auto"

prompt = "Say hi." if stream else "Say hello in one word."
response = messages.create(
    model="claude-sonnet-5-5",
    max_tokens=100,
    messages=[{"role": "user", "content": prompt}],
    **options,
)
if raw:
    response = response.parse()
if stream:
    with response:
        for _ in response:
            pass
