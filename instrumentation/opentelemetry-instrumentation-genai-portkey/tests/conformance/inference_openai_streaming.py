# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

from portkey_ai import Portkey

client = Portkey(
    provider="openai",
    Authorization=os.environ["OPENAI_API_KEY"],
)
stream = client.chat.completions.create(
    messages=[{"role": "user", "content": "Say this is a test"}],
    model="gpt-4o-mini",
    stream=True,
    stream_options={"include_usage": True},
)
for _ in stream:
    pass
