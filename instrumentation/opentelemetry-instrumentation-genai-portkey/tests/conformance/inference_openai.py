# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

from portkey_ai import Portkey

client = Portkey(
    provider="openai",
    Authorization=os.environ["OPENAI_API_KEY"],
)
client.chat.completions.create(
    messages=[{"role": "user", "content": "Say this is a test"}],
    model="gpt-4o-mini",
    stream=False,
)
