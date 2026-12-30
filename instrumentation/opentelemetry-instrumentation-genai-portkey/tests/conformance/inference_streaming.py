# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

from portkey_ai import Portkey

client = Portkey(
    base_url=os.environ["PORTKEY_BASE_URL"],
    provider="google",
    Authorization=os.environ["GEMINI_API_KEY"],
)
stream = client.chat.completions.create(
    messages=[{"role": "user", "content": "Say this is a test"}],
    model="gemini-3.5-flash",
    stream=True,
    service_tier="flex",
)
for _ in stream:
    pass
