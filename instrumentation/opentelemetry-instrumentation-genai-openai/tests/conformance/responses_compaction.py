# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

# Well past ``compact_threshold`` so the server compacts during the request.
COMPACTION_TRIGGER_INPUT = (
    "Remember this sentence for later. " * 400 + "Now say this is a test."
)

OpenAI().responses.create(
    model="gpt-5.4",
    instructions="You are a helpful assistant.",
    input=COMPACTION_TRIGGER_INPUT,
    extra_body={
        "context_management": [
            {"type": "compaction", "compact_threshold": 1000}
        ]
    },
)
