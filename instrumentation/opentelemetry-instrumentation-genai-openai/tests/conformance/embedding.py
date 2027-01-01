# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

client = OpenAI()
kwargs = {
    "input": "The quick brown fox jumps over the lazy dog",
    "model": "text-embedding-3-small",
}
client.embeddings.create(**kwargs)
# Not parsed: the span must not depend on the caller's parse().
client.embeddings.with_raw_response.create(**kwargs)
