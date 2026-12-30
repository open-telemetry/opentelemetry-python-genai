# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

import ollama

ollama.Client(host=os.environ["OLLAMA_HOST"]).chat(
    model="qwen2.5:0.5b",
    messages=[{"role": "user", "content": "Say this is a test"}],
)
