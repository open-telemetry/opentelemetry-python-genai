# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

import ollama

ollama.Client(host=os.environ["OLLAMA_HOST"]).embed(
    model="nomic-embed-text",
    input="The quick brown fox jumps over the lazy dog",
)
