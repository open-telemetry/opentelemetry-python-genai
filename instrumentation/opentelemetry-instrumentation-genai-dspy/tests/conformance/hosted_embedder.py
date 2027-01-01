# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: hosted Embedder execution for DSPy."""

from __future__ import annotations

import os

import dspy

embedder = dspy.Embedder(
    "openai/text-embedding-3-small",
    caching=False,
    encoding_format="float",
    api_base=os.environ["OPENAI_BASE_URL"],
)
embedder(["hello", "world"])
