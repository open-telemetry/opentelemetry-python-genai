# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: local callable Embedder execution for DSPy."""

from __future__ import annotations

from typing import Any

import dspy


def _dummy_embedder(texts: list[str], **kwargs: Any) -> list[list[float]]:
    del kwargs
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


embedder = dspy.Embedder(
    _dummy_embedder,
    caching=False,
    encoding_format="float",
    api_base="https://api.openai.com:443/v1",
)
embedder(["hello", "world"])
