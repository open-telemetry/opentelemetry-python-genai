# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: Embedder execution for DSPy."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import dspy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from conftest import run_mock_server


def _dummy_embedder(texts: list[str], **kwargs: Any) -> list[list[float]]:
    del kwargs
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


mode = sys.argv[1] if len(sys.argv) > 1 else "local"
if mode == "local":
    embedder = dspy.Embedder(
        _dummy_embedder,
        caching=False,
        encoding_format="float",
        api_base="https://api.openai.com:443/v1",
    )
    embedder(["hello", "world"])
elif mode == "hosted":
    with run_mock_server() as server:
        embedder = dspy.Embedder(
            "openai/text-embedding-3-small",
            caching=False,
            encoding_format="float",
            api_base=server.url,
        )
        embedder(["hello", "world"])
else:
    raise ValueError(f"Unknown embedder conformance mode: {mode}")
