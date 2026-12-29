# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios: retrieval execution for DSPy."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import dspy
import numpy as np
from dspy.dsp.utils import dotdict
from dspy.retrievers.embeddings import EmbeddingsWithScores


class _DummyPassage:
    def __init__(self, text: str, pid: str, score: float) -> None:
        self.long_text = text
        self.pid = pid
        self.score = score


class _DummyRM:
    def __call__(self, query: str, k: int = 3, **kwargs: Any) -> list[Any]:
        del kwargs
        return [
            _DummyPassage(
                f"Passage {i} for {query}",
                pid=f"doc-{i}",
                score=round(0.95 - (i * 0.1), 2),
            )
            for i in range(k)
        ]


mode = sys.argv[1] if len(sys.argv) > 1 else "retrieve"
if mode == "retrieve":
    dspy.settings.configure(rm=_DummyRM())
    retrieve = dspy.Retrieve(k=2)
    retrieve("What is OpenTelemetry?")
elif mode == "colbertv2":

    def fake_get_request(url: str, query: str, k: int) -> list[Any]:
        del url
        return [
            dotdict(
                {
                    "long_text": f"ColBERT result {i} for {query}",
                    "pid": 100 + i,
                    "score": round(0.95 - (i * 0.1), 2),
                }
            )
            for i in range(k)
        ]

    colbert = dspy.ColBERTv2(url="http://colbert.example.com:8893/api/search")
    with patch(
        "dspy.dsp.colbertv2.colbertv2_get_request",
        side_effect=fake_get_request,
    ):
        colbert("What is OpenTelemetry?", k=2)
elif mode == "embeddings":

    def fake_embedder(texts: list[str]) -> Any:
        vecs = []
        for t in texts:
            if "OpenTelemetry" in t:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.array(vecs, dtype=np.float32)

    corpus = [
        "OpenTelemetry is an observability framework.",
        "DSPy is a declarative framework for language models.",
    ]
    emb_retriever = EmbeddingsWithScores(
        corpus=corpus,
        embedder=fake_embedder,
        k=1,
        brute_force_threshold=10,
    )
    emb_retriever("What is OpenTelemetry?")
else:
    raise ValueError(f"Unknown retrieval conformance mode: {mode}")
