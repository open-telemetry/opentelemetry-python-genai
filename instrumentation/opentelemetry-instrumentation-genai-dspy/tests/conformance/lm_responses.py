# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: DSPy language model responses API execution."""

from __future__ import annotations

import os

import dspy

lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base=os.environ["OPENAI_BASE_URL"],
    cache=False,
    num_retries=0,
    timeout=5,
    temperature=0.2,
    max_tokens=40,
)
lm("Describe the weather.")
