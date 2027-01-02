# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: in-process smolagents ``chat`` operation."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from test_utils import MESSAGES, transformers_model

transformers_model().generate(messages=MESSAGES)
