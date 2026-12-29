# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: in-process smolagents ``chat`` with tool definitions."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from test_utils import MESSAGES, GetWeatherTool, transformers_model

transformers_model().generate(
    messages=MESSAGES, tools_to_call_from=[GetWeatherTool()]
)
