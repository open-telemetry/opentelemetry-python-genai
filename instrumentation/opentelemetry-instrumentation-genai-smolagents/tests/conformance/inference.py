# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenarios for in-process smolagents ``chat`` operations."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from test_utils import MESSAGES, GetWeatherTool, transformers_model

mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
if mode == "chat":
    transformers_model().generate(messages=MESSAGES)
elif mode == "streamed_chat":
    model = transformers_model(stream_chunks=["In ", "Paris"])
    list(model.generate_stream(messages=MESSAGES))
elif mode == "tool_definitions":
    transformers_model().generate(
        messages=MESSAGES, tools_to_call_from=[GetWeatherTool()]
    )
else:
    raise ValueError(f"Unknown inference conformance mode: {mode}")
