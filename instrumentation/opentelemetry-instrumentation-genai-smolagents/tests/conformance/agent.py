# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: a ToolCallingAgent run with an image input."""

from __future__ import annotations

import os
import pathlib
import sys

from PIL import Image
from smolagents import OpenAIModel, ToolCallingAgent

stream = "--stream" in sys.argv[1:]
image_path = (
    pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "img.png"
)

model = OpenAIModel(
    model_id="gpt-4o",
    api_base=os.environ["OPENAI_BASE_URL"],
)
agent = ToolCallingAgent(tools=[], model=model, max_steps=3)
result = agent.run(
    "Describe what you see in this image briefly.",
    images=[Image.open(image_path)],
    stream=stream,
)
if stream:
    list(result)
