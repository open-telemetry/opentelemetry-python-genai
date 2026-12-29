# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import yaml
from anthropic import Anthropic

# Reuse the recorded image and PDF payloads, including their Files API IDs.
cassette = (
    Path(__file__).parents[1]
    / "cassettes"
    / "test_chat_anthropic_multimodal_image_llm_call.yaml"
)
recording = yaml.safe_load(cassette.read_text(encoding="utf-8"))
request = json.loads(recording["interactions"][0]["request"]["body"])
Anthropic().messages.create(
    **request, extra_headers={"anthropic-beta": "files-api-2025-04-14"}
)
