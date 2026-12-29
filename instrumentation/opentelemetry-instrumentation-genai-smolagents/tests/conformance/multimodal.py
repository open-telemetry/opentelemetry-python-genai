# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario for an image ``uri`` part on a ``chat`` input."""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from test_utils import vllm_model

_IMAGE_URL = (
    "https://fastly.picsum.photos/id/237/200/300.jpg"
    "?hmac=TmmQSbShHz9CdQm0NkEjx1Dyh_Y984R9LpNrpvH2D_U"
)

# vllm_model fakes the vllm modules for the duration of the call.
with pytest.MonkeyPatch.context() as monkeypatch:
    model = vllm_model(monkeypatch)
    model._is_vlm = True
    model.flatten_messages_as_text = False
    model.generate(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What breed is this dog?",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": _IMAGE_URL},
                    },
                ],
            }
        ]
    )
