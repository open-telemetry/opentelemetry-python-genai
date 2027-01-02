# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: streamed DSPy language model execution."""

from __future__ import annotations

import os

import dspy


class _StreamProgram(dspy.Module):
    def __init__(self, lm: dspy.LM) -> None:
        super().__init__()
        self.lm = lm

    def forward(self, request: dspy.lm15.Request) -> dspy.Prediction:
        response = self.lm(request)
        text = "".join(
            part.text
            for part in response.message.parts
            if isinstance(part, dspy.lm15.TextPart)
        )
        return dspy.Prediction(answer=text)


lm = dspy.LM(
    "openai/gpt-4o-mini",
    model_type="chat",
    api_base=os.environ["OPENAI_BASE_URL"],
    cache=False,
    num_retries=0,
    timeout=5,
    temperature=0.2,
    max_tokens=40,
)
stream_fn = dspy.streamify(
    _StreamProgram(lm),
    is_async_program=False,
    async_streaming=False,
)
list(
    stream_fn(
        request=dspy.lm15.Request(
            model=lm.model,
            messages=[
                dspy.lm15.Message(
                    role="user",
                    parts=[
                        dspy.lm15.TextPart(text="Describe the weather."),
                        dspy.lm15.AudioPart(
                            data="aGVsbG8=",
                            media_type="audio/wav",
                        ),
                    ],
                )
            ],
        )
    )
)
