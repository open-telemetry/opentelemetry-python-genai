# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: in-process DSPy language model (chat) execution."""

from __future__ import annotations

from typing import Any

import dspy


class _FakeEngine:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def complete(self, request: Any) -> Any:
        return self._handler(request)


class FakeLM(dspy.LM):
    """Test helper inheriting directly from dspy.LM."""

    def __init__(
        self,
        responses: list[str] | None = None,
        model: str = "openai/gpt-4o",
        model_type: str = "chat",
        **kwargs: Any,
    ) -> None:
        self._responses = list(responses or ["Paris"])
        self._idx = 0
        super().__init__(
            model=model,
            model_type=model_type,
            engine=_FakeEngine(self._complete),
            cache=False,
            **kwargs,
        )

    def _complete(self, _request: Any) -> Any:
        resp_text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return dspy.lm15.Response(
            id="chatcmpl-123",
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(
                dspy.lm15.TextPart(str(resp_text))
            ),
            finish_reason="stop",
            usage=dspy.lm15.Usage(
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=4,
                cache_write_tokens=2,
                reasoning_tokens=3,
                input_audio_tokens=1,
                output_audio_tokens=2,
            ),
            provider_data={
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {
                        "cached_tokens": 4,
                        "cache_write_tokens": 2,
                        "text_tokens": 6,
                        "image_tokens": 3,
                        "audio_tokens": 1,
                        "cached_tokens_details": {
                            "text_tokens": 2,
                            "image_tokens": 1,
                            "audio_tokens": 1,
                        },
                    },
                    "completion_tokens_details": {
                        "reasoning_tokens": 3,
                        "text_tokens": 4,
                        "image_tokens": 1,
                        "audio_tokens": 2,
                    },
                }
            },
        )


lm = FakeLM(responses=["Paris"])
lm(
    dspy.lm15.Request(
        model=lm.model,
        messages=[
            dspy.lm15.Message(
                role="user",
                parts=[
                    dspy.lm15.TextPart(text="What is the capital of France?"),
                    dspy.lm15.AudioPart(
                        data="aGVsbG8=",
                        media_type="audio/wav",
                    ),
                    dspy.lm15.VideoPart(
                        data="aGVsbG8=",
                        media_type="video/mp4",
                    ),
                ],
            )
        ],
    )
)
