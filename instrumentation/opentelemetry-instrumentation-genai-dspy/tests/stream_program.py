# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading

import dspy


class StreamProgram(dspy.Module):
    def __init__(
        self,
        lm: dspy.LM,
        done_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.done_event = done_event

    def forward(self, question: str) -> dspy.Prediction:
        try:
            outputs = self.lm(question)
            return dspy.Prediction(answer=outputs[0])
        finally:
            if self.done_event is not None:
                self.done_event.set()

    async def aforward(self, question: str) -> dspy.Prediction:
        try:
            outputs = await self.lm.acall(question)
            return dspy.Prediction(answer=outputs[0])
        finally:
            if self.done_event is not None:
                self.done_event.set()
