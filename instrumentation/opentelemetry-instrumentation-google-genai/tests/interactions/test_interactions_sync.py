# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from .base import TestCase


class TestInteractionsSync(TestCase):
    def run_interaction(self, *args: Any, **kwargs: Any) -> Any:
        return self.client.interactions.create(*args, **kwargs)

    def run_streaming_interaction(
        self, *args: Any, **kwargs: Any
    ) -> list[Any]:
        stream = self.client.interactions.create(*args, **kwargs)
        return list(stream)

    def run_streaming_interaction_with_caller_error(
        self, *args: Any, **kwargs: Any
    ) -> None:
        with self.client.interactions.create(*args, **kwargs) as stream:
            next(iter(stream))
            raise RuntimeError("caller blew up")

    def run_streaming_interaction_closed_early(
        self, *args: Any, **kwargs: Any
    ) -> Any:
        stream = self.client.interactions.create(*args, **kwargs)
        first = next(iter(stream))
        self.assertEqual(len(self.otel.get_finished_spans()), 0)
        stream.close()
        return first
