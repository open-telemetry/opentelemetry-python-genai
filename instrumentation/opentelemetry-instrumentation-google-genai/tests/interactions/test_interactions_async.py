# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import Any

from .base import TestCase


class TestInteractionsAsync(TestCase):
    def run_interaction(self, *args: Any, **kwargs: Any) -> Any:
        return asyncio.run(
            self.client.aio.interactions.create(*args, **kwargs)
        )

    def run_streaming_interaction(
        self, *args: Any, **kwargs: Any
    ) -> list[Any]:
        async def _run() -> list[Any]:
            stream = await self.client.aio.interactions.create(*args, **kwargs)
            events = []
            async for event in stream:
                events.append(event)
            return events

        return asyncio.run(_run())

    def run_streaming_interaction_with_caller_error(
        self, *args: Any, **kwargs: Any
    ) -> None:
        async def _run() -> None:
            stream = await self.client.aio.interactions.create(*args, **kwargs)
            async with stream:
                await anext(aiter(stream))
                raise RuntimeError("caller blew up")

        asyncio.run(_run())

    def run_streaming_interaction_closed_early(
        self, *args: Any, **kwargs: Any
    ) -> Any:
        async def _run() -> Any:
            stream = await self.client.aio.interactions.create(*args, **kwargs)
            first = await anext(aiter(stream))
            self.assertEqual(len(self.otel.get_finished_spans()), 0)
            await stream.aclose()
            return first

        return asyncio.run(_run())
