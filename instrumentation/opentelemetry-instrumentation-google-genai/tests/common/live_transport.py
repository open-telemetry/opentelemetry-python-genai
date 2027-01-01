# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared deterministic websocket replay helpers for Gemini Live tests."""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any


class FakeLiveWebSocket:
    """Deterministic fake websocket transport for public genai.Client replay tests."""

    def __init__(
        self, server_frames: Sequence[dict[str, Any] | BaseException]
    ):
        self._frames = list(server_frames)
        self.sent_frames: list[dict[str, Any]] = []

    async def send(self, payload: str | bytes) -> None:
        raw = (
            payload.decode("utf-8")
            if isinstance(payload, bytes)
            else str(payload)
        )
        self.sent_frames.append(json.loads(raw))

    async def recv(self, decode: bool = True) -> bytes | str:  # pylint: disable=unused-argument
        if not self._frames:
            raise AssertionError(
                "FakeLiveWebSocket exhausted: no more server frames to replay"
            )
        item = self._frames.pop(0)
        if isinstance(item, BaseException):
            raise item
        encoded = json.dumps(item).encode("utf-8")
        return encoded if not decode else encoded.decode("utf-8")

    async def close(self) -> None:
        pass


def make_fake_ws_connect(*fake_sockets: FakeLiveWebSocket):
    remaining = list(fake_sockets)

    @contextlib.asynccontextmanager
    async def _ws_connect(
        uri: str,  # pylint: disable=unused-argument
        additional_headers: Any = None,  # pylint: disable=unused-argument
        **kwargs: Any,  # pylint: disable=unused-argument
    ) -> AsyncIterator[FakeLiveWebSocket]:
        yield remaining.pop(0)

    return _ws_connect
