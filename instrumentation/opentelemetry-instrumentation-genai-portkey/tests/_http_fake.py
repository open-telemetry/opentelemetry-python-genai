# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""HTTP-level fake for driving the public Portkey clients in tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterator
from importlib.metadata import version

import httpx
import pytest

# portkey-ai 1.x parses bodies into a GenericResponse model that requires
# ``success``/``data``/``warning``; it allows extra fields, so the completion
# fields are also spread at top level. portkey-ai 2.x parses the body directly.
_NEEDS_ENVELOPE = version("portkey-ai").split(".", 1)[0] == "1"


def envelope(payload: dict[str, object]) -> dict[str, object]:
    if _NEEDS_ENVELOPE:
        return {"success": True, "data": payload, "warning": None, **payload}
    return payload


class _ResponseStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], error: Exception | None) -> None:
        self._chunks = chunks
        self._error = error

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks
        if self._error is not None:
            raise self._error
        yield b"data: [DONE]\n\n"

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self:
            yield chunk


def json_response(
    request: httpx.Request,
    body: dict[str, object],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        200, json=envelope(body), headers=headers, request=request
    )


def sse_response(
    request: httpx.Request,
    payloads: list[dict[str, object]],
    error: Exception | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    chunks = [
        ("data: " + json.dumps(envelope(payload)) + "\n\n").encode()
        for payload in payloads
    ]
    response_headers = {"content-type": "text/event-stream"}
    if headers:
        response_headers.update(headers)
    return httpx.Response(
        200,
        headers=response_headers,
        stream=_ResponseStream(chunks, error),
        request=request,
    )


def patch_transport(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx.Request], httpx.Response],
) -> None:
    def handle_request(
        _transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        return respond(request)

    async def handle_async_request(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        return respond(request)

    # Older Portkey versions do not accept an injected HTTP client.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request
    )
