# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator

import httpx
import portkey_ai
import pytest

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

_REQUEST_TIER = "gen_ai.request.service_tier"
_RESPONSE_TIER = "gen_ai.response.service_tier"


class _ResponseStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks
        yield b"data: [DONE]\n\n"

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self:
            yield chunk


def _portkey_major() -> str:
    from importlib.metadata import version

    return version("portkey-ai").split(".", 1)[0]


def _envelope(payload: dict[str, object]) -> dict[str, object]:
    # portkey-ai 1.x parses bodies into a GenericResponse envelope model.
    if _portkey_major() == "1":
        return {"success": True, "data": payload, "warning": None, **payload}
    return payload


def _mock_http(monkeypatch: pytest.MonkeyPatch, tier: str | None) -> None:
    def response(request: httpx.Request) -> httpx.Response:
        body: dict[str, object] = {
            "id": "completion-test",
            "object": "chat.completion",
            "created": 1,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "reply"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
        }
        if tier is not None:
            body["service_tier"] = tier
        if not json.loads(request.content).get("stream"):
            return httpx.Response(200, json=_envelope(body), request=request)

        chunks = [
            {
                **body,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": None,
            }
            for text, finish_reason in (("re", None), ("ply", "stop"))
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ResponseStream(
                [
                    ("data: " + json.dumps(_envelope(c)) + "\n\n").encode()
                    for c in chunks
                ]
            ),
            request=request,
        )

    def handle_request(
        _transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        return response(request)

    async def handle_async_request(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        return response(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request
    )


def _metric_points(metric_reader: InMemoryMetricReader) -> dict[str, list]:
    data = metric_reader.get_metrics_data()
    assert data is not None
    return {
        metric.name: list(metric.data.data_points)
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "asynchronous",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not hasattr(portkey_ai, "AsyncPortkey"),
                reason="AsyncPortkey is unavailable in this SDK version",
            ),
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_service_tier(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    streaming: bool,
) -> None:
    _mock_http(monkeypatch, "default")
    client_type = (
        getattr(portkey_ai, "AsyncPortkey")
        if asynchronous
        else portkey_ai.Portkey
    )
    client = client_type(
        api_key="test-key",
        provider="openai",
        base_url="https://portkey.test/v1",
    )
    result = client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=streaming,
        service_tier="auto",
    )
    if asynchronous:
        result = await result
    if streaming:
        if asynchronous:
            _ = [chunk async for chunk in result]
        else:
            _ = list(result)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[_REQUEST_TIER] == "auto"
    assert span.attributes[_RESPONSE_TIER] == "default"

    points = _metric_points(metric_reader)
    expected_metrics = ["gen_ai.client.inference.duration"]
    if streaming:
        expected_metrics += [
            "gen_ai.client.inference.time_to_first_chunk",
            "gen_ai.client.inference.time_per_output_chunk",
        ]
    else:
        expected_metrics.append(
            "gen_ai.client.inference.operation.input_tokens"
        )
    for name in expected_metrics:
        assert points[name], name
        for point in points[name]:
            assert point.attributes[_RESPONSE_TIER] == "default", name
            assert _REQUEST_TIER not in point.attributes


def test_chat_service_tier_not_set(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
) -> None:
    _mock_http(monkeypatch, None)
    client = portkey_ai.Portkey(
        api_key="test-key",
        provider="openai",
        base_url="https://portkey.test/v1",
    )
    client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert _REQUEST_TIER not in span.attributes
    assert _RESPONSE_TIER not in span.attributes
