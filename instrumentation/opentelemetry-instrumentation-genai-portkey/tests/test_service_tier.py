# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import httpx
import portkey_ai
import pytest

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from ._http_fake import json_response, patch_transport, sse_response

_REQUEST_TIER = "gen_ai.request.service_tier"
_RESPONSE_TIER = "gen_ai.response.service_tier"
_TIMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)
_USAGE = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}


def _mock_http(
    monkeypatch: pytest.MonkeyPatch,
    tiers: list[str | None],
    headers: dict[str, str] | None = None,
) -> None:
    """Non-streaming responses carry ``tiers[0]``; streams send one chunk per tier."""

    def respond(request: httpx.Request) -> httpx.Response:
        base: dict[str, object] = {
            "id": "completion-test",
            "created": 1,
            "model": "test-model",
        }
        if not json.loads(request.content).get("stream"):
            body: dict[str, object] = {
                **base,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": _USAGE,
            }
            if tiers[0] is not None:
                body["service_tier"] = tiers[0]
            return json_response(request, body, headers=headers)

        chunks: list[dict[str, object]] = []
        for index, tier in enumerate(tiers):
            last = index == len(tiers) - 1
            chunk: dict[str, object] = {
                **base,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "r"},
                        "finish_reason": "stop" if last else None,
                    }
                ],
                "usage": _USAGE if last else None,
            }
            if tier is not None:
                chunk["service_tier"] = tier
            chunks.append(chunk)
        return sse_response(request, chunks, headers=headers)

    patch_transport(monkeypatch, respond)


def _metric_tiers(
    metric_reader: InMemoryMetricReader,
) -> dict[str, list[object]]:
    data = metric_reader.get_metrics_data()
    assert data is not None
    return {
        metric.name: [
            (point.attributes or {}).get(_RESPONSE_TIER)
            for point in metric.data.data_points
        ]
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }


def _span_tiers(
    span_exporter: InMemorySpanExporter,
) -> tuple[object, object]:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    return span.attributes.get(_REQUEST_TIER), span.attributes.get(
        _RESPONSE_TIER
    )


def _stream(tiers: list[str | None], monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, tiers)
    client = portkey_ai.Portkey(
        api_key="test-key",
        provider="openai",
        base_url="https://portkey.test/v1",
    )
    stream = client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        service_tier="auto",
    )
    assert len(list(stream)) == len(tiers)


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
    _mock_http(monkeypatch, ["default", "default", "default"])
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

    assert _span_tiers(span_exporter) == ("auto", "default")
    metrics = _metric_tiers(metric_reader)
    expected = {
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
    }
    if streaming:
        expected.update(_TIMING_METRICS)
    assert expected <= metrics.keys()
    for name, tiers in metrics.items():
        assert tiers and set(tiers) == {"default"}, name


def test_stream_service_tier_after_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    _stream([None, "default", "default"], monkeypatch)

    assert _span_tiers(span_exporter) == ("auto", "default")
    metrics = _metric_tiers(metric_reader)
    assert metrics["gen_ai.client.inference.duration"] == ["default"]
    for name in _TIMING_METRICS:
        assert metrics[name] and set(metrics[name]) == {None}, name


@pytest.mark.parametrize("streaming", [False, True])
def test_chat_service_tier_not_set(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    streaming: bool,
) -> None:
    _mock_http(monkeypatch, [None, None])
    client = portkey_ai.Portkey(
        api_key="test-key",
        provider="openai",
        base_url="https://portkey.test/v1",
    )
    result = client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=streaming,
    )
    if streaming:
        _ = list(result)

    assert _span_tiers(span_exporter) == (None, None)
    for name, tiers in _metric_tiers(metric_reader).items():
        assert set(tiers) == {None}, name


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("body_tiers", "expected_tier"),
    [
        pytest.param([None, None], "standard", id="header_fallback"),
        pytest.param(["priority", "priority"], "priority", id="body_wins"),
    ],
)
def test_chat_service_tier_from_gemini_header(
    monkeypatch: pytest.MonkeyPatch,
    instrument_portkey: object,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    streaming: bool,
    body_tiers: list[str | None],
    expected_tier: str,
) -> None:
    _mock_http(
        monkeypatch,
        body_tiers,
        headers={"x-gemini-service-tier": "standard"},
    )
    client = portkey_ai.Portkey(
        api_key="test-key",
        provider="google",
        base_url="https://portkey.test/v1",
    )
    result = client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        stream=streaming,
        service_tier="flex",
    )
    if streaming:
        _ = list(result)

    assert _span_tiers(span_exporter) == ("flex", expected_tier)
    metrics = _metric_tiers(metric_reader)
    expected = {
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
    }
    if streaming:
        expected.update(_TIMING_METRICS)
    assert expected <= metrics.keys()
    for name, tiers in metrics.items():
        assert tiers and set(tiers) == {expected_tier}, name
