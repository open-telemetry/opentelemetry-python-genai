# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Iterator

try:
    import httpx
except ImportError:
    import httpx2 as httpx
import pytest
from google.genai import Client, types

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.allowlist_util import AllowList
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.test_util_genai.metrics import collect_metric_attributes

if "httpx_client" not in types.HttpOptions.model_fields:
    pytest.skip("This SDK can't take an httpx client", allow_module_level=True)

_HAS_GEMINI_SERVICE_TIER = (
    "service_tier" in types.GenerateContentResponseUsageMetadata.model_fields
)
_TIMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)
_MODEL = "gemini-2.5-flash"

# (tier on each streamed chunk, tier on timing metrics, tier on span and
# other metrics).
_STREAM_CASES = [
    pytest.param(("flex", "flex", "flex"), "flex", "flex", id="first-chunk"),
    pytest.param((None, None, "flex"), None, "flex", id="late"),
]


@pytest.fixture
def requests() -> list[dict[str, object]]:
    return []


@pytest.fixture
def instrumented(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
) -> Iterator[None]:
    with instrument(
        GoogleGenAiSdkInstrumentor(
            generate_content_config_key_allowlist=AllowList(includes=["*"])
        ),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        yield


def _client(
    requests: list[dict[str, object]],
    body: dict[str, object] | list[dict[str, object]],
    *,
    vertexai: bool = False,
    headers: dict[str, str] | None = None,
    extra_body: dict[str, object] | None = None,
) -> Client:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if isinstance(body, dict):
            return httpx.Response(200, headers=headers, json=body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", **(headers or {})},
            content=_sse(body),
        )

    return Client(
        api_key="test-key",
        vertexai=vertexai,
        http_options=types.HttpOptions(
            httpx_client=httpx.Client(transport=httpx.MockTransport(respond)),
            extra_body=extra_body,
        ),
    )


def _sse(events: list[dict[str, object]]) -> bytes:
    lines = []
    for event in events:
        event_type = event.get("event_type")
        if isinstance(event_type, str):
            lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(event)}\n")
    if lines[0].startswith("event: "):
        lines.append("event: done\ndata: [DONE]\n")
    return "\n".join(lines).encode() + b"\n"


def _span_tiers(
    span_exporter: InMemorySpanExporter,
) -> tuple[object, object]:
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    return (
        span.attributes.get("gen_ai.request.service_tier"),
        span.attributes.get("gen_ai.response.service_tier"),
    )


def _metric_tiers(
    metric_reader: InMemoryMetricReader,
) -> dict[str, set[object]]:
    return {
        name: {
            attributes.get("gen_ai.response.service_tier")
            for _, attributes in points
        }
        for name, points in collect_metric_attributes(metric_reader).items()
    }


def _assert_metric_tiers(
    metric_reader: InMemoryMetricReader,
    *,
    tier: str | None,
    timing_tier: str | None = None,
    streaming: bool = False,
) -> None:
    tiers = _metric_tiers(metric_reader)
    assert "gen_ai.client.inference.duration" in tiers
    assert "gen_ai.client.inference.operation.input_tokens" in tiers
    assert all(name in tiers for name in _TIMING_METRICS) is streaming
    for name, values in tiers.items():
        expected = timing_tier if name in _TIMING_METRICS else tier
        assert values == {expected}, name


def _gemini_usage(tier: str | None) -> dict[str, object]:
    usage: dict[str, object] = {
        "promptTokenCount": 6,
        "candidatesTokenCount": 5,
        "totalTokenCount": 11,
    }
    if tier is not None:
        usage["serviceTier"] = tier
    return usage


def _gemini_response(
    text: str,
    usage: dict[str, object],
    finish_reason: str | None = "STOP",
) -> dict[str, object]:
    candidate: dict[str, object] = {
        "content": {"parts": [{"text": text}], "role": "model"},
        "index": 0,
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    return {
        "candidates": [candidate],
        "usageMetadata": usage,
        "modelVersion": _MODEL,
        "responseId": "Ibo-aoj4EpSy1MkPsezpqQE",
    }


@pytest.mark.skipif(
    not _HAS_GEMINI_SERVICE_TIER, reason="SDK predates service_tier"
)
def test_generate_content_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = _client(
        requests, _gemini_response("This is a test.", _gemini_usage("flex"))
    )
    client.models.generate_content(
        model=_MODEL,
        contents="Say this is a test",
        config=types.GenerateContentConfig(service_tier="flex"),
    )

    assert requests[0]["serviceTier"] == "flex"
    assert _span_tiers(span_exporter) == ("flex", "flex")
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert "gcp.gen_ai.operation.config.service_tier" not in span.attributes
    _assert_metric_tiers(metric_reader, tier="flex")


def test_generate_content_without_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = _client(
        requests, _gemini_response("This is a test.", _gemini_usage(None))
    )
    client.models.generate_content(model=_MODEL, contents="Say this is a test")

    assert _span_tiers(span_exporter) == (None, None)
    _assert_metric_tiers(metric_reader, tier=None)


def test_generate_content_vertex_traffic_type(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    usage = {**_gemini_usage(None), "trafficType": "ON_DEMAND"}
    client = _client(
        requests, _gemini_response("This is a test.", usage), vertexai=True
    )
    client.models.generate_content(model=_MODEL, contents="Say this is a test")

    assert _span_tiers(span_exporter) == (None, "ON_DEMAND")
    _assert_metric_tiers(metric_reader, tier="ON_DEMAND")


def test_generate_content_vertex_unspecified_traffic_type(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
) -> None:
    usage = {**_gemini_usage(None), "trafficType": "TRAFFIC_TYPE_UNSPECIFIED"}
    client = _client(
        requests, _gemini_response("This is a test.", usage), vertexai=True
    )
    client.models.generate_content(model=_MODEL, contents="Say this is a test")

    assert _span_tiers(span_exporter) == (None, None)


_EXTRA_BODY_CASES = [
    pytest.param(
        None, None, {"serviceTier": "priority"}, "priority", id="client"
    ),
    pytest.param(
        None,
        types.HttpOptions(extra_body={"service_tier": "priority"}),
        None,
        "priority",
        id="config-snake-case",
    ),
    pytest.param(
        None,
        types.HttpOptions(extra_body={"serviceTier": "standard"}),
        {"serviceTier": "priority"},
        "standard",
        id="config-replaces-client",
    ),
    pytest.param(
        None,
        types.HttpOptions(headers={"x-test": "1"}),
        {"serviceTier": "priority"},
        "priority",
        id="config-without-extra-body",
    ),
    pytest.param(
        None,
        types.HttpOptions(extra_body={"thinking": True}),
        {"serviceTier": "priority"},
        None,
        id="config-extra-body-drops-client",
    ),
]
if "service_tier" in types.GenerateContentConfig.model_fields:
    _EXTRA_BODY_CASES += [
        pytest.param(
            "flex",
            None,
            {"serviceTier": "priority"},
            "priority",
            id="client-overrides-config-tier",
        ),
        pytest.param(
            "flex",
            types.HttpOptions(extra_body={"service_tier": "priority"}),
            None,
            "priority",
            id="config-extra-body-overrides-config-tier",
        ),
        pytest.param(
            "flex",
            types.HttpOptions(extra_body={"serviceTier": None}),
            None,
            None,
            id="config-extra-body-null-overrides-config-tier",
        ),
    ]


@pytest.mark.parametrize(
    "config_tier,config_http_options,client_extra_body,expected",
    _EXTRA_BODY_CASES,
)
def test_generate_content_extra_body_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    config_tier: str | None,
    config_http_options: types.HttpOptions | None,
    client_extra_body: dict[str, object] | None,
    expected: str | None,
) -> None:
    client = _client(
        requests,
        _gemini_response("This is a test.", _gemini_usage(None)),
        extra_body=client_extra_body,
    )
    config: dict[str, object] = {"http_options": config_http_options}
    if config_tier is not None:
        config["service_tier"] = config_tier
    client.models.generate_content(
        model=_MODEL,
        contents="Say this is a test",
        config=types.GenerateContentConfig.model_validate(config),
    )

    sent = requests[0].get("serviceTier", requests[0].get("service_tier"))
    assert sent == expected
    assert _span_tiers(span_exporter) == (expected, None)


@pytest.mark.parametrize(
    "header_name", ["x-gemini-service-tier", "X-Gemini-Service-Tier"]
)
def test_generate_content_service_tier_header(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    header_name: str,
) -> None:
    client = _client(
        requests,
        _gemini_response("This is a test.", _gemini_usage(None)),
        headers={header_name: "flex"},
    )
    client.models.generate_content(model=_MODEL, contents="Say this is a test")

    assert _span_tiers(span_exporter) == (None, "flex")
    _assert_metric_tiers(metric_reader, tier="flex")


@pytest.mark.skipif(
    not _HAS_GEMINI_SERVICE_TIER, reason="SDK predates service_tier"
)
def test_generate_content_usage_service_tier_wins_over_header(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
) -> None:
    client = _client(
        requests,
        _gemini_response("This is a test.", _gemini_usage("flex")),
        headers={"x-gemini-service-tier": "standard"},
    )
    client.models.generate_content(model=_MODEL, contents="Say this is a test")

    assert _span_tiers(span_exporter) == (None, "flex")


def test_generate_content_stream_service_tier_header(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    texts = ("This", " is a", " test.")
    chunks = [
        _gemini_response(
            text,
            _gemini_usage(None),
            finish_reason="STOP" if index == len(texts) - 1 else None,
        )
        for index, text in enumerate(texts)
    ]
    client = _client(
        requests, chunks, headers={"x-gemini-service-tier": "flex"}
    )
    for _ in client.models.generate_content_stream(
        model=_MODEL, contents="Say this is a test"
    ):
        pass

    assert _span_tiers(span_exporter) == (None, "flex")
    _assert_metric_tiers(
        metric_reader, tier="flex", timing_tier="flex", streaming=True
    )


@pytest.mark.skipif(
    not _HAS_GEMINI_SERVICE_TIER, reason="SDK predates service_tier"
)
@pytest.mark.parametrize("chunk_tiers,timing_tier,tier", _STREAM_CASES)
def test_generate_content_stream_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    chunk_tiers: tuple[str | None, ...],
    timing_tier: str | None,
    tier: str,
) -> None:
    texts = ("This", " is a", " test.")
    chunks = [
        _gemini_response(
            text,
            _gemini_usage(chunk_tier),
            finish_reason="STOP" if index == len(texts) - 1 else None,
        )
        for index, (text, chunk_tier) in enumerate(zip(texts, chunk_tiers))
    ]
    client = _client(requests, chunks)
    for _ in client.models.generate_content_stream(
        model=_MODEL,
        contents="Say this is a test",
        config=types.GenerateContentConfig(service_tier="flex"),
    ):
        pass

    assert requests[0]["serviceTier"] == "flex"
    assert _span_tiers(span_exporter) == ("flex", tier)
    _assert_metric_tiers(
        metric_reader, tier=tier, timing_tier=timing_tier, streaming=True
    )


_INTERACTION_ID = (
    "v1_ChdMaWM4YXF2ekNMQ1k5TW9QLUpHZ3dBYxIXTGljOGFxdnpDTENZOU1vUC1KR2d3QWM"
)
_INTERACTION_USAGE = {
    "total_tokens": 15,
    "total_input_tokens": 10,
    "total_output_tokens": 5,
}


def _interaction(tier: str | None, **fields: object) -> dict[str, object]:
    interaction: dict[str, object] = {
        "id": _INTERACTION_ID,
        "object": "interaction",
        "model": _MODEL,
        **fields,
    }
    if tier is not None:
        interaction["service_tier"] = tier
    return interaction


interactions_only = pytest.mark.skipif(
    not _HAS_INTERACTIONS, reason="This SDK has no Interactions API"
)


@interactions_only
def test_interactions_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = _client(
        requests,
        _interaction(
            "flex",
            status="completed",
            usage=_INTERACTION_USAGE,
            steps=[
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "Hello!"}],
                }
            ],
        ),
    )
    client.interactions.create(
        model=_MODEL, input="Hello", service_tier="flex"
    )

    assert requests[0]["service_tier"] == "flex"
    assert _span_tiers(span_exporter) == ("flex", "flex")
    _assert_metric_tiers(metric_reader, tier="flex")


@interactions_only
@pytest.mark.parametrize(
    "service_tier,extra_body,expected",
    [
        pytest.param(
            "standard", {"service_tier": "flex"}, "flex", id="override"
        ),
        pytest.param(None, {"service_tier": "flex"}, "flex", id="extra-only"),
        pytest.param("standard", {"service_tier": None}, None, id="null"),
        pytest.param(
            "standard", {"thinking": True}, "standard", id="unrelated"
        ),
    ],
)
def test_interactions_extra_body_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    service_tier: str | None,
    extra_body: dict[str, object],
    expected: str | None,
) -> None:
    client = _client(
        requests,
        _interaction(None, status="completed", usage=_INTERACTION_USAGE),
    )
    kwargs: dict[str, object] = {"extra_body": extra_body}
    if service_tier is not None:
        kwargs["service_tier"] = service_tier
    client.interactions.create(model=_MODEL, input="Hello", **kwargs)

    assert requests[0].get("service_tier") == expected
    assert _span_tiers(span_exporter) == (expected, None)


@interactions_only
def test_interactions_without_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    client = _client(
        requests,
        _interaction(None, status="completed", usage=_INTERACTION_USAGE),
    )
    client.interactions.create(model=_MODEL, input="Hello")

    assert _span_tiers(span_exporter) == (None, None)
    _assert_metric_tiers(metric_reader, tier=None)


@interactions_only
@pytest.mark.parametrize("chunk_tiers,timing_tier,tier", _STREAM_CASES)
def test_interactions_stream_service_tier(
    instrumented: None,
    requests: list[dict[str, object]],
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    chunk_tiers: tuple[str | None, ...],
    timing_tier: str | None,
    tier: str,
) -> None:
    created_tier, _, completed_tier = chunk_tiers
    events: list[dict[str, object]] = [
        {
            "event_type": "interaction.created",
            "interaction": _interaction(created_tier),
        },
        {
            "event_type": "step.start",
            "index": 0,
            "step": {"type": "model_output"},
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Hello"},
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "!"},
        },
        {"event_type": "step.stop", "index": 0},
        {
            "event_type": "interaction.completed",
            "interaction": _interaction(
                completed_tier, status="completed", usage=_INTERACTION_USAGE
            ),
        },
    ]
    client = _client(requests, events)
    for _ in client.interactions.create(
        model=_MODEL, input="Hello", service_tier="flex", stream=True
    ):
        pass

    assert requests[0]["service_tier"] == "flex"
    assert _span_tiers(span_exporter) == ("flex", tier)
    _assert_metric_tiers(
        metric_reader, tier=tier, timing_tier=timing_tier, streaming=True
    )
