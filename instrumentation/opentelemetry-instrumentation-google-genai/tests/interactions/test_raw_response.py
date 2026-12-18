# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit and transport tests for google-genai raw and streaming responses."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

try:
    import httpx
except ImportError:
    import httpx2 as httpx
import pytest
from google.genai import Client
from google.genai.types import HttpOptions

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument

if not _HAS_INTERACTIONS:
    pytest.skip("This SDK has no Interactions API", allow_module_level=True)


def _sse_body() -> bytes:
    events = [
        {
            "event_type": "interaction.created",
            "interaction": {
                "id": "int_stream_1",
                "object": "interaction",
                "model": "gemini-2.5-flash",
                "status": "in_progress",
            },
        },
        {
            "event_type": "step.start",
            "index": 0,
            "step": {"type": "model_output"},
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Hello stream"},
        },
        {
            "event_type": "step.stop",
            "index": 0,
        },
        {
            "event_type": "interaction.completed",
            "interaction": {
                "id": "int_stream_1",
                "object": "interaction",
                "model": "gemini-2.5-flash",
                "status": "completed",
                "usage": {
                    "total_input_tokens": 6,
                    "total_output_tokens": 4,
                },
            },
        },
    ]
    return (
        "".join(
            f"event: {ev['event_type']}\ndata: {json.dumps(ev)}\n\n"
            for ev in events
        )
        + "event: done\ndata: [DONE]\n\n"
    ).encode()


class _ChunkedByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __iter__(self) -> Iterator[bytes]:
        yield self._payload

    async def __aiter__(self):
        yield self._payload


class _FakeTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    def _respond(self, request: httpx.Request) -> httpx.Response:
        if (
            request.url.path.endswith("/interactions")
            and request.method == "POST"
        ):
            body = json.loads(request.content or b"{}")
            if body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_ChunkedByteStream(_sse_body()),
                )
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "int_sync_1",
                    "object": "interaction",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "outputs": [{"type": "text", "text": "Hello sync"}],
                    "usage": {
                        "total_input_tokens": 7,
                        "total_output_tokens": 3,
                    },
                },
            )
        if request.url.path.endswith("/interactions/int_get_1"):
            if "stream=true" in str(request.url.query):
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_ChunkedByteStream(_sse_body()),
                )
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "int_get_1",
                    "object": "interaction",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "outputs": [{"type": "text", "text": "Fetched output"}],
                },
            )
        return httpx.Response(404)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._respond(request)

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        return self._respond(request)


@pytest.fixture
def telemetry():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=LoggerProvider(),
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        yield exporter


@pytest.mark.parametrize("accessor", ["raw", "streaming"])
def test_sync_create_streaming_raw_response_captures_telemetry(
    telemetry: InMemorySpanExporter, accessor: str
) -> None:
    transport = _FakeTransport()
    with Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_client=httpx.Client(transport=transport)
        ),
    ) as client:
        if accessor == "raw":
            raw = client.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            assert len(telemetry.get_finished_spans()) == 0
            stream = raw.parse()
            assert raw.parse() is stream
            events = list(stream)
        else:
            with client.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            ) as raw:
                assert len(telemetry.get_finished_spans()) == 0
                events = list(raw.parse())

    assert len(events) == 5
    spans = telemetry.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_stream_1"
    assert "gen_ai.response.time_to_first_chunk" in attrs
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("accessor", ["raw", "streaming"])
async def test_async_create_streaming_raw_response_captures_telemetry(
    telemetry: InMemorySpanExporter, accessor: str
) -> None:
    transport = _FakeTransport()
    with Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=transport)
        ),
    ) as client:
        if accessor == "raw":
            raw = await client.aio.interactions.with_raw_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            )
            assert len(telemetry.get_finished_spans()) == 0
            stream = await raw.parse()
            assert await raw.parse() is stream
            events = [ev async for ev in stream]
        else:
            async with client.aio.interactions.with_streaming_response.create(
                model="gemini-2.5-flash", input="hi", stream=True
            ) as raw:
                assert len(telemetry.get_finished_spans()) == 0
                stream = await raw.parse()
                events = [ev async for ev in stream]

    assert len(events) == 5
    spans = telemetry.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "int_stream_1"
    assert "gen_ai.response.time_to_first_chunk" in attrs
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4


def test_sync_streaming_raw_response_abandoned_without_draining_closes_span(
    telemetry: InMemorySpanExporter,
) -> None:
    transport = _FakeTransport()
    with Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_client=httpx.Client(transport=transport)
        ),
    ) as client:
        with client.interactions.with_streaming_response.create(
            model="gemini-2.5-flash", input="hi", stream=True
        ) as raw:
            stream = raw.parse()
            first = next(iter(stream))
            assert first.event_type == "interaction.created"
            assert len(telemetry.get_finished_spans()) == 0

    spans = telemetry.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert "gen_ai.response.time_to_first_chunk" in attrs


def test_sync_get_streaming_raw_response_captures_telemetry(
    telemetry: InMemorySpanExporter,
) -> None:
    transport = _FakeTransport()
    with Client(
        api_key="test",
        http_options=HttpOptions(
            httpx_client=httpx.Client(transport=transport)
        ),
    ) as client:
        with client.interactions.with_streaming_response.get(
            "int_get_1", stream=True
        ) as raw:
            assert len(telemetry.get_finished_spans()) == 0
            events = list(raw.parse())

    assert len(events) == 5
    spans = telemetry.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs is not None
    assert attrs["gen_ai.response.id"] == "int_get_1"
    assert attrs["gen_ai.response.status"] == "completed"


def test_direct_read_and_parse_failure_paths() -> None:
    from opentelemetry.instrumentation.google_genai._raw_response import (
        RawResponseProxy,
        wrap_raw_response,
    )
    from opentelemetry.instrumentation.google_genai.interactions import (
        _interaction_from_read_body,
    )

    stopped = 0

    class _Inv:
        context = None

        def stop(self) -> None:
            nonlocal stopped
            stopped += 1

    payload = {
        "id": "int_read_1",
        "object": "interaction",
        "model": "gemini-2.5-flash",
        "status": "completed",
    }
    resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        stream=_ChunkedByteStream(json.dumps(payload).encode()),
    )

    class _Raw:
        def __init__(self, http_response: httpx.Response) -> None:
            self.http_response = http_response

        def parse(self, **_kwargs: Any) -> Any:
            raise ValueError("decode error")

    seen: list[str] = []

    def _apply(parsed: Any) -> bool:
        if hasattr(parsed, "id"):
            seen.append(str(parsed.id))
            return True
        return False

    proxy = wrap_raw_response(
        _Raw(resp),
        _Inv(),
        apply_interaction=_apply,
        wrap_stream=lambda _p: None,
        deserialize_body=_interaction_from_read_body,
    )
    assert isinstance(proxy, RawResponseProxy)
    assert stopped == 0
    resp.read()
    assert stopped == 1
    assert seen == ["int_read_1"]

    # Parse failure finalizes without suppressing exception.
    stopped_err = 0

    class _InvErr:
        context = None

        def stop(self) -> None:
            nonlocal stopped_err
            stopped_err += 1

    open_resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        stream=_ChunkedByteStream(b"invalid"),
    )
    err_proxy = wrap_raw_response(
        _Raw(open_resp),
        _InvErr(),
        apply_interaction=lambda _p: False,
        wrap_stream=lambda _p: None,
        deserialize_body=_interaction_from_read_body,
    )
    with pytest.raises(ValueError, match="decode error"):
        err_proxy.parse()
    assert stopped_err == 1
