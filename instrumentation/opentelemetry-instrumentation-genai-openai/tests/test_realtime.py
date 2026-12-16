# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest
from openai import AsyncOpenAI, OpenAI

from opentelemetry import trace
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.logs import SeverityNumber
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import SpanKind, StatusCode

try:
    from openai.resources.realtime.realtime import (
        AsyncRealtimeConnection,
        AsyncRealtimeConnectionManager,
        RealtimeConnection,
        RealtimeConnectionManager,
    )
    from websockets.exceptions import (
        ConnectionClosedError,
        ConnectionClosedOK,
    )
    from websockets.frames import Close

    _HAS_REALTIME = True
except ImportError:
    _HAS_REALTIME = False

requires_realtime = pytest.mark.skipif(
    not _HAS_REALTIME,
    reason="openai realtime resources and websockets are required",
)

_REALTIME_SESSION_ID_ATTR = "gen_ai.realtime_session.id"
_REALTIME_SESSION_STARTED = "gen_ai.client.realtime_session.started"
_REALTIME_SESSION_ENDED = "gen_ai.client.realtime_session.ended"


class _FakeSyncWebSocket:
    """In-memory WebSocket delivering raw JSON frames to the real OpenAI SDK."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        *,
        exhausted_error: BaseException | None = None,
    ) -> None:
        self._frames = [json.dumps(e).encode("utf-8") for e in events]
        self._index = 0
        self._exhausted_error = exhausted_error
        self.sent: list[str | bytes] = []
        self.closed = False

    def recv(self, decode: bool = False) -> bytes | str:
        if self._index >= len(self._frames):
            if self._exhausted_error is not None:
                raise self._exhausted_error
            raise ConnectionClosedOK(Close(1000, ""), None)
        frame = self._frames[self._index]
        self._index += 1
        return frame.decode("utf-8") if decode else frame

    def send(self, data: str | bytes) -> None:
        self.sent.append(data)

    def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


class _FakeAsyncWebSocket:
    """Async in-memory WebSocket delivering raw JSON frames to the real OpenAI SDK."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        *,
        exhausted_error: BaseException | None = None,
    ) -> None:
        self._frames = [json.dumps(e).encode("utf-8") for e in events]
        self._index = 0
        self._exhausted_error = exhausted_error
        self.sent: list[str | bytes] = []
        self.closed = False

    async def recv(self, decode: bool = False) -> bytes | str:
        if self._index >= len(self._frames):
            if self._exhausted_error is not None:
                raise self._exhausted_error
            raise ConnectionClosedOK(Close(1000, ""), None)
        frame = self._frames[self._index]
        self._index += 1
        return frame.decode("utf-8") if decode else frame

    async def send(self, data: str | bytes) -> None:
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


def _session_created(
    session_id: str = "sess_1",
    model: str | None = "gpt-realtime-2025-08-28",
) -> dict[str, Any]:
    session: dict[str, Any] = {"type": "realtime", "id": session_id}
    if model is not None:
        session["model"] = model
    return {
        "type": "session.created",
        "event_id": "evt_session_created",
        "session": session,
    }


def _session_updated(
    session_id: str | None = "sess_2",
    model: str | None = "gpt-realtime-1.5",
) -> dict[str, Any]:
    session: dict[str, Any] = {"type": "realtime"}
    if session_id is not None:
        session["id"] = session_id
    if model is not None:
        session["model"] = model
    return {
        "type": "session.updated",
        "event_id": "evt_session_updated",
        "session": session,
    }


def _speech_started(item_id: str = "item_1") -> dict[str, Any]:
    return {
        "type": "input_audio_buffer.speech_started",
        "event_id": "evt_speech_started",
        "audio_start_ms": 100,
        "item_id": item_id,
    }


def _speech_stopped(item_id: str = "item_1") -> dict[str, Any]:
    return {
        "type": "input_audio_buffer.speech_stopped",
        "event_id": "evt_speech_stopped",
        "audio_end_ms": 1500,
        "item_id": item_id,
    }


def _response_created(
    response_id: str = "resp_1",
    conversation_id: str | None = "conv_1",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "id": response_id,
        "object": "realtime.response",
        "status": "in_progress",
        "output": [],
    }
    if conversation_id is not None:
        resp["conversation_id"] = conversation_id
    return {
        "type": "response.created",
        "event_id": f"evt_created_{response_id}",
        "response": resp,
    }


def _response_done(
    response_id: str = "resp_1",
    *,
    status: str = "completed",
    status_details: dict[str, Any] | None = None,
    output_modalities: list[str] | None = None,
    max_output_tokens: int | str | None = 2048,
    output: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    conversation_id: str | None = "conv_1",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "id": response_id,
        "object": "realtime.response",
        "status": status,
        "output": output if output is not None else [],
    }
    if status_details is not None:
        resp["status_details"] = status_details
    if output_modalities is not None:
        resp["output_modalities"] = output_modalities
    if max_output_tokens is not None:
        resp["max_output_tokens"] = max_output_tokens
    if usage is not None:
        resp["usage"] = usage
    if conversation_id is not None:
        resp["conversation_id"] = conversation_id
    return {
        "type": "response.done",
        "event_id": f"evt_done_{response_id}",
        "response": resp,
    }


def _full_usage() -> dict[str, Any]:
    return {
        "total_tokens": 110,
        "input_tokens": 60,
        "output_tokens": 50,
        "input_token_details": {
            "text_tokens": 10,
            "audio_tokens": 45,
            "image_tokens": 5,
            "cached_tokens": 20,
            "cached_tokens_details": {
                "text_tokens": 4,
                "audio_tokens": 14,
                "image_tokens": 2,
            },
        },
        "output_token_details": {
            "text_tokens": 15,
            "audio_tokens": 35,
        },
    }


def _extract_log_records(log_exporter: Any) -> list[Any]:
    return [entry.log_record for entry in log_exporter.get_finished_logs()]


def _patch_sync_ws(
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    *,
    exhausted_error: BaseException | None = None,
) -> _FakeSyncWebSocket:
    ws = _FakeSyncWebSocket(events, exhausted_error=exhausted_error)
    monkeypatch.setattr(
        RealtimeConnectionManager,
        "_connect_ws",
        lambda self, extra_query, extra_headers: ws,
    )
    return ws


def _patch_async_ws(
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    *,
    exhausted_error: BaseException | None = None,
) -> _FakeAsyncWebSocket:
    ws = _FakeAsyncWebSocket(events, exhausted_error=exhausted_error)

    async def _connect_ws(
        self: Any, extra_query: Any, extra_headers: Any
    ) -> _FakeAsyncWebSocket:
        return ws

    monkeypatch.setattr(
        AsyncRealtimeConnectionManager,
        "_connect_ws",
        _connect_ws,
    )
    return ws


@requires_realtime
def test_sync_realtime_lifecycle_for_iteration(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    metric_reader: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    events = [
        _session_created(),
        _speech_started(),
        _speech_stopped(),
        _response_created(),
        _response_done(
            output_modalities=["audio"],
            max_output_tokens=2048,
            usage=_full_usage(),
        ),
    ]
    ws = _patch_sync_ws(monkeypatch, events)

    seen_types: list[str] = []
    manager = openai_client.realtime.connect(model="gpt-realtime")
    assert isinstance(manager, RealtimeConnectionManager)

    with manager as conn:
        assert isinstance(conn, RealtimeConnection)
        for event in conn:
            seen_types.append(event.type)

    assert ws.closed
    assert seen_types == [
        "session.created",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "response.created",
        "response.done",
    ]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    speech_span, inf_span = spans
    assert speech_span.name == "user_speech"
    assert speech_span.kind == SpanKind.INTERNAL
    assert speech_span.status.status_code == StatusCode.UNSET
    assert speech_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == (
        "user_speech"
    )
    assert isinstance(
        speech_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME], str
    )
    assert speech_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == (
        "openai"
    )
    assert speech_span.attributes[_REALTIME_SESSION_ID_ATTR] == "sess_1"
    assert isinstance(speech_span.attributes[_REALTIME_SESSION_ID_ATTR], str)

    assert inf_span.name == "realtime_inference gpt-realtime"
    assert inf_span.kind == SpanKind.CLIENT
    assert inf_span.status.status_code == StatusCode.UNSET
    attrs = inf_span.attributes
    assert attrs[GenAIAttributes.GEN_AI_OPERATION_NAME] == "realtime_inference"
    assert attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "gpt-realtime"
    assert (
        attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-realtime-2025-08-28"
    )
    assert attrs[_REALTIME_SESSION_ID_ATTR] == "sess_1"
    assert attrs[GenAIAttributes.GEN_AI_CONVERSATION_ID] == "conv_1"
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "resp_1"
    assert attrs[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == "speech"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 2048
    assert isinstance(attrs[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS], int)
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[ServerAttributes.SERVER_ADDRESS] == "api.openai.com"
    assert ServerAttributes.SERVER_PORT not in attrs

    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 60
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 50
    assert attrs[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 20
    assert attrs["gen_ai.usage.text.input_tokens"] == 10
    assert attrs["gen_ai.usage.audio.input_tokens"] == 45
    assert attrs["gen_ai.usage.image.input_tokens"] == 5
    assert attrs["gen_ai.usage.text.output_tokens"] == 15
    assert attrs["gen_ai.usage.audio.output_tokens"] == 35
    assert attrs["gen_ai.usage.text.cache_read.input_tokens"] == 4
    assert attrs["gen_ai.usage.audio.cache_read.input_tokens"] == 14
    assert attrs["gen_ai.usage.image.cache_read.input_tokens"] == 2
    for token_key in (
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
        GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
        "gen_ai.usage.text.input_tokens",
        "gen_ai.usage.audio.input_tokens",
        "gen_ai.usage.image.input_tokens",
        "gen_ai.usage.text.output_tokens",
        "gen_ai.usage.audio.output_tokens",
        "gen_ai.usage.text.cache_read.input_tokens",
        "gen_ai.usage.audio.cache_read.input_tokens",
        "gen_ai.usage.image.cache_read.input_tokens",
    ):
        assert type(attrs[token_key]) is int

    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]
    for record in logs:
        assert record.severity_number == SeverityNumber.INFO
        assert (
            record.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"
        )
        assert (
            record.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
            == "gpt-realtime"
        )
        assert record.attributes[_REALTIME_SESSION_ID_ATTR] == "sess_1"
        assert (
            record.attributes[ServerAttributes.SERVER_ADDRESS]
            == "api.openai.com"
        )
        assert ErrorAttributes.ERROR_TYPE not in record.attributes

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is None or not metrics_data.resource_metrics


@requires_realtime
@pytest.mark.asyncio
async def test_async_realtime_lifecycle_aiter(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    events = [
        _session_created(),
        _speech_started(),
        _speech_stopped(),
        _response_created(),
        _response_done(
            output_modalities=["audio"],
            max_output_tokens=1024,
            usage=_full_usage(),
        ),
    ]
    ws = _patch_async_ws(monkeypatch, events)

    seen_types: list[str] = []
    manager = async_openai_client.realtime.connect(model="gpt-realtime")
    assert isinstance(manager, AsyncRealtimeConnectionManager)

    async with manager as conn:
        assert isinstance(conn, AsyncRealtimeConnection)
        async for event in conn:
            seen_types.append(event.type)

    assert ws.closed
    assert seen_types == [
        "session.created",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "response.created",
        "response.done",
    ]

    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == [
        "user_speech",
        "realtime_inference gpt-realtime",
    ]
    assert spans[1].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 60
    assert (
        spans[1].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 50
    )

    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
def test_sync_recv_and_dispatch_events(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    # Exercise direct conn.recv()
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_recv"),
            _response_created("resp_recv"),
            _response_done("resp_recv", output_modalities=["text"]),
        ],
    )
    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        assert conn.recv().type == "session.created"
        assert conn.recv().type == "response.created"
        assert conn.recv().type == "response.done"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == (
        "resp_recv"
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == "text"
    span_exporter.clear()
    log_exporter.clear()

    # Exercise conn.dispatch_events() (must observe each event once)
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_disp"),
            _response_created("resp_disp"),
            _response_done("resp_disp", output_modalities=["audio"]),
        ],
    )
    handled: list[str] = []
    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        conn.on("response.done", lambda e: handled.append(e.response.id or ""))
        conn.dispatch_events()

    assert handled == ["resp_disp"]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == (
        "resp_disp"
    )
    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
@pytest.mark.asyncio
async def test_async_recv_and_dispatch_events(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_arecv"),
            _response_created("resp_arecv"),
            _response_done("resp_arecv", output_modalities=["text"]),
        ],
    )
    async with async_openai_client.realtime.connect(
        model="gpt-realtime"
    ) as conn:
        assert (await conn.recv()).type == "session.created"
        assert (await conn.recv()).type == "response.created"
        assert (await conn.recv()).type == "response.done"

    assert len(span_exporter.get_finished_spans()) == 1
    span_exporter.clear()
    log_exporter.clear()

    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_adisp"),
            _response_created("resp_adisp"),
            _response_done("resp_adisp", output_modalities=["audio"]),
        ],
    )
    handled: list[str] = []
    async with async_openai_client.realtime.connect(
        model="gpt-realtime"
    ) as conn:
        conn.on("response.done", lambda e: handled.append(e.response.id or ""))
        await conn.dispatch_events()

    assert handled == ["resp_adisp"]
    assert len(span_exporter.get_finished_spans()) == 1
    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
def test_sync_manual_enter_and_close(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    ws = _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_manual"),
            _response_created("resp_manual"),
            _response_done("resp_manual"),
        ],
    )
    conn = openai_client.realtime.connect(model="gpt-realtime").enter()
    assert isinstance(conn, RealtimeConnection)
    for _ in conn:
        pass
    conn.close()
    conn.close()  # idempotent

    assert ws.closed
    assert len(span_exporter.get_finished_spans()) == 1
    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
@pytest.mark.asyncio
async def test_async_manual_enter_and_close(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    ws = _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_amanual"),
            _response_created("resp_amanual"),
            _response_done("resp_amanual"),
        ],
    )
    conn = await async_openai_client.realtime.connect(
        model="gpt-realtime"
    ).enter()
    assert isinstance(conn, AsyncRealtimeConnection)
    async for _ in conn:
        pass
    await conn.close()
    await conn.close()  # idempotent

    assert ws.closed
    assert len(span_exporter.get_finished_spans()) == 1
    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
def test_session_updated_and_websocket_base_url(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created(
                session_id="sess_init", model="gpt-realtime-2025-08-28"
            ),
            _session_updated(session_id="sess_upd", model="gpt-realtime-1.5"),
            _response_created("resp_upd"),
            _response_done("resp_upd"),
        ],
    )
    client = OpenAI(
        api_key="test_key",
        websocket_base_url="wss://realtime.example.com:8443/v1",
    )
    with client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    (inf_span,) = span_exporter.get_finished_spans()
    assert inf_span.name == "realtime_inference gpt-realtime"
    assert (
        inf_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "gpt-realtime"
    )
    assert (
        inf_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-realtime-1.5"
    )
    assert inf_span.attributes[_REALTIME_SESSION_ID_ATTR] == "sess_upd"
    assert (
        inf_span.attributes[ServerAttributes.SERVER_ADDRESS]
        == "realtime.example.com"
    )
    assert inf_span.attributes[ServerAttributes.SERVER_PORT] == 8443

    started, ended = _extract_log_records(log_exporter)
    assert started.attributes[_REALTIME_SESSION_ID_ATTR] == "sess_init"
    assert (
        started.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "gpt-realtime"
    )
    assert (
        started.attributes[ServerAttributes.SERVER_ADDRESS]
        == "realtime.example.com"
    )
    assert started.attributes[ServerAttributes.SERVER_PORT] == 8443
    assert ended.attributes[_REALTIME_SESSION_ID_ATTR] == "sess_upd"
    assert (
        ended.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "gpt-realtime"
    )


@requires_realtime
def test_malformed_websocket_base_url_port_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_badport"),
            _response_created("resp_badport"),
            _response_done("resp_badport"),
        ],
    )
    client = OpenAI(
        api_key="test_key",
        websocket_base_url="wss://realtime.example.com:notaport/v1",
    )
    with client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    (inf_span,) = span_exporter.get_finished_spans()
    assert (
        inf_span.attributes[ServerAttributes.SERVER_ADDRESS]
        == "realtime.example.com"
    )
    assert ServerAttributes.SERVER_PORT not in inf_span.attributes
    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
def test_sync_chained_event_handlers_preserve_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_chain_mgr"),
            _response_created("resp_chain_mgr"),
            _response_done("resp_chain_mgr"),
        ],
    )
    handled: list[str] = []

    def _removed(_event: Any) -> None:
        handled.append("removed")

    with (
        openai_client.realtime.connect(model="gpt-realtime")
        .on("response.done", lambda e: handled.append(f"done:{e.response.id}"))
        .once(
            "session.created",
            lambda e: handled.append(f"created:{e.session.id}"),
        )
        .on("response.created", _removed)
        .off("response.created", _removed)
    ) as conn:

        @conn.on("response.created")
        def _on_created(event: Any) -> None:
            handled.append(f"dec:{event.response.id}")

        conn.dispatch_events()

    assert handled == [
        "created:sess_chain_mgr",
        "dec:resp_chain_mgr",
        "done:resp_chain_mgr",
    ]
    assert len(span_exporter.get_finished_spans()) == 1
    assert [r.event_name for r in _extract_log_records(log_exporter)] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]

    span_exporter.clear()
    log_exporter.clear()

    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_chain_conn"),
            _response_created("resp_chain_conn"),
            _response_done("resp_chain_conn"),
        ],
    )
    manual_handled: list[str] = []
    conn = (
        openai_client.realtime.connect(model="gpt-realtime")
        .enter()
        .on(
            "response.done",
            lambda e: manual_handled.append(e.response.id or ""),
        )
    )
    conn.dispatch_events()
    conn.close()

    assert manual_handled == ["resp_chain_conn"]
    assert len(span_exporter.get_finished_spans()) == 1
    assert [r.event_name for r in _extract_log_records(log_exporter)] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
@pytest.mark.asyncio
async def test_async_chained_event_handlers_preserve_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_achain_mgr"),
            _response_created("resp_achain_mgr"),
            _response_done("resp_achain_mgr"),
        ],
    )
    handled: list[str] = []

    def _removed(_event: Any) -> None:
        handled.append("removed")

    async with (
        async_openai_client.realtime.connect(model="gpt-realtime")
        .on("response.done", lambda e: handled.append(f"done:{e.response.id}"))
        .once(
            "session.created",
            lambda e: handled.append(f"created:{e.session.id}"),
        )
        .on("response.created", _removed)
        .off("response.created", _removed)
    ) as conn:

        @conn.on("response.created")
        def _on_created(event: Any) -> None:
            handled.append(f"dec:{event.response.id}")

        await conn.dispatch_events()

    assert handled == [
        "created:sess_achain_mgr",
        "dec:resp_achain_mgr",
        "done:resp_achain_mgr",
    ]
    assert len(span_exporter.get_finished_spans()) == 1
    assert [r.event_name for r in _extract_log_records(log_exporter)] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]

    span_exporter.clear()
    log_exporter.clear()

    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_achain_conn"),
            _response_created("resp_achain_conn"),
            _response_done("resp_achain_conn"),
        ],
    )
    manual_handled: list[str] = []
    conn = (
        await async_openai_client.realtime.connect(
            model="gpt-realtime"
        ).enter()
    ).on(
        "response.done",
        lambda e: manual_handled.append(e.response.id or ""),
    )
    await conn.dispatch_events()
    await conn.close()

    assert manual_handled == ["resp_achain_conn"]
    assert len(span_exporter.get_finished_spans()) == 1
    assert [r.event_name for r in _extract_log_records(log_exporter)] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]


@requires_realtime
def test_sync_connection_handshake_failure_emits_no_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    err = ConnectionError("handshake failed")

    def _fail_connect(self: Any, extra_query: Any, extra_headers: Any) -> Any:
        raise err

    monkeypatch.setattr(
        RealtimeConnectionManager,
        "_connect_ws",
        _fail_connect,
    )

    with pytest.raises(ConnectionError) as exc_info:
        with openai_client.realtime.connect(model="gpt-realtime"):
            pass

    assert exc_info.value is err
    assert span_exporter.get_finished_spans() == ()
    assert log_exporter.get_finished_logs() == ()


@requires_realtime
@pytest.mark.asyncio
async def test_async_connection_handshake_failure_emits_no_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    err = ConnectionError("async handshake failed")

    async def _fail_connect(
        self: Any, extra_query: Any, extra_headers: Any
    ) -> Any:
        raise err

    monkeypatch.setattr(
        AsyncRealtimeConnectionManager,
        "_connect_ws",
        _fail_connect,
    )

    with pytest.raises(ConnectionError) as exc_info:
        async with async_openai_client.realtime.connect(model="gpt-realtime"):
            pass

    assert exc_info.value is err
    assert span_exporter.get_finished_spans() == ()
    assert log_exporter.get_finished_logs() == ()


@requires_realtime
def test_sync_mid_session_network_error_fails_spans_and_emits_warn(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    err = ConnectionClosedError(Close(1006, "abnormal"), None)
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_net_err"),
            _speech_started(),
            _response_created("resp_net_err"),
        ],
        exhausted_error=err,
    )

    with pytest.raises(ConnectionClosedError) as exc_info:
        with openai_client.realtime.connect(model="gpt-realtime") as conn:
            for _ in conn:
                pass

    assert exc_info.value is err

    spans = span_exporter.get_finished_spans()
    assert sorted(s.name for s in spans) == [
        "realtime_inference gpt-realtime",
        "user_speech",
    ]
    for span in spans:
        assert span.status.status_code == StatusCode.ERROR
        assert (
            span.attributes[ErrorAttributes.ERROR_TYPE]
            == "websockets.exceptions.ConnectionClosedError"
        )

    started, ended = _extract_log_records(log_exporter)
    assert started.event_name == _REALTIME_SESSION_STARTED
    assert started.severity_number == SeverityNumber.INFO
    assert ended.event_name == _REALTIME_SESSION_ENDED
    assert ended.severity_number == SeverityNumber.WARN
    assert (
        ended.attributes[ErrorAttributes.ERROR_TYPE]
        == "websockets.exceptions.ConnectionClosedError"
    )


@requires_realtime
@pytest.mark.asyncio
async def test_async_mid_session_network_error_fails_spans_and_emits_warn(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    err = ConnectionClosedError(Close(1006, "abnormal"), None)
    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_anet_err"),
            _speech_started(),
            _response_created("resp_anet_err"),
        ],
        exhausted_error=err,
    )

    with pytest.raises(ConnectionClosedError) as exc_info:
        async with async_openai_client.realtime.connect(
            model="gpt-realtime"
        ) as conn:
            async for _ in conn:
                pass

    assert exc_info.value is err

    spans = span_exporter.get_finished_spans()
    assert sorted(s.name for s in spans) == [
        "realtime_inference gpt-realtime",
        "user_speech",
    ]
    for span in spans:
        assert span.status.status_code == StatusCode.ERROR
        assert (
            span.attributes[ErrorAttributes.ERROR_TYPE]
            == "websockets.exceptions.ConnectionClosedError"
        )

    started, ended = _extract_log_records(log_exporter)
    assert started.event_name == _REALTIME_SESSION_STARTED
    assert started.severity_number == SeverityNumber.INFO
    assert ended.event_name == _REALTIME_SESSION_ENDED
    assert ended.severity_number == SeverityNumber.WARN
    assert (
        ended.attributes[ErrorAttributes.ERROR_TYPE]
        == "websockets.exceptions.ConnectionClosedError"
    )


@requires_realtime
def test_finish_reasons_status_variants_and_zero_usage(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    events = [
        _session_created("sess_variants", model="gpt-realtime"),
        # 1. tool_call + text output + max_output_tokens="inf" + zero usage
        _response_created("resp_tool"),
        _response_done(
            "resp_tool",
            status="completed",
            output_modalities=["text"],
            max_output_tokens="inf",
            output=[
                {
                    "type": "function_call",
                    "id": "item_fn",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"NYC"}',
                }
            ],
            usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        ),
        # 2. cancelled -> interrupted
        _response_created("resp_cancel"),
        _response_done(
            "resp_cancel",
            status="cancelled",
            status_details={"type": "cancelled", "reason": "turn_detected"},
        ),
        # 3. incomplete max_output_tokens -> length
        _response_created("resp_len"),
        _response_done(
            "resp_len",
            status="incomplete",
            status_details={
                "type": "incomplete",
                "reason": "max_output_tokens",
            },
        ),
        # 4. incomplete content_filter -> content_filter
        _response_created("resp_filter"),
        _response_done(
            "resp_filter",
            status="incomplete",
            status_details={
                "type": "incomplete",
                "reason": "content_filter",
            },
        ),
        # 5. failed -> ERROR status + error.type
        _response_created("resp_fail"),
        _response_done(
            "resp_fail",
            status="failed",
            status_details={
                "type": "failed",
                "error": {
                    "type": "server_error",
                    "code": "rate_limit_exceeded",
                    "message": "Rate limit reached",
                },
            },
        ),
        # 6. response.done without prior response.created
        _response_done("resp_orphan", status="completed"),
    ]
    _patch_sync_ws(monkeypatch, events)

    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    by_id = {
        s.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]: s for s in spans
    }

    tool_span = by_id["resp_tool"]
    assert tool_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)
    assert tool_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == "text"
    assert (
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS not in tool_span.attributes
    )
    assert tool_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0
    assert (
        tool_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    )

    cancel_span = by_id["resp_cancel"]
    assert cancel_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("interrupted",)
    assert cancel_span.status.status_code == StatusCode.UNSET

    len_span = by_id["resp_len"]
    assert len_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("length",)

    filter_span = by_id["resp_filter"]
    assert filter_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("content_filter",)

    fail_span = by_id["resp_fail"]
    assert fail_span.status.status_code == StatusCode.ERROR
    assert fail_span.status.description == "Rate limit reached"
    assert (
        fail_span.attributes[ErrorAttributes.ERROR_TYPE]
        == "rate_limit_exceeded"
    )
    assert fail_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("error",)

    orphan_span = by_id["resp_orphan"]
    assert orphan_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)


@requires_realtime
def test_disconnect_cleanup_and_paired_session_events(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    # Disconnect with active user_speech (two speech_started in a row) and
    # active response, and NO session.created event.
    _patch_sync_ws(
        monkeypatch,
        [
            _speech_started("item_1"),
            _speech_started("item_2"),
            _response_created("resp_open"),
        ],
    )
    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == [
        "user_speech",
        "realtime_inference gpt-realtime",
        "user_speech",
    ]
    inf_span = spans[1]
    assert inf_span.status.status_code == StatusCode.UNSET
    assert inf_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("interrupted",)

    logs = _extract_log_records(log_exporter)
    assert [r.event_name for r in logs] == [
        _REALTIME_SESSION_STARTED,
        _REALTIME_SESSION_ENDED,
    ]
    assert logs[0].severity_number == SeverityNumber.INFO
    assert logs[1].severity_number == SeverityNumber.INFO


@requires_realtime
def test_sync_caller_exception_fails_in_flight_spans_and_emits_warn(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_err"),
            _speech_started(),
            _response_created("resp_err"),
        ],
    )
    boom = RuntimeError("caller failed")
    with pytest.raises(RuntimeError) as exc_info:
        with openai_client.realtime.connect(model="gpt-realtime") as conn:
            for event in conn:
                if event.type == "response.created":
                    raise boom

    assert exc_info.value is boom

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"

    started, ended = _extract_log_records(log_exporter)
    assert started.event_name == _REALTIME_SESSION_STARTED
    assert started.severity_number == SeverityNumber.INFO
    assert ended.event_name == _REALTIME_SESSION_ENDED
    assert ended.severity_number == SeverityNumber.WARN
    assert ended.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@requires_realtime
@pytest.mark.asyncio
async def test_async_caller_exception_fails_in_flight_spans_and_emits_warn(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    log_exporter: Any,
    instrument_no_content: Any,
    async_openai_client: AsyncOpenAI,
) -> None:
    _patch_async_ws(
        monkeypatch,
        [
            _session_created("sess_aerr"),
            _speech_started(),
            _response_created("resp_aerr"),
        ],
    )
    boom = RuntimeError("async caller failed")
    with pytest.raises(RuntimeError) as exc_info:
        async with async_openai_client.realtime.connect(
            model="gpt-realtime"
        ) as conn:
            async for event in conn:
                if event.type == "response.created":
                    raise boom

    assert exc_info.value is boom

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"

    started, ended = _extract_log_records(log_exporter)
    assert started.event_name == _REALTIME_SESSION_STARTED
    assert ended.event_name == _REALTIME_SESSION_ENDED
    assert ended.severity_number == SeverityNumber.WARN
    assert ended.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"


@requires_realtime
def test_parent_context_and_no_context_leak(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    span_exporter: Any,
    instrument_no_content: Any,
    openai_client: OpenAI,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_ctx"),
            _speech_started(),
            _response_created("resp_ctx"),
            _speech_stopped(),
            _response_done("resp_ctx"),
        ],
    )
    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("voice_call") as parent:
        with openai_client.realtime.connect(model="gpt-realtime") as conn:
            for _ in conn:
                assert trace.get_current_span() is parent
        assert trace.get_current_span() is parent

    spans = span_exporter.get_finished_spans()
    parent_span = next(s for s in spans if s.name == "voice_call")
    children = [s for s in spans if s.name != "voice_call"]
    assert len(children) == 2
    for child in children:
        assert child.parent is not None
        assert child.parent.span_id == parent_span.context.span_id


@requires_realtime
def test_content_capture_enabled_leaves_message_attributes_absent(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: Any,
    instrument_with_content: Any,
    openai_client: OpenAI,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_cap"),
            _response_created("resp_cap"),
            _response_done("resp_cap", output_modalities=["audio"]),
        ],
    )
    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    (inf_span,) = span_exporter.get_finished_spans()
    for content_attr in (
        GenAIAttributes.GEN_AI_INPUT_MESSAGES,
        GenAIAttributes.GEN_AI_OUTPUT_MESSAGES,
        GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS,
        "gen_ai.tool.definitions",
    ):
        assert content_attr not in inf_span.attributes


@requires_realtime
def test_uninstrument_leaves_realtime_uninstrumented(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    log_exporter: Any,
    openai_client: OpenAI,
) -> None:
    _patch_sync_ws(
        monkeypatch,
        [
            _session_created("sess_uninst"),
            _speech_started(),
            _speech_stopped(),
            _response_created("resp_uninst"),
            _response_done("resp_uninst"),
        ],
    )
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        pass

    with openai_client.realtime.connect(model="gpt-realtime") as conn:
        for _ in conn:
            pass

    assert span_exporter.get_finished_spans() == ()
    assert log_exporter.get_finished_logs() == ()


def test_missing_realtime_module_does_not_break_instrument_or_uninstrument(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
) -> None:
    with patch(
        "opentelemetry.instrumentation.genai.openai._get_realtime_module",
        return_value=None,
    ):
        with instrument(
            OpenAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            pass
