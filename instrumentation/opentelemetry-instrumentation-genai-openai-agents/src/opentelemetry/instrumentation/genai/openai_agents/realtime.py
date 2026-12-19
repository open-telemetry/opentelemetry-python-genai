# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Instrumentation for the OpenAI Agents SDK Realtime API."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qs, urlparse

from agents.tool import FunctionTool
from wrapt import wrap_function_wrapper

from opentelemetry.context import Context, get_current
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    RealtimeInferenceInvocation,
    ToolInvocation,
    UserSpeechInvocation,
)
from opentelemetry.util.genai.types import Error, Modality

if TYPE_CHECKING:
    from agents.realtime.events import RealtimeToolStart
    from agents.realtime.model import (
        RealtimeModel,
    )
    from agents.realtime.model import (
        RealtimeModelListener as _RealtimeModelListenerBase,
    )
    from agents.realtime.model_events import RealtimeModelEvent
    from agents.realtime.session import RealtimeSession
else:
    try:
        from agents.realtime.model import (
            RealtimeModelListener as _RealtimeModelListenerBase,
        )
    except ImportError:

        class _RealtimeModelListenerBase:
            pass


_CURRENT_TOOL_CALL_ID: ContextVar[str | None] = ContextVar(
    "otel_openai_agents_realtime_tool_call_id", default=None
)

_DEFAULT_PORTS: dict[str, int] = {
    "http": 80,
    "https": 443,
    "ws": 80,
    "wss": 443,
}

_DEFAULT_OPENAI_REALTIME_HOST = "api.openai.com"


def _as_mapping(value: object) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value)
    return None


def _as_sequence(value: object) -> Sequence[Any] | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return cast(Sequence[Any], value)
    return None


def _non_empty_str(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _extract_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _extract_output_type(response: Mapping[str, Any]) -> str | None:
    modalities = _as_sequence(response.get("output_modalities"))
    if modalities is None:
        modalities = _as_sequence(response.get("modalities"))
    if modalities is None:
        return None
    normalized = {m.lower() for m in modalities if isinstance(m, str)}
    if "audio" in normalized:
        return GenAI.GenAiOutputTypeValues.SPEECH.value
    if "text" in normalized:
        return GenAI.GenAiOutputTypeValues.TEXT.value
    return None


def _has_function_call_output(output: object) -> bool:
    items = _as_sequence(output)
    if items is None:
        return False
    for item in items:
        item_map = _as_mapping(item)
        if item_map is not None and item_map.get("type") == "function_call":
            return True
    return False


def _error_from_mapping(
    data: Mapping[str, Any], default_message: str
) -> Error:
    error_type = (
        _non_empty_str(data.get("code"))
        or _non_empty_str(data.get("type"))
        or error_attributes.ErrorTypeValues.OTHER.value
    )
    message = (
        _non_empty_str(data.get("message"))
        or _non_empty_str(data.get("code"))
        or _non_empty_str(data.get("type"))
        or default_message
    )
    return Error(type=error_type, message=message)


def _error_from_model_error(err: object) -> BaseException | Error:
    if isinstance(err, BaseException):
        return err
    err_map = _as_mapping(err)
    if err_map is not None:
        return _error_from_mapping(err_map, "Realtime model error")
    code = _non_empty_str(getattr(err, "code", None))
    kind = _non_empty_str(getattr(err, "type", None))
    message = _non_empty_str(getattr(err, "message", None)) or str(err)
    return Error(
        type=code or kind or error_attributes.ErrorTypeValues.OTHER.value,
        message=message,
    )


def _resolve_endpoint(
    model: RealtimeModel,
    model_config: Mapping[str, Any],
    openai_ws_model_cls: type[object] | None,
) -> tuple[str | None, int | None]:
    url = _non_empty_str(model_config.get("url"))
    if url is not None:
        parsed = urlparse(url)
        address = parsed.hostname
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None and port == _DEFAULT_PORTS.get(
            parsed.scheme.lower()
        ):
            port = None
        return address, port
    if openai_ws_model_cls is not None and isinstance(
        model, openai_ws_model_cls
    ):
        return _DEFAULT_OPENAI_REALTIME_HOST, None
    return None, None


def _resolve_request_model(
    session: RealtimeSession,
    model_config: Mapping[str, Any],
) -> str | None:
    initial_settings = _as_mapping(model_config.get("initial_model_settings"))
    if initial_settings is not None:
        model_name = _non_empty_str(initial_settings.get("model_name"))
        if model_name is not None:
            return model_name

    base_settings = _as_mapping(getattr(session, "_base_model_settings", None))
    if base_settings is not None:
        model_name = _non_empty_str(base_settings.get("model_name"))
        if model_name is not None:
            return model_name

    run_config = _as_mapping(getattr(session, "_run_config", None))
    if run_config is not None:
        rc_settings = _as_mapping(run_config.get("model_settings"))
        if rc_settings is not None:
            model_name = _non_empty_str(rc_settings.get("model_name"))
            if model_name is not None:
                return model_name

    url = _non_empty_str(model_config.get("url"))
    if url is not None:
        query_models = parse_qs(urlparse(url).query).get("model")
        if query_models:
            query_model = _non_empty_str(query_models[0])
            if query_model is not None:
                return query_model

    if not model_config.get("call_id"):
        return _non_empty_str(getattr(session._model, "model", None))
    return None


@dataclass
class _PendingResponseCreateMeta:
    conversation_id: str | None = None
    max_tokens: int | None = None
    output_type: str | None = None
    response_model: str | None = None


@dataclass
class _PendingResponseDoneMeta:
    conversation_id: str | None = None
    max_tokens: int | None = None
    output_type: str | None = None
    response_model: str | None = None
    status: str | None = None
    finish_reason: str | None = None
    error: Error | None = None
    raw_usage: Mapping[str, Any] | None = None


@dataclass
class _ActiveTurn:
    invocation: RealtimeInferenceInvocation
    interrupted: bool = False


def _build_done_meta(
    response: Mapping[str, Any],
) -> _PendingResponseDoneMeta:
    status = _non_empty_str(response.get("status"))
    status_details = _as_mapping(response.get("status_details"))
    has_tool_call = _has_function_call_output(response.get("output"))

    finish_reason: str | None = None
    error: Error | None = None
    if status == "completed":
        finish_reason = "tool_call" if has_tool_call else "stop"
    elif status == "cancelled":
        finish_reason = "interrupted"
    elif status == "incomplete":
        reason = (
            _non_empty_str(status_details.get("reason"))
            if status_details is not None
            else None
        )
        if reason == "max_output_tokens":
            finish_reason = "length"
        elif reason == "content_filter":
            finish_reason = "content_filter"
        elif reason is not None:
            finish_reason = reason
    elif status == "failed":
        finish_reason = "error"
        raw_err = (
            _as_mapping(status_details.get("error"))
            if status_details is not None
            else None
        )
        if raw_err is not None:
            error = _error_from_mapping(raw_err, "Realtime response failed")
        else:
            error = Error(
                type=error_attributes.ErrorTypeValues.OTHER.value,
                message="Realtime response failed",
            )

    return _PendingResponseDoneMeta(
        conversation_id=_non_empty_str(response.get("conversation_id")),
        max_tokens=_extract_int(response.get("max_output_tokens")),
        output_type=_extract_output_type(response),
        response_model=_non_empty_str(response.get("model")),
        status=status,
        finish_reason=finish_reason,
        error=error,
        raw_usage=_as_mapping(response.get("usage")),
    )


def _apply_usage_event(
    invocation: RealtimeInferenceInvocation,
    event: object,
) -> None:
    usage: object = getattr(event, "usage", None)
    if usage is None:
        return
    input_tokens = _extract_int(getattr(usage, "input_tokens", None))
    output_tokens = _extract_int(getattr(usage, "output_tokens", None))
    if input_tokens is not None:
        invocation.input_tokens = input_tokens
    if output_tokens is not None:
        invocation.output_tokens = output_tokens

    cached_tokens: int | None = None
    input_details: object = getattr(event, "input_tokens_details", None)
    if input_details is not None:
        cached_tokens = _extract_int(
            getattr(input_details, "cached_tokens", None)
        )
        invocation.set_input_tokens(
            (
                (
                    Modality.TEXT,
                    _extract_int(getattr(input_details, "text_tokens", None)),
                ),
                (
                    Modality.AUDIO,
                    _extract_int(getattr(input_details, "audio_tokens", None)),
                ),
                (
                    Modality.IMAGE,
                    _extract_int(getattr(input_details, "image_tokens", None)),
                ),
            )
        )
        cached_details: object = getattr(
            input_details, "cached_tokens_details", None
        )
        if cached_details is not None:
            invocation.set_cache_read_input_tokens(
                (
                    (
                        Modality.TEXT,
                        _extract_int(
                            getattr(cached_details, "text_tokens", None)
                        ),
                    ),
                    (
                        Modality.AUDIO,
                        _extract_int(
                            getattr(cached_details, "audio_tokens", None)
                        ),
                    ),
                    (
                        Modality.IMAGE,
                        _extract_int(
                            getattr(cached_details, "image_tokens", None)
                        ),
                    ),
                )
            )
    if cached_tokens is None:
        usage_in_details: object = getattr(usage, "input_tokens_details", None)
        if usage_in_details is not None:
            cached_tokens = _extract_int(
                getattr(usage_in_details, "cached_tokens", None)
            )
    if cached_tokens is not None:
        invocation.cache_read_input_tokens = cached_tokens

    output_details: object = getattr(event, "output_tokens_details", None)
    if output_details is not None:
        invocation.set_output_tokens(
            (
                (
                    Modality.TEXT,
                    _extract_int(getattr(output_details, "text_tokens", None)),
                ),
                (
                    Modality.AUDIO,
                    _extract_int(
                        getattr(output_details, "audio_tokens", None)
                    ),
                ),
            )
        )
    usage_out_details: object = getattr(usage, "output_tokens_details", None)
    if usage_out_details is not None:
        reasoning_tokens = _extract_int(
            getattr(usage_out_details, "reasoning_tokens", None)
        )
        if reasoning_tokens is not None:
            invocation.thinking_tokens = reasoning_tokens


def _apply_raw_usage_fallback(
    invocation: RealtimeInferenceInvocation,
    raw_usage: Mapping[str, Any],
) -> None:
    input_tokens = _extract_int(raw_usage.get("input_tokens"))
    output_tokens = _extract_int(raw_usage.get("output_tokens"))
    if input_tokens is not None:
        invocation.input_tokens = input_tokens
    if output_tokens is not None:
        invocation.output_tokens = output_tokens

    input_details = _as_mapping(raw_usage.get("input_token_details"))
    if input_details is not None:
        cached = _extract_int(input_details.get("cached_tokens"))
        if cached is not None:
            invocation.cache_read_input_tokens = cached
        invocation.set_input_tokens(
            (
                (
                    Modality.TEXT,
                    _extract_int(input_details.get("text_tokens")),
                ),
                (
                    Modality.AUDIO,
                    _extract_int(input_details.get("audio_tokens")),
                ),
                (
                    Modality.IMAGE,
                    _extract_int(input_details.get("image_tokens")),
                ),
            )
        )
        cached_details = _as_mapping(
            input_details.get("cached_tokens_details")
        )
        if cached_details is not None:
            invocation.set_cache_read_input_tokens(
                (
                    (
                        Modality.TEXT,
                        _extract_int(cached_details.get("text_tokens")),
                    ),
                    (
                        Modality.AUDIO,
                        _extract_int(cached_details.get("audio_tokens")),
                    ),
                    (
                        Modality.IMAGE,
                        _extract_int(cached_details.get("image_tokens")),
                    ),
                )
            )

    output_details = _as_mapping(raw_usage.get("output_token_details"))
    if output_details is not None:
        invocation.set_output_tokens(
            (
                (
                    Modality.TEXT,
                    _extract_int(output_details.get("text_tokens")),
                ),
                (
                    Modality.AUDIO,
                    _extract_int(output_details.get("audio_tokens")),
                ),
            )
        )


class _RealtimeSessionTracker(_RealtimeModelListenerBase):
    """Owns all telemetry state for a single ``RealtimeSession``."""

    def __init__(
        self,
        session: RealtimeSession,
        handler: TelemetryHandler,
        provider: str,
        parent_context: Context,
        openai_ws_model_cls: type[object] | None,
    ) -> None:
        self._session = session
        self._model: RealtimeModel = session._model
        self._handler = handler
        self._provider = provider
        self._parent_context = parent_context
        self._is_openai_ws_model = openai_ws_model_cls is not None and (
            isinstance(session._model, openai_ws_model_cls)
        )

        model_config = _as_mapping(getattr(session, "_model_config", None))
        effective_config: Mapping[str, Any] = (
            model_config if model_config is not None else {}
        )
        self.request_model: str | None = _resolve_request_model(
            session, effective_config
        )
        self.response_model: str | None = None
        self.server_address, self.server_port = _resolve_endpoint(
            session._model, effective_config, openai_ws_model_cls
        )

        self.realtime_session_id: str | None = None
        self.connected: bool = False
        self.session_started: bool = False
        self.session_ended: bool = False
        self._listener_attached: bool = False

        self.active_user_speech: UserSpeechInvocation | None = None
        self.active_responses: dict[str, _ActiveTurn] = {}
        self.fallback_response: _ActiveTurn | None = None
        self._pending_create_meta: dict[str, _PendingResponseCreateMeta] = {}
        self._fallback_create_meta: _PendingResponseCreateMeta | None = None
        self._pending_done_meta: dict[str, _PendingResponseDoneMeta] = {}
        self._fallback_done_meta: _PendingResponseDoneMeta | None = None
        self._last_done_response_id: str | None = None

        self.active_tools: dict[str, ToolInvocation] = {}
        self._fallback_tools: list[ToolInvocation] = []

        self.last_error: BaseException | Error | None = None
        self._exception_error: BaseException | None = None
        self.exit_error: BaseException | None = None

    def attach_listener(self) -> None:
        if not self._listener_attached:
            self._model.add_listener(self)
            self._listener_attached = True

    def detach_listener(self) -> None:
        if self._listener_attached:
            self._listener_attached = False
            self._model.remove_listener(self)

    def mark_connected(self) -> None:
        self.connected = True
        if self.request_model is None:
            model_attr = _non_empty_str(getattr(self._model, "model", None))
            if model_attr is not None:
                self.request_model = model_attr
        # OpenAIRealtimeWebSocketModel delivers session.created asynchronously
        # from its background listener after connect() returns; defer started
        # for it so the event carries gen_ai.realtime_session.id.
        if not self._is_openai_ws_model and not self.session_started:
            self._emit_started()

    def _emit_started(self) -> None:
        if self.session_started:
            return
        self.session_started = True
        self._handler.emit_realtime_session_started(
            self._provider,
            request_model=self.request_model,
            realtime_session_id=self.realtime_session_id,
            server_address=self.server_address,
            server_port=self.server_port,
            context=self._parent_context,
        )

    def _ensure_started(self) -> None:
        if not self.session_started:
            self._emit_started()

    def _backfill_session_id(self) -> None:
        if self.realtime_session_id is None:
            return
        if (
            self.active_user_speech is not None
            and self.active_user_speech.realtime_session_id is None
        ):
            self.active_user_speech.realtime_session_id = (
                self.realtime_session_id
            )
        for turn in self.active_responses.values():
            if turn.invocation.realtime_session_id is None:
                turn.invocation.realtime_session_id = self.realtime_session_id
        if (
            self.fallback_response is not None
            and self.fallback_response.invocation.realtime_session_id is None
        ):
            self.fallback_response.invocation.realtime_session_id = (
                self.realtime_session_id
            )

    def _current_active_turn(self) -> _ActiveTurn | None:
        if (
            self._last_done_response_id is not None
            and self._last_done_response_id in self.active_responses
        ):
            return self.active_responses[self._last_done_response_id]
        if self.active_responses:
            return next(reversed(self.active_responses.values()))
        return self.fallback_response

    async def on_event(self, event: RealtimeModelEvent) -> None:
        if self.session_ended:
            return

        event_type = str(event.type)
        if event.type == "raw_server_event":
            raw_data = _as_mapping(event.data)
            if raw_data is not None:
                self._handle_raw_server_event(raw_data)
        elif event.type == "connection_status":
            if event.status == "connected" and not self.session_started:
                self._emit_started()
        elif event.type == "turn_started":
            response_id = _non_empty_str(getattr(event, "response_id", None))
            self._handle_turn_started(response_id)
        elif event.type == "audio_interrupted":
            turn = self._current_active_turn()
            if turn is not None:
                turn.interrupted = True
        elif event.type == "turn_ended":
            response_id = _non_empty_str(getattr(event, "response_id", None))
            self._handle_turn_ended(response_id)
        elif event.type == "error":
            self.last_error = _error_from_model_error(event.error)
        elif event.type == "exception":
            self.last_error = event.exception
            self._exception_error = event.exception
        elif event_type == "usage":
            turn = self._current_active_turn()
            if turn is not None:
                _apply_usage_event(turn.invocation, event)

    def _handle_raw_server_event(self, data: Mapping[str, Any]) -> None:
        event_type = data.get("type")
        if event_type in ("session.created", "session.updated"):
            session_obj = _as_mapping(data.get("session"))
            if session_obj is not None:
                sid = _non_empty_str(session_obj.get("id"))
                if sid is not None:
                    self.realtime_session_id = sid
                    self._backfill_session_id()
                model = _non_empty_str(session_obj.get("model"))
                if model is not None:
                    self.response_model = model
                    if self.request_model is None:
                        self.request_model = model
            if not self.session_started:
                self._emit_started()
        elif event_type == "input_audio_buffer.speech_started":
            self._ensure_started()
            if self.active_user_speech is not None:
                self.active_user_speech.stop()
                self.active_user_speech = None
            self.active_user_speech = self._handler.user_speech(
                provider=self._provider,
                realtime_session_id=self.realtime_session_id,
                context=self._parent_context,
                _attach_to_context=False,
            )
        elif event_type == "input_audio_buffer.speech_stopped":
            if self.active_user_speech is not None:
                self.active_user_speech.stop()
                self.active_user_speech = None
        elif event_type == "response.created":
            response = _as_mapping(data.get("response"))
            if response is not None:
                meta = _PendingResponseCreateMeta(
                    conversation_id=_non_empty_str(
                        response.get("conversation_id")
                    ),
                    max_tokens=_extract_int(response.get("max_output_tokens")),
                    output_type=_extract_output_type(response),
                    response_model=_non_empty_str(response.get("model")),
                )
                response_id = _non_empty_str(response.get("id"))
                if response_id is not None:
                    self._pending_create_meta[response_id] = meta
                else:
                    self._fallback_create_meta = meta
        elif event_type == "response.done":
            response = _as_mapping(data.get("response"))
            if response is not None:
                done_meta = _build_done_meta(response)
                response_id = _non_empty_str(response.get("id"))
                if response_id is not None:
                    self._pending_done_meta[response_id] = done_meta
                    self._last_done_response_id = response_id
                else:
                    self._fallback_done_meta = done_meta

    def _handle_turn_started(self, response_id: str | None) -> None:
        self._ensure_started()
        self.last_error = None
        effective_response_id = response_id
        meta: _PendingResponseCreateMeta | None = None
        if effective_response_id is not None:
            meta = self._pending_create_meta.pop(effective_response_id, None)
        elif self._pending_create_meta:
            raw_resp_id = next(iter(self._pending_create_meta))
            meta = self._pending_create_meta.pop(raw_resp_id)
            effective_response_id = raw_resp_id
        if meta is None:
            meta = self._fallback_create_meta
            self._fallback_create_meta = None

        invocation = self._handler.realtime_inference(
            self._provider,
            request_model=self.request_model,
            server_address=self.server_address,
            server_port=self.server_port,
            realtime_session_id=self.realtime_session_id,
            conversation_id=meta.conversation_id if meta is not None else None,
            context=self._parent_context,
            _attach_to_context=False,
        )
        if effective_response_id is not None:
            invocation.response_id = effective_response_id
        if meta is not None:
            if meta.max_tokens is not None:
                invocation.max_tokens = meta.max_tokens
            if meta.output_type is not None:
                invocation.output_type = meta.output_type
            if meta.response_model is not None:
                invocation.response_model_name = meta.response_model
        if (
            invocation.response_model_name is None
            and self.response_model is not None
        ):
            invocation.response_model_name = self.response_model

        turn = _ActiveTurn(invocation=invocation)
        if effective_response_id is not None:
            existing = self.active_responses.pop(effective_response_id, None)
            if existing is not None:
                existing.invocation.stop()
            self.active_responses[effective_response_id] = turn
        else:
            if self.fallback_response is not None:
                self.fallback_response.invocation.stop()
            self.fallback_response = turn

    def _handle_turn_ended(self, response_id: str | None) -> None:
        turn: _ActiveTurn | None = None
        resolved_key: str | None = None
        if response_id is not None:
            turn = self.active_responses.pop(response_id, None)
            if turn is not None:
                resolved_key = response_id
        if turn is None and self.fallback_response is not None:
            turn = self.fallback_response
            self.fallback_response = None
        if turn is None and response_id is None and self.active_responses:
            if (
                self._last_done_response_id is not None
                and self._last_done_response_id in self.active_responses
            ):
                resolved_key = self._last_done_response_id
                turn = self.active_responses.pop(resolved_key)
            else:
                resolved_key = next(iter(self.active_responses))
                turn = self.active_responses.pop(resolved_key)
        if turn is None:
            if (
                response_id is not None
                and self._last_done_response_id == response_id
            ):
                self._last_done_response_id = None
            return

        done_meta: _PendingResponseDoneMeta | None = None
        done_key: str | None = None
        lookup_id = response_id or turn.invocation.response_id
        if lookup_id is not None:
            done_meta = self._pending_done_meta.pop(lookup_id, None)
            if done_meta is not None:
                done_key = lookup_id
        if (
            done_meta is None
            and response_id is None
            and self._last_done_response_id is not None
        ):
            done_meta = self._pending_done_meta.pop(
                self._last_done_response_id, None
            )
            if done_meta is not None:
                done_key = self._last_done_response_id
        if (
            done_meta is None
            and response_id is None
            and self._pending_done_meta
        ):
            raw_done_id = next(iter(self._pending_done_meta))
            done_meta = self._pending_done_meta.pop(raw_done_id)
            done_key = raw_done_id
        if done_meta is None:
            done_meta = self._fallback_done_meta
            self._fallback_done_meta = None

        if done_key is not None and turn.invocation.response_id is None:
            turn.invocation.response_id = done_key

        if self._last_done_response_id is not None and (
            self._last_done_response_id
            in (response_id, resolved_key, done_key)
        ):
            self._last_done_response_id = None

        invocation = turn.invocation
        if done_meta is not None:
            if (
                done_meta.conversation_id is not None
                and invocation.conversation_id is None
            ):
                invocation.conversation_id = done_meta.conversation_id
            if (
                done_meta.max_tokens is not None
                and invocation.max_tokens is None
            ):
                invocation.max_tokens = done_meta.max_tokens
            if (
                done_meta.output_type is not None
                and invocation.output_type is None
            ):
                invocation.output_type = done_meta.output_type
            if done_meta.response_model is not None:
                invocation.response_model_name = done_meta.response_model
            if (
                done_meta.raw_usage is not None
                and invocation.input_tokens is None
                and invocation.output_tokens is None
            ):
                _apply_raw_usage_fallback(invocation, done_meta.raw_usage)

        if done_meta is not None and done_meta.finish_reason is not None:
            invocation.finish_reasons = [done_meta.finish_reason]
        elif turn.interrupted:
            invocation.finish_reasons = ["interrupted"]

        if done_meta is not None and done_meta.status == "failed":
            invocation.fail(
                done_meta.error
                or Error(
                    type=error_attributes.ErrorTypeValues.OTHER.value,
                    message="Realtime response failed",
                )
            )
        else:
            self.last_error = None
            invocation.stop()

    def start_tool(
        self, event: RealtimeToolStart, *, call_id: str | None
    ) -> None:
        if self.session_ended:
            return
        self._ensure_started()
        invocation = self._handler.tool(
            event.tool.name,
            tool_type="function",
            agent_name=event.agent.name,
            context=self._parent_context,
            _attach_to_context=False,
        )
        if call_id is not None:
            invocation.tool_call_id = call_id
        if isinstance(event.tool, FunctionTool) and event.tool.description:
            invocation.tool_description = event.tool.description
        if call_id is not None:
            existing = self.active_tools.pop(call_id, None)
            if existing is not None:
                existing.stop()
            self.active_tools[call_id] = invocation
        else:
            self._fallback_tools.append(invocation)

    def _pop_tool(self, *, call_id: str | None) -> ToolInvocation | None:
        if call_id is not None:
            invocation = self.active_tools.pop(call_id, None)
            if invocation is not None:
                return invocation
        if self._fallback_tools:
            return self._fallback_tools.pop()
        return None

    def end_tool(self, *, call_id: str | None) -> None:
        invocation = self._pop_tool(call_id=call_id)
        if invocation is not None:
            invocation.stop()

    def fail_tool(
        self, *, call_id: str | None, error: BaseException | Error
    ) -> None:
        invocation = self._pop_tool(call_id=call_id)
        if invocation is not None:
            invocation.fail(error)

    def finish(self, *, error: BaseException | Error | None = None) -> None:
        self.detach_listener()
        if self.session_ended:
            return
        self.session_ended = True

        session_error: BaseException | Error | None = (
            error or self.exit_error or self._exception_error
        )
        turn_error = session_error or self.last_error

        if self.active_user_speech is not None:
            speech = self.active_user_speech
            self.active_user_speech = None
            if session_error is not None:
                speech.fail(session_error)
            else:
                speech.stop()

        open_turns: list[_ActiveTurn] = list(self.active_responses.values())
        self.active_responses.clear()
        if self.fallback_response is not None:
            open_turns.append(self.fallback_response)
            self.fallback_response = None
        for turn in open_turns:
            if turn_error is not None:
                turn.invocation.fail(turn_error)
            else:
                if turn.interrupted and turn.invocation.finish_reasons is None:
                    turn.invocation.finish_reasons = ["interrupted"]
                turn.invocation.stop()

        open_tools: list[ToolInvocation] = list(self.active_tools.values())
        self.active_tools.clear()
        open_tools.extend(self._fallback_tools)
        self._fallback_tools.clear()
        for tool_inv in open_tools:
            if session_error is not None:
                tool_inv.fail(session_error)
            else:
                tool_inv.stop()

        self._pending_create_meta.clear()
        self._fallback_create_meta = None
        self._pending_done_meta.clear()
        self._fallback_done_meta = None
        self._last_done_response_id = None

        if self.connected and not self.session_started:
            self._emit_started()
        if self.session_started:
            self._handler.emit_realtime_session_ended(
                self._provider,
                request_model=self.request_model,
                realtime_session_id=self.realtime_session_id,
                server_address=self.server_address,
                server_port=self.server_port,
                error=session_error,
                context=self._parent_context,
            )


@dataclass
class _RealtimePatchState:
    session_cls: type[RealtimeSession]
    original_methods: dict[str, object]
    trackers: weakref.WeakKeyDictionary[
        RealtimeSession, _RealtimeSessionTracker
    ]


def instrument_realtime(
    handler: TelemetryHandler, provider: str
) -> _RealtimePatchState | None:
    """Instrument ``agents.realtime.session.RealtimeSession`` if available."""
    try:
        from agents.realtime.events import (  # pylint: disable=import-outside-toplevel
            RealtimeToolEnd,
            RealtimeToolStart,
        )
        from agents.realtime.model_events import (  # pylint: disable=import-outside-toplevel
            RealtimeModelToolCallEvent,
        )
        from agents.realtime.session import (  # pylint: disable=import-outside-toplevel
            RealtimeSession,
        )
    except ImportError:
        return None

    try:
        from agents.realtime.openai_realtime import (  # pylint: disable=import-outside-toplevel
            OpenAIRealtimeWebSocketModel,
        )

        openai_ws_model_cls: type[object] | None = OpenAIRealtimeWebSocketModel
    except ImportError:
        openai_ws_model_cls = None

    trackers: weakref.WeakKeyDictionary[
        RealtimeSession, _RealtimeSessionTracker
    ] = weakref.WeakKeyDictionary()

    async def _wrap_aenter(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        tracker = _RealtimeSessionTracker(
            session=instance,
            handler=handler,
            provider=provider,
            parent_context=get_current(),
            openai_ws_model_cls=openai_ws_model_cls,
        )
        trackers[instance] = tracker
        tracker.attach_listener()
        try:
            result = await wrapped(*args, **kwargs)
        except BaseException as exc:
            trackers.pop(instance, None)
            tracker.finish(error=exc)
            raise
        tracker.mark_connected()
        return result

    async def _wrap_aexit(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        exc_val_obj: object = (
            args[1]
            if len(args) > 1
            else kwargs.get("_exc_val", kwargs.get("exc_val"))
        )
        exc_val = (
            exc_val_obj if isinstance(exc_val_obj, BaseException) else None
        )
        tracker = trackers.get(instance)
        if tracker is not None and exc_val is not None:
            tracker.exit_error = exc_val
        try:
            return await wrapped(*args, **kwargs)
        except BaseException as exc:
            if tracker is not None:
                tracker.finish(error=exc_val or exc)
            raise
        finally:
            popped = trackers.pop(instance, None) or tracker
            if popped is not None:
                popped.finish(error=exc_val)

    async def _wrap_close(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        tracker = trackers.get(instance)
        close_error: BaseException | None = None
        try:
            return await wrapped(*args, **kwargs)
        except BaseException as exc:
            close_error = exc
            raise
        finally:
            if tracker is not None:
                stored: object = getattr(instance, "_stored_exception", None)
                stored_exc = (
                    stored if isinstance(stored, BaseException) else None
                )
                tracker.finish(
                    error=tracker.exit_error or close_error or stored_exc
                )

    async def _wrap_handle_tool_call(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        event_obj: object = args[0] if args else kwargs.get("event")
        call_id: str | None = (
            _non_empty_str(event_obj.call_id)
            if isinstance(event_obj, RealtimeModelToolCallEvent)
            else _non_empty_str(getattr(event_obj, "call_id", None))
        )
        token = _CURRENT_TOOL_CALL_ID.set(call_id)
        try:
            result = await wrapped(*args, **kwargs)
        except BaseException as exc:
            tracker = trackers.get(instance)
            if tracker is not None:
                tracker.fail_tool(call_id=call_id, error=exc)
            raise
        else:
            tracker = trackers.get(instance)
            if (
                tracker is not None
                and call_id is not None
                and call_id in tracker.active_tools
            ):
                tracker.end_tool(call_id=call_id)
            return result
        finally:
            _CURRENT_TOOL_CALL_ID.reset(token)

    def _observe_session_event(
        instance: RealtimeSession, event: object
    ) -> None:
        tracker = trackers.get(instance)
        if tracker is None:
            return
        if isinstance(event, RealtimeToolStart):
            tracker.start_tool(event, call_id=_CURRENT_TOOL_CALL_ID.get())
        elif isinstance(event, RealtimeToolEnd):
            tracker.end_tool(call_id=_CURRENT_TOOL_CALL_ID.get())

    async def _wrap_put_event(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        event_obj: object = args[0] if args else kwargs.get("event")
        _observe_session_event(instance, event_obj)
        return await wrapped(*args, **kwargs)

    def _wrap_put_event_nowait(
        wrapped: Callable[..., Any],
        instance: RealtimeSession,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        event_obj: object = args[0] if args else kwargs.get("event")
        _observe_session_event(instance, event_obj)
        return wrapped(*args, **kwargs)

    wrappers: dict[str, Callable[..., Any]] = {
        "__aenter__": _wrap_aenter,
        "__aexit__": _wrap_aexit,
        "close": _wrap_close,
        "_handle_tool_call": _wrap_handle_tool_call,
        "_put_event": _wrap_put_event,
        "_put_event_nowait": _wrap_put_event_nowait,
    }
    original_methods: dict[str, object] = {}
    for name, wrapper in wrappers.items():
        if name in RealtimeSession.__dict__:
            original_methods[name] = RealtimeSession.__dict__[name]
            wrap_function_wrapper(
                "agents.realtime.session",
                f"RealtimeSession.{name}",
                wrapper,
            )

    return _RealtimePatchState(
        session_cls=RealtimeSession,
        original_methods=original_methods,
        trackers=trackers,
    )


def uninstrument_realtime(state: _RealtimePatchState | None) -> None:
    """Restore ``RealtimeSession`` methods patched by :func:`instrument_realtime`."""
    if state is None:
        return
    for name, original in state.original_methods.items():
        setattr(state.session_cls, name, original)
    for tracker in list(state.trackers.values()):
        tracker.detach_listener()
    state.trackers.clear()
