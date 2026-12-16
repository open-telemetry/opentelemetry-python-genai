# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for OpenAI Realtime API WebSocket connections."""

from __future__ import annotations

import functools
from collections.abc import AsyncIterator, Callable
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

from opentelemetry.context import Context, get_current
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    Error,
    RealtimeInferenceInvocation,
    UserSpeechInvocation,
)
from opentelemetry.util.genai.types import Modality

from .utils import get_server_address_and_port, value_is_set

if TYPE_CHECKING:
    from openai.resources.realtime.realtime import (
        AsyncRealtime,
        AsyncRealtimeConnection,
        AsyncRealtimeConnectionManager,
        Realtime,
        RealtimeConnection,
        RealtimeConnectionManager,
    )
    from openai.types.realtime.realtime_response import RealtimeResponse
    from openai.types.realtime.realtime_response_status import (
        RealtimeResponseStatus,
    )
    from openai.types.realtime.realtime_response_usage import (
        RealtimeResponseUsage,
    )
    from openai.types.realtime.realtime_server_event import RealtimeServerEvent

    class _ObjectProxy:
        __wrapped__: Any

        def __init__(self, wrapped: object) -> None: ...
else:
    from wrapt import ObjectProxy as _ObjectProxy

_INCOMPLETE_REASON_TO_FINISH_REASON: dict[str, str] = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty_str(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _get_realtime_server_address_and_port(
    client_instance: Realtime | AsyncRealtime,
) -> tuple[str | None, int | None]:
    base_client = getattr(client_instance, "_client", None)
    ws_base_url = getattr(base_client, "websocket_base_url", None)
    if ws_base_url:
        address = _non_empty_str(getattr(ws_base_url, "host", None))
        port = getattr(ws_base_url, "port", None)
        if address is None:
            parsed = urlparse(str(ws_base_url))
            address = parsed.hostname
            try:
                port = parsed.port
            except ValueError:
                port = None
        if port == 443 or not _is_int(port):
            port = None
        return address, port

    address, port = get_server_address_and_port(client_instance)
    return address or None, port if _is_int(port) else None


def _extract_response_error(
    status_details: RealtimeResponseStatus | None,
) -> Error:
    err = status_details.error if status_details is not None else None
    err_code = _non_empty_str(err.code) if err is not None else None
    err_type = _non_empty_str(err.type) if err is not None else None
    # The SDK Error model only declares `code` and `type`; `message` arrives
    # via Pydantic model_extra when sent by the server.
    err_message = (
        _non_empty_str(getattr(err, "message", None))
        if err is not None
        else None
    )
    resolved_type = (
        err_code or err_type or error_attributes.ErrorTypeValues.OTHER.value
    )
    resolved_message = (
        err_message or err_code or err_type or "Realtime response failed"
    )
    return Error(message=resolved_message, type=resolved_type)


def _apply_usage(
    invocation: RealtimeInferenceInvocation,
    usage: RealtimeResponseUsage,
) -> None:
    if _is_int(usage.input_tokens):
        invocation.input_tokens = usage.input_tokens
    if _is_int(usage.output_tokens):
        invocation.output_tokens = usage.output_tokens

    input_details = usage.input_token_details
    if input_details is not None:
        if _is_int(input_details.cached_tokens):
            invocation.cache_read_input_tokens = input_details.cached_tokens
        invocation.set_input_tokens(
            (
                (Modality.TEXT, input_details.text_tokens),
                (Modality.AUDIO, input_details.audio_tokens),
                (Modality.IMAGE, input_details.image_tokens),
            )
        )
        cached_details = input_details.cached_tokens_details
        if cached_details is not None:
            invocation.set_cache_read_input_tokens(
                (
                    (Modality.TEXT, cached_details.text_tokens),
                    (Modality.AUDIO, cached_details.audio_tokens),
                    (Modality.IMAGE, cached_details.image_tokens),
                )
            )

    output_details = usage.output_token_details
    if output_details is not None:
        invocation.set_output_tokens(
            (
                (Modality.TEXT, output_details.text_tokens),
                (Modality.AUDIO, output_details.audio_tokens),
            )
        )


def _extract_output_type(response: RealtimeResponse) -> str | None:
    modalities = response.output_modalities
    if modalities is None:
        modalities = getattr(response, "modalities", None)
    if not isinstance(modalities, (list, tuple)):
        return None
    if "audio" in modalities:
        return GenAIAttributes.GenAiOutputTypeValues.SPEECH.value
    if "text" in modalities:
        return GenAIAttributes.GenAiOutputTypeValues.TEXT.value
    return None


class _RealtimeSessionTracker:
    """Tracks lifecycle events and spans for a single Realtime WebSocket session."""

    def __init__(
        self,
        handler: TelemetryHandler,
        provider: str,
        *,
        request_model: str | None,
        server_address: str | None,
        server_port: int | None,
        parent_context: Context,
    ) -> None:
        self.handler = handler
        self.provider = provider
        self.request_model = request_model
        self.server_address = server_address
        self.server_port = server_port
        self.parent_context = parent_context
        self.realtime_session_id: str | None = None
        self.session_started: bool = False
        self.session_ended: bool = False
        self.active_user_speech: UserSpeechInvocation | None = None
        self.active_responses: dict[str, RealtimeInferenceInvocation] = {}
        self.fallback_response: RealtimeInferenceInvocation | None = None
        self._connected: bool = False
        self._session_model: str | None = None

    def mark_connected(self, parent_context: Context) -> None:
        self.parent_context = parent_context
        self._connected = True

    def _emit_session_started(self) -> None:
        if self.session_started:
            return
        self.session_started = True
        self.handler.emit_realtime_session_started(
            self.provider,
            request_model=self.request_model,
            realtime_session_id=self.realtime_session_id,
            server_address=self.server_address,
            server_port=self.server_port,
            context=self.parent_context,
        )

    def _stop_active_user_speech(self) -> None:
        if self.active_user_speech is None:
            return
        speech = self.active_user_speech
        self.active_user_speech = None
        if (
            self.realtime_session_id is not None
            and speech.realtime_session_id is None
        ):
            speech.realtime_session_id = self.realtime_session_id
        speech.stop()

    def _start_realtime_inference(
        self,
        response: RealtimeResponse,
    ) -> RealtimeInferenceInvocation:
        response_model = _non_empty_str(getattr(response, "model", None))
        model = self.request_model or response_model or self._session_model
        conversation_id = _non_empty_str(response.conversation_id)
        invocation = self.handler.realtime_inference(
            self.provider,
            request_model=model,
            server_address=self.server_address,
            server_port=self.server_port,
            realtime_session_id=self.realtime_session_id,
            conversation_id=conversation_id,
            context=self.parent_context,
            _attach_to_context=False,
        )
        response_id = _non_empty_str(response.id)
        if response_id is not None:
            invocation.response_id = response_id
        return invocation

    def _handle_session_created(self, session: object) -> None:
        # `id` is not declared on RealtimeSessionCreateRequest; Pydantic stores
        # it in model_extra and exposes it via attribute access.
        session_id = _non_empty_str(getattr(session, "id", None))
        if session_id is not None:
            self.realtime_session_id = session_id
        session_model = _non_empty_str(getattr(session, "model", None))
        if session_model is not None:
            self._session_model = session_model
            if self.request_model is None:
                self.request_model = session_model
        self._emit_session_started()

    def _handle_session_updated(self, session: object) -> None:
        session_id = _non_empty_str(getattr(session, "id", None))
        if session_id is not None:
            self.realtime_session_id = session_id
        session_model = _non_empty_str(getattr(session, "model", None))
        if session_model is not None:
            self._session_model = session_model
            if self.request_model is None:
                self.request_model = session_model

    def _handle_response_created(self, response: RealtimeResponse) -> None:
        invocation = self._start_realtime_inference(response)
        response_id = _non_empty_str(response.id)
        if response_id is not None:
            existing = self.active_responses.pop(response_id, None)
            if existing is not None:
                existing.stop()
            self.active_responses[response_id] = invocation
        else:
            if self.fallback_response is not None:
                self.fallback_response.stop()
            self.fallback_response = invocation

    def _handle_response_done(self, response: RealtimeResponse) -> None:
        response_id = _non_empty_str(response.id)
        invocation: RealtimeInferenceInvocation | None = None
        if response_id is not None:
            invocation = self.active_responses.pop(response_id, None)
        if invocation is None and self.fallback_response is not None:
            invocation = self.fallback_response
            self.fallback_response = None
        if invocation is None:
            invocation = self._start_realtime_inference(response)

        if response_id is not None:
            invocation.response_id = response_id
        if self.realtime_session_id is not None:
            invocation.realtime_session_id = self.realtime_session_id

        response_model = (
            _non_empty_str(getattr(response, "model", None))
            or self._session_model
            or self.request_model
        )
        if response_model is not None:
            invocation.response_model_name = response_model

        output_type = _extract_output_type(response)
        if output_type is not None:
            invocation.output_type = output_type

        if _is_int(response.max_output_tokens):
            invocation.max_tokens = cast(int, response.max_output_tokens)

        if response.usage is not None:
            _apply_usage(invocation, response.usage)

        status = response.status
        if status == "completed":
            has_tool_call = any(
                getattr(item, "type", None) == "function_call"
                for item in (response.output or ())
            )
            invocation.finish_reasons = (
                ["tool_call"] if has_tool_call else ["stop"]
            )
            invocation.stop()
        elif status == "cancelled":
            invocation.finish_reasons = ["interrupted"]
            invocation.stop()
        elif status == "incomplete":
            reason = (
                response.status_details.reason
                if response.status_details is not None
                else None
            )
            if isinstance(reason, str) and reason:
                invocation.finish_reasons = [
                    _INCOMPLETE_REASON_TO_FINISH_REASON.get(reason, reason)
                ]
            invocation.stop()
        elif status == "failed":
            invocation.finish_reasons = ["error"]
            invocation.fail(_extract_response_error(response.status_details))
        else:
            invocation.stop()

    def on_server_event(self, event: RealtimeServerEvent) -> None:
        event_type = getattr(event, "type", None)
        if event_type == "session.created":
            session = getattr(event, "session", None)
            if session is not None:
                self._handle_session_created(session)
        elif event_type == "session.updated":
            session = getattr(event, "session", None)
            if session is not None:
                self._handle_session_updated(session)
        elif event_type == "input_audio_buffer.speech_started":
            self._stop_active_user_speech()
            self.active_user_speech = self.handler.user_speech(
                provider=self.provider,
                realtime_session_id=self.realtime_session_id,
                context=self.parent_context,
                _attach_to_context=False,
            )
        elif event_type == "input_audio_buffer.speech_stopped":
            self._stop_active_user_speech()
        elif event_type == "response.created":
            response = getattr(event, "response", None)
            if response is not None:
                self._handle_response_created(response)
        elif event_type == "response.done":
            response = getattr(event, "response", None)
            if response is not None:
                self._handle_response_done(response)

    def finish(self, error: BaseException | None = None) -> None:
        if not self._connected or self.session_ended:
            return
        self.session_ended = True

        if not self.session_started:
            self._emit_session_started()

        open_responses = list(self.active_responses.values())
        self.active_responses.clear()
        if self.fallback_response is not None:
            open_responses.append(self.fallback_response)
            self.fallback_response = None

        for inv in open_responses:
            if (
                self.realtime_session_id is not None
                and inv.realtime_session_id is None
            ):
                inv.realtime_session_id = self.realtime_session_id
            if error is not None:
                inv.fail(error)
            else:
                if inv.finish_reasons is None:
                    inv.finish_reasons = ["interrupted"]
                inv.stop()

        if self.active_user_speech is not None:
            speech = self.active_user_speech
            self.active_user_speech = None
            if (
                self.realtime_session_id is not None
                and speech.realtime_session_id is None
            ):
                speech.realtime_session_id = self.realtime_session_id
            if error is not None:
                speech.fail(error)
            else:
                speech.stop()

        self.handler.emit_realtime_session_ended(
            self.provider,
            request_model=self.request_model,
            realtime_session_id=self.realtime_session_id,
            server_address=self.server_address,
            server_port=self.server_port,
            error=error,
            context=self.parent_context,
        )


def _wrap_sync_recv(
    connection: RealtimeConnection,
    tracker: _RealtimeSessionTracker,
) -> None:
    original_recv = connection.recv

    @functools.wraps(original_recv)
    def _traced_recv() -> RealtimeServerEvent:
        event = original_recv()
        tracker.on_server_event(event)
        return event

    setattr(connection, "recv", _traced_recv)


def _wrap_async_recv(
    connection: AsyncRealtimeConnection,
    tracker: _RealtimeSessionTracker,
) -> None:
    original_recv = connection.recv

    @functools.wraps(original_recv)
    async def _traced_recv() -> RealtimeServerEvent:
        event = await original_recv()
        tracker.on_server_event(event)
        return event

    setattr(connection, "recv", _traced_recv)


class _EventHandlerProxy(_ObjectProxy):
    """Base proxy preserving the wrapper across chained ``on``/``off``/``once`` calls."""

    def on(self, *args: Any, **kwargs: Any) -> Any:
        result = self.__wrapped__.on(*args, **kwargs)
        return self if result is self.__wrapped__ else result

    def off(self, *args: Any, **kwargs: Any) -> Any:
        result = self.__wrapped__.off(*args, **kwargs)
        return self if result is self.__wrapped__ else result

    def once(self, *args: Any, **kwargs: Any) -> Any:
        result = self.__wrapped__.once(*args, **kwargs)
        return self if result is self.__wrapped__ else result


class _SyncRealtimeConnectionProxy(_EventHandlerProxy):
    """Transparent proxy over ``RealtimeConnection`` that finalizes on ``close()``."""

    __wrapped__: RealtimeConnection

    def __init__(
        self,
        connection: RealtimeConnection,
        tracker: _RealtimeSessionTracker,
    ) -> None:
        super().__init__(connection)
        self._self_tracker = tracker

    def close(self, *args: Any, **kwargs: Any) -> None:
        try:
            self.__wrapped__.close(*args, **kwargs)
        except BaseException as exc:
            self._self_tracker.finish(error=exc)
            raise
        else:
            self._self_tracker.finish(error=None)


class _AsyncRealtimeConnectionProxy(_EventHandlerProxy):
    """Transparent proxy over ``AsyncRealtimeConnection`` that finalizes on ``close()``."""

    __wrapped__: AsyncRealtimeConnection

    def __init__(
        self,
        connection: AsyncRealtimeConnection,
        tracker: _RealtimeSessionTracker,
    ) -> None:
        super().__init__(connection)
        self._self_tracker = tracker

    def __aiter__(self) -> AsyncIterator[RealtimeServerEvent]:
        return self.__wrapped__.__aiter__()

    async def close(self, *args: Any, **kwargs: Any) -> None:
        try:
            await self.__wrapped__.close(*args, **kwargs)
        except BaseException as exc:
            self._self_tracker.finish(error=exc)
            raise
        else:
            self._self_tracker.finish(error=None)


class _SyncRealtimeConnectionManagerProxy(_EventHandlerProxy):
    """Transparent proxy over ``RealtimeConnectionManager``."""

    __wrapped__: RealtimeConnectionManager

    def __init__(
        self,
        manager: RealtimeConnectionManager,
        tracker: _RealtimeSessionTracker,
    ) -> None:
        super().__init__(manager)
        self._self_tracker = tracker

    def __enter__(self) -> RealtimeConnection:
        parent_context = get_current()
        connection = self.__wrapped__.__enter__()
        self._self_tracker.mark_connected(parent_context)
        _wrap_sync_recv(connection, self._self_tracker)
        return cast(
            "RealtimeConnection",
            _SyncRealtimeConnectionProxy(connection, self._self_tracker),
        )

    enter = __enter__

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)
        except BaseException as close_exc:
            self._self_tracker.finish(
                error=exc_val if exc_val is not None else close_exc
            )
            raise
        finally:
            self._self_tracker.finish(error=exc_val)


class _AsyncRealtimeConnectionManagerProxy(_EventHandlerProxy):
    """Transparent proxy over ``AsyncRealtimeConnectionManager``."""

    __wrapped__: AsyncRealtimeConnectionManager

    def __init__(
        self,
        manager: AsyncRealtimeConnectionManager,
        tracker: _RealtimeSessionTracker,
    ) -> None:
        super().__init__(manager)
        self._self_tracker = tracker

    async def __aenter__(self) -> AsyncRealtimeConnection:
        parent_context = get_current()
        connection = await self.__wrapped__.__aenter__()
        self._self_tracker.mark_connected(parent_context)
        _wrap_async_recv(connection, self._self_tracker)
        return cast(
            "AsyncRealtimeConnection",
            _AsyncRealtimeConnectionProxy(connection, self._self_tracker),
        )

    enter = __aenter__

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)
        except BaseException as close_exc:
            self._self_tracker.finish(
                error=exc_val if exc_val is not None else close_exc
            )
            raise
        finally:
            self._self_tracker.finish(error=exc_val)


def _create_tracker(
    handler: TelemetryHandler,
    instance: Realtime | AsyncRealtime,
    kwargs: dict[str, Any],
) -> _RealtimeSessionTracker:
    raw_model = kwargs.get("model")
    request_model = (
        _non_empty_str(raw_model) if value_is_set(raw_model) else None
    )
    server_address, server_port = _get_realtime_server_address_and_port(
        instance
    )
    return _RealtimeSessionTracker(
        handler=handler,
        provider=GenAIAttributes.GenAiProviderNameValues.OPENAI.value,
        request_model=request_model,
        server_address=server_address,
        server_port=server_port,
        parent_context=get_current(),
    )


def realtime_connect(
    handler: TelemetryHandler,
) -> Callable[..., RealtimeConnectionManager]:
    """Wrap ``Realtime.connect`` to trace Realtime API sessions."""

    def traced_method(
        wrapped: Callable[..., RealtimeConnectionManager],
        instance: Realtime,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> RealtimeConnectionManager:
        manager = wrapped(*args, **kwargs)
        tracker = _create_tracker(handler, instance, kwargs)
        return cast(
            "RealtimeConnectionManager",
            _SyncRealtimeConnectionManagerProxy(manager, tracker),
        )

    return traced_method


def async_realtime_connect(
    handler: TelemetryHandler,
) -> Callable[..., AsyncRealtimeConnectionManager]:
    """Wrap ``AsyncRealtime.connect`` to trace async Realtime API sessions."""

    def traced_method(
        wrapped: Callable[..., AsyncRealtimeConnectionManager],
        instance: AsyncRealtime,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> AsyncRealtimeConnectionManager:
        manager = wrapped(*args, **kwargs)
        tracker = _create_tracker(handler, instance, kwargs)
        return cast(
            "AsyncRealtimeConnectionManager",
            _AsyncRealtimeConnectionManagerProxy(manager, tracker),
        )

    return traced_method
