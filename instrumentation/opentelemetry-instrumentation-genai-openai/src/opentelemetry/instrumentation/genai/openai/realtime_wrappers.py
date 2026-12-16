# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for OpenAI Realtime API WebSocket connections."""

from __future__ import annotations

import functools
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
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
from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    Role,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
    TranscriptionPart,
)
from opentelemetry.util.genai.utils import (
    image_from_url,
    object_to_any_value,
    tool_arguments_to_any_value,
)

from .utils import (
    get_server_address_and_port,
    value_is_set,
)

if TYPE_CHECKING:
    from openai.resources.realtime.realtime import (
        AsyncRealtime,
        AsyncRealtimeConnection,
        AsyncRealtimeConnectionManager,
        Realtime,
        RealtimeConnection,
        RealtimeConnectionManager,
    )
    from openai.types.realtime.conversation_item import ConversationItem
    from openai.types.realtime.conversation_item_input_audio_transcription_completed_event import (
        ConversationItemInputAudioTranscriptionCompletedEvent,
    )
    from openai.types.realtime.realtime_conversation_item_user_message import (
        Content as UserMessageContent,
    )
    from openai.types.realtime.realtime_response import RealtimeResponse
    from openai.types.realtime.realtime_response_status import (
        RealtimeResponseStatus,
    )
    from openai.types.realtime.realtime_response_usage import (
        RealtimeResponseUsage,
    )
    from openai.types.realtime.realtime_server_event import RealtimeServerEvent
    from openai.types.realtime.realtime_session_create_request import (
        RealtimeSessionCreateRequest,
    )
    from openai.types.realtime.realtime_tools_config_union import (
        RealtimeToolsConfigUnion,
    )
    from openai.types.realtime.realtime_transcription_session_create_request import (
        RealtimeTranscriptionSessionCreateRequest,
    )

    class _ObjectProxy:
        __wrapped__: Any

        def __init__(self, wrapped: object) -> None: ...
else:
    from wrapt import ObjectProxy as _ObjectProxy

_INCOMPLETE_REASON_TO_FINISH_REASON: dict[str, str] = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}

_MAX_PENDING_INPUTS = 64


@dataclass
class _PendingInput:
    item_id: str | None
    message: InputMessage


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


def _extract_tool_definitions(
    tools: Sequence[RealtimeToolsConfigUnion],
) -> list[ToolDefinition] | None:
    if not tools:
        return None
    definitions: list[ToolDefinition] = []
    for tool in tools:
        if tool.type == "function":
            name = _non_empty_str(tool.name)
            if name is None:
                continue
            definitions.append(
                FunctionToolDefinition(
                    name=name,
                    description=(
                        tool.description
                        if isinstance(tool.description, str)
                        else None
                    ),
                    parameters=(
                        object_to_any_value(tool.parameters)
                        if tool.parameters is not None
                        else None
                    ),
                )
            )
        elif tool.type == "mcp":
            server_label = _non_empty_str(tool.server_label)
            if server_label is not None:
                definitions.append(
                    GenericToolDefinition(name=server_label, type=tool.type)
                )
    return definitions or None


def _extract_user_message_parts(
    content: Sequence[UserMessageContent] | None,
) -> list[MessagePart]:
    if not content:
        return []
    parts: list[MessagePart] = []
    for block in content:
        if block.type in ("input_text", "text"):
            text = _non_empty_str(block.text)
            if text is not None:
                parts.append(TextPart(content=text))
        elif block.type in ("input_audio", "audio"):
            transcript = _non_empty_str(block.transcript)
            if transcript is not None:
                parts.append(TranscriptionPart(content=transcript))
        elif block.type == "input_image":
            image_url = _non_empty_str(block.image_url)
            if image_url is not None:
                image_part = image_from_url(image_url)
                if image_part is not None:
                    parts.append(image_part)
    return parts


def _extract_input_item(
    item: ConversationItem,
) -> tuple[str | None, InputMessage] | None:
    item_id = _non_empty_str(item.id)
    if item.type == "message":
        if item.role != "user":
            return None
        parts = _extract_user_message_parts(item.content)
        if not parts:
            return None
        return (
            item_id,
            InputMessage(role=Role.USER.value, parts=parts),
        )
    if item.type == "function_call_output":
        call_id = _non_empty_str(item.call_id) or item_id
        response = tool_arguments_to_any_value(item.output)
        return (
            item_id,
            InputMessage(
                role=Role.TOOL.value,
                parts=[ToolCallResponsePart(id=call_id, response=response)],
            ),
        )
    return None


def _upsert_transcription_part(
    parts: list[MessagePart], transcript: str
) -> None:
    part = TranscriptionPart(content=transcript)
    for idx, existing in enumerate(parts):
        if isinstance(existing, TranscriptionPart):
            parts[idx] = part
            return
    parts.append(part)


def _extract_output_messages(
    response: RealtimeResponse,
) -> list[OutputMessage]:
    output_items = response.output
    if not output_items:
        return []
    parts: list[MessagePart] = []
    for item in output_items:
        if item.type == "message":
            if item.role != "assistant":
                continue
            for block in item.content or ():
                if block.type in ("output_text", "text"):
                    text = _non_empty_str(block.text)
                    if text is not None:
                        parts.append(TextPart(content=text))
                elif block.type in ("output_audio", "audio"):
                    transcript = _non_empty_str(block.transcript)
                    if transcript is not None:
                        parts.append(TranscriptionPart(content=transcript))
        elif item.type == "function_call":
            name = _non_empty_str(item.name)
            if name is None:
                continue
            call_id = _non_empty_str(item.call_id) or _non_empty_str(item.id)
            arguments = tool_arguments_to_any_value(item.arguments)
            parts.append(
                ToolCallRequestPart(id=call_id, name=name, arguments=arguments)
            )
    if not parts:
        return []
    return [OutputMessage(role=Role.ASSISTANT.value, parts=parts)]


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
        self._capture_content: bool = handler.should_capture_content()
        self._system_instructions: list[TextPart] | None = None
        self._tool_definitions: list[ToolDefinition] | None = None
        self._pending_inputs: deque[_PendingInput] | None = None
        self._active_input_items: dict[int, dict[str, InputMessage]] | None = (
            None
        )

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
        self._claim_turn_content(invocation)
        return invocation

    def _update_session_content(
        self, session: RealtimeSessionCreateRequest
    ) -> None:
        if not self._capture_content:
            return
        instructions = session.instructions
        if instructions is not None:
            if instructions:
                self._system_instructions = [TextPart(content=instructions)]
            else:
                self._system_instructions = None
        tools = session.tools
        if tools is not None:
            self._tool_definitions = _extract_tool_definitions(tools)

    def _claim_turn_content(
        self, invocation: RealtimeInferenceInvocation
    ) -> None:
        if not self._capture_content:
            return
        pending = list(self._pending_inputs) if self._pending_inputs else []
        if self._pending_inputs is not None:
            self._pending_inputs.clear()
        if not invocation.should_capture_content:
            return
        if self._system_instructions:
            invocation.system_instruction = list(self._system_instructions)
        if self._tool_definitions:
            invocation.tool_definitions = list(self._tool_definitions)
        if pending:
            invocation.input_messages = [entry.message for entry in pending]
            item_map = {
                entry.item_id: entry.message
                for entry in pending
                if entry.item_id is not None
            }
            if item_map:
                if self._active_input_items is None:
                    self._active_input_items = {}
                self._active_input_items[id(invocation)] = item_map

    def _current_active_response(
        self,
    ) -> RealtimeInferenceInvocation | None:
        if self.active_responses:
            return next(reversed(self.active_responses.values()))
        return self.fallback_response

    def _handle_conversation_item(self, item: ConversationItem) -> None:
        if not self._capture_content:
            return
        extracted = _extract_input_item(item)
        if extracted is None:
            return
        item_id, message = extracted
        if self._pending_inputs is None:
            self._pending_inputs = deque(maxlen=_MAX_PENDING_INPUTS)
        if item_id is not None:
            for existing in self._pending_inputs:
                if existing.item_id == item_id:
                    if (
                        existing.message.role == Role.USER.value
                        and message.role == Role.USER.value
                    ):
                        existing_transcript = next(
                            (
                                p.content
                                for p in existing.message.parts
                                if isinstance(p, TranscriptionPart)
                            ),
                            None,
                        )
                        existing.message.parts = list(message.parts)
                        if existing_transcript is not None and not any(
                            isinstance(p, TranscriptionPart)
                            for p in existing.message.parts
                        ):
                            existing.message.parts.append(
                                TranscriptionPart(content=existing_transcript)
                            )
                    else:
                        existing.message = message
                    return
        self._pending_inputs.append(
            _PendingInput(item_id=item_id, message=message)
        )

    def _handle_input_audio_transcription_completed(
        self, event: ConversationItemInputAudioTranscriptionCompletedEvent
    ) -> None:
        if not self._capture_content:
            return
        transcript = _non_empty_str(event.transcript)
        if transcript is None:
            return
        item_id = _non_empty_str(event.item_id)

        if item_id is not None and self._pending_inputs:
            for existing in self._pending_inputs:
                if (
                    existing.item_id == item_id
                    and existing.message.role == Role.USER.value
                ):
                    _upsert_transcription_part(
                        existing.message.parts, transcript
                    )
                    return

        if item_id is not None and self._active_input_items:
            for item_map in self._active_input_items.values():
                if (
                    item_id in item_map
                    and item_map[item_id].role == Role.USER.value
                ):
                    _upsert_transcription_part(
                        item_map[item_id].parts, transcript
                    )
                    return

        active = self._current_active_response()
        if active is not None:
            if active.should_capture_content:
                if self._active_input_items is None:
                    self._active_input_items = {}
                item_map = self._active_input_items.setdefault(id(active), {})
                msg = InputMessage(
                    role=Role.USER.value,
                    parts=[TranscriptionPart(content=transcript)],
                )
                active.input_messages.append(msg)
                if item_id is not None:
                    item_map[item_id] = msg
            return

        if self._pending_inputs is None:
            self._pending_inputs = deque(maxlen=_MAX_PENDING_INPUTS)
        self._pending_inputs.append(
            _PendingInput(
                item_id=item_id,
                message=InputMessage(
                    role=Role.USER.value,
                    parts=[TranscriptionPart(content=transcript)],
                ),
            )
        )

    def _handle_session_created(
        self,
        session: RealtimeSessionCreateRequest
        | RealtimeTranscriptionSessionCreateRequest,
    ) -> None:
        # `id` is not declared on RealtimeSessionCreateRequest; Pydantic stores
        # it in model_extra and exposes it via attribute access.
        session_id = _non_empty_str(getattr(session, "id", None))
        if session_id is not None:
            self.realtime_session_id = session_id
        if session.type != "transcription":
            session_model = _non_empty_str(session.model)
            if session_model is not None:
                self._session_model = session_model
                if self.request_model is None:
                    self.request_model = session_model
            self._update_session_content(session)
        self._emit_session_started()

    def _handle_session_updated(
        self,
        session: RealtimeSessionCreateRequest
        | RealtimeTranscriptionSessionCreateRequest,
    ) -> None:
        session_id = _non_empty_str(getattr(session, "id", None))
        if session_id is not None:
            self.realtime_session_id = session_id
        if session.type != "transcription":
            session_model = _non_empty_str(session.model)
            if session_model is not None:
                self._session_model = session_model
                if self.request_model is None:
                    self.request_model = session_model
            self._update_session_content(session)

    def _handle_response_created(self, response: RealtimeResponse) -> None:
        invocation = self._start_realtime_inference(response)
        response_id = _non_empty_str(response.id)
        if response_id is not None:
            existing = self.active_responses.pop(response_id, None)
            if existing is not None:
                if self._active_input_items is not None:
                    self._active_input_items.pop(id(existing), None)
                existing.stop()
            self.active_responses[response_id] = invocation
        else:
            if self.fallback_response is not None:
                if self._active_input_items is not None:
                    self._active_input_items.pop(
                        id(self.fallback_response), None
                    )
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
        if self._active_input_items is not None:
            self._active_input_items.pop(id(invocation), None)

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

        if self._capture_content and invocation.should_capture_content:
            output_messages = _extract_output_messages(response)
            if output_messages:
                invocation.output_messages = output_messages

        status = response.status
        if status == "completed":
            has_tool_call = any(
                item.type == "function_call"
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
        if event.type == "session.created":
            self._handle_session_created(event.session)
        elif event.type == "session.updated":
            self._handle_session_updated(event.session)
        elif event.type == "input_audio_buffer.speech_started":
            self._stop_active_user_speech()
            self.active_user_speech = self.handler.user_speech(
                provider=self.provider,
                realtime_session_id=self.realtime_session_id,
                context=self.parent_context,
                _attach_to_context=False,
            )
        elif event.type == "input_audio_buffer.speech_stopped":
            self._stop_active_user_speech()
        elif (
            event.type == "conversation.item.created"
            or event.type == "conversation.item.added"
        ):
            if self._capture_content:
                self._handle_conversation_item(event.item)
        elif (
            event.type
            == "conversation.item.input_audio_transcription.completed"
        ):
            if self._capture_content:
                self._handle_input_audio_transcription_completed(event)
        elif event.type == "response.created":
            self._handle_response_created(event.response)
        elif event.type == "response.done":
            self._handle_response_done(event.response)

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
        if self._pending_inputs is not None:
            self._pending_inputs.clear()
        if self._active_input_items is not None:
            self._active_input_items.clear()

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


class RealtimeConnectionManagerWrapper(_EventHandlerProxy):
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


class AsyncRealtimeConnectionManagerWrapper(_EventHandlerProxy):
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


def create_realtime_tracker(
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
