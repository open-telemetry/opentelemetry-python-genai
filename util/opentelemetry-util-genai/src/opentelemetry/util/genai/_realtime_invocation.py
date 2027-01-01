# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from opentelemetry.context import Context, get_current
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.trace import SpanKind, Tracer
from opentelemetry.util.genai._inference_base import (
    _BaseInferenceInvocation,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    Error,
    GenAIInvocation,
    _is_active_completion_hook,
    get_content_attributes,
)
from opentelemetry.util.genai._semconv.error import (
    attributes as error_attributes,
)
from opentelemetry.util.genai._semconv.gen_ai import attributes as GenAI
from opentelemetry.util.genai._semconv.server import (
    attributes as server_attributes,
)
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    ErrorTypeResolver,
    InputMessage,
    MessagePart,
    OutputMessage,
    SystemInstructionPart,
    ToolDefinition,
)
from opentelemetry.util.types import AttributeValue

_REALTIME_SESSION_STARTED_EVENT_NAME: Final = (
    "gen_ai.client.realtime_session.started"
)
_REALTIME_SESSION_ENDED_EVENT_NAME: Final = (
    "gen_ai.client.realtime_session.ended"
)


@dataclass
class _RealtimeInferenceData:
    """Typed data container for realtime inference invocations."""

    provider_name: str | None = None
    request_model: str | None = None
    server_address: str | None = None
    server_port: int | None = None
    realtime_session_id: str | None = None
    output_type: str | None = None
    request_max_tokens: int | None = None
    request_reasoning_level: str | None = None
    response_finish_reasons: list[str] | None = None
    response_id: str | None = None
    response_model: str | None = None
    input_messages: Sequence[InputMessage] | None = None
    output_messages: Sequence[OutputMessage] | None = None
    system_instructions: (
        Sequence[SystemInstructionPart] | Sequence[MessagePart] | None
    ) = None
    tool_definitions: list[ToolDefinition] | None = None
    usage_audio_cache_read_input_tokens: int | None = None
    usage_audio_input_tokens: int | None = None
    usage_audio_output_tokens: int | None = None
    usage_cache_read_input_tokens: int | None = None
    usage_cache_write_input_tokens: int | None = None
    usage_image_cache_read_input_tokens: int | None = None
    usage_image_input_tokens: int | None = None
    usage_image_output_tokens: int | None = None
    usage_input_tokens: int | None = None
    usage_output_tokens: int | None = None
    usage_reasoning_output_tokens: int | None = None
    usage_text_cache_read_input_tokens: int | None = None
    usage_text_input_tokens: int | None = None
    usage_text_output_tokens: int | None = None


class RealtimeInferenceInvocation(_BaseInferenceInvocation):
    """Represents a single realtime inference generation turn.

    Use ``handler.realtime_inference(provider)`` rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-realtime.md#realtime-content-generation

    Emits a ``CLIENT`` span named ``realtime_inference {gen_ai.request.model}``
    (or ``realtime_inference`` when ``request_model`` is unset) carrying the
    attributes defined by the realtime semantic conventions, including
    ``gen_ai.realtime_session.id`` (set at span start when provided, or updated
    on finish if assigned afterward), token usage, and opt-in message content.
    Unlike ``InferenceInvocation``, ``realtime_inference`` emits no client
    metrics, no ``gen_ai.client.inference.operation.details`` event, and no
    ``gen_ai.client.inference.exception`` event.
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        realtime_session_id: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = False,
        conversation_id: str | None = None,
    ) -> None:
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
                (GenAI.GEN_AI_REQUEST_MODEL, request_model),
                (server_attributes.SERVER_ADDRESS, server_address),
                (server_attributes.SERVER_PORT, server_port),
                (GenAI.GEN_AI_REALTIME_SESSION_ID, realtime_session_id),
            )
            if v is not None
        }
        self._data: _RealtimeInferenceData = _RealtimeInferenceData(
            provider_name=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            realtime_session_id=realtime_session_id,
            input_messages=[],
            output_messages=[],
            system_instructions=[],
        )
        op_name = GenAI.GenAiOperationNameValues.REALTIME_INFERENCE.value
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook,
            operation_name=op_name,
            span_name=f"{op_name} {request_model}"
            if request_model
            else op_name,
            span_kind=SpanKind.CLIENT,
            error_type_resolver=error_type_resolver,
            start_attributes=start_attributes,
            context=context,
            conversation_id=conversation_id,
            content_capturing_mode=content_capturing_mode,
            _attach_to_context=_attach_to_context,
        )

    @property
    def _inference_data(self) -> _RealtimeInferenceData:
        return self._data

    def mark_end(self) -> None:
        """Record the operation end timestamp before finalization.

        Used when a completion or interruption signal arrives before final
        metadata (such as trailing usage), so the span end timestamp reflects
        the observed operation end rather than finalization time.
        """
        if self._finished or self._end_time_ns is not None:
            return
        self._end_time_ns = time.time_ns()

    @property
    def realtime_session_id(self) -> str | None:
        return self._data.realtime_session_id

    @realtime_session_id.setter
    def realtime_session_id(self, value: str | None) -> None:
        self._data.realtime_session_id = value

    @property
    def should_capture_content(self) -> bool:
        """Return True when message content should be captured for realtime_inference.

        Because ``realtime_inference`` does not emit a
        ``gen_ai.client.inference.operation.details`` event, ``EVENT_ONLY`` mode
        captures content only when a completion hook is active.
        """
        return self._should_capture_content_on_span or (
            _is_active_completion_hook(self._completion_hook)
        )

    def _get_attributes(self) -> dict[str, AttributeValue]:
        attrs = self._get_common_attributes()
        if self.conversation_id is not None:
            attrs[GenAI.GEN_AI_CONVERSATION_ID] = self.conversation_id
        if self._data.realtime_session_id is not None:
            attrs[GenAI.GEN_AI_REALTIME_SESSION_ID] = (
                self._data.realtime_session_id
            )
        return attrs

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        if self.span.is_recording():
            attributes: dict[str, AttributeValue] = {}
            attributes.update(self._get_attributes())
            attributes.update(
                get_content_attributes(
                    input_messages=self.input_messages,
                    output_messages=self.output_messages,
                    system_instruction=self.system_instruction,
                    tool_definitions=self.tool_definitions,
                    for_span=True,
                    content_capturing_mode=self._content_capturing_mode,
                )
            )
            attributes.update(self.attributes)
            span_attributes = {
                k: v
                for k, v in attributes.items()
                if k not in self._start_attributes
                or self._start_attributes[k] != v
            }
            if span_attributes:
                self.span.set_attributes(span_attributes)
        self._call_completion_hook(
            inputs=self.input_messages,
            outputs=self.output_messages,
            system_instruction=self.system_instruction,
            tool_definitions=self.tool_definitions,
            log_record=None,
        )


@dataclass
class _UserSpeechData:
    """Typed data container for a user_speech invocation."""

    provider_name: str | None = None
    realtime_session_id: str | None = None


class UserSpeechInvocation(GenAIInvocation):
    """Represents a user_speech span capturing a user speech utterance.

    Use ``handler.user_speech()`` rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-realtime.md#user-speech-span

    Semantic convention attributes for user speech spans:

    - ``gen_ai.operation.name``: ``"user_speech"`` (Required)
    - ``gen_ai.provider.name``: Set at span start only when ``provider`` is provided (Recommended)
    - ``gen_ai.realtime_session.id``: Set at span start when ``realtime_session_id`` is provided,
      or updated on finish if assigned afterward (Conditionally Required)
    - ``error.type``: Set when the operation ends in an error (Conditionally Required)
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        *,
        provider: str | None = None,
        realtime_session_id: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = False,
    ) -> None:
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
                (GenAI.GEN_AI_REALTIME_SESSION_ID, realtime_session_id),
            )
            if v is not None
        }
        self._data: _UserSpeechData = _UserSpeechData(
            provider_name=provider,
            realtime_session_id=realtime_session_id,
        )
        op_name = GenAI.GenAiOperationNameValues.USER_SPEECH.value
        super().__init__(
            tracer,
            instruments,
            logger,
            _NoOpCompletionHook(),
            operation_name=op_name,
            span_name=op_name,
            span_kind=SpanKind.INTERNAL,
            error_type_resolver=error_type_resolver,
            start_attributes=start_attributes,
            context=context,
            _attach_to_context=_attach_to_context,
            content_capturing_mode=content_capturing_mode,
        )

    @property
    def should_capture_content(self) -> bool:
        """Return False because ``user_speech`` spans never capture message content."""
        return False

    @property
    def provider(self) -> str | None:
        return self._data.provider_name

    @property
    def realtime_session_id(self) -> str | None:
        return self._data.realtime_session_id

    @realtime_session_id.setter
    def realtime_session_id(self, value: str | None) -> None:
        self._data.realtime_session_id = value

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        if not self.span.is_recording():
            return
        attributes: dict[str, AttributeValue] = {}
        if (
            self._data.realtime_session_id is not None
            and self._data.realtime_session_id
            != self._start_attributes.get(GenAI.GEN_AI_REALTIME_SESSION_ID)
        ):
            attributes[GenAI.GEN_AI_REALTIME_SESSION_ID] = (
                self._data.realtime_session_id
            )
        attributes.update(self.attributes)
        if attributes:
            self.span.set_attributes(attributes)


def _emit_realtime_session_event(
    logger: Logger,
    event_name: str,
    severity_number: SeverityNumber,
    provider: str,
    *,
    request_model: str | None = None,
    realtime_session_id: str | None = None,
    server_address: str | None = None,
    server_port: int | None = None,
    error: Error | BaseException | None = None,
    error_type_resolver: ErrorTypeResolver | None = None,
    context: Context | None = None,
) -> None:
    """Emit a realtime session lifecycle event when the logger is enabled."""
    ctx = context if context is not None else get_current()
    if not logger.enabled(
        context=ctx,
        severity_number=severity_number,
        event_name=event_name,
    ):
        return
    resolved_error_type: str | None = None
    if error is not None:
        if isinstance(error, BaseException):
            error = Error.from_exception(error, error_type_resolver)
        resolved_error_type = error.type
    optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
        (GenAI.GEN_AI_PROVIDER_NAME, provider),
        (GenAI.GEN_AI_REQUEST_MODEL, request_model),
        (GenAI.GEN_AI_REALTIME_SESSION_ID, realtime_session_id),
        (server_attributes.SERVER_ADDRESS, server_address),
        (server_attributes.SERVER_PORT, server_port),
        (error_attributes.ERROR_TYPE, resolved_error_type),
    )
    attributes = {k: v for k, v in optional_attrs if v is not None}
    logger.emit(
        LogRecord(
            event_name=event_name,
            severity_number=severity_number,
            attributes=attributes,
            context=ctx,
        )
    )


def emit_realtime_session_started_event(
    logger: Logger,
    provider: str,
    *,
    request_model: str | None = None,
    realtime_session_id: str | None = None,
    server_address: str | None = None,
    server_port: int | None = None,
    context: Context | None = None,
) -> None:
    """Emit a ``gen_ai.client.realtime_session.started`` event (INFO severity).

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-realtime.md#event-gen_aiclientrealtime_sessionstarted

    Sets ``gen_ai.provider.name`` (Required) and, when provided,
    ``gen_ai.request.model``, ``gen_ai.realtime_session.id``,
    ``server.address``, and ``server.port``.
    """
    _emit_realtime_session_event(
        logger,
        _REALTIME_SESSION_STARTED_EVENT_NAME,
        SeverityNumber.INFO,
        provider,
        request_model=request_model,
        realtime_session_id=realtime_session_id,
        server_address=server_address,
        server_port=server_port,
        context=context,
    )


def emit_realtime_session_ended_event(
    logger: Logger,
    provider: str,
    *,
    request_model: str | None = None,
    realtime_session_id: str | None = None,
    server_address: str | None = None,
    server_port: int | None = None,
    error: Error | BaseException | None = None,
    error_type_resolver: ErrorTypeResolver | None = None,
    context: Context | None = None,
) -> None:
    """Emit a ``gen_ai.client.realtime_session.ended`` event.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-realtime.md#event-gen_aiclientrealtime_sessionended

    Sets severity to ``INFO`` on normal close and ``WARN`` when ``error`` is
    provided. Sets ``gen_ai.provider.name`` (Required) and, when provided,
    ``gen_ai.request.model``, ``gen_ai.realtime_session.id``,
    ``server.address``, ``server.port``, and ``error.type`` (resolved from
    ``error``).
    """
    severity = (
        SeverityNumber.WARN if error is not None else SeverityNumber.INFO
    )
    _emit_realtime_session_event(
        logger,
        _REALTIME_SESSION_ENDED_EVENT_NAME,
        severity,
        provider,
        request_model=request_model,
        realtime_session_id=realtime_session_id,
        server_address=server_address,
        server_port=server_port,
        error=error,
        error_type_resolver=error_type_resolver,
        context=context,
    )
