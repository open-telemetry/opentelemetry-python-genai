# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import functools
import inspect
import uuid
from collections import deque
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Final, cast
from urllib.parse import urlsplit

from google.genai import _transformers as genai_transformers
from google.genai import live as genai_live
from google.genai.live import AsyncLive, AsyncSession
from google.genai.types import (
    Content,
    ContentUnion,
    ContentUnionDict,
    FunctionResponse,
    GenerationConfig,
    HttpOptions,
    LiveClientToolResponse,
    LiveConnectConfig,
    LiveConnectConfigOrDict,
    LiveServerContent,
    LiveServerMessage,
    Tool,
    ToolListUnion,
    ToolListUnionDict,
    ToolUnionDict,
    UsageMetadata,
)

from opentelemetry.context import Context, attach, detach, get_current
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    RealtimeInferenceInvocation,
    UserSpeechInvocation,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    ReasoningPart,
    Role,
    SystemInstructionPart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
    TranscriptionPart,
)
from opentelemetry.util.genai.utils import get_argument, object_to_any_value

from ._error_type import resolve_error_type
from .client_info import get_client_info
from .generate_content import _to_tool_definition
from .message import _to_part, to_system_instructions

_MAX_BUFFERED_MEDIA_BYTES: Final = 4 * 1024 * 1024
_RESOLVED_LIVE_CONFIG: ContextVar[list[LiveConnectConfig] | None] = ContextVar(
    "otel_google_genai_resolved_live_config", default=None
)


def _is_non_conversational_live_model(model: str | None) -> bool:
    """Return True for continuous translation/transcription Live models.

    These models stream audio continuously without conversational turn
    boundaries; per the realtime semantic conventions, instrumentation skips
    ``realtime_inference`` spans for them by default.
    """
    if not model:
        return False
    lower = model.lower()
    return "-live-translate" in lower or "-transcribe-live" in lower


def _strip_model_prefix(model: str | None) -> str | None:
    if not model:
        return None
    model_str = str(model)
    if model_str.startswith("models/"):
        return model_str[len("models/") :]
    return model_str


def _normalize_live_config(
    config: LiveConnectConfigOrDict | None,
) -> LiveConnectConfig | None:
    if config is None:
        return None
    if isinstance(config, LiveConnectConfig):
        return config
    if isinstance(config, Mapping):
        try:
            return LiveConnectConfig.model_validate(config)
        except Exception:  # pylint: disable=broad-exception-caught
            return None
    return None


def _normalize_http_options(raw_http_options: object) -> HttpOptions | None:
    if isinstance(raw_http_options, HttpOptions):
        return raw_http_options
    if isinstance(raw_http_options, Mapping):
        try:
            return HttpOptions.model_validate(raw_http_options)
        except Exception:  # pylint: disable=broad-exception-caught
            return None
    return None


def _extract_live_endpoint_info(
    live_instance: AsyncLive,
    config: LiveConnectConfig | None = None,
) -> tuple[str, str | None, int | None]:
    """Return ``(provider, server_address, server_port)`` for an ``AsyncLive`` instance."""
    is_vertex, server_address = get_client_info(live_instance)
    provider = (
        GenAI.GenAiProviderNameValues.GCP_VERTEX_AI.value
        if is_vertex
        else GenAI.GenAiProviderNameValues.GCP_GEMINI.value
    )
    api_client: object = getattr(live_instance, "_api_client", None)
    client_http_options = _normalize_http_options(
        getattr(api_client, "_http_options", None)
    )
    config_http_options = config.http_options if config is not None else None
    raw_url = (
        (config_http_options.base_url if config_http_options else None)
        or (client_http_options.base_url if client_http_options else None)
        or getattr(api_client, "custom_base_url", None)
    )
    if raw_url:
        url_str = str(raw_url)
        parsed = urlsplit(url_str if "://" in url_str else f"wss://{url_str}")
        server_address = parsed.hostname or server_address
        server_port = parsed.port or (
            80 if parsed.scheme in ("ws", "http") else 443
        )
        return provider, server_address, server_port
    return provider, server_address, 443 if server_address else None


def _resolve_output_type(
    config: LiveConnectConfig | None,
    gen_config: GenerationConfig | None,
    is_vertex: bool,
) -> str | None:
    modalities = (
        config.response_modalities
        if config is not None and config.response_modalities
        else (
            gen_config.response_modalities if gen_config is not None else None
        )
    )
    if modalities:
        upper_modalities = [m.value.upper() for m in modalities]
        if any(m.endswith("AUDIO") for m in upper_modalities):
            return GenAI.GenAiOutputTypeValues.SPEECH.value
        if any(m.endswith("TEXT") for m in upper_modalities):
            return GenAI.GenAiOutputTypeValues.TEXT.value
        if any(m.endswith("IMAGE") for m in upper_modalities):
            return GenAI.GenAiOutputTypeValues.IMAGE.value
    if is_vertex:
        # Vertex AI Live defaults responseModalities to ["AUDIO"] when omitted.
        return GenAI.GenAiOutputTypeValues.SPEECH.value
    return None


def _extract_system_instruction(
    sys_inst: ContentUnion | ContentUnionDict | None,
) -> list[SystemInstructionPart]:
    if sys_inst is None:
        return []
    try:
        t_content = cast(
            Callable[[object], Content], genai_transformers.t_content
        )
        return to_system_instructions(content=t_content(sys_inst))
    except Exception:  # pylint: disable=broad-exception-caught
        return []


def _extract_tool_definitions(
    tools: ToolListUnion | ToolListUnionDict | None,
) -> list[ToolDefinition]:
    if (
        not tools
        or not isinstance(tools, Sequence)
        or isinstance(tools, (str, bytes, bytearray))
    ):
        return []
    definitions: list[ToolDefinition] = []
    for item in tools:
        tool_item: object = item
        if tool_item is None:
            continue
        if isinstance(tool_item, Mapping):
            try:
                tool_item = Tool.model_validate(tool_item)
            except Exception:  # pylint: disable=broad-exception-caught
                continue
        try:
            definitions.extend(
                _to_tool_definition(cast(ToolUnionDict, tool_item))
            )
        except Exception:  # pylint: disable=broad-exception-caught
            continue
    return definitions


def _turn_complete_reason(
    server_content: LiveServerContent | None,
) -> str | None:
    if server_content is None:
        return None
    reason: object = getattr(server_content, "turn_complete_reason", None)
    if reason is None:
        return None
    reason_val = str(getattr(reason, "value", reason))
    if (
        not reason_val
        or reason_val.upper() == "TURN_COMPLETE_REASON_UNSPECIFIED"
    ):
        return None
    return reason_val.lower()


def _is_interaction_complete(
    server_content: LiveServerContent | None,
) -> bool:
    if server_content is None:
        return False
    checker = getattr(genai_live, "_is_interaction_complete", None)
    if callable(checker):
        try:
            return bool(checker(server_content))
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return bool(getattr(server_content, "turn_complete", False))


def _is_interaction_ongoing(
    server_content: LiveServerContent | None,
    interaction_complete: bool,
) -> bool:
    """Return True when ``server_content`` signals an ongoing multi-turn interaction."""
    if server_content is None or interaction_complete:
        return False
    status: object = getattr(server_content, "interaction_status", None)
    if status is not None:
        status_str = str(getattr(status, "value", status)).upper()
        if status_str and status_str != "INTERACTION_STATUS_UNSPECIFIED":
            return status_str != "IDLE"
    return bool(server_content.turn_complete)


def _completed_finish_reason(active_gen: _ActiveGeneration) -> str | None:
    if active_gen.turn_complete_reason:
        return active_gen.turn_complete_reason
    if active_gen.interrupted:
        return "interrupted"
    if active_gen.generation_complete or active_gen.turn_complete:
        return "tool_call" if active_gen.has_pending_tool_call else "stop"
    return None


@dataclass
class _PendingTranscriptBucket:
    deltas: list[str] = field(default_factory=list)
    sealed: bool = False


@dataclass
class _PendingSend:
    context: Context | None = None
    callback: Callable[[], None] | None = None
    completed: bool = False
    succeeded: bool = False


@dataclass
class _PendingToolCall:
    part: ToolCallRequestPart
    answered_response: ToolCallResponsePart | None = None


@dataclass(frozen=True)
class _ToolResponseSnapshot:
    name: str | None
    part: ToolCallResponsePart


def _snapshot_tool_definitions(
    definitions: Sequence[ToolDefinition],
) -> list[ToolDefinition]:
    return [
        FunctionToolDefinition(
            name=defn.name,
            description=defn.description,
            parameters=object_to_any_value(defn.parameters),
        )
        if isinstance(defn, FunctionToolDefinition)
        and defn.parameters is not None
        else defn
        for defn in definitions
    ]


def _snapshot_tool_responses(
    responses: Sequence[FunctionResponse],
) -> tuple[_ToolResponseSnapshot, ...]:
    return tuple(
        _ToolResponseSnapshot(
            name=resp.name,
            part=ToolCallResponsePart(
                id=resp.id,
                response=object_to_any_value(resp.response),
            ),
        )
        for resp in responses
    )


def _normalize_function_responses(
    raw_responses: object,
) -> list[FunctionResponse]:
    if raw_responses is None:
        return []
    items = (
        list(raw_responses)
        if isinstance(raw_responses, Sequence)
        and not isinstance(raw_responses, (str, bytes, Mapping))
        else [raw_responses]
    )
    normalized: list[FunctionResponse] = []
    for item in items:
        if isinstance(item, FunctionResponse):
            normalized.append(item)
        elif isinstance(item, Mapping):
            try:
                normalized.append(FunctionResponse.model_validate(item))
            except Exception:  # pylint: disable=broad-exception-caught
                continue
    return normalized


def _extract_legacy_send_tool_responses(
    raw_input: object,
) -> list[FunctionResponse]:
    if raw_input is None:
        return []
    if isinstance(raw_input, LiveClientToolResponse):
        return _normalize_function_responses(raw_input.function_responses)
    if isinstance(raw_input, FunctionResponse):
        return [raw_input]
    if isinstance(raw_input, Mapping):
        if "function_responses" in raw_input:
            return _normalize_function_responses(
                raw_input.get("function_responses")
            )
        if "functionResponses" in raw_input:
            return _normalize_function_responses(
                raw_input.get("functionResponses")
            )
        if "name" in raw_input and "response" in raw_input:
            return _normalize_function_responses(raw_input)
        return []
    if isinstance(raw_input, Sequence) and not isinstance(
        raw_input, (str, bytes)
    ):
        responses = _normalize_function_responses(raw_input)
        if responses and len(responses) == len(raw_input):
            return responses
    return []


@dataclass(eq=False)
class _ActiveGeneration:
    invocation: RealtimeInferenceInvocation
    system_instruction: list[SystemInstructionPart] = field(
        default_factory=list
    )
    tool_definitions: list[ToolDefinition] = field(default_factory=list)
    completed_output_messages: list[OutputMessage] = field(
        default_factory=list
    )
    input_tool_responses: list[ToolCallResponsePart] = field(
        default_factory=list
    )
    input_transcript_deltas: list[str] = field(default_factory=list)
    output_transcript_deltas: list[str] = field(default_factory=list)
    output_audio_chunks: list[bytes] = field(default_factory=list)
    output_audio_bytes: int = 0
    output_audio_mime_type: str | None = None
    output_text_deltas: list[str] = field(default_factory=list)
    output_thought_deltas: list[str] = field(default_factory=list)
    output_other_parts: list[MessagePart] = field(default_factory=list)
    pending_tool_calls: list[_PendingToolCall] = field(default_factory=list)
    has_pending_tool_call: bool = False
    usage_metadata: UsageMetadata | None = None
    turn_complete_reason: str | None = None
    interrupted: bool = False
    generation_complete: bool = False
    turn_complete: bool = False
    accepting_input_transcription: bool = True

    def flush_current_turn_output_message(self) -> OutputMessage | None:
        parts: list[MessagePart] = []
        if self.output_thought_deltas:
            parts.append(
                ReasoningPart(content="".join(self.output_thought_deltas))
            )
            self.output_thought_deltas.clear()
        if self.output_audio_chunks:
            parts.append(
                BlobPart(
                    mime_type=self.output_audio_mime_type or "audio/pcm",
                    modality=Modality.AUDIO,
                    content=b"".join(self.output_audio_chunks),
                )
            )
            self.output_audio_chunks.clear()
            self.output_audio_bytes = 0
            self.output_audio_mime_type = None
        if self.output_text_deltas:
            parts.append(TextPart(content="".join(self.output_text_deltas)))
            self.output_text_deltas.clear()
        if self.output_transcript_deltas:
            parts.append(
                TranscriptionPart(
                    content="".join(self.output_transcript_deltas)
                )
            )
            self.output_transcript_deltas.clear()
        if self.output_other_parts:
            parts.extend(self.output_other_parts)
            self.output_other_parts.clear()
        if self.pending_tool_calls:
            parts.extend(tc.part for tc in self.pending_tool_calls)
            self.pending_tool_calls.clear()

        if not parts:
            return None
        msg = OutputMessage(
            role="assistant",
            parts=parts,
        )
        self.completed_output_messages.append(msg)
        return msg


class _LiveSessionTracker:
    """Tracks state for a single ``AsyncSession`` established by ``AsyncLive.connect``.

    Client-side outbound audio and text inputs (``send_client_content``,
    ``send_realtime_input``) are not buffered on spans because Gemini Live
    does not expose per-turn correlation identifiers on the wire; user speech
    uses server-reported ``input_transcription``. Tool responses sent via
    ``send_tool_response`` (or legacy ``send``) are recorded on the ongoing
    generation span or attached to the next generation span when sent between
    turns, except for blocking single-span calls resolved within the same
    generation.
    """

    def __init__(
        self,
        *,
        telemetry_handler: TelemetryHandler,
        provider: str,
        is_vertex: bool,
        request_model: str | None,
        realtime_session_id: str | None,
        server_address: str | None,
        server_port: int | None,
        config: LiveConnectConfig | None,
        caller_context: Context,
    ) -> None:
        self._telemetry_handler = telemetry_handler
        self.provider = provider
        self.request_model = request_model
        self.realtime_session_id = realtime_session_id
        self.server_address = server_address
        self.server_port = server_port
        self.caller_context = caller_context

        gen_config = config.generation_config if config is not None else None
        self.output_type = _resolve_output_type(config, gen_config, is_vertex)
        self.max_tokens = (
            config.max_output_tokens
            if config is not None and config.max_output_tokens is not None
            else (
                gen_config.max_output_tokens
                if gen_config is not None
                else None
            )
        )
        # thinking_config was added after google-genai==1.32.0.
        thinking_config: object = (
            getattr(config, "thinking_config", None)
            if config is not None
            else None
        )
        if thinking_config is None and gen_config is not None:
            thinking_config = getattr(gen_config, "thinking_config", None)
        thinking_level: object = (
            getattr(thinking_config, "thinking_level", None)
            if thinking_config is not None
            else None
        )
        self.reasoning_level = (
            str(getattr(thinking_level, "value", thinking_level))
            if thinking_level is not None
            else None
        )

        self._skip_realtime_inference: bool = (
            _is_non_conversational_live_model(request_model)
        )

        self._pending_input_transcripts: deque[_PendingTranscriptBucket] = (
            deque()
        )
        self._pending_tool_responses: deque[ToolCallResponsePart] = deque()
        self._pending_sends: deque[_PendingSend] = deque()
        self._active_gen: _ActiveGeneration | None = None
        self._speech_invocation: UserSpeechInvocation | None = None
        self._awaiting_trailing_turn_complete: bool = False
        self._session_finalized: bool = False
        self.terminal_error: BaseException | None = None

        # Raw system instructions / tool definitions are parsed lazily only
        # when a generation actually captures content.
        self._raw_system_instruction: (
            ContentUnion | ContentUnionDict | None
        ) = config.system_instruction if config is not None else None
        self._raw_tools: ToolListUnion | ToolListUnionDict | None = (
            config.tools if config is not None else None
        )
        self.system_instruction: list[SystemInstructionPart] = []
        self.tool_definitions: list[ToolDefinition] = []
        self._system_instruction_dirty: bool = True
        self._tool_definitions_dirty: bool = True

    def _refresh_context(self) -> None:
        if self._system_instruction_dirty:
            self._system_instruction_dirty = False
            self.system_instruction = _extract_system_instruction(
                self._raw_system_instruction
            )
        if self._tool_definitions_dirty:
            self._tool_definitions_dirty = False
            self.tool_definitions = _extract_tool_definitions(self._raw_tools)

    def enqueue_send(self) -> _PendingSend:
        entry = _PendingSend(context=get_current())
        self._pending_sends.append(entry)
        return entry

    def complete_send(
        self,
        entry: _PendingSend,
        callback: Callable[[], None] | None = None,
    ) -> None:
        entry.completed = True
        entry.succeeded = callback is not None
        entry.callback = callback
        if callback is None:
            entry.context = None
        while self._pending_sends and self._pending_sends[0].completed:
            head = self._pending_sends.popleft()
            if (
                head.succeeded
                and head.callback is not None
                and not self._session_finalized
            ):
                if head.context is not None:
                    token = attach(head.context)
                    try:
                        head.callback()
                    finally:
                        detach(token)
                else:
                    head.callback()
        while (
            self._pending_sends
            and self._pending_sends[-1].completed
            and self._pending_sends[-1].callback is None
        ):
            self._pending_sends.pop()

    def _append_pending_input_transcript(self, text: str) -> None:
        if (
            not self._pending_input_transcripts
            or self._pending_input_transcripts[-1].sealed
        ):
            self._pending_input_transcripts.append(_PendingTranscriptBucket())
        self._pending_input_transcripts[-1].deltas.append(text)

    def _seal_pending_input_transcript(self) -> None:
        if (
            self._pending_input_transcripts
            and self._pending_input_transcripts[-1].deltas
        ):
            self._pending_input_transcripts[-1].sealed = True

    def _pop_pending_input_transcript(self) -> list[str]:
        if self._pending_input_transcripts:
            return self._pending_input_transcripts.popleft().deltas
        return []

    def _pop_pending_tool_responses(self) -> list[ToolCallResponsePart]:
        if not self._pending_tool_responses:
            return []
        responses = list(self._pending_tool_responses)
        self._pending_tool_responses.clear()
        return responses

    @staticmethod
    def _match_pending_tool_call(
        active_gen: _ActiveGeneration,
        call_id: str | None,
        call_name: str | None,
    ) -> _PendingToolCall | None:
        for tc in active_gen.pending_tool_calls:
            if tc.answered_response is not None:
                continue
            if call_id:
                if tc.part.id == call_id:
                    return tc
            elif call_name and tc.part.name == call_name:
                return tc
        return None

    def _can_capture_content(self) -> bool:
        return (
            not self._session_finalized
            and not self._skip_realtime_inference
            and self._telemetry_handler.should_capture_content()
        )

    def _record_tool_responses(
        self, responses: Sequence[_ToolResponseSnapshot]
    ) -> None:
        if not self._can_capture_content():
            return
        for resp in responses:
            part = resp.part
            if self._active_gen is not None:
                matched = self._match_pending_tool_call(
                    self._active_gen, part.id, resp.name
                )
                if matched is not None:
                    matched.answered_response = part
                    continue
                if self._active_gen.invocation.should_capture_content:
                    self._active_gen.input_tool_responses.append(part)
            else:
                self._pending_tool_responses.append(part)

    def snapshot_send_tool_response(
        self, function_responses: object
    ) -> Callable[[], None] | None:
        if not self._can_capture_content():
            return None
        responses = _snapshot_tool_responses(
            _normalize_function_responses(function_responses)
        )
        if not responses:
            return None
        return functools.partial(self._record_tool_responses, responses)

    def snapshot_legacy_send(
        self, raw_input: object
    ) -> Callable[[], None] | None:
        if not self._can_capture_content():
            return None
        responses = _snapshot_tool_responses(
            _extract_legacy_send_tool_responses(raw_input)
        )
        if not responses:
            return None
        return functools.partial(self._record_tool_responses, responses)

    def _mark_new_user_utterance(self) -> None:
        if self._active_gen is not None:
            self._active_gen.accepting_input_transcription = False

    def _start_user_speech(self) -> None:
        if self._session_finalized:
            return
        self._mark_new_user_utterance()
        if self._speech_invocation is not None:
            return
        self._seal_pending_input_transcript()
        self._speech_invocation = self._telemetry_handler.user_speech(
            provider=self.provider,
            realtime_session_id=self.realtime_session_id,
            error_type_resolver=resolve_error_type,
            context=get_current(),
        )

    def _stop_user_speech(self, error: BaseException | None = None) -> None:
        if self._speech_invocation is None:
            return
        speech = self._speech_invocation
        self._speech_invocation = None
        if error is not None:
            speech.fail(error)
        else:
            speech.stop()

    def _apply_realtime_input(
        self,
        *,
        activity_start: bool,
        new_utterance: bool,
        activity_end: bool,
    ) -> None:
        if self._session_finalized:
            return
        if activity_start:
            self._start_user_speech()
        if new_utterance:
            self._mark_new_user_utterance()
        if activity_end:
            self._mark_new_user_utterance()
            self._stop_user_speech()

    def snapshot_send_realtime_input(
        self, kwargs: Mapping[str, object]
    ) -> Callable[[], None] | None:
        if self._session_finalized:
            return None
        activity_start = kwargs.get("activity_start") is not None
        new_utterance = kwargs.get("text") is not None or bool(
            kwargs.get("audio_stream_end")
        )
        activity_end = kwargs.get("activity_end") is not None
        if not (activity_start or new_utterance or activity_end):
            return None
        return functools.partial(
            self._apply_realtime_input,
            activity_start=activity_start,
            new_utterance=new_utterance,
            activity_end=activity_end,
        )

    def on_send_client_content(self) -> None:
        if self._session_finalized:
            return
        self._mark_new_user_utterance()

    def _apply_context_update(
        self,
        *,
        system_instruction: list[SystemInstructionPart] | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> None:
        if self._session_finalized:
            return
        if system_instruction is not None:
            self.system_instruction = system_instruction
            self._raw_system_instruction = None
            self._system_instruction_dirty = False
        if tools is not None:
            self.tool_definitions = tools
            self._raw_tools = None
            self._tool_definitions_dirty = False

    def snapshot_send_context_update(
        self,
        system_instruction: ContentUnion | ContentUnionDict | None = None,
        tools: ToolListUnion | ToolListUnionDict | None = None,
    ) -> Callable[[], None] | None:
        if not self._can_capture_content():
            return None
        extracted_sys = (
            _extract_system_instruction(system_instruction)
            if system_instruction is not None
            else None
        )
        extracted_tools = (
            _snapshot_tool_definitions(_extract_tool_definitions(tools))
            if tools is not None
            else None
        )
        if extracted_sys is None and extracted_tools is None:
            return None
        return functools.partial(
            self._apply_context_update,
            system_instruction=extracted_sys,
            tools=extracted_tools,
        )

    def ensure_active_generation(self) -> _ActiveGeneration:
        if self._active_gen is None:
            self._awaiting_trailing_turn_complete = False
            invocation = self._telemetry_handler.realtime_inference(
                self.provider,
                request_model=self.request_model,
                server_address=self.server_address,
                server_port=self.server_port,
                realtime_session_id=self.realtime_session_id,
                error_type_resolver=resolve_error_type,
                context=get_current(),
            )
            try:
                capture_content = invocation.should_capture_content
                if capture_content:
                    self._refresh_context()
                invocation.output_type = self.output_type
                if self.max_tokens is not None:
                    invocation.max_tokens = self.max_tokens
                if self.reasoning_level is not None:
                    invocation.reasoning_level = self.reasoning_level

                pending_tool_responses = self._pop_pending_tool_responses()
                self._active_gen = _ActiveGeneration(
                    invocation=invocation,
                    input_tool_responses=(
                        pending_tool_responses if capture_content else []
                    ),
                    input_transcript_deltas=self._pop_pending_input_transcript(),
                    system_instruction=(
                        list(self.system_instruction)
                        if capture_content
                        else []
                    ),
                    tool_definitions=(
                        list(self.tool_definitions) if capture_content else []
                    ),
                )
            except BaseException as exc:
                invocation.fail(exc)
                raise
        return self._active_gen

    def _populate_and_finish_generation(
        self,
        active_gen: _ActiveGeneration,
        finish_reason: str,
        error: BaseException | None = None,
    ) -> None:
        invocation = active_gen.invocation
        capture_content = invocation.should_capture_content

        if capture_content:
            deferred_tool_responses = [
                tc.answered_response
                for tc in active_gen.pending_tool_calls
                if tc.answered_response is not None
            ]
            if deferred_tool_responses:
                self._pending_tool_responses.extend(deferred_tool_responses)

            input_messages: list[InputMessage] = []
            if active_gen.input_tool_responses:
                input_messages.append(
                    InputMessage(
                        role=Role.TOOL.value,
                        parts=list(active_gen.input_tool_responses),
                    )
                )
                active_gen.input_tool_responses.clear()
            if active_gen.input_transcript_deltas:
                input_transcript = "".join(active_gen.input_transcript_deltas)
                active_gen.input_transcript_deltas.clear()
                input_messages.append(
                    InputMessage(
                        role=Role.USER.value,
                        parts=[TranscriptionPart(content=input_transcript)],
                    )
                )
            if input_messages:
                invocation.input_messages = input_messages
            active_gen.flush_current_turn_output_message()
            invocation.output_messages = active_gen.completed_output_messages
            if active_gen.system_instruction:
                invocation.system_instruction = active_gen.system_instruction
            if active_gen.tool_definitions:
                invocation.tool_definitions = active_gen.tool_definitions

        invocation.finish_reasons = [finish_reason]

        usage = active_gen.usage_metadata
        if usage is not None:
            if usage.prompt_token_count is not None:
                invocation.input_tokens = usage.prompt_token_count

            thoughts_tokens = usage.thoughts_token_count
            if thoughts_tokens is not None:
                invocation.thinking_tokens = thoughts_tokens

            if usage.response_token_count is not None:
                # Both Gemini Developer API (`responseTokenCount`) and Vertex
                # Live (`candidatesTokenCount`) exclude reasoning tokens;
                # `output_tokens` is the full output count including reasoning.
                invocation.output_tokens = usage.response_token_count + (
                    thoughts_tokens or 0
                )
            elif thoughts_tokens is not None:
                invocation.output_tokens = thoughts_tokens

            if usage.cached_content_token_count is not None:
                invocation.cache_read_input_tokens = (
                    usage.cached_content_token_count
                )

            if usage.prompt_tokens_details is not None:
                invocation.set_input_tokens(
                    (detail.modality, detail.token_count)
                    for detail in usage.prompt_tokens_details
                )

            if usage.response_tokens_details is not None:
                invocation.set_output_tokens(
                    (detail.modality, detail.token_count)
                    for detail in usage.response_tokens_details
                )

            if usage.cache_tokens_details is not None:
                invocation.set_cache_read_input_tokens(
                    (detail.modality, detail.token_count)
                    for detail in usage.cache_tokens_details
                )

        if error is not None:
            invocation.fail(error)
        else:
            invocation.stop()

    def on_server_message(self, message: LiveServerMessage | None) -> None:
        if self._session_finalized:
            return
        self.terminal_error = None
        if message is None:
            return

        # Server-side VAD is reported via voice_activity or
        # voice_activity_detection_signal (both added after google-genai==1.32.0).
        voice_activity: object = getattr(message, "voice_activity", None)
        vad_signal: object = getattr(
            message, "voice_activity_detection_signal", None
        )
        server_content = message.server_content
        tool_call = message.tool_call
        usage_metadata = message.usage_metadata

        raw_vad: object = (
            getattr(voice_activity, "voice_activity_type", None)
            if voice_activity is not None
            else getattr(vad_signal, "vad_signal_type", None)
            if vad_signal is not None
            else None
        )
        if raw_vad is not None:
            vad_str = str(getattr(raw_vad, "value", raw_vad)).upper()
            if "START" in vad_str or "BOS" in vad_str or "SOS" in vad_str:
                self._start_user_speech()
            elif "END" in vad_str or "EOS" in vad_str:
                self._stop_user_speech()

        if self._skip_realtime_inference:
            return

        is_interrupted = bool(
            server_content is not None and server_content.interrupted
        )
        is_generation_complete = bool(
            server_content is not None and server_content.generation_complete
        )
        if is_interrupted:
            self._mark_new_user_utterance()

        # Accumulate input transcription deltas without starting the generation span.
        if server_content is not None:
            input_tx = server_content.input_transcription
            if input_tx is not None and input_tx.text:
                if (
                    self._active_gen is not None
                    and self._active_gen.accepting_input_transcription
                ):
                    if self._active_gen.invocation.should_capture_content:
                        self._active_gen.input_transcript_deltas.append(
                            str(input_tx.text)
                        )
                elif self._telemetry_handler.should_capture_content():
                    self._append_pending_input_transcript(str(input_tx.text))

        provider_reason = _turn_complete_reason(server_content)
        interaction_complete = _is_interaction_complete(server_content)
        interaction_ongoing = _is_interaction_ongoing(
            server_content, interaction_complete
        )
        has_model_output = bool(
            server_content is not None
            and (
                (
                    server_content.output_transcription is not None
                    and server_content.output_transcription.text
                )
                or (
                    server_content.model_turn is not None
                    and server_content.model_turn.parts
                )
            )
        )
        has_completion_signal = bool(
            server_content is not None
            and not interaction_ongoing
            and (
                is_interrupted
                or is_generation_complete
                or interaction_complete
                or provider_reason is not None
            )
        )
        has_tool_call = bool(
            tool_call is not None and tool_call.function_calls
        )

        if (
            self._active_gen is None
            and not has_model_output
            and not has_tool_call
        ):
            if (
                self._awaiting_trailing_turn_complete
                and interaction_complete
                and not is_interrupted
            ):
                self._awaiting_trailing_turn_complete = False
                return
            if is_interrupted:
                self._pop_pending_input_transcript()
                self._awaiting_trailing_turn_complete = (
                    not interaction_complete
                )
                return
            if interaction_complete and (
                provider_reason is not None or not is_generation_complete
            ):
                self._pop_pending_input_transcript()
            return

        active_gen = self.ensure_active_generation()
        capture_content = active_gen.invocation.should_capture_content

        if usage_metadata is not None:
            active_gen.usage_metadata = usage_metadata

        if server_content is not None:
            if provider_reason is not None:
                active_gen.turn_complete_reason = provider_reason

            model_turn = server_content.model_turn
            if model_turn is not None and model_turn.parts:
                # Drop intermediate tool calls already answered inside this same
                # generation (blocking single-span exchanges), while keeping
                # unanswered (non-blocking/async) calls on this span's output.
                active_gen.has_pending_tool_call = False
                active_gen.pending_tool_calls = [
                    tc
                    for tc in active_gen.pending_tool_calls
                    if tc.answered_response is None
                ]

            if capture_content:
                output_tx = server_content.output_transcription
                if output_tx is not None and output_tx.text:
                    active_gen.output_transcript_deltas.append(
                        str(output_tx.text)
                    )

                if model_turn is not None and model_turn.parts:
                    for part in model_turn.parts:
                        converted = _to_part(
                            part, len(active_gen.output_other_parts)
                        )
                        if converted is None:
                            continue
                        if isinstance(converted, ReasoningPart):
                            active_gen.output_thought_deltas.append(
                                converted.content
                            )
                        elif isinstance(converted, TextPart):
                            active_gen.output_text_deltas.append(
                                converted.content
                            )
                        elif isinstance(converted, BlobPart) and (
                            converted.modality == Modality.AUDIO
                            or converted.modality == "audio"
                        ):
                            raw_audio = converted.content
                            if isinstance(raw_audio, bytes):
                                remaining = (
                                    _MAX_BUFFERED_MEDIA_BYTES
                                    - active_gen.output_audio_bytes
                                )
                                if remaining > 0:
                                    chunk = raw_audio[:remaining]
                                    active_gen.output_audio_chunks.append(
                                        chunk
                                    )
                                    active_gen.output_audio_bytes += len(chunk)
                                if active_gen.output_audio_mime_type is None:
                                    active_gen.output_audio_mime_type = (
                                        converted.mime_type or "audio/pcm"
                                    )
                        else:
                            active_gen.output_other_parts.append(converted)

            if server_content.interrupted:
                active_gen.interrupted = True
            if server_content.generation_complete and not interaction_ongoing:
                active_gen.generation_complete = True
            if interaction_complete:
                active_gen.turn_complete = True
            if has_completion_signal:
                active_gen.invocation.mark_end()

        if has_tool_call and tool_call is not None:
            active_gen.has_pending_tool_call = True
            if capture_content:
                for fc in tool_call.function_calls or []:
                    active_gen.pending_tool_calls.append(
                        _PendingToolCall(
                            part=ToolCallRequestPart(
                                id=fc.id,
                                name=fc.name or "",
                                arguments=(
                                    dict(fc.args)
                                    if fc.args is not None
                                    else {}
                                ),
                            )
                        )
                    )

        if interaction_complete:
            finish_reason = (
                active_gen.turn_complete_reason
                or ("interrupted" if active_gen.interrupted else None)
                or (
                    "tool_call" if active_gen.has_pending_tool_call else "stop"
                )
            )
            self._active_gen = None
            self._populate_and_finish_generation(
                active_gen, finish_reason=finish_reason
            )

    def _close_active_operations(
        self, error: BaseException | None = None
    ) -> None:
        if error is not None:
            self.terminal_error = error
        self._stop_user_speech(error=error)
        if self._active_gen is None:
            return
        active_gen = self._active_gen
        self._active_gen = None
        completed_reason = _completed_finish_reason(active_gen)
        if completed_reason is not None:
            self._populate_and_finish_generation(
                active_gen, finish_reason=completed_reason, error=None
            )
            return
        if error is not None:
            self._populate_and_finish_generation(
                active_gen, finish_reason="error", error=error
            )
            return
        self._populate_and_finish_generation(
            active_gen, finish_reason="interrupted", error=None
        )

    def on_error(self, exc: BaseException) -> None:
        if not self._session_finalized:
            self._close_active_operations(error=exc)

    def finalize_session(self, error: BaseException | None = None) -> None:
        if self._session_finalized:
            return
        self._session_finalized = True
        self._pending_sends.clear()
        self._pending_tool_responses.clear()
        self._close_active_operations(error=error)
        effective_error = error if error is not None else self.terminal_error
        self._telemetry_handler.emit_realtime_session_ended(
            self.provider,
            request_model=self.request_model,
            realtime_session_id=self.realtime_session_id,
            server_address=self.server_address,
            server_port=self.server_port,
            error=effective_error,
            error_type_resolver=resolve_error_type,
            context=self.caller_context,
        )


def _wrap_send_method(
    obj: object,
    name: str,
    tracker: _LiveSessionTracker,
    *,
    ignore_validation_errors: bool = True,
    build_callback: Callable[
        [tuple[object, ...], Mapping[str, object]],
        Callable[[], None] | None,
    ]
    | None = None,
) -> None:
    orig = getattr(obj, name, None)
    if not callable(orig):
        return

    @functools.wraps(orig)
    async def wrapped(*args: object, **kwargs: object) -> object:
        pending = (
            tracker.enqueue_send() if build_callback is not None else None
        )
        try:
            res = orig(*args, **kwargs)
            if inspect.isawaitable(res):
                res = await res
        except BaseException as exc:
            if pending is not None:
                tracker.complete_send(pending, None)
            if not (
                ignore_validation_errors
                and isinstance(exc, (ValueError, TypeError))
            ):
                tracker.on_error(exc)
            raise
        if pending is not None and build_callback is not None:
            try:
                callback = build_callback(args, kwargs)
            except BaseException:
                tracker.complete_send(pending, None)
                raise
            tracker.complete_send(pending, callback)
        return res

    with contextlib.suppress(Exception):
        setattr(obj, name, wrapped)


def _wrap_session(session: AsyncSession, tracker: _LiveSessionTracker) -> None:
    """Wrap the methods of a live ``AsyncSession`` instance to record telemetry."""
    ws: object = getattr(session, "_ws", None)
    if ws is not None:
        _wrap_send_method(ws, "send", tracker, ignore_validation_errors=False)

    _wrap_send_method(
        session,
        "send_realtime_input",
        tracker,
        build_callback=lambda _a, kw: tracker.snapshot_send_realtime_input(kw),
    )
    _wrap_send_method(
        session,
        "send_client_content",
        tracker,
        build_callback=lambda _a, _kw: tracker.on_send_client_content,
    )
    orig_send_tool_response = getattr(session, "send_tool_response", None)
    if callable(orig_send_tool_response):
        _wrap_send_method(
            session,
            "send_tool_response",
            tracker,
            build_callback=lambda args, kw: (
                tracker.snapshot_send_tool_response(
                    get_argument(
                        "function_responses", orig_send_tool_response, args, kw
                    )
                )
            ),
        )

    orig_send = getattr(session, "send", None)
    if callable(orig_send):
        _wrap_send_method(
            session,
            "send",
            tracker,
            build_callback=lambda args, kw: tracker.snapshot_legacy_send(
                get_argument("input", orig_send, args, kw)
            ),
        )

    orig_ctx = getattr(session, "send_context_update", None)
    if callable(orig_ctx):
        _wrap_send_method(
            session,
            "send_context_update",
            tracker,
            build_callback=lambda args, kw: (
                tracker.snapshot_send_context_update(
                    system_instruction=cast(
                        ContentUnion | ContentUnionDict | None,
                        get_argument("system_instruction", orig_ctx, args, kw),
                    ),
                    tools=cast(
                        ToolListUnion | ToolListUnionDict | None,
                        get_argument("tools", orig_ctx, args, kw),
                    ),
                )
            ),
        )

    orig_receive = session._receive

    @functools.wraps(orig_receive)
    async def wrapped_receive(
        *args: object, **kwargs: object
    ) -> LiveServerMessage:
        active_gen = tracker._active_gen
        cm = (
            active_gen.invocation.activate()
            if active_gen is not None
            else contextlib.nullcontext()
        )
        with cm:
            try:
                message = await orig_receive(*args, **kwargs)
            except BaseException as exc:
                tracker.on_error(exc)
                raise
        tracker.on_server_message(message)
        return message

    setattr(session, "_receive", wrapped_receive)

    orig_close = getattr(session, "close", None)
    if callable(orig_close):

        @functools.wraps(orig_close)
        async def wrapped_close(*args: object, **kwargs: object) -> object:
            close_error: BaseException | None = None
            try:
                res = orig_close(*args, **kwargs)
                if inspect.isawaitable(res):
                    res = await res
                return res
            except BaseException as exc:
                close_error = exc
                raise
            finally:
                tracker.finalize_session(error=close_error)

        setattr(session, "close", wrapped_close)


@contextlib.asynccontextmanager
async def _connect_context_manager(
    live_instance: AsyncLive,
    original_connect: Callable[..., AbstractAsyncContextManager[AsyncSession]],
    telemetry_handler: TelemetryHandler,
    *args: object,
    **kwargs: object,
) -> AsyncIterator[AsyncSession]:
    bound_args = (live_instance, *args)
    raw_model = get_argument("model", original_connect, bound_args, kwargs)
    model = str(raw_model) if raw_model is not None else None
    raw_config = cast(
        LiveConnectConfigOrDict | None,
        get_argument("config", original_connect, bound_args, kwargs),
    )
    normalized_config = _normalize_live_config(raw_config)
    request_model_name = _strip_model_prefix(model)
    provider, server_address, server_port = _extract_live_endpoint_info(
        live_instance, config=normalized_config
    )
    api_client: object = getattr(live_instance, "_api_client", None)
    is_vertex = bool(getattr(api_client, "vertexai", False))
    caller_context = get_current()

    session_error: BaseException | None = None
    tracker: _LiveSessionTracker | None = None
    resolved_slot: list[LiveConnectConfig] = []
    token = _RESOLVED_LIVE_CONFIG.set(resolved_slot)
    try:
        async with original_connect(live_instance, *args, **kwargs) as session:
            if token is not None:
                _RESOLVED_LIVE_CONFIG.reset(token)
                token = None
            effective_config = (
                resolved_slot[-1] if resolved_slot else normalized_config
            )
            raw_session_id = getattr(session, "session_id", None)
            realtime_session_id = (
                str(raw_session_id) if raw_session_id else str(uuid.uuid4())
            )
            telemetry_handler.emit_realtime_session_started(
                provider,
                request_model=request_model_name,
                realtime_session_id=realtime_session_id,
                server_address=server_address,
                server_port=server_port,
                context=caller_context,
            )
            tracker = _LiveSessionTracker(
                telemetry_handler=telemetry_handler,
                provider=provider,
                is_vertex=is_vertex,
                request_model=request_model_name,
                realtime_session_id=realtime_session_id,
                server_address=server_address,
                server_port=server_port,
                config=effective_config,
                caller_context=caller_context,
            )
            _wrap_session(session, tracker)
            yield session
    except BaseException as exc:
        session_error = exc
        raise
    finally:
        if token is not None:
            _RESOLVED_LIVE_CONFIG.reset(token)
        if tracker is not None:
            tracker.finalize_session(error=session_error)


class _LiveMethodsSnapshot:
    def __init__(self) -> None:
        self._original_connect = AsyncLive.connect
        self._original_t_live_connect_config: object | None = getattr(
            genai_live, "_t_live_connect_config", None
        )

    def restore(self) -> None:
        setattr(AsyncLive, "connect", self._original_connect)
        if self._original_t_live_connect_config is not None:
            setattr(
                genai_live,
                "_t_live_connect_config",
                self._original_t_live_connect_config,
            )


def instrument_live(
    telemetry_handler: TelemetryHandler,
) -> _LiveMethodsSnapshot:
    """Instrument ``AsyncLive.connect`` on ``google.genai.live``."""
    snapshot = _LiveMethodsSnapshot()
    original_connect = snapshot._original_connect
    original_t_config = snapshot._original_t_live_connect_config
    if callable(original_t_config):

        @functools.wraps(original_t_config)
        async def instrumented_t_live_connect_config(
            *args: object, **kwargs: object
        ) -> LiveConnectConfig:
            resolved = await cast(
                Callable[..., Awaitable[LiveConnectConfig]],
                original_t_config,
            )(*args, **kwargs)
            slot = _RESOLVED_LIVE_CONFIG.get()
            if slot is not None:
                slot.append(resolved)
            return resolved

        setattr(
            genai_live,
            "_t_live_connect_config",
            instrumented_t_live_connect_config,
        )

    @functools.wraps(original_connect)
    def instrumented_connect(
        self: AsyncLive, *args: object, **kwargs: object
    ) -> AbstractAsyncContextManager[AsyncSession]:
        return _connect_context_manager(
            self,
            original_connect,
            telemetry_handler,
            *args,
            **kwargs,
        )

    setattr(AsyncLive, "connect", instrumented_connect)
    return snapshot


def uninstrument_live(snapshot: _LiveMethodsSnapshot) -> None:
    """Restore ``AsyncLive.connect`` on ``google.genai.live``."""
    snapshot.restore()
