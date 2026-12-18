# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import logging
import math
import os
from collections.abc import (
    AsyncIterable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from sys import float_info
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Union,
    cast,
    get_args,
    get_origin,
)

try:
    # Google GenAI < 2.9.0
    from google.genai._interactions._streaming import AsyncStream, Stream
    from google.genai._interactions.resources.interactions import (
        AsyncInteractionsResource,
        InteractionsResource,
    )
    from google.genai._interactions.types.audio_content import AudioContent
    from google.genai._interactions.types.document_content import (
        DocumentContent,
    )
    from google.genai._interactions.types.function import Function
    from google.genai._interactions.types.function_call_step import (
        FunctionCallStep,
    )
    from google.genai._interactions.types.function_result_step import (
        FunctionResultStep,
    )
    from google.genai._interactions.types.image_content import ImageContent
    from google.genai._interactions.types.interaction import Interaction, Usage
    from google.genai._interactions.types.interaction_create_params import (
        Input,
    )
    from google.genai._interactions.types.interaction_sse_event import (
        InteractionSSEEvent,
    )
    from google.genai._interactions.types.step import Step
    from google.genai._interactions.types.text_content import TextContent
    from google.genai._interactions.types.tool import MCPServer, Tool
    from google.genai._interactions.types.user_input_step import UserInputStep
    from google.genai._interactions.types.video_content import VideoContent

    _HAS_INTERACTIONS = True
    _STREAMS_ON_TRUTHY = True
    _MODEL_DUMP_EXCLUDE_UNSET = True
    _USES_LEGACY_INTERACTIONS = True

    def _request_capture_target(
        instance: InteractionsResource | AsyncInteractionsResource,
    ) -> object:
        return instance._client
except ImportError:
    try:
        # Google GenAI >= 2.9.0
        from google.genai._gaos.interactions import (
            AsyncInteractions as AsyncInteractionsResource,
        )
        from google.genai._gaos.interactions import (
            AsyncStream,
            Stream,
        )
        from google.genai._gaos.interactions import (
            Interactions as InteractionsResource,
        )
        from google.genai._gaos.types.interactions import (
            AudioContent,
            DocumentContent,
            Function,
            FunctionCallStep,
            FunctionResultStep,
            ImageContent,
            Interaction,
            InteractionSSEEvent,
            MCPServer,
            Step,
            TextContent,
            Tool,
            Usage,
            UserInputStep,
            VideoContent,
        )
        from google.genai._gaos.types.interactions import (
            InteractionsInput as Input,
        )

        _HAS_INTERACTIONS = True
        _STREAMS_ON_TRUTHY = False
        _MODEL_DUMP_EXCLUDE_UNSET = False
        _USES_LEGACY_INTERACTIONS = False

        def _request_capture_target(
            instance: InteractionsResource | AsyncInteractionsResource,
        ) -> object:
            return instance
    except ImportError:
        if TYPE_CHECKING:
            raise
        _HAS_INTERACTIONS = False
        _STREAMS_ON_TRUTHY = False
        _MODEL_DUMP_EXCLUDE_UNSET = False
        _USES_LEGACY_INTERACTIONS = False
        # Only names referenced at module/test import time when interactions
        # are unavailable.
        InteractionsResource = None
        AsyncInteractionsResource = None
        Interaction = None
        InteractionSSEEvent = object


try:
    # Google GenAI >= 2.34.0
    from google.genai.errors import ContinuationInterruptedError
except ImportError:

    class ContinuationInterruptedError(Exception):
        partial_interaction: Interaction | None = None


from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.google_genai._error_type import (
    resolve_error_type,
)
from opentelemetry.instrumentation.google_genai._raw_response import (
    wrap_raw_response,
)
from opentelemetry.instrumentation.google_genai.client_info import (
    get_client_info as _get_client_info,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    FetchResponseInvocation,
    InferenceInvocation,
    RemoteAgentInvocation,
)
from opentelemetry.util.genai.stream import (
    AsyncStreamWrapper,
    SyncStreamWrapper,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    Error,
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    ModalityTokens,
    OutputMessage,
    Role,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
    UriPart,
)
from opentelemetry.util.genai.utils import decode_base64

_logger = logging.getLogger(__name__)


def _union_model_types(annotation: object) -> tuple[type[object], ...]:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _union_model_types(get_args(annotation)[0])
    if origin in (Union, UnionType):
        models: list[type[object]] = []
        for arg in get_args(annotation):
            models.extend(_union_model_types(arg))
        return tuple(models)
    if isinstance(annotation, type):
        return (annotation,)
    return ()


_STEP_MODEL_TYPES: tuple[type[object], ...] = (
    _union_model_types(Step) if _HAS_INTERACTIONS else ()
)
_TOOL_MODEL_TYPES: tuple[type[object], ...] = (
    _union_model_types(Tool) if _HAS_INTERACTIONS else ()
)

# Interaction.status values that differ from the gen_ai.response.status value
# set. `in_progress`, `completed`, `failed`, `cancelled` and `incomplete` are
# already spelled identically; `budget_exceeded` maps onto `incomplete`, which
# semconv describes as generation stopping short of completion. semconv has no
# member for `requires_action` -- none covers waiting on the caller to supply
# tool results -- so it is reported as a provider-specific value, which semconv
# permits when no member applies.
_INTERACTION_STATUS_TO_SEMCONV: dict[str, str] = {
    "budget_exceeded": "incomplete",
}


# Interaction.status describes the lifecycle of the *original* generation, so it
# maps onto the semconv finish reason value set. A still-running interaction has
# no finish reason yet.
_INTERACTION_STATUS_FINISH_REASONS: dict[str, str] = {
    "budget_exceeded": "length",
    "cancelled": "error",
    "completed": "stop",
    "failed": "error",
    "incomplete": "length",
    "requires_action": "tool_calls",
}


class _InteractionsMethodsSnapshot:
    def __init__(
        self,
        create_class: type[InteractionsResource],
        async_create_class: type[AsyncInteractionsResource],
        extra_methods: Sequence[tuple[type[object], str]] = (),
    ) -> None:
        self._create_class = create_class
        self._async_create_class = async_create_class
        self._original_create = create_class.create
        self._original_create_code = create_class.create.__code__
        self._original_async_create = async_create_class.create
        self._original_async_create_code = async_create_class.create.__code__
        self._original_get = InteractionsResource.get
        self._original_get_code = InteractionsResource.get.__code__
        self._original_async_get = AsyncInteractionsResource.get
        self._original_async_get_code = AsyncInteractionsResource.get.__code__
        self._extra_methods = [
            (owner, name, getattr(owner, name))
            for owner, name in extra_methods
        ]

    def restore(self) -> None:
        self._original_create.__code__ = self._original_create_code
        self._original_async_create.__code__ = self._original_async_create_code

        self._create_class.create = self._original_create
        self._async_create_class.create = self._original_async_create

        self._original_get.__code__ = self._original_get_code
        self._original_async_get.__code__ = self._original_async_get_code

        InteractionsResource.get = self._original_get
        AsyncInteractionsResource.get = self._original_async_get

        for owner, name, original in self._extra_methods:
            setattr(owner, name, original)


# Magic incantation used by native Google ADK instrumentation to identify
# instrumented functions and suppress its own internal tracing when OTel is active.
def _set_co_filename(wrapped: object) -> None:
    wrapped.__wrapped__.__code__ = wrapped.__wrapped__.__code__.replace(
        co_filename=__file__.replace("\\", "/")
    )


def _apply_interaction_response_attributes(
    response: Interaction,
    invocation: InferenceInvocation | RemoteAgentInvocation,
    telemetry_handler: TelemetryHandler,
    streamed_parts: list[MessagePart] | None = None,
    hop_usages: Sequence[Usage] | None = None,
) -> None:
    _apply_response_identity(invocation, response)

    if hop_usages is None:
        hop_usages = [response.usage] if response.usage is not None else []
    _apply_usage(invocation, hop_usages)

    finish_reason = _interaction_finish_reason(_get_field(response, "status"))
    if finish_reason:
        invocation.finish_reasons = [finish_reason]

    if telemetry_handler.should_capture_content():
        if streamed_parts:
            invocation.output_messages = _streamed_output_messages(
                streamed_parts
            )
        else:
            invocation.output_messages = _interactions_response_to_messages(
                response, finish_reason=None
            )


def _apply_response_identity(
    invocation: InferenceInvocation | RemoteAgentInvocation,
    interaction: Interaction,
) -> None:
    if isinstance(invocation, InferenceInvocation):
        invocation.response_model_name = interaction.model
        if interaction.id:
            invocation.response_id = interaction.id


def _apply_usage(
    invocation: InferenceInvocation | RemoteAgentInvocation,
    hop_usages: Sequence[Usage],
) -> None:
    """Record token usage summed across automatic continuation hops.

    Every hop re-prefills and bills the prompt, so the summed input tokens
    exceed the prompt size.
    """
    if not hop_usages:
        return
    invocation.input_tokens = _sum_tokens(
        usage.total_input_tokens for usage in hop_usages
    )
    # total_output_tokens excludes thoughts; output_tokens must be the full
    # output count including reasoning tokens.
    invocation.output_tokens = _sum_tokens(
        _sum_tokens((usage.total_output_tokens, usage.total_thought_tokens))
        for usage in hop_usages
    )
    invocation.cache_read_input_tokens = _sum_tokens(
        usage.total_cached_tokens for usage in hop_usages
    )

    if isinstance(invocation, InferenceInvocation):
        invocation.thinking_tokens = _sum_tokens(
            usage.total_thought_tokens for usage in hop_usages
        )
        invocation.set_input_tokens(
            _modality_tokens(hop_usages, "input_tokens_by_modality")
        )
        invocation.set_output_tokens(
            _modality_tokens(hop_usages, "output_tokens_by_modality")
        )
        invocation.set_cache_read_input_tokens(
            _modality_tokens(hop_usages, "cached_tokens_by_modality")
        )


def _sum_tokens(counts: Iterable[int | None]) -> int | None:
    present = [count for count in counts if count is not None]
    return sum(present) if present else None


def _modality_tokens(
    hop_usages: Sequence[Usage], name: str
) -> ModalityTokens | None:
    totals: dict[str, int | None] = {}
    reported = False
    for usage in hop_usages:
        entries = _get_field(usage, name)
        if entries is None:
            continue
        reported = True
        for entry in entries:
            modality = _get_field(entry, "modality") or ""
            tokens = _get_field(entry, "tokens")
            if modality not in totals:
                totals[modality] = tokens
            else:
                totals[modality] = _sum_tokens((totals[modality], tokens))
    if not reported:
        return None
    return list(totals.items())


def _get_field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


_SERVER_TOOL_CALL_NAMES = {
    "code_execution_call": "code_execution",
    "file_search_call": "file_search",
    "google_maps_call": "google_maps",
    "google_search_call": "google_search",
    "mcp_server_tool_call": "mcp",
    "processing_call": "processing",
    "retrieval_call": "retrieval",
    "url_context_call": "url_context",
}

_SERVER_TOOL_RESPONSE_NAMES = {
    "code_execution_result": "code_execution",
    "file_search_result": "file_search",
    "google_maps_result": "google_maps",
    "google_search_result": "google_search",
    "mcp_server_tool_result": "mcp",
    "processing_result": "processing",
    "retrieval_result": "retrieval",
    "url_context_result": "url_context",
}

_OUTPUT_TOOL_STEP_TYPES = {
    "function_call",
    *_SERVER_TOOL_CALL_NAMES,
    *_SERVER_TOOL_RESPONSE_NAMES,
}


def _to_server_tool_part(
    item: Step | dict[str, object],
) -> MessagePart | None:
    item_type = item.get("type") if isinstance(item, dict) else item.type
    if not isinstance(item_type, str):
        return None
    tool_name = _SERVER_TOOL_CALL_NAMES.get(item_type)
    response_name = _SERVER_TOOL_RESPONSE_NAMES.get(item_type)
    if tool_name is None and response_name is None:
        return None

    payload = dict(item) if isinstance(item, dict) else _as_payload(item)
    if payload is None:
        return None

    item_id = payload.pop("id", None)
    call_id = payload.pop("call_id", None)
    payload.pop("type", None)
    name = payload.pop("name", None)
    canonical_name = tool_name or response_name
    if canonical_name is None:
        return None
    payload["type"] = canonical_name

    if response_name is not None:
        return ServerToolCallResponsePart(
            id=call_id if isinstance(call_id, str) else None,
            server_tool_call_response=payload,
        )
    return ServerToolCallPart(
        id=item_id if isinstance(item_id, str) else None,
        name=name if isinstance(name, str) else canonical_name,
        server_tool_call=payload,
    )


def _interaction_output_item_to_part(
    item: Step | dict[str, object],
) -> MessagePart | None:
    if isinstance(item, FunctionCallStep):
        return ToolCallRequestPart(
            id=item.id if isinstance(item.id, str) else None,
            name=item.name if isinstance(item.name, str) else "",
            arguments=item.arguments,
        )
    if isinstance(item, dict) and item.get("type") == "function_call":
        item_id = item.get("id")
        name = item.get("name")
        return ToolCallRequestPart(
            id=item_id if isinstance(item_id, str) else None,
            name=name if isinstance(name, str) else "",
            arguments=item.get("arguments"),
        )
    return _to_server_tool_part(item)


def _interaction_item_to_part(
    item: Step | dict[str, object],
) -> MessagePart | None:
    if isinstance(item, FunctionResultStep):
        return ToolCallResponsePart(
            id=item.call_id if isinstance(item.call_id, str) else None,
            response=item.result,
        )
    if isinstance(item, dict) and item.get("type") == "function_result":
        call_id = item.get("call_id")
        return ToolCallResponsePart(
            id=call_id if isinstance(call_id, str) else None,
            response=item.get("result"),
        )
    return _interaction_output_item_to_part(item)


_MEDIA_CONTENT_MODALITIES: dict[str, Modality] = {
    "audio": Modality.AUDIO,
    "document": Modality.DOCUMENT,
    "image": Modality.IMAGE,
    "video": Modality.VIDEO,
}


def _media_to_part(
    *,
    modality: Modality,
    mime_type: str | None,
    uri: str | None,
    data: str | None,
) -> MessagePart | None:
    if uri:
        return UriPart(
            mime_type=mime_type,
            modality=modality,
            uri=uri,
        )
    if data:
        decoded = decode_base64(data)
        if decoded is None:
            return None
        return BlobPart(
            mime_type=mime_type,
            modality=modality,
            content=decoded,
        )
    return None


def _content_item_to_part(
    item: object,
) -> MessagePart | None:
    if isinstance(item, str):
        return TextPart(content=item)
    if isinstance(item, TextContent):
        return TextPart(content=item.text)
    if isinstance(
        item, (AudioContent, DocumentContent, ImageContent, VideoContent)
    ):
        return _media_to_part(
            modality=_MEDIA_CONTENT_MODALITIES[item.type],
            mime_type=item.mime_type,
            uri=item.uri,
            data=item.data,
        )
    if isinstance(item, dict):
        item_dict = cast(dict[str, object], item)
        item_type = item_dict.get("type")
        if item_type == "text" or (item_type is None and "text" in item_dict):
            # The SDK types untyped content blocks as text before sending.
            text = item_dict.get("text")
            return TextPart(content=text if isinstance(text, str) else "")
        if isinstance(item_type, str) and (
            modality := _MEDIA_CONTENT_MODALITIES.get(item_type)
        ):
            mime_type = item_dict.get("mime_type")
            uri = item_dict.get("uri")
            data = item_dict.get("data")
            return _media_to_part(
                modality=modality,
                mime_type=mime_type if isinstance(mime_type, str) else None,
                uri=uri if isinstance(uri, str) else None,
                data=data if isinstance(data, str) else None,
            )
    return None


# Logic for parsing Input is tricky:
# https://github.com/open-telemetry/donation-openinference/blob/6cdd644d79fccf50aedcb614187f924ddfcafb7b/python/instrumentation/openinference-instrumentation-google-genai/src/openinference/instrumentation/google_genai/interactions_attributes.py#L103
# It doesn't make sense for this to be a List[InputMessage] (per semconv),
# because this API doesn't take conversation history as input (unlike the generate_content API).
# Conversation history is stored server-side and referenced via a interaction ID parameter.
def _interactions_input_to_messages(
    input_data: Input | None,
) -> list[InputMessage]:
    # None will end up raising an exception by the SDK
    if input_data is None:
        return []
    if isinstance(input_data, str):
        return [
            InputMessage(
                role=Role.USER.value, parts=[TextPart(content=input_data)]
            )
        ]

    if isinstance(input_data, (bytes, bytearray)) or not isinstance(
        input_data, Sequence
    ):
        input_data = [input_data]

    parts: list[MessagePart] = []
    for item in input_data:
        if isinstance(item, UserInputStep):
            user_input_content: Sequence[object] | None = item.content or ()
        elif isinstance(item, dict) and item.get("type") == "user_input":
            content = cast(dict[str, object], item).get("content")
            user_input_content = (
                content
                if isinstance(content, Sequence)
                and not isinstance(content, (str, bytes, bytearray))
                else ()
            )
        else:
            user_input_content = None

        if user_input_content is not None:
            for sub_item in user_input_content:
                if (part := _content_item_to_part(sub_item)) is not None:
                    parts.append(part)
            continue

        if isinstance(item, dict):
            item_dict = cast(dict[str, object], item)
            if (part := _interaction_item_to_part(item_dict)) is not None or (
                part := _content_item_to_part(item_dict)
            ) is not None:
                parts.append(part)
            continue

        if (part := _content_item_to_part(item)) is not None:
            parts.append(part)
            continue

        if isinstance(item, _STEP_MODEL_TYPES):
            if (
                part := _interaction_item_to_part(cast(Step, item))
            ) is not None:
                parts.append(part)

    if not parts:
        return []
    return [InputMessage(role=Role.USER.value, parts=parts)]


def _get_interaction_output_text(interaction: Interaction) -> str:
    if getattr(interaction, "output_text", None):
        return interaction.output_text

    texts = []
    if interaction.steps:
        for step in interaction.steps:
            if getattr(step, "type", None) == "model_output":
                content = getattr(step, "content", None)
                if content:
                    for item in content:
                        if getattr(item, "type", None) == "text" and hasattr(
                            item, "text"
                        ):
                            texts.append(item.text)
    return "".join(texts)


# It doesn't make sense for this to be a list of OutputMessage (per semconv),
# because this API doesn't return conversation history as output (unlike the generate_content API).
# Model's response is returned as a list of steps:
# https://ai.google.dev/gemini-api/docs/migrate-to-interactions#basic-input-output
# https://ai.google.dev/api/interactions-api#Resource:Step
def _interactions_response_to_messages(
    interaction: Interaction,
    finish_reason: str | None = "stop",
) -> list[OutputMessage]:
    parts: list[MessagePart] = []
    for step in interaction.steps or []:
        if part := _interaction_output_item_to_part(step):
            parts.append(part)
            continue
        if step.type != "model_output":
            continue
        for item in step.content or []:
            if item.type == "text" and isinstance(item.text, str):
                text = item.text
                parts.append(TextPart(content=text))

    if not any(isinstance(part, TextPart) for part in parts):
        if output_text := _get_interaction_output_text(interaction):
            parts.append(TextPart(content=output_text))
    if not parts:
        return []
    return [
        OutputMessage(
            role=Role.ASSISTANT.value,
            parts=parts,
            finish_reason=finish_reason,
        )
    ]


def _interaction_response_status(status: str | None) -> str | None:
    """Return the gen_ai.response.status value for an interaction status.

    Args:
        status: The fetched ``Interaction.status``, or None when absent.

    Returns:
        The matching member of the semconv value set, the status unchanged when
        it is already one (or has no closest member), or None when no status was
        reported.
    """
    if not status:
        return None
    return _INTERACTION_STATUS_TO_SEMCONV.get(status, status)


def _interaction_finish_reason(status: str | None) -> str | None:
    """Return the finish reason implied by an interaction status.

    Args:
        status: The fetched ``Interaction.status``, or None when absent.

    Returns:
        The matching semconv finish reason, or None when the generation has not
        finished (or no status was reported).
    """
    if not status:
        return None
    return _INTERACTION_STATUS_FINISH_REASONS.get(status)


def _interaction_tool_definitions(
    interaction: Interaction,
) -> list[ToolDefinition] | None:
    """Extract the tool definitions carried by a fetched interaction.

    Args:
        interaction: The fetched interaction.

    Returns:
        The tool definitions declared on the interaction, or None when it
        declares none that map to a semconv tool definition.
    """
    return _maybe_get_tool_definitions(_get_field(interaction, "tools"))


def _apply_fetched_interaction_attributes(
    response: Interaction,
    invocation: FetchResponseInvocation,
    telemetry_handler: TelemetryHandler,
    streamed_parts: list[MessagePart] | None = None,
) -> None:
    """Record the attributes of a *fetched* interaction on its invocation.

    Deliberately separate from _apply_interaction_response_attributes: the token
    counts carried by a fetched interaction belong to the original generation
    and must not be reported again here.

    Args:
        response: The fetched interaction.
        invocation: The in-flight fetch invocation to record onto.
        telemetry_handler: Handler consulted for whether to capture content.
        streamed_parts: Parts accumulated from stream events, used when the
            interaction itself carries no content.
    """
    invocation.response_model_name = _get_field(response, "model")
    status = _get_field(response, "status")
    invocation.response_status = _interaction_response_status(status)
    finish_reason = _interaction_finish_reason(status)
    invocation.finish_reasons = [finish_reason] if finish_reason else None

    if telemetry_handler.should_capture_content():
        # gen_ai.tool.definitions is opt-in, so dumping the tools is wasted
        # work unless content is being captured.
        invocation.tool_definitions = _interaction_tool_definitions(response)
        messages = _interactions_response_to_messages(
            response, finish_reason=None
        )
        if streamed_parts and not _has_content(messages):
            messages = _streamed_output_messages(streamed_parts)
        invocation.output_messages = messages
        if system_instruction := _get_field(response, "system_instruction"):
            invocation.system_instruction = [
                TextPart(content=system_instruction)
            ]


class _InteractionStreamMixin:
    """Event handling shared by the interaction stream wrappers.

    A completion event usually carries the interaction's metadata but no
    steps, so the output is rebuilt from the ``step.start`` / ``step.delta``
    events.
    """

    _self_invocation: Any
    _self_telemetry_handler: TelemetryHandler
    _self_last_interaction: Interaction | None
    _self_capture_content: bool
    _self_content: _StreamedContent

    def _init_stream_state(self, telemetry_handler: TelemetryHandler) -> None:
        self._self_telemetry_handler = telemetry_handler
        self._self_last_interaction = None
        # Snapshotted so no response text is buffered when content capture is
        # off; the handler settles the mode at construction anyway.
        self._self_capture_content = telemetry_handler.should_capture_content()
        self._self_content = _StreamedContent()

    def _process_chunk(self, chunk: InteractionSSEEvent) -> None:
        event_type = _get_field(chunk, "event_type")
        if event_type in ("step.start", "step.delta"):
            if self._self_capture_content:
                try:
                    self._self_content.add(chunk)
                except Exception:  # pylint: disable=broad-exception-caught
                    # A payload the accumulator can't handle must not break the
                    # caller's stream; drop the captured output instead.
                    self._self_capture_content = False
                    self._self_content = _StreamedContent()
                    _logger.debug(
                        "Failed to accumulate interaction stream content",
                        exc_info=True,
                    )
            return
        if interaction := _interaction_from_event(chunk):
            self._process_completed_interaction(interaction)
        else:
            self._process_other_event(chunk)

    def _process_completed_interaction(self, interaction: Interaction) -> None:
        self._self_last_interaction = interaction

    def _process_other_event(self, chunk: InteractionSSEEvent) -> None:
        """Handle an event that is neither a step nor the completion."""

    def _record_interaction(
        self, interaction: Interaction, streamed_parts: list[MessagePart]
    ) -> None:
        raise NotImplementedError

    def _streamed_parts(self) -> list[MessagePart]:
        return self._self_content.parts()

    def _record_response(self) -> None:
        try:
            streamed_parts = self._streamed_parts()
        except Exception:  # pylint: disable=broad-exception-caught
            # Same as a failed accumulation: drop the captured output.
            streamed_parts = []
            self._self_capture_content = False
            _logger.debug(
                "Failed to rebuild interaction stream content", exc_info=True
            )
        if self._self_last_interaction:
            self._record_interaction(
                self._self_last_interaction, streamed_parts
            )
            if not self._self_capture_content:
                self._self_invocation.output_messages = []
        elif streamed_parts and self._self_capture_content:
            # No completion event arrived, but report what was received.
            self._self_invocation.output_messages = _streamed_output_messages(
                streamed_parts
            )

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class _CreateStreamMixin(_InteractionStreamMixin):
    """Records a streamed ``interactions.create``.

    With automatic continuation, each hop ends in its own completion event
    carrying that hop's usage, so usage is summed over all of them and the rest
    is taken from the last one. Each hop also numbers its steps from 0 again,
    so a hop's output is rebuilt when it completes and kept apart from the next.
    """

    _self_invocation: InferenceInvocation | RemoteAgentInvocation
    _self_hop_usages: list[Usage]
    _self_closed_hop_parts: list[MessagePart]

    def _process_completed_interaction(self, interaction: Interaction) -> None:
        super()._process_completed_interaction(interaction)
        if interaction.usage is not None:
            self._self_hop_usages.append(interaction.usage)
        self._close_hop(interaction)

    def _process_other_event(self, chunk: InteractionSSEEvent) -> None:
        # A hop resumed from a mid-hop checkpoint starts without the dropped
        # hop ever completing.
        if _get_field(chunk, "event_type") == "interaction.created":
            self._close_hop(None)

    def _close_hop(self, completed: Interaction | None) -> None:
        """Keep the hop's output apart from the next hop's reused indices."""
        if not self._self_capture_content:
            return
        try:
            parts = self._self_content.parts()
            if not parts and completed is not None:
                # A hop's completion may also carry its steps; they repeat
                # the streamed output, so they stand in only when nothing
                # streamed.
                parts = _interaction_content_parts(completed)
            self._self_closed_hop_parts.extend(parts)
        except Exception:  # pylint: disable=broad-exception-caught
            # Same as a failed accumulation: drop the captured output.
            self._self_capture_content = False
            self._self_closed_hop_parts = []
            _logger.debug(
                "Failed to rebuild interaction stream content", exc_info=True
            )
        self._self_content = _StreamedContent()

    def _streamed_parts(self) -> list[MessagePart]:
        return [*self._self_closed_hop_parts, *super()._streamed_parts()]

    def _record_interaction(
        self, interaction: Interaction, streamed_parts: list[MessagePart]
    ) -> None:
        _apply_interaction_response_attributes(
            interaction,
            self._self_invocation,
            self._self_telemetry_handler,
            streamed_parts=streamed_parts,
            hop_usages=self._self_hop_usages,
        )

    def _on_stream_end(self) -> None:
        self._record_response()
        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        if self._self_last_interaction is not None:
            _apply_response_identity(
                self._self_invocation, self._self_last_interaction
            )
        _apply_usage(self._self_invocation, self._self_hop_usages)
        # Only closed hops: output after the last hop boundary is regenerated
        # when the caller resumes from its continuation token.
        if self._self_capture_content and self._self_closed_hop_parts:
            self._self_invocation.output_messages = _streamed_output_messages(
                self._self_closed_hop_parts
            )
        super()._on_stream_error(error)


class InteractionsStreamWrapper(
    _CreateStreamMixin, SyncStreamWrapper[InteractionSSEEvent]
):
    def __init__(
        self,
        stream: Iterable[InteractionSSEEvent],
        invocation: InferenceInvocation | RemoteAgentInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_hop_usages = []
        self._self_closed_hop_parts = []
        self._init_stream_state(telemetry_handler)

    @property
    def response(self) -> Any:
        return self._finalize_on_close(self._self_stream.response)


class AsyncInteractionsStreamWrapper(
    _CreateStreamMixin, AsyncStreamWrapper[InteractionSSEEvent]
):
    def __init__(
        self,
        stream: AsyncIterable[InteractionSSEEvent],
        invocation: InferenceInvocation | RemoteAgentInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_hop_usages = []
        self._self_closed_hop_parts = []
        self._init_stream_state(telemetry_handler)

    @property
    def response(self) -> Any:
        return self._finalize_on_aclose(self._self_stream.response)


def _maybe_json(value: str) -> Any:
    """Parse streamed tool arguments, keeping the raw string if incomplete."""
    try:
        return json.loads(value)
    except ValueError:
        return value


def _as_json_value(value: Any) -> Any:
    """A streamed payload value as JSON-compatible data.

    Step deltas carry SDK models, including nested inside lists -- a search
    result set, for instance. Leaving one in place makes the span's content
    attribute unserializable, and the resulting error would surface inside the
    caller's own call rather than in telemetry. ``bytes`` is left alone because
    the util's encoder base64s it.
    """
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, (list, tuple)):
        return [_as_json_value(item) for item in value]
    dumped = _as_payload(value)
    return dumped if dumped is not None else str(value)


def _as_payload(value: Any) -> dict[str, Any] | None:
    """A step or delta payload as a JSON-compatible dict, or None if neither."""
    if isinstance(value, dict):
        return {key: _as_json_value(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(
            exclude_unset=_MODEL_DUMP_EXCLUDE_UNSET,
            mode="json",
        )
        return dumped if isinstance(dumped, dict) else None
    return None


def _step_content_text(payload: dict[str, Any] | None) -> str:
    """Text carried by a model output step's own ``content``.

    A ``step.start`` may already contain output, with the deltas that follow
    continuing it. Only text items are read, matching the non-streamed mapping.
    """
    if payload is None:
        return ""
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    return "".join(
        item["text"]
        for item in content
        if isinstance(item, dict)
        and item.get("type") == "text"
        and isinstance(item.get("text"), str)
    )


class _StreamedContent:
    """Accumulates output message parts from an interaction stream.

    A streamed fetch's completion event carries metadata only -- ``steps`` comes
    back null -- so every part has to be rebuilt from the step events.
    ``step.start`` carries the whole step; ``step.delta`` then fills it in, as a
    model output's text, a function call's arguments in string fragments, or a
    server tool's structured arguments and results. Each step's payload is
    merged as it arrives and converted once at the end, so the same mapping
    that handles a non-streamed interaction produces the parts.
    """

    def __init__(self) -> None:
        # Keyed by step index, in the order the steps were first seen.
        self._steps: dict[object, dict[str, Any]] = {}

    def add(self, chunk: InteractionSSEEvent) -> None:
        """Accumulate one ``step.start`` or ``step.delta`` event."""
        entry = self._steps.setdefault(
            _get_field(chunk, "index"),
            {"type": None, "payload": None, "text": [], "arguments": []},
        )
        if _get_field(chunk, "event_type") == "step.start":
            step = _get_field(chunk, "step")
            entry["type"] = _get_field(step, "type")
            entry["payload"] = _as_payload(step)
            return
        # A resumed stream picks up mid-interaction, so an index whose
        # step.start went to the dropped connection has no type yet and stays
        # eligible. A thought delta carries an opaque signature rather than
        # text, and user_input / function_result steps are caller inputs rather
        # than model output, so they contribute nothing either way.
        if entry["type"] in ("thought", "user_input", "function_result"):
            return
        delta = _get_field(chunk, "delta")
        if delta is None:
            return
        text = _get_field(delta, "text")
        if isinstance(text, str):
            entry["text"].append(text)
        self._merge_delta(entry, delta)

    @staticmethod
    def _merge_delta(entry: dict[str, Any], delta: Any) -> None:
        """Fold a delta's structured fields into the step's payload."""
        delta_type = _get_field(delta, "type")
        if entry["payload"] is None and delta_type in _OUTPUT_TOOL_STEP_TYPES:
            # The step.start was delivered to a connection that dropped.
            entry["payload"] = {"type": delta_type}
        payload = entry["payload"]

        arguments = _get_field(delta, "arguments")
        if isinstance(arguments, str):
            # A function call streams its arguments as JSON fragments.
            entry["arguments"].append(arguments)
        elif arguments is not None and payload is not None:
            # A server tool call carries them structured instead.
            merged = _as_payload(arguments)
            if merged is not None:
                existing = payload.get("arguments")
                if isinstance(existing, dict):
                    existing.update(merged)
                else:
                    payload["arguments"] = merged

        if payload is None:
            return
        result = _get_field(delta, "result")
        if result is not None:
            existing_result = payload.get("result")
            converted = _as_json_value(result)
            if isinstance(existing_result, str) and isinstance(converted, str):
                payload["result"] = existing_result + converted
            else:
                payload["result"] = converted
        is_error = _get_field(delta, "is_error")
        if is_error is not None:
            payload["is_error"] = is_error

    def parts(self) -> list[MessagePart]:
        """The accumulated parts, in step order."""
        parts: list[MessagePart] = []
        for entry in self._steps.values():
            payload = entry["payload"]
            if payload is not None and payload.get("type"):
                if entry["arguments"]:
                    payload = {
                        **payload,
                        "arguments": _maybe_json("".join(entry["arguments"])),
                    }
                if part := _interaction_output_item_to_part(payload):
                    parts.append(part)
                    continue
            # Only a model output step carries output text. A resumed stream may
            # not know the type -- its step.start went to the connection that
            # dropped -- so an unknown one stays eligible; a user input or a
            # thought is not output and must not be reported as one.
            if entry["type"] not in (None, "model_output"):
                continue
            # The step may have arrived with content already, which the
            # deltas then continued.
            if text := _step_content_text(payload) + "".join(entry["text"]):
                parts.append(TextPart(content=text))
        return parts


def _interaction_content_parts(interaction: Interaction) -> list[MessagePart]:
    """The parts of an interaction's own steps, without empty placeholders."""
    if not interaction.steps:
        return []
    messages = _interactions_response_to_messages(
        interaction, finish_reason=None
    )
    return [
        part
        for message in messages
        for part in message.parts
        if not isinstance(part, TextPart) or part.content
    ]


def _streamed_output_messages(parts: list[MessagePart]) -> list[OutputMessage]:
    """Wrap parts accumulated from stream events as an output message."""
    return [OutputMessage(role=Role.ASSISTANT.value, parts=parts)]


def _has_content(messages: list[OutputMessage]) -> bool:
    """Whether a message carries content, ignoring empty text placeholders."""
    return any(
        not isinstance(part, TextPart) or part.content
        for message in messages
        for part in message.parts
    )


def _interaction_stream_error(chunk: InteractionSSEEvent) -> Error | None:
    """Return the provider error an ``error`` stream event reports, if any.

    An interaction stream reports a generation failure in-band, over a
    successful HTTP response, rather than by raising.

    Args:
        chunk: One event from an interaction stream.

    Returns:
        The reported error, carrying the provider's own error code as
        ``error.type``, or None for every other event.
    """
    if _get_field(chunk, "event_type") != "error":
        return None
    error = _get_field(chunk, "error")
    code = _get_field(error, "code")
    return Error(
        message=_get_field(error, "message"),
        type=code if isinstance(code, str) and code else "error",
    )


def _interaction_from_event(chunk: InteractionSSEEvent) -> Interaction | None:
    """Return the completed interaction a stream event carries, if any.

    Args:
        chunk: One event from an interaction stream.

    Returns:
        The interaction attached to a completion event, or None for every other
        event.
    """
    # The SSE discriminator is dot-separated on the wire ("interaction.completed"),
    # not underscored.
    if _get_field(chunk, "event_type") != "interaction.completed":
        return None
    return _get_field(chunk, "interaction")


class _FetchStreamMixin(_InteractionStreamMixin):
    """Records a streamed ``interactions.get``."""

    _self_invocation: FetchResponseInvocation
    _self_stream_error: Error | None

    def _process_other_event(self, chunk: InteractionSSEEvent) -> None:
        if error := _interaction_stream_error(chunk):
            self._self_stream_error = error

    def _record_interaction(
        self, interaction: Interaction, streamed_parts: list[MessagePart]
    ) -> None:
        _apply_fetched_interaction_attributes(
            interaction,
            self._self_invocation,
            self._self_telemetry_handler,
            streamed_parts=streamed_parts,
        )

    def _on_stream_end(self) -> None:
        self._record_response()
        if self._self_stream_error is not None:
            # The provider reported the failure in-band; the caller never
            # receives the response, so the retrieval itself failed.
            self._self_invocation.fail(self._self_stream_error)
            return
        self._self_invocation.stop()


class FetchInteractionStreamWrapper(
    _FetchStreamMixin, SyncStreamWrapper[InteractionSSEEvent]
):
    """Instruments a streamed ``interactions.get``.

    Keeps the fetch invocation open until the caller drains, closes, or fails
    the stream, then records the interaction from the completion event.
    """

    def __init__(
        self,
        stream: Iterable[InteractionSSEEvent],
        invocation: FetchResponseInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_stream_error = None
        self._init_stream_state(telemetry_handler)

    @property
    def response(self) -> Any:
        return self._finalize_on_close(self._self_stream.response)


class AsyncFetchInteractionStreamWrapper(
    _FetchStreamMixin, AsyncStreamWrapper[InteractionSSEEvent]
):
    """Async counterpart of FetchInteractionStreamWrapper."""

    def __init__(
        self,
        stream: AsyncIterable[InteractionSSEEvent],
        invocation: FetchResponseInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_stream_error = None
        self._init_stream_state(telemetry_handler)

    @property
    def response(self) -> Any:
        return self._finalize_on_aclose(self._self_stream.response)


_GENERIC_TOOL_TYPES = frozenset(
    {
        "bash",
        "code_execution",
        "filesystem",
        "file_search",
        "google_maps",
        "google_search",
        "url_context",
        "computer_use",
    }
)


def _tool_definition_from_model(tool: Tool) -> ToolDefinition | None:
    if isinstance(tool, Function):
        return FunctionToolDefinition(
            name=tool.name or "function",
            description=tool.description,
            parameters=tool.parameters,
        )
    if isinstance(tool, MCPServer):
        return GenericToolDefinition(
            name=tool.name or tool.url or "mcp_server",
            type="mcp_server",
        )
    if tool.type in _GENERIC_TOOL_TYPES:
        return GenericToolDefinition(
            name=tool.type,
            type=tool.type,
        )
    return None


# See https://ai.google.dev/gemini-api/docs/function-calling
def _maybe_get_tool_definitions(
    tools: object,
) -> list[ToolDefinition] | None:
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        return None
    definitions: list[ToolDefinition] = []
    for raw_tool in tools:
        if isinstance(raw_tool, _TOOL_MODEL_TYPES):
            if definition := _tool_definition_from_model(cast(Tool, raw_tool)):
                definitions.append(definition)
            continue
        if not isinstance(raw_tool, dict):
            continue
        tool = cast(dict[str, object], raw_tool)
        # This is currently a required field and the SDK will raise an error if it isn't present or
        # takes on a type field that isn't supported.
        tool_type = tool.get("type")
        if not isinstance(tool_type, str):
            continue
        if tool_type in _GENERIC_TOOL_TYPES:
            name = tool.get("name")
            definitions.append(
                GenericToolDefinition(
                    name=name if isinstance(name, str) and name else tool_type,
                    type=tool_type,
                )
            )
        elif tool_type == "mcp_server":
            # Name and uri are optional.
            name = tool.get("name")
            url = tool.get("url")
            resolved_name = (
                name
                if isinstance(name, str) and name
                else url
                if isinstance(url, str) and url
                else "mcp_server"
            )
            # GenericToolDefinition only has 2 fields (name and type). It'd be useful to
            # add support for extra fields somehow, so we can put the URI in here.
            definitions.append(
                GenericToolDefinition(
                    name=resolved_name,
                    type="mcp_server",
                )
            )
        elif tool_type == "function":
            name = tool.get("name")
            description = tool.get("description")
            definitions.append(
                FunctionToolDefinition(
                    name=name
                    if isinstance(name, str) and name
                    else "function",
                    description=(
                        description if isinstance(description, str) else None
                    ),
                    parameters=tool.get("parameters"),
                )
            )
    return definitions if definitions else None


def _explicit_request_fields(value: object) -> Mapping[str, object]:
    stored_fields = getattr(value, "__dict__", value)
    if not isinstance(stored_fields, dict):
        return {}
    fields: dict[str, object] = stored_fields
    supplied = getattr(value, "model_fields_set", None)
    if isinstance(supplied, set):
        # Model dumps can serialize lazy content; stored fields also avoid
        # invoking the SDK's deprecated property accessors.
        extra = getattr(value, "model_extra", None)
        if isinstance(extra, dict):
            fields = fields | extra
        return {name: fields[name] for name in supplied if name in fields}
    return fields


def _interaction_request(kwargs: dict[str, Any]) -> Mapping[str, object]:
    body = _get_field(kwargs.get("request"), "body")
    return _explicit_request_fields(body) if body is not None else kwargs


def _is_interaction_stream(
    response: object, request: Mapping[str, object]
) -> bool:
    if isinstance(response, (Stream, AsyncStream)):
        return True
    if isinstance(response, Interaction):
        return False
    return bool(_get_field(request, "stream"))


def _output_type_from_mime_type(mime_type: object) -> str | None:
    if not isinstance(mime_type, str):
        return None
    mime_type = mime_type.partition(";")[0].strip().lower()
    output_types = GenAIAttributes.GenAiOutputTypeValues
    if mime_type == "application/json" or mime_type.endswith("+json"):
        return output_types.JSON.value
    if mime_type.startswith("text/"):
        return output_types.TEXT.value
    if mime_type.startswith("image/"):
        return output_types.IMAGE.value
    if mime_type.startswith("audio/"):
        return output_types.SPEECH.value
    return None


def _output_type_from_format(response_format: object) -> str | None:
    if isinstance(response_format, (list, tuple)):
        output_types = {
            _output_type_from_format(item) for item in response_format
        }
        return output_types.pop() if len(output_types) == 1 else None

    output_type = _output_type_from_mime_type(
        _get_field(response_format, "mime_type")
    )
    if output_type is not None:
        return output_type

    format_type = _get_field(response_format, "type")
    if not isinstance(format_type, str):
        return None
    output_types = GenAIAttributes.GenAiOutputTypeValues
    if format_type == "text":
        return output_types.TEXT.value
    if format_type == "image":
        return output_types.IMAGE.value
    if format_type == "audio":
        return output_types.SPEECH.value
    if format_type in (
        "object",
        "array",
        "string",
        "number",
        "integer",
        "boolean",
        "null",
        "json",
        "json_object",
        "json_schema",
    ):
        return output_types.JSON.value
    return None


def _coerce_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > float_info.max:
        return None
    if isinstance(value, (int, float)) and value >= 0 and math.isfinite(value):
        return float(value)
    return None


def _apply_interaction_request_attributes(
    invocation: InferenceInvocation | RemoteAgentInvocation,
    request: Mapping[str, object],
) -> None:
    previous_interaction_id = _get_field(request, "previous_interaction_id")
    if isinstance(previous_interaction_id, str) and previous_interaction_id:
        invocation.previous_response_id = previous_interaction_id

    config = _explicit_request_fields(_get_field(request, "generation_config"))
    invocation.temperature = _coerce_float(_get_field(config, "temperature"))
    invocation.top_p = _coerce_float(_get_field(config, "top_p"))
    max_tokens = _get_field(config, "max_output_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        invocation.max_tokens = max_tokens
    seed = _get_field(config, "seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        invocation.seed = seed
    stop_sequences = _get_field(config, "stop_sequences")
    if (
        isinstance(stop_sequences, (list, tuple))
        and stop_sequences
        and all(isinstance(item, str) for item in stop_sequences)
    ):
        invocation.stop_sequences = list(stop_sequences)

    response_format = _get_field(request, "response_format")
    invocation.output_type = _output_type_from_format(response_format)
    if invocation.output_type is None and not isinstance(
        response_format, (list, tuple)
    ):
        invocation.output_type = _output_type_from_mime_type(
            _get_field(request, "response_mime_type")
        )


# The strings a pydantic bool field accepts as true, compared case-insensitively.
_TRUE_STREAM_STRINGS = frozenset({"1", "true", "yes", "on", "t", "y"})


def _requests_stream(value: object) -> bool:
    """Whether the SDK sends a request with this ``stream`` as streaming.

    Google GenAI >= 2.9.0 validates ``stream`` as a pydantic bool and rejects
    other values before sending; older SDKs stream on any truthy value.
    """
    if _STREAMS_ON_TRUTHY:
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.lower() in _TRUE_STREAM_STRINGS
    return False


@dataclass
class _PendingInputCapture:
    target: object
    raw_input: Input | None
    transformed_input: Input | None = None
    captured: bool = False

    def record(self, transformed_input: Input | None) -> None:
        self.transformed_input = transformed_input
        self.captured = True

    def apply(
        self, invocation: InferenceInvocation | RemoteAgentInvocation
    ) -> None:
        invocation.input_messages = _interactions_input_to_messages(
            self.transformed_input if self.captured else self.raw_input
        )


_ACTIVE_INPUT_CAPTURE: ContextVar[_PendingInputCapture | None] = ContextVar(
    "google_genai_interactions_input_capture", default=None
)


def _is_file_backed_media_dict(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    item_dict = cast(dict[str, object], item)
    item_type = item_dict.get("type")
    if (
        not isinstance(item_type, str)
        or item_type not in _MEDIA_CONTENT_MODALITIES
    ):
        return False
    return isinstance(item_dict.get("data"), (io.IOBase, os.PathLike))


def _has_file_backed_media(input_data: object) -> bool:
    if input_data is None or isinstance(input_data, (str, bytes, bytearray)):
        return False
    items: Sequence[object] = (
        cast(Sequence[object], input_data)
        if isinstance(input_data, Sequence)
        else (input_data,)
    )
    for item in items:
        if _is_file_backed_media_dict(item):
            return True
        if not isinstance(item, dict):
            continue
        item_dict = cast(dict[str, object], item)
        item_type = item_dict.get("type")
        if item_type == "user_input":
            nested = item_dict.get("content")
        elif item_type == "function_result":
            nested = item_dict.get("result")
        else:
            continue
        if isinstance(nested, Sequence) and not isinstance(
            nested, (str, bytes, bytearray)
        ):
            nested_items = cast(Sequence[object], nested)
            if any(_is_file_backed_media_dict(sub) for sub in nested_items):
                return True
    return False


@contextmanager
def _activate_input_capture(
    capture: _PendingInputCapture | None,
    invocation: InferenceInvocation | RemoteAgentInvocation,
) -> Iterator[None]:
    if capture is None:
        yield
        return
    token = _ACTIVE_INPUT_CAPTURE.set(capture)
    try:
        yield
    finally:
        _ACTIVE_INPUT_CAPTURE.reset(token)
        capture.apply(invocation)


def _start_interactions_invocation(
    telemetry_handler: TelemetryHandler,
    instance: InteractionsResource | AsyncInteractionsResource,
    request: Mapping[str, object],
) -> tuple[
    InferenceInvocation | RemoteAgentInvocation, _PendingInputCapture | None
]:
    # Vertex AI does not support the interactions API yet, but eventually will.
    # SDK will raise an exception if model or agent is not passed or if input data is not passed.
    is_vertex, server_address = _get_client_info(instance)
    provider = (
        GenAIAttributes.GenAiSystemValues.VERTEX_AI.value
        if is_vertex
        else GenAIAttributes.GenAiSystemValues.GEMINI.value
    )
    streaming = _requests_stream(_get_field(request, "stream"))
    if agent := _get_field(request, "agent"):
        invocation: InferenceInvocation | RemoteAgentInvocation = (
            telemetry_handler.invoke_remote_agent(
                provider=provider,
                request_model=_get_field(request, "model"),
                server_address=server_address,
                agent_name=agent,
                request_stream=True if streaming else None,
                _attach_to_context=False,
            )
        )
    else:
        invocation = telemetry_handler.inference(
            provider=provider,
            request_model=_get_field(request, "model"),
            server_address=server_address,
            error_type_resolver=resolve_error_type,
            _attach_to_context=False,
        )
        # Raw-response streams are returned unparsed, never reaching the stream
        # wrapper that would otherwise flag the request.
        if streaming:
            invocation.request_stream = True
    _apply_interaction_request_attributes(invocation, request)

    input_capture: _PendingInputCapture | None = None
    if telemetry_handler.should_capture_content():
        invocation.tool_definitions = _maybe_get_tool_definitions(
            _get_field(request, "tools")
        )
        raw_input = _get_field(request, "input")
        if _has_file_backed_media(raw_input):
            # Defer extraction until the SDK encodes file-backed media inputs so
            # files are never eagerly read before SDK validation.
            input_capture = _PendingInputCapture(
                target=_request_capture_target(instance),
                raw_input=raw_input,
            )
        else:
            invocation.input_messages = _interactions_input_to_messages(
                raw_input
            )
        if system_instruction := _get_field(request, "system_instruction"):
            invocation.system_instruction = [
                TextPart(content=system_instruction)
            ]

    return invocation, input_capture


def _record_interrupted_hops(
    invocation: InferenceInvocation | RemoteAgentInvocation,
    telemetry_handler: TelemetryHandler,
    error: ContinuationInterruptedError,
) -> None:
    """Record the hops that completed before automatic continuation failed."""
    partial = error.partial_interaction
    if partial is None:
        return
    _apply_response_identity(invocation, partial)
    if partial.usage is not None:
        _apply_usage(invocation, [partial.usage])
    if telemetry_handler.should_capture_content() and (
        parts := _interaction_content_parts(partial)
    ):
        invocation.output_messages = _streamed_output_messages(parts)


def _interaction_from_read_body(http_response: object) -> Interaction | None:
    """Deserialize an already-read HTTP response body into an ``Interaction``.

    Reads directly from ``http_response`` instead of calling ``parse()`` so the
    caller's deferred parse cache and custom ``to=`` target remain untouched.
    """
    if http_response is None or not _HAS_INTERACTIONS:
        return None
    headers = getattr(http_response, "headers", None)
    if headers is not None:
        content_type = str(headers.get("content-type", "")).lower()
        if "text/event-stream" in content_type:
            return None
    try:
        json_fn = getattr(http_response, "json", None)
        if not callable(json_fn):
            return None
        body = json_fn()
        if not isinstance(body, dict) or not any(
            key in body for key in ("id", "status", "outputs", "steps")
        ):
            return None
        if _USES_LEGACY_INTERACTIONS:
            from google.genai._interactions._models import construct_type

            return cast(
                "Interaction",
                construct_type(type_=Interaction, value=body),
            )
        if hasattr(http_response, "text"):
            from google.genai._gaos.utils.unmarshal_json_response import (
                unmarshal_json_response,
            )

            return cast(
                "Interaction",
                unmarshal_json_response(
                    Interaction,
                    cast(Any, http_response),
                    validate=False,
                ),
            )
        return cast("Interaction", Interaction.model_validate(body))
    except Exception:  # pylint: disable=broad-exception-caught
        _logger.debug(
            "Could not deserialize raw-response body into Interaction",
            exc_info=True,
        )
        return None


def _is_non_collection_iterable(value: object, attr: str) -> bool:
    return hasattr(value, attr) and not isinstance(
        value, (str, bytes, bytearray, Mapping)
    )


def _wrap_create_raw_response(
    response: object,
    invocation: InferenceInvocation | RemoteAgentInvocation,
    telemetry_handler: TelemetryHandler,
    request: Mapping[str, object],
) -> Any:
    def _apply_interaction(parsed: object) -> bool:
        if isinstance(parsed, Interaction) or _is_fetched_interaction(parsed):
            _apply_interaction_response_attributes(
                cast("Interaction", parsed), invocation, telemetry_handler
            )
            return True
        return False

    def _wrap_stream(parsed: object) -> object | None:
        if isinstance(parsed, AsyncStream) or _is_non_collection_iterable(
            parsed, "__aiter__"
        ):
            return AsyncInteractionsStreamWrapper(
                cast("AsyncIterable[InteractionSSEEvent]", parsed),
                invocation,
                telemetry_handler,
            )
        if isinstance(parsed, Stream) or (
            _is_non_collection_iterable(parsed, "__iter__")
            and _is_interaction_stream(parsed, request)
        ):
            return InteractionsStreamWrapper(
                cast("Iterable[InteractionSSEEvent]", parsed),
                invocation,
                telemetry_handler,
            )
        return None

    return wrap_raw_response(
        response,
        invocation,
        apply_interaction=_apply_interaction,
        wrap_stream=_wrap_stream,
        deserialize_body=_interaction_from_read_body,
    )


def _wrap_fetch_raw_response(
    result: object,
    invocation: FetchResponseInvocation,
    telemetry_handler: TelemetryHandler,
) -> Any:
    def _apply_interaction(parsed: object) -> bool:
        if _is_fetched_interaction(parsed) or isinstance(parsed, Interaction):
            _apply_fetched_interaction_attributes(
                cast("Interaction", parsed), invocation, telemetry_handler
            )
            return True
        return False

    def _wrap_stream(parsed: object) -> object | None:
        if _is_non_collection_iterable(parsed, "__aiter__"):
            return AsyncFetchInteractionStreamWrapper(
                cast("AsyncStream[InteractionSSEEvent]", parsed),
                invocation,
                telemetry_handler,
            )
        if _is_non_collection_iterable(parsed, "__iter__"):
            return FetchInteractionStreamWrapper(
                cast("Stream[InteractionSSEEvent]", parsed),
                invocation,
                telemetry_handler,
            )
        return None

    return wrap_raw_response(
        result,
        invocation,
        apply_interaction=_apply_interaction,
        wrap_stream=_wrap_stream,
        deserialize_body=_interaction_from_read_body,
    )


def _create_instrumented_interactions_create(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., Interaction | Stream[InteractionSSEEvent]],
        InteractionsResource,
        tuple[Any, ...],
        dict[str, Any],
    ],
    Interaction | InteractionsStreamWrapper,
]:
    def instrumented_interactions_create(
        wrapped: Callable[..., Interaction | Stream[InteractionSSEEvent]],
        instance: InteractionsResource,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Interaction | InteractionsStreamWrapper:
        request = _interaction_request(kwargs)
        invocation, input_capture = _start_interactions_invocation(
            telemetry_handler, instance, request
        )

        with invocation.activate():
            with _activate_input_capture(input_capture, invocation):
                try:
                    response = wrapped(*args, **kwargs)
                except ContinuationInterruptedError as exc:
                    _record_interrupted_hops(
                        invocation, telemetry_handler, exc
                    )
                    raise
            if _is_unparsed_response(response):
                return _wrap_create_raw_response(
                    response, invocation, telemetry_handler, request
                )
            if _is_interaction_stream(response, request):
                return InteractionsStreamWrapper(
                    response,
                    invocation,
                    telemetry_handler,
                )
            _apply_interaction_response_attributes(
                response, invocation, telemetry_handler
            )
        invocation.stop()
        return response

    return instrumented_interactions_create


def _create_instrumented_async_interactions_create(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., Any],
        AsyncInteractionsResource,
        tuple[Any, ...],
        dict[str, Any],
    ],
    Any,
]:
    async def instrumented_interactions_create(
        wrapped: Callable[..., Any],
        instance: AsyncInteractionsResource,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Interaction | AsyncInteractionsStreamWrapper:
        request = _interaction_request(kwargs)
        invocation, input_capture = _start_interactions_invocation(
            telemetry_handler, instance, request
        )

        with invocation.activate():
            with _activate_input_capture(input_capture, invocation):
                try:
                    response = await wrapped(*args, **kwargs)
                except ContinuationInterruptedError as exc:
                    _record_interrupted_hops(
                        invocation, telemetry_handler, exc
                    )
                    raise
            if _is_unparsed_response(response):
                return _wrap_create_raw_response(
                    response, invocation, telemetry_handler, request
                )
            if _is_interaction_stream(response, request):
                return AsyncInteractionsStreamWrapper(
                    response,
                    invocation,
                    telemetry_handler,
                )
            response = cast(
                Interaction,
                response,
            )
            _apply_interaction_response_attributes(
                response, invocation, telemetry_handler
            )
        invocation.stop()
        return response

    return instrumented_interactions_create


def _is_fetched_interaction(result: object) -> bool:
    """Whether a ``get`` result is a parsed interaction.

    Checked before any stream test because an Interaction is itself iterable.
    """
    return hasattr(result, "steps")


def _is_unparsed_response(result: object) -> bool:
    """Whether a ``create`` or ``get`` result's body is still unread.

    ``with_raw_response`` and ``with_streaming_response`` route through the
    same methods but hand back an unparsed response (which exposes ``parse``)
    until the caller parses, reads, or closes it.
    """
    return hasattr(result, "parse")


def _get_interaction_id(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> str | None:
    """Return the interaction id a ``get`` call was made with.

    Args:
        args: Positional arguments the caller passed, excluding ``self``.
        kwargs: Keyword arguments the caller passed.

    Returns:
        The id, passed either positionally or as ``id``, or None when it is
        missing or not a non-empty string.
    """
    interaction_id = args[0] if args else kwargs.get("id")
    if isinstance(interaction_id, str) and interaction_id:
        return interaction_id
    return None


def _start_fetch_invocation(
    telemetry_handler: TelemetryHandler,
    instance: InteractionsResource | AsyncInteractionsResource,
    interaction_id: str,
    kwargs: dict[str, Any],
) -> FetchResponseInvocation:
    """Start a fetch invocation for an ``interactions.get`` call.

    Args:
        telemetry_handler: Handler that creates the invocation.
        instance: The interactions resource the call was made on, used to
            resolve the provider and server address.
        interaction_id: The id being fetched.
        kwargs: Keyword arguments the caller passed, read for ``stream`` and
            ``last_event_id``.

    Returns:
        A started fetch invocation; the caller must stop or fail it.
    """
    is_vertex, server_address = _get_client_info(instance)
    provider = (
        GenAIAttributes.GenAiSystemValues.VERTEX_AI.value
        if is_vertex
        else GenAIAttributes.GenAiSystemValues.GEMINI.value
    )
    streaming = _requests_stream(kwargs.get("stream"))
    invocation = telemetry_handler.fetch_response(
        provider=provider,
        response_id=interaction_id,
        request_stream=True if streaming else None,
        server_address=server_address,
        error_type_resolver=resolve_error_type,
        _attach_to_context=False,
    )
    last_event_id = kwargs.get("last_event_id")
    if streaming and isinstance(last_event_id, str) and last_event_id:
        invocation.stream_cursor = last_event_id
    return invocation


def _finalize_fetch_response(
    result: Any,
    invocation: FetchResponseInvocation,
    telemetry_handler: TelemetryHandler,
    *,
    is_async: bool,
) -> Any:
    if _is_unparsed_response(result):
        return _wrap_fetch_raw_response(result, invocation, telemetry_handler)
    if _is_fetched_interaction(result):
        _apply_fetched_interaction_attributes(
            cast(Interaction, result), invocation, telemetry_handler
        )
        return result
    if is_async and hasattr(result, "__aiter__"):
        return AsyncFetchInteractionStreamWrapper(
            result, invocation, telemetry_handler
        )
    if not is_async and hasattr(result, "__iter__"):
        return FetchInteractionStreamWrapper(
            cast("Stream[InteractionSSEEvent]", result),
            invocation,
            telemetry_handler,
        )
    return result


def _create_instrumented_interactions_get(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., Interaction | Stream[InteractionSSEEvent]],
        InteractionsResource,
        tuple[Any, ...],
        dict[str, Any],
    ],
    Interaction | FetchInteractionStreamWrapper,
]:
    """Build the wrapt wrapper for the sync ``Interactions.get``.

    Args:
        telemetry_handler: Handler the wrapper records telemetry through.

    Returns:
        A wrapper that emits a fetch_response span around the call and returns
        the SDK's own interaction, or a stream wrapper when streaming.
    """

    def instrumented_interactions_get(
        wrapped: Callable[..., Interaction | Stream[InteractionSSEEvent]],
        instance: InteractionsResource,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Interaction | FetchInteractionStreamWrapper:
        interaction_id = _get_interaction_id(args, kwargs)
        if interaction_id is None:
            # Without an id the SDK raises before issuing a request; there is
            # no response to describe.
            return cast(Interaction, wrapped(*args, **kwargs))

        invocation = _start_fetch_invocation(
            telemetry_handler, instance, interaction_id, kwargs
        )

        with invocation.activate():
            result = wrapped(*args, **kwargs)
            handled = _finalize_fetch_response(
                result, invocation, telemetry_handler, is_async=False
            )
            if handled is not result:
                return handled
        invocation.stop()
        return result

    return instrumented_interactions_get


def _create_instrumented_async_interactions_get(
    telemetry_handler: TelemetryHandler,
) -> Callable[
    [
        Callable[..., Any],
        AsyncInteractionsResource,
        tuple[Any, ...],
        dict[str, Any],
    ],
    Any,
]:
    """Build the wrapt wrapper for the async ``Interactions.get``.

    Args:
        telemetry_handler: Handler the wrapper records telemetry through.

    Returns:
        A coroutine wrapper mirroring the sync one.
    """

    async def instrumented_interactions_get(
        wrapped: Callable[..., Any],
        instance: AsyncInteractionsResource,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Interaction | AsyncFetchInteractionStreamWrapper:
        interaction_id = _get_interaction_id(args, kwargs)
        if interaction_id is None:
            return cast(Interaction, await wrapped(*args, **kwargs))

        invocation = _start_fetch_invocation(
            telemetry_handler, instance, interaction_id, kwargs
        )

        with invocation.activate():
            result = await wrapped(*args, **kwargs)
            handled = _finalize_fetch_response(
                result, invocation, telemetry_handler, is_async=True
            )
            if handled is not result:
                return handled
        invocation.stop()
        return result

    return instrumented_interactions_get


def uninstrument_interactions(snapshot: object) -> None:
    if snapshot is None:
        return
    assert isinstance(snapshot, _InteractionsMethodsSnapshot)
    snapshot.restore()


def _create_resource_classes() -> tuple[
    type[InteractionsResource], type[AsyncInteractionsResource]
]:
    try:
        # Google GenAI >= 2.9.0. `client.interactions` is this subclass, whose
        # `create` calls the base one once per automatic continuation hop.
        from google.genai._gaos.google_genai import (
            AsyncGeminiNextGenInteractions,
            GeminiNextGenInteractions,
        )
    except ImportError:
        return InteractionsResource, AsyncInteractionsResource
    return GeminiNextGenInteractions, AsyncGeminiNextGenInteractions


def _create_request_capture_hooks() -> tuple[
    tuple[type[object], str, Callable[..., Any]], ...
]:
    if _USES_LEGACY_INTERACTIONS:
        from google.genai._interactions._base_client import (
            AsyncAPIClient,
            SyncAPIClient,
        )
        from google.genai._interactions._models import FinalRequestOptions

        def _record_legacy_request(
            instance: SyncAPIClient | AsyncAPIClient,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            capture = _ACTIVE_INPUT_CAPTURE.get()
            if (
                capture is not None
                and not capture.captured
                and capture.target is instance
            ):
                options = args[1] if len(args) > 1 else kwargs.get("options")
                if isinstance(options, FinalRequestOptions) and isinstance(
                    options.json_data, dict
                ):
                    json_data = cast(dict[str, object], options.json_data)
                    capture.record(
                        cast("Input | None", json_data.get("input"))
                    )

        def _observe_legacy_sync_request(
            wrapped: Callable[..., Any],
            instance: SyncAPIClient,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            _record_legacy_request(instance, args, kwargs)
            return wrapped(*args, **kwargs)

        async def _observe_legacy_async_request(
            wrapped: Callable[..., Any],
            instance: AsyncAPIClient,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            _record_legacy_request(instance, args, kwargs)
            return await wrapped(*args, **kwargs)

        return (
            (SyncAPIClient, "request", _observe_legacy_sync_request),
            (AsyncAPIClient, "request", _observe_legacy_async_request),
        )

    from google.genai._gaos.basesdk import AsyncBaseSDK, BaseSDK
    from google.genai._gaos.models import CreateInteractionRequest

    def _observe_gaos_build_request(
        wrapped: Callable[..., Any],
        instance: BaseSDK | AsyncBaseSDK,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        capture = _ACTIVE_INPUT_CAPTURE.get()
        if (
            capture is not None
            and not capture.captured
            and capture.target is instance
        ):
            req = (
                kwargs.get("request")
                if "request" in kwargs
                else (args[4] if len(args) > 4 else None)
            )
            if isinstance(req, CreateInteractionRequest):
                capture.record(req.body.input)
        return wrapped(*args, **kwargs)

    return (
        (BaseSDK, "_build_request", _observe_gaos_build_request),
        (AsyncBaseSDK, "_build_request_async", _observe_gaos_build_request),
    )


def _fail_context_manager_response(
    instance: object, error: BaseException
) -> None:
    response = getattr(instance, "_response", None)
    if response is None:
        response = getattr(instance, "_ResponseContextManager__response", None)
    if response is None:
        response = getattr(
            instance, "_AsyncResponseContextManager__response", None
        )
    fail = getattr(response, "_fail", None)
    if not callable(fail):
        return
    try:
        fail(error)
    except Exception:  # pylint: disable=broad-exception-caught
        _logger.debug(
            "Failed to record an exception from a raw response context manager",
            exc_info=True,
        )


def _response_context_manager_exit(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    error = (
        args[1]
        if len(args) > 1
        else kwargs.get("exc", kwargs.get("exc_val"))
    )
    if isinstance(error, BaseException):
        _fail_context_manager_response(instance, error)
    return wrapped(*args, **kwargs)


async def _async_response_context_manager_exit(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    error = (
        args[1]
        if len(args) > 1
        else kwargs.get("exc", kwargs.get("exc_val"))
    )
    if isinstance(error, BaseException):
        _fail_context_manager_response(instance, error)
    return await wrapped(*args, **kwargs)


def _create_context_manager_hooks() -> tuple[
    tuple[type[object], str, Callable[..., Any]], ...
]:
    try:
        if _USES_LEGACY_INTERACTIONS:
            from google.genai._interactions._response import (
                AsyncResponseContextManager,
                ResponseContextManager,
            )
        else:
            from google.genai._gaos.utils.response_helpers import (
                AsyncResponseContextManager,
                ResponseContextManager,
            )
    except ImportError:
        return ()
    return (
        (ResponseContextManager, "__exit__", _response_context_manager_exit),
        (
            AsyncResponseContextManager,
            "__aexit__",
            _async_response_context_manager_exit,
        ),
    )


def instrument_interactions(
    telemetry_handler: TelemetryHandler,
) -> object | None:
    if not _HAS_INTERACTIONS:
        return None

    create_class, async_create_class = _create_resource_classes()
    extra_hooks = _create_request_capture_hooks() + _create_context_manager_hooks()
    snapshot = _InteractionsMethodsSnapshot(
        create_class,
        async_create_class,
        extra_methods=[(owner, name) for owner, name, _ in extra_hooks],
    )

    try:
        import google.genai._interactions.resources.interactions  # noqa: F401

        module_path = "google.genai._interactions.resources.interactions"
        sync_class = "InteractionsResource"
        async_class = "AsyncInteractionsResource"
    except ImportError:
        # In version 2.9 of google-genai these were moved.
        module_path = "google.genai._gaos.interactions"
        sync_class = "Interactions"
        async_class = "AsyncInteractions"

    wrapped = wrap_function_wrapper(
        create_class,
        "create",
        _create_instrumented_interactions_create(telemetry_handler),
    )
    _set_co_filename(wrapped)
    wrapped2 = wrap_function_wrapper(
        async_create_class,
        "create",
        _create_instrumented_async_interactions_create(telemetry_handler),
    )
    _set_co_filename(wrapped2)

    wrapped3 = wrap_function_wrapper(
        module_path,
        f"{sync_class}.get",
        _create_instrumented_interactions_get(telemetry_handler),
    )
    _set_co_filename(wrapped3)
    wrapped4 = wrap_function_wrapper(
        module_path,
        f"{async_class}.get",
        _create_instrumented_async_interactions_get(telemetry_handler),
    )
    _set_co_filename(wrapped4)
    for owner, name, wrapper in extra_hooks:
        wrap_function_wrapper(owner, name, wrapper)
    return snapshot
