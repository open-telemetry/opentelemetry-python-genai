# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeGuard, cast

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    MessageLikeRepresentation,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.outputs import ChatGenerationChunk, GenerationChunk

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    FilePart,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    ModalityTokens,
    OutputMessage,
    ReasoningPart,
    Role,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import decode_base64, image_from_url
from opentelemetry.util.types import AnyValue

# Mapping from LangChain ``ls_provider`` metadata values to the well-known
# ``gen_ai.provider.name`` values defined by the GenAI semantic conventions.
_PROVIDER_NAME_OVERRIDES: dict[str, str] = {
    "amazon_bedrock": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "bedrock": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "bedrock_converse": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "azure_openai": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "azure": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_INFERENCE.value,
    "vertexai": GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "google_vertexai": GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "google_genai": GenAIAttributes.GenAiProviderNameValues.GCP_GEN_AI.value,
    "google_generativeai": GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value,
    # Renamed from mistral_ai to mistral in semantic-conventions-genai#506.
    "mistralai": "mistral",
    "mistral": "mistral",
    "mistral_ai": "mistral",
}


_METADATA_ONLY_BLOCK_TYPES = frozenset(
    {
        "signature",
        "signature_delta",
        "citation",
        "citations",
        "citations_delta",
    }
)


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value)
    return None


def _reasoning_summary_has_text(summary: Any) -> bool:
    if isinstance(summary, str):
        return bool(summary)
    if isinstance(summary, list):
        for item in cast(list[Any], summary):
            if isinstance(item, str) and item:
                return True
            item_map = _as_mapping(item)
            if item_map is not None and item_map.get("text"):
                return True
    return False


def _content_block_has_output(block: Any) -> bool:
    if isinstance(block, str):
        return bool(block)
    block_map = _as_mapping(block)
    if block_map is None:
        return False
    block_type = block_map.get("type")
    if block_type in _METADATA_ONLY_BLOCK_TYPES:
        return False
    if (
        block_type in ("text", "text_delta", "output_text")
        or block_type is None
    ):
        return bool(block_map.get("text"))
    if block_type == "refusal":
        return bool(block_map.get("refusal") or block_map.get("text"))
    if block_type in (
        "thinking",
        "thinking_delta",
        "reasoning",
        "reasoning_content",
    ):
        return bool(
            block_map.get("thinking")
            or block_map.get("reasoning")
            or block_map.get("text")
            or block_map.get("encrypted_content")
            or block_map.get("data")
            or _reasoning_summary_has_text(block_map.get("summary"))
        )
    if block_type == "redacted_thinking":
        return bool(block_map.get("data"))
    if block_type in ("compaction", "compaction_delta"):
        return _content_has_output(block_map.get("content"))
    if block_type in (
        "tool_use",
        "server_tool_use",
        "tool_call",
        "tool_call_chunk",
        "input_json_delta",
    ):
        return bool(
            block_map.get("name")
            or block_map.get("input")
            or block_map.get("args")
            or block_map.get("partial_json")
        )
    if block_type in ("audio", "output_audio"):
        return bool(
            block_map.get("data")
            or block_map.get("transcript")
            or block_map.get("base64")
            or block_map.get("url")
        )
    if block_type in ("image", "image_url", "output_image"):
        image_url = block_map.get("image_url")
        image_url_map = _as_mapping(image_url)
        has_image_url = (
            bool(image_url_map.get("url"))
            if image_url_map is not None
            else bool(image_url)
        )
        source_map = _as_mapping(block_map.get("source"))
        has_source_payload = source_map is not None and bool(
            source_map.get("data") or source_map.get("url")
        )
        return bool(
            block_map.get("data")
            or block_map.get("base64")
            or block_map.get("url")
            or has_image_url
            or has_source_payload
        )
    if block_type == "non_standard":
        value_map = _as_mapping(block_map.get("value"))
        return value_map is not None and _content_block_has_output(value_map)
    return bool(
        block_map.get("text")
        or block_map.get("refusal")
        or block_map.get("thinking")
        or block_map.get("reasoning")
        or block_map.get("data")
        or block_map.get("transcript")
        or block_map.get("partial_json")
        or block_map.get("base64")
        or block_map.get("url")
    )


def _content_has_output(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        return any(
            _content_block_has_output(item)
            for item in cast(list[Any], content)
        )
    return False


def _tool_calls_have_output(calls: Any) -> bool:
    if not isinstance(calls, list):
        return False
    for call in cast(list[Any], calls):
        call_map = _as_mapping(call)
        if call_map is not None:
            if (
                call_map.get("name")
                or call_map.get("args")
                or call_map.get("arguments")
            ):
                return True
            fn_map = _as_mapping(call_map.get("function"))
            if fn_map is not None and (
                fn_map.get("name") or fn_map.get("arguments")
            ):
                return True
        else:
            if (
                getattr(call, "name", None)
                or getattr(call, "args", None)
                or getattr(call, "arguments", None)
            ):
                return True
            fn = getattr(call, "function", None)
            if fn is not None and (
                getattr(fn, "name", None) or getattr(fn, "arguments", None)
            ):
                return True
    return False


def is_output_stream_chunk(
    token: str | list[str | dict[str, Any]],
    chunk: GenerationChunk | ChatGenerationChunk | None,
) -> bool:
    """Whether an ``on_llm_new_token`` callback carries new, non-empty output."""
    if _content_has_output(token):
        return True
    if chunk is None:
        return False
    if chunk.text:
        return True
    if not isinstance(chunk, ChatGenerationChunk):
        return False
    message = chunk.message
    if _content_has_output(message.content):
        return True
    if isinstance(message, AIMessageChunk) and (
        _tool_calls_have_output(message.tool_call_chunks)
        or _tool_calls_have_output(message.tool_calls)
        or _tool_calls_have_output(message.invalid_tool_calls)
    ):
        return True
    additional_kwargs = message.additional_kwargs
    if additional_kwargs:
        for field in ("refusal", "reasoning_content"):
            val = additional_kwargs.get(field)
            if isinstance(val, str) and val:
                return True
        reasoning = additional_kwargs.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            return True
        reasoning_map = _as_mapping(reasoning)
        if reasoning_map is not None and _content_block_has_output(
            {"type": "reasoning", **reasoning_map}
        ):
            return True
        audio = _as_mapping(additional_kwargs.get("audio"))
        if audio is not None and (
            audio.get("data") or audio.get("transcript")
        ):
            return True
        function_call = _as_mapping(additional_kwargs.get("function_call"))
        if function_call is not None and (
            function_call.get("name") or function_call.get("arguments")
        ):
            return True
        if _tool_calls_have_output(additional_kwargs.get("tool_calls")):
            return True
    return False


def normalize_provider(metadata: dict[str, Any] | None) -> str | None:
    """Return the spec ``gen_ai.provider.name`` value derived from metadata.

    Returns ``None`` when no provider can be determined; callers decide how
    to handle that (typically by skipping the span).
    """
    if not metadata:
        return None
    raw = metadata.get("ls_provider")
    if not isinstance(raw, str) or not raw:
        return None
    return _PROVIDER_NAME_OVERRIDES.get(raw, raw)


_ROLE_BY_CLASS: tuple[tuple[type[BaseMessage], Role], ...] = (
    (ToolMessage, Role.TOOL),
    (FunctionMessage, Role.TOOL),
    (AIMessage, Role.ASSISTANT),
    (HumanMessage, Role.USER),
    (SystemMessage, Role.SYSTEM),
)


def _normalize_role(message: BaseMessage) -> str | None:
    # ChatMessage is not binding to a specific role
    # but it carries a role in the `role` field.
    if isinstance(message, ChatMessage):
        return message.role or None
    for message_class, role in _ROLE_BY_CLASS:
        if isinstance(message, message_class):
            return role.value
    return None


def _message_name(message: BaseMessage) -> str | None:
    name = getattr(message, "name", None)
    return str(name) if name is not None else None


def _blob_from_base64(data: Any, mime_type: Any) -> MessagePart | None:
    if not isinstance(data, str):
        return None
    decoded = decode_base64(data)
    if decoded is None:
        return None
    return BlobPart(
        mime_type=mime_type if isinstance(mime_type, str) else None,
        modality=Modality.IMAGE,
        content=decoded,
    )


def _file_from_id(file_id: Any, mime_type: Any) -> MessagePart | None:
    """Build a :class:`FilePart` for a provider-hosted image reference."""
    if not isinstance(file_id, str) or not file_id:
        return None
    return FilePart(
        mime_type=mime_type if isinstance(mime_type, str) else None,
        modality=Modality.IMAGE,
        file_id=file_id,
    )


def _media_part(item: dict[str, Any]) -> MessagePart | None:
    """Convert a LangChain multimodal image content block into a media part.

    Handles every image block shape LangChain chat models accept:

    - OpenAI style ``{"type": "image_url", "image_url": {"url": ...}}`` (or a
      bare ``"image_url": "..."`` string). A ``data:<mime>;base64,<payload>``
      URL becomes a :class:`BlobPart`; any other URL becomes a :class:`UriPart`.
    - OpenAI Responses API ``{"type": "input_image", "image_url": "..."}``,
      which langchain-openai passes through verbatim.
    - Anthropic style ``{"type": "image", "source": {...}}`` where ``source``
      is either ``{"type": "base64", "media_type": ..., "data": ...}`` (→
      :class:`BlobPart`) or ``{"type": "url", "url": ...}`` (→ :class:`UriPart`).
    - langchain-core 0.3 standard blocks ``{"type": "image", "source_type":
      "base64"|"url"|"id", "data"/"url"/"id": ..., "mime_type": ...}``.
    - langchain-core 1.x standard blocks ``{"type": "image",
      "base64"|"url"|"id": ..., "mime_type": ...}``.

    A provider-hosted image, referenced by file id rather than carrying bytes
    or a URL, becomes a :class:`FilePart`. Returns ``None`` only when the
    block carries no recordable reference at all.
    """
    block_type = item.get("type")
    # OpenAI style: {"type": "image_url", "image_url": {"url": ...}}
    if block_type in ("image_url", "input_image"):
        image_url = item.get("image_url")
        url: str | None = None
        if isinstance(image_url, str):
            url = image_url
        elif isinstance(image_url, dict):
            image_url_dict = cast(dict[str, Any], image_url)
            raw_url = image_url_dict.get("url")
            url = raw_url if isinstance(raw_url, str) else None
        if not url:
            return _file_from_id(item.get("file_id"), item.get("mime_type"))
        return image_from_url(url)
    if block_type != "image":
        return None

    # Anthropic style: {"type": "image", "source": {...}}
    source = item.get("source")
    if isinstance(source, dict):
        source_dict = cast(dict[str, Any], source)
        source_type = source_dict.get("type")
        if source_type == "base64":
            return _blob_from_base64(
                source_dict.get("data"), source_dict.get("media_type")
            )
        if source_type == "url":
            source_url = source_dict.get("url")
            if isinstance(source_url, str) and source_url:
                return image_from_url(source_url)
            return None
        if source_type == "file":
            return _file_from_id(
                source_dict.get("file_id"), source_dict.get("media_type")
            )
        return None

    # langchain-core 0.3 standard block: tagged with "source_type". Standard
    # blocks name the MIME key ``mime_type``, not Anthropic's ``media_type``.
    source_type = item.get("source_type")
    if source_type == "base64":
        return _blob_from_base64(item.get("data"), item.get("mime_type"))
    if source_type == "url":
        standard_url = item.get("url")
        if isinstance(standard_url, str) and standard_url:
            return image_from_url(standard_url)
        return None
    if source_type == "id":
        return _file_from_id(item.get("id"), item.get("mime_type"))

    # langchain-core 1.x standard block: payload keys sit at the top level.
    base64_data = item.get("base64")
    if isinstance(base64_data, str):
        return _blob_from_base64(base64_data, item.get("mime_type"))
    standard_url = item.get("url")
    if isinstance(standard_url, str) and standard_url:
        return image_from_url(standard_url)
    return _file_from_id(
        item.get("id") or item.get("file_id"), item.get("mime_type")
    )


def _content_to_parts(
    content: str | list[str | dict[str, Any]],
) -> list[MessagePart]:
    """Convert a LangChain message ``content`` payload into ``MessagePart`` s.

    Content may be a plain string or a list of provider-specific block dicts
    (e.g. Anthropic structured content). We extract :class:`TextPart` and
    :class:`ReasoningPart` parts; ``tool_use`` blocks are intentionally ignored
    here because LangChain consolidates them into ``message.tool_calls`` which
    is read separately.
    """
    parts: list[MessagePart] = []
    if isinstance(content, str):
        if content:
            parts.append(TextPart(content=content))
        return parts
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append(TextPart(content=item))
            continue
        block_type = item.get("type")
        if block_type in ("text", "input_text", "output_text"):
            text_value = item.get("text")
            if isinstance(text_value, str) and text_value:
                parts.append(TextPart(content=text_value))
        elif block_type in ("thinking", "reasoning"):
            reasoning_value = (
                item.get("thinking")
                or item.get("reasoning")
                or item.get("text")
            )
            if isinstance(reasoning_value, str) and reasoning_value:
                parts.append(ReasoningPart(content=reasoning_value))
        elif block_type in ("image_url", "image", "input_image"):
            media = _media_part(item)
            if media is not None:
                parts.append(media)
    return parts


def _has_content(message: BaseMessage) -> bool:
    # Whether the message carried content we failed to convert.
    content = message.content
    if isinstance(content, str):
        return bool(content)
    return any(bool(block) for block in content)


def _legacy_function_call_request(
    message: AIMessage,
) -> ToolCallRequestPart | None:
    """Extract a legacy OpenAI ``function_call`` as a :class:`ToolCallRequestPart`.

    Pre-tools OpenAI models return a single call under
    ``additional_kwargs['function_call']`` (``{"name", "arguments"}``) rather
    than ``message.tool_calls``. ``arguments`` may be a JSON string or an
    already-decoded mapping. Returns ``None`` when absent or unnamed.
    """
    function_call = message.additional_kwargs.get("function_call")
    if not isinstance(function_call, dict):
        return None
    function_call = cast(dict[str, Any], function_call)
    name = function_call.get("name")
    if not name:
        return None
    raw_arguments = function_call.get("arguments")
    arguments: Any = raw_arguments
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, ValueError):
            arguments = raw_arguments
    return ToolCallRequestPart(arguments=arguments, name=name, id=None)


def _ai_message_parts(message: AIMessage) -> list[MessagePart]:
    """Build :class:`MessagePart` s for an :class:`AIMessage`.

    Includes any text/reasoning content followed by a
    :class:`ToolCallRequestPart` for each entry in ``message.tool_calls``, plus a
    legacy ``additional_kwargs['function_call']`` when present.
    """
    parts: list[MessagePart] = _content_to_parts(message.content)
    for call in message.tool_calls:
        name = call["name"]
        if not name:
            continue
        parts.append(
            ToolCallRequestPart(
                arguments=call["args"],
                name=name,
                id=call["id"],
            )
        )
    if not message.tool_calls:
        legacy_call = _legacy_function_call_request(message)
        if legacy_call is not None:
            parts.append(legacy_call)
    return parts


def _tool_message_parts(message: ToolMessage) -> list[MessagePart]:
    """Build :class:`MessagePart` s for a :class:`ToolMessage` (tool result)."""
    tool_call_id = getattr(message, "tool_call_id", None)
    return [
        ToolCallResponsePart(
            response=message.content,
            id=tool_call_id if isinstance(tool_call_id, str) else None,
        )
    ]


def _message_parts(message: BaseMessage) -> list[MessagePart]:
    if isinstance(message, ToolMessage):
        return _tool_message_parts(message)
    if isinstance(message, AIMessage):
        return _ai_message_parts(message)
    return _content_to_parts(message.content)


def _normalize_messages(
    messages: Iterable[MessageLikeRepresentation],
) -> list[BaseMessage]:
    """Convert entries to ``BaseMessage`` s, skipping unconvertible ones."""
    materialized = list(messages)
    try:
        return convert_to_messages(materialized)
    except Exception:  # pylint: disable=broad-except
        normalized: list[BaseMessage] = []
        for message in materialized:
            if isinstance(message, BaseMessage):
                normalized.append(message)
                continue
            try:
                normalized.extend(convert_to_messages([message]))
            except Exception:  # pylint: disable=broad-except
                continue
        return normalized


def to_input_messages(
    messages: Iterable[MessageLikeRepresentation],
) -> list[InputMessage]:
    """Convert LangChain messages into spec-conformant ``InputMessage`` s.

    Called only when content capture is enabled
    (``TelemetryHandler.should_capture_content()``).
    """
    result: list[InputMessage] = []
    for message in _normalize_messages(messages):
        parts = _message_parts(message)
        if not parts and not _has_content(message):
            continue
        result.append(
            InputMessage(
                role=_normalize_role(message) or Role.USER.value,
                parts=parts,
                name=_message_name(message),
            )
        )
    return result


def to_output_messages(
    messages: Iterable[MessageLikeRepresentation],
    *,
    finish_reason: str = "",
) -> list[OutputMessage]:
    """Convert LangChain messages into ``OutputMessage`` s.

    Only assistant turns are recorded as ``gen_ai.output.messages``. Tool
    execution results belong on the *input* side of the next inference call,
    not the output side of the previous one.

    Called only when content capture is enabled
    (``TelemetryHandler.should_capture_content()``).
    """
    result: list[OutputMessage] = []
    for message in _normalize_messages(messages):
        if not isinstance(message, AIMessage):
            continue
        parts = _ai_message_parts(message)
        if not parts and not _has_content(message):
            continue
        result.append(
            OutputMessage(
                role=_normalize_role(message) or Role.ASSISTANT.value,
                parts=parts,
                finish_reason=finish_reason,
                name=_message_name(message),
            )
        )
    return result


def _get_property_value(obj: Any, property_name: str) -> Any:
    if isinstance(obj, dict):
        return cast(dict[str, Any], obj).get(property_name)

    return getattr(obj, property_name, None)


def prepare_tool_definitions(tools: list[Any]) -> list[ToolDefinition] | None:
    if not tools:
        return None

    definitions: list[ToolDefinition] = []
    for tool in tools:
        tool_type = _get_property_value(tool, "type")
        if tool_type == "function":
            func = _get_property_value(tool, "function")
            if func:
                func_name = _get_property_value(func, "name")
                func_description = _get_property_value(func, "description")
                definitions.append(
                    FunctionToolDefinition(
                        name=str(func_name) if func_name is not None else "",
                        description=str(func_description)
                        if func_description is not None
                        else None,
                        parameters=_get_property_value(func, "parameters"),
                    )
                )
        elif (
            tool_type is None and _get_property_value(tool, "name") is not None
        ):
            # Pre-tools OpenAI ``functions`` entries are flat mappings
            # (``{"name", "description", "parameters"}``) with no ``type`` or
            # nested ``function`` wrapper. Surface them so the legacy
            # function-calling path still populates ``gen_ai.tool.definitions``.
            func_name = _get_property_value(tool, "name")
            func_description = _get_property_value(tool, "description")
            definitions.append(
                FunctionToolDefinition(
                    name=str(func_name),
                    description=str(func_description)
                    if func_description is not None
                    else None,
                    parameters=_get_property_value(tool, "parameters"),
                )
            )
    return definitions or None


def make_input_message(data: Any) -> list[InputMessage]:
    """Build ``InputMessage`` s from a workflow/agent input mapping.

    When ``data['messages']`` is present, every LangChain ``BaseMessage`` in it
    is converted via :func:`to_input_messages` (which preserves the original
    role: a prior ``AIMessage`` becomes ``role='assistant'``, a
    ``SystemMessage`` becomes ``role='system'``, and so on) and includes
    tool-call structure.

    When no ``messages`` key exists (common in LangGraph state dicts), the
    remaining state fields are serialized as JSON and emitted as a single
    user-role :class:`TextPart` part.

    Called only when content capture is enabled
    (``TelemetryHandler.should_capture_content()``).
    """
    if not isinstance(data, dict):
        return []
    data_dict = cast(dict[str, Any], data)
    messages: Any = data_dict.get("messages")
    if messages is not None:
        if isinstance(messages, (str, bytes)) or not isinstance(
            messages, Iterable
        ):
            return []
        return to_input_messages(
            cast(Iterable[MessageLikeRepresentation], messages)
        )
    # Fallback: serialize non-message state fields as input.
    # Common in LangGraph where nodes use structured state fields
    # (e.g., user_query) rather than a message list.
    exclude_keys = {"messages", "intermediate_steps"}
    input_data: dict[str, Any] = {
        k: v
        for k, v in data_dict.items()
        if k not in exclude_keys and v is not None
    }
    if input_data:
        serialized = serialize(input_data)
        if serialized:
            return [
                InputMessage(
                    role=Role.USER.value, parts=[TextPart(serialized)]
                )
            ]
    return []


def make_last_output_message(data: Any) -> list[OutputMessage]:
    """Extract only the last AI message as the output.

    For Workflow and AgentInvocation spans, the final AI message best represents
    the actual output. Intermediate AI messages (e.g., tool-call decisions) are
    already captured in child LLM invocation spans. ``finish_reason`` is
    left empty: the per-call finish reasons are recorded on those child
    spans, and util-genai filters empty values out of
    ``gen_ai.response.finish_reasons``.

    Called only when content capture is enabled
    (``TelemetryHandler.should_capture_content()``).
    """
    messages = _output_messages_field(data)
    if messages is None:
        return []
    if not isinstance(messages, Sequence):
        messages = list(messages)
    for message in reversed(messages):
        output = to_output_messages([message])
        if output:
            return output
    return []


def _output_messages_field(
    data: Any,
) -> Iterable[MessageLikeRepresentation] | None:
    """Return ``data['messages']`` when it is a non-string iterable."""
    if not isinstance(data, dict):
        return None
    messages: Any = cast(dict[str, Any], data).get("messages")
    if (
        messages is None
        or isinstance(messages, (str, bytes))
        or not isinstance(messages, Iterable)
    ):
        return None
    return cast(Iterable[MessageLikeRepresentation], messages)


def serialize(obj: Any) -> str | None:
    """Serialize object to JSON string.

    Uses default=str to handle non-JSON-serializable objects (like LangChain
    message objects) by converting them to their string representation while
    keeping the overall structure as valid JSON.
    """
    if obj is None:
        return None
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return None


def _first_string(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
    return None


_LANGCHAIN_RUN_ID_RE = re.compile(
    r"^(?:lc_run--|run--?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?:-\d+)?$)",
    re.IGNORECASE,
)


def response_fields_from_generation(
    chat_generation: Any,
) -> tuple[str | None, str | None]:
    """Return the ``(response_model, primary_response_id)`` a generation carries."""
    message = getattr(chat_generation, "message", None)
    response_metadata: Mapping[str, Any] = (
        getattr(message, "response_metadata", None) or {}
    )
    generation_info: Mapping[str, Any] = (
        getattr(chat_generation, "generation_info", None) or {}
    )

    response_model = _first_string(
        response_metadata.get("model_name"),
        response_metadata.get("model"),
        generation_info.get("model_name"),
        generation_info.get("model"),
    )
    response_id = _first_string(
        response_metadata.get("id"),
        generation_info.get("id"),
    )
    return response_model, response_id


def response_id_fallback_from_generation(
    chat_generation: Any,
) -> str | None:
    """Return a fallback response ID when no choice provides a primary ``id``."""
    message = getattr(chat_generation, "message", None)
    raw_message_id = message.id if isinstance(message, BaseMessage) else None
    if isinstance(raw_message_id, str) and _LANGCHAIN_RUN_ID_RE.match(
        raw_message_id
    ):
        raw_message_id = None
    return _first_string(raw_message_id)


def resolve_response_model_and_id(
    *,
    llm_output: Mapping[str, Any] | None,
    served_model: str | None,
    generation_model: str | None,
    generation_response_id: str | None,
) -> tuple[str | None, str | None]:
    """Return the ``gen_ai.response.model`` and ``gen_ai.response.id`` to record.

    The model comes from the Responses API header if there is one, else
    ``llm_output``, else the generation. The id comes from ``llm_output``, else
    the generation.
    """
    response_model: str | None = None
    response_id: str | None = None

    if llm_output is not None:
        raw_model = llm_output.get("model_name") or llm_output.get("model")
        if raw_model is not None:
            response_model = str(raw_model)
        raw_id = llm_output.get("id")
        if raw_id is not None:
            response_id = str(raw_id)

    if response_model is None:
        response_model = generation_model
    if response_id is None:
        response_id = generation_response_id
    if served_model:
        response_model = served_model

    return response_model, response_id


def _is_int(value: AnyValue) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def raw_usage_matches_message_usage(
    usage_metadata: Mapping[str, Any],
    raw_usage: Mapping[str, AnyValue],
    input_tokens: int,
    output_tokens: int,
) -> bool:
    """Return True when raw Vertex usage agrees with selected message usage."""
    raw_input = raw_usage.get("prompt_token_count")
    if raw_input is not None and (
        not _is_int(raw_input) or raw_input != input_tokens
    ):
        return False
    raw_output = raw_usage.get("candidates_token_count")
    if raw_output is not None and (
        not _is_int(raw_output) or raw_output != output_tokens
    ):
        return False
    msg_total = usage_metadata.get("total_tokens")
    raw_total = raw_usage.get("total_token_count")
    if msg_total is not None and raw_total is not None:
        if (
            not _is_int(msg_total)
            or not _is_int(raw_total)
            or raw_total != msg_total
        ):
            return False
    thoughts = raw_usage.get("thoughts_token_count")
    if _is_int(thoughts) and _is_int(msg_total):
        tool_use_prompt = raw_usage.get("tool_use_prompt_token_count")
        if tool_use_prompt is not None and not _is_int(tool_use_prompt):
            return False
        if (
            input_tokens + output_tokens + thoughts + (tool_use_prompt or 0)
            != msg_total
        ):
            return False
    return True


def raw_vertex_thoughts_tokens(
    raw_usage: Mapping[str, AnyValue] | None,
    *,
    provider: str | None,
) -> int | None:
    """Return raw Vertex ``thoughts_token_count`` when present for Vertex AI."""
    if (
        provider != GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value
        or raw_usage is None
    ):
        return None
    thoughts = raw_usage.get("thoughts_token_count")
    return thoughts if _is_int(thoughts) else None


def normalize_output_tokens(
    output_tokens: int,
    reasoning_tokens: int | None,
    raw_usage: Mapping[str, AnyValue] | None,
    *,
    provider: str | None,
) -> int:
    """Include excluded Vertex AI thinking tokens in output_tokens."""
    if provider != GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value:
        return output_tokens
    if reasoning_tokens is None:
        reasoning_tokens = raw_vertex_thoughts_tokens(
            raw_usage, provider=provider
        )
    return output_tokens + (reasoning_tokens or 0)


def extract_token_usage(
    usage: Mapping[str, AnyValue],
    *,
    provider: str | None = None,
) -> tuple[int | None, int | None]:
    """Read input and output totals from LangChain provider usage metadata."""
    input_tokens = usage.get(
        "input_tokens",
        usage.get("prompt_tokens", usage.get("prompt_token_count")),
    )
    output_tokens = usage.get(
        "output_tokens",
        usage.get("completion_tokens", usage.get("candidates_token_count")),
    )
    if _is_int(input_tokens):
        # Anthropic reports cached input separately from uncached input.
        for key in ("cache_read_input_tokens", "cache_creation_input_tokens"):
            cache_tokens = usage.get(key)
            if _is_int(cache_tokens):
                input_tokens += cache_tokens
    else:
        input_tokens = None

    if _is_int(output_tokens):
        if "output_tokens" not in usage and "completion_tokens" not in usage:
            # Raw Gemini/Vertex payloads report thoughts_token_count separately from candidates_token_count.
            thoughts_tokens = usage.get("thoughts_token_count")
            if _is_int(thoughts_tokens) and thoughts_tokens > 0:
                output_tokens += thoughts_tokens
        else:
            output_details = usage.get("output_token_details")
            reasoning_tokens = (
                output_details.get("reasoning")
                if isinstance(output_details, Mapping)
                else None
            )
            output_tokens = normalize_output_tokens(
                output_tokens,
                reasoning_tokens if _is_int(reasoning_tokens) else None,
                None,
                provider=provider,
            )
    else:
        output_tokens = None
        if "output_tokens" not in usage and "completion_tokens" not in usage:
            thoughts_tokens = usage.get("thoughts_token_count")
            if _is_int(thoughts_tokens) and thoughts_tokens > 0:
                output_tokens = thoughts_tokens

    return (input_tokens, output_tokens)


def extract_token_details(usage_metadata: Mapping[str, Any]) -> dict[str, int]:
    """Extract cache and reasoning token break-downs from LangChain usage metadata."""

    token_details: dict[str, int] = {}
    raw_input_details = usage_metadata.get("input_token_details")
    input_details: Mapping[str, Any] = (
        cast(Mapping[str, Any], raw_input_details)
        if isinstance(raw_input_details, Mapping)
        else {}
    )
    raw_output_details = usage_metadata.get("output_token_details")
    output_details: Mapping[str, Any] = (
        cast(Mapping[str, Any], raw_output_details)
        if isinstance(raw_output_details, Mapping)
        else {}
    )

    def _get_positive_int(d: Mapping[str, Any], key: str) -> int | None:
        val = d.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        return None

    def _get_detail(d: Mapping[str, Any], key: str) -> int | None:
        # langchain-openai prefixes these keys with the service tier
        # (e.g. ``flex_cache_read``) for flex and priority requests.
        for prefix in ("", "flex_", "priority_"):
            if (val := _get_positive_int(d, prefix + key)) is not None:
                return val
        return None

    cache_write = _get_detail(input_details, "cache_write")
    if cache_write is None:
        cache_write = _get_detail(input_details, "cache_creation")
    if cache_write is None:
        # langchain-anthropic zeroes ``cache_creation`` when Anthropic reports
        # the per-TTL breakdown, moving the count into these keys.
        cache_write = (
            sum(
                _get_positive_int(input_details, key) or 0
                for key in (
                    "ephemeral_5m_input_tokens",
                    "ephemeral_1h_input_tokens",
                )
            )
            or None
        )
    if cache_write is not None:
        token_details["cache_write_input_tokens"] = cache_write

    if (cache_read := _get_detail(input_details, "cache_read")) is not None:
        token_details["cache_read_input_tokens"] = cache_read

    if (reasoning := _get_detail(output_details, "reasoning")) is not None:
        token_details["reasoning_tokens"] = reasoning
    elif (
        thoughts := _get_positive_int(usage_metadata, "thoughts_token_count")
    ) is not None:
        token_details["reasoning_tokens"] = thoughts

    return token_details


def modality_tokens(
    usage_metadata: Mapping[str, Any], key: str
) -> ModalityTokens | None:
    """Read one of LangChain's ``*_token_details`` maps as modality pairs.

    Returns ``None`` when the key is absent or not a mapping, so the caller
    leaves any previously recorded breakdown alone. Non-modality keys such as
    ``cache_read`` and ``reasoning`` are dropped downstream.
    """
    details = usage_metadata.get(key)
    if not isinstance(details, Mapping):
        return None
    return list(cast("Mapping[str, int | None]", details).items())
