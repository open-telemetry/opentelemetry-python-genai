# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helper utilities for Anthropic instrumentation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from anthropic.types import (
    RedactedThinkingBlock,
    ServerToolUseBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)

from opentelemetry.util.genai.types import (
    BlobPart,
    CompactionPart,
    FilePart,
    MessagePart,
    Modality,
    ReasoningPart,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    UriPart,
)

_SERVER_TOOL_RESULT_TYPES = {
    "web_search_tool_result": "web_search",
    "web_fetch_tool_result": "web_fetch",
    "code_execution_tool_result": "code_execution",
    "bash_code_execution_tool_result": "bash_code_execution",
    "text_editor_code_execution_tool_result": "text_editor_code_execution",
    "tool_search_tool_result": "tool_search",
}
from opentelemetry.util.genai.utils import decode_base64, image_from_url

if TYPE_CHECKING:
    from anthropic.types import (
        ContentBlock,
        ContentBlockParam,
        RawContentBlockDelta,
    )
    from anthropic.types.beta import (
        BetaContentBlock,
        BetaContentBlockParam,
        BetaRawContentBlockDelta,
        BetaRedactedThinkingBlock,
        BetaTextBlock,
        BetaThinkingBlock,
        BetaToolUseBlock,
    )
    from anthropic.types.beta import (
        BetaMessage as AnthropicBetaMessage,
    )
else:
    try:
        import anthropic.types.beta as _beta_types
    except (ImportError, AttributeError):
        _beta_types = None

    def _get_beta_type(name: str) -> type:
        cls = getattr(_beta_types, name, None)
        return cls if isinstance(cls, type) else type(name, (), {})

    AnthropicBetaMessage = _get_beta_type("BetaMessage")
    BetaRedactedThinkingBlock = _get_beta_type("BetaRedactedThinkingBlock")
    BetaTextBlock = _get_beta_type("BetaTextBlock")
    BetaThinkingBlock = _get_beta_type("BetaThinkingBlock")
    BetaToolUseBlock = _get_beta_type("BetaToolUseBlock")


__all__ = [
    "AnthropicBetaMessage",
    "convert_content_to_parts",
    "create_stream_block_state",
    "is_anthropic_async_stream",
    "is_anthropic_stream",
    "normalize_finish_reason",
    "stream_block_state_to_part",
    "update_stream_block_state",
]


def is_anthropic_stream(value: object) -> bool:
    """Whether ``value`` is a sync SDK ``Stream`` we can drive.

    Matched on shape rather than on ``anthropic._streaming.Stream``: its
    metaclass answers ``isinstance`` ``True`` only for the exact class, so the
    check would have to be duck-typed for subclasses anyway, and importing a
    private SDK module would make a rename break instrumentation at import time.
    """
    return (
        hasattr(value, "__next__")
        and callable(getattr(value, "close", None))
        and hasattr(value, "response")
    )


def is_anthropic_async_stream(value: object) -> bool:
    """Whether ``value`` is an async SDK ``AsyncStream`` we can drive.

    See ``is_anthropic_stream`` for why this is matched on shape.
    """
    return (
        hasattr(value, "__anext__")
        and callable(getattr(value, "close", None))
        and hasattr(value, "response")
    )


@dataclass
class StreamBlockState:
    type: str
    text_parts: list[str] = field(default_factory=list[str])
    tool_id: str | None = None
    tool_name: str = ""
    tool_input: dict[str, object] | None = None
    input_json_parts: list[str] = field(default_factory=list[str])
    thinking_parts: list[str] = field(default_factory=list[str])


def normalize_finish_reason(stop_reason: str | None) -> str | None:
    if stop_reason is None:
        return None
    normalized = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_call",
    }.get(stop_reason)
    return normalized or stop_reason


def _extract_base64_blob(
    source: object, modality: Modality | str
) -> MessagePart | None:
    """Convert an Anthropic base64 source to a GenAI message part.

    String data becomes a ``BlobPart``; file-backed data is dropped so it is
    never read.
    """
    if not isinstance(source, dict):
        return None
    source_dict = cast(dict[str, object], source)
    data = source_dict.get("data")
    if not isinstance(data, str):
        return None
    decoded = decode_base64(data)
    if decoded is None:
        return None
    media_type = source_dict.get("media_type")
    return BlobPart(
        mime_type=media_type if isinstance(media_type, str) else None,
        modality=modality,
        content=decoded,
    )


def _extract_image_source(source: object) -> MessagePart | None:
    """Convert an Anthropic image source into a GenAI message part."""
    if not isinstance(source, dict):
        return None
    source_dict = cast(dict[str, object], source)
    source_type = source_dict.get("type")
    if source_type == "base64":
        return _extract_base64_blob(source_dict, Modality.IMAGE)
    if source_type == "url":
        url = source_dict.get("url")
        if isinstance(url, str) and url:
            return image_from_url(url)
    if source_type == "file":
        return _extract_file_source(source_dict, Modality.IMAGE)
    return None


def _extract_file_source(
    source: Mapping[str, object], modality: Modality | str
) -> FilePart | None:
    file_id = source.get("file_id")
    if not isinstance(file_id, str) or not file_id:
        return None
    return FilePart(mime_type=None, modality=modality, file_id=file_id)


def _extract_document_source(source: object) -> list[MessagePart]:
    """Convert an Anthropic document source into GenAI message parts."""
    if not isinstance(source, dict):
        return []
    source_dict = cast(dict[str, object], source)
    source_type = source_dict.get("type")
    if source_type == "base64":
        part = _extract_base64_blob(source_dict, Modality.DOCUMENT)
        return [part] if part is not None else []
    if source_type == "url":
        url = source_dict.get("url")
        if isinstance(url, str) and url:
            media_type = source_dict.get("media_type")
            return [
                UriPart(
                    mime_type=media_type
                    if isinstance(media_type, str)
                    else None,
                    modality=Modality.DOCUMENT,
                    uri=url,
                )
            ]
        return []
    if source_type == "text":
        data = source_dict.get("data")
        if isinstance(data, str):
            media_type = source_dict.get("media_type")
            return [
                BlobPart(
                    mime_type=media_type
                    if isinstance(media_type, str)
                    else "text/plain",
                    modality=Modality.DOCUMENT,
                    content=data.encode(),
                )
            ]
        return []
    if source_type == "content":
        content = source_dict.get("content")
        if isinstance(content, str):
            return [TextPart(content=content)]
        # Dropped rather than consumed: the SDK still needs to read it.
        if isinstance(content, Iterator):
            return []
        if isinstance(content, Iterable):
            return convert_content_to_parts(
                cast("Iterable[ContentBlock | ContentBlockParam]", content)
            )
    if source_type == "file":
        part = _extract_file_source(source_dict, Modality.DOCUMENT)
        return [part] if part is not None else []
    return []


def _convert_document_block(block: Mapping[str, object]) -> list[MessagePart]:
    return _extract_document_source(block.get("source"))


def _convert_dict_block_to_part(
    block: Mapping[str, object],
) -> MessagePart | None:
    """Convert a request-param content block (TypedDict/dict) to a MessagePart."""
    block_type = block.get("type")

    if block_type == "text":
        text = block.get("text")
        return TextPart(content=str(text) if text is not None else "")

    if block_type == "tool_use":
        inp = block.get("input")
        return ToolCallRequestPart(
            arguments=inp if isinstance(inp, dict) else None,
            name=str(block.get("name", "")),
            id=str(block.get("id", "")),
        )

    if block_type == "server_tool_use":
        name = str(block.get("name", ""))
        server_tool_call = {
            key: value
            for key, value in block.items()
            if key not in ("id", "name", "type")
        }
        server_tool_call["type"] = name
        block_id = block.get("id")
        return ServerToolCallPart(
            name=name,
            server_tool_call=server_tool_call,
            id=str(block_id) if block_id is not None else None,
        )

    if block_type == "mcp_tool_use":
        mcp_tool_call: dict[str, Any] = {
            "type": block_type,
            "arguments": block.get("input"),
        }
        for key in ("caller", "server_name"):
            value = block.get(key)
            if value is not None:
                mcp_tool_call[key] = value
        return ServerToolCallPart(
            name=str(block.get("name", "")),
            server_tool_call=mcp_tool_call,
            id=str(block.get("id", "")),
        )

    if block_type == "tool_result":
        return ToolCallResponsePart(
            response=block.get("content"),
            id=str(block.get("tool_use_id", "")),
        )

    if isinstance(block_type, str) and (
        server_tool_name := _SERVER_TOOL_RESULT_TYPES.get(block_type)
    ):
        server_tool_call_response = {
            key: value
            for key, value in block.items()
            if key not in ("tool_use_id", "type")
        }
        server_tool_call_response["type"] = server_tool_name
        tool_use_id = block.get("tool_use_id")
        return ServerToolCallResponsePart(
            server_tool_call_response=server_tool_call_response,
            id=str(tool_use_id) if tool_use_id is not None else None,
        )

    if isinstance(block_type, str) and block_type.endswith("_tool_result"):
        return ServerToolCallResponsePart(
            server_tool_call_response={
                key: value
                for key, value in block.items()
                if key != "tool_use_id"
            },
            id=str(block.get("tool_use_id", "")),
        )

    if block_type in ("thinking", "redacted_thinking"):
        thinking = block.get("thinking") or block.get("data")
        return ReasoningPart(
            content=str(thinking) if thinking is not None else ""
        )

    if block_type == "image":
        return _extract_image_source(block.get("source"))

    if block_type == "document":
        parts = _convert_document_block(block)
        return parts[0] if parts else None

    if block_type in ("audio", "video", "file"):
        return _extract_base64_blob(block.get("source"), str(block_type))

    if block_type == "container_upload":
        file_id = block.get("file_id")
        if isinstance(file_id, str):
            return FilePart(
                mime_type=None,
                modality=Modality.DOCUMENT,
                file_id=file_id,
            )

    if block_type == "compaction":
        content = block.get("content")
        return CompactionPart(
            content=content if isinstance(content, str) else None
        )

    return None


def _convert_content_block_to_part(
    block: ContentBlock
    | ContentBlockParam
    | BetaContentBlock
    | BetaContentBlockParam,
) -> MessagePart | None:
    """Convert an Anthropic content block to a MessagePart."""
    if isinstance(block, Mapping):
        return _convert_dict_block_to_part(cast(Mapping[str, object], block))

    if isinstance(block, (TextBlock, BetaTextBlock)):
        return TextPart(content=block.text)

    if isinstance(block, (ToolUseBlock, BetaToolUseBlock)):
        return ToolCallRequestPart(
            arguments=block.input, name=block.name, id=block.id
        )

    if isinstance(block, ServerToolUseBlock):
        return _convert_dict_block_to_part(block.model_dump(exclude_none=True))

    if isinstance(
        block,
        (
            ThinkingBlock,
            RedactedThinkingBlock,
            BetaThinkingBlock,
            BetaRedactedThinkingBlock,
        ),
    ):
        content = (
            block.thinking
            if isinstance(block, (ThinkingBlock, BetaThinkingBlock))
            else block.data
        )
        return ReasoningPart(content=content)

    if getattr(block, "type", None) in _SERVER_TOOL_RESULT_TYPES:
        return _convert_dict_block_to_part(
            cast(Mapping[str, object], block.model_dump(exclude_none=True))
        )

    # Beta-only or unrecognized pydantic block types (e.g. MCP tool blocks,
    # compaction, container_upload) have no dedicated branch above; dump and
    # route them through the dict path instead of dropping them. Matches the
    # explicit branches above in excluding unset fields (e.g. ``caller``)
    # rather than leaking them into the recorded part.
    model_dump = getattr(block, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
        except TypeError:
            dumped = model_dump()
        if isinstance(dumped, Mapping):
            return _convert_dict_block_to_part(cast(Mapping[str, Any], dumped))

    return None


def convert_content_to_parts(
    content: str
    | Iterable[
        ContentBlock
        | ContentBlockParam
        | BetaContentBlock
        | BetaContentBlockParam
    ]
    | None,
) -> list[MessagePart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextPart(content=content)]
    parts: list[MessagePart] = []
    for item in content:
        if isinstance(item, Mapping):
            item_mapping = cast(Mapping[str, object], item)
            if item_mapping.get("type") == "document":
                parts.extend(_convert_document_block(item_mapping))
                continue
        part = _convert_content_block_to_part(item)
        if part is not None:
            parts.append(part)
    return parts


def create_stream_block_state(
    content_block: ContentBlock | BetaContentBlock,
) -> StreamBlockState:
    if content_block.type == "text":
        parts = [content_block.text] if content_block.text else []
        return StreamBlockState(type="text", text_parts=parts)

    if (
        content_block.type == "tool_use"
        or content_block.type == "server_tool_use"
    ):
        return StreamBlockState(
            type="tool_use",
            tool_id=content_block.id,
            tool_name=content_block.name,
            tool_input=content_block.input,
        )

    if content_block.type == "thinking":
        parts = [content_block.thinking] if content_block.thinking else []
        return StreamBlockState(type="thinking", thinking_parts=parts)

    if content_block.type == "redacted_thinking":
        return StreamBlockState(type="redacted_thinking")

    return StreamBlockState(type=content_block.type)


def update_stream_block_state(
    state: StreamBlockState,
    delta: RawContentBlockDelta | BetaRawContentBlockDelta,
) -> None:
    if delta.type == "text_delta":
        state.type = "text"
        if delta.text:
            state.text_parts.append(delta.text)
    elif delta.type == "input_json_delta":
        state.type = "tool_use"
        if delta.partial_json:
            state.input_json_parts.append(delta.partial_json)
    elif delta.type == "thinking_delta":
        state.type = "thinking"
        if delta.thinking:
            state.thinking_parts.append(delta.thinking)


def stream_block_state_to_part(state: StreamBlockState) -> MessagePart | None:
    if state.type == "text":
        return TextPart(content="".join(state.text_parts))

    if state.type == "tool_use":
        arguments: str | dict[str, object] | None = state.tool_input
        if state.input_json_parts:
            input_json = "".join(state.input_json_parts)
            try:
                arguments = json.loads(input_json)
            except ValueError:
                arguments = input_json
        return ToolCallRequestPart(
            arguments=arguments,
            name=state.tool_name,
            id=state.tool_id,
        )

    if state.type in ("thinking", "redacted_thinking"):
        return ReasoningPart(content="".join(state.thinking_parts))

    return None
