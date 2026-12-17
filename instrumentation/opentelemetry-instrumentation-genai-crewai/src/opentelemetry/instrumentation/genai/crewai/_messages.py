# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert CrewAI tasks, messages, tools, and results to util-genai types."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from crewai.lite_agent_output import LiteAgentOutput
from crewai.tools.base_tool import BaseTool
from crewai.tools.structured_tool import CrewStructuredTool
from crewai.utilities.string_utils import sanitize_tool_name
from pydantic import BaseModel
from pydantic.errors import PydanticUserError

from opentelemetry.util.genai.types import (
    BlobPart,
    FilePart,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    Role,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import (
    decode_base64,
    image_from_url,
    object_to_any_value,
    tool_arguments_to_any_value,
)

if TYPE_CHECKING:
    from crewai.task import Task
    from crewai.utilities.types import LLMMessage

_logger = logging.getLogger(__name__)

CrewAITool = BaseTool | CrewStructuredTool


def tool_name(tool: CrewAITool) -> str:
    return sanitize_tool_name(tool.name)


def tool_description(tool: CrewAITool) -> str | None:
    description = tool.description
    if description.startswith("Tool Name: "):
        _, marker, authored = description.partition("\nTool Description: ")
        if marker:
            description = authored
    return description or None


def tool_definitions(tools: Iterable[CrewAITool]) -> list[ToolDefinition]:
    return [
        FunctionToolDefinition(
            name=tool_name(tool),
            description=tool_description(tool),
            parameters=_tool_parameters(tool),
        )
        for tool in tools
    ]


def _tool_parameters(tool: CrewAITool) -> dict[str, Any] | None:
    schema = tool.args_schema
    if schema is None:
        return None
    try:
        return schema.model_json_schema()
    except PydanticUserError:
        _logger.debug(
            "Cannot build a JSON schema for CrewAI tool %r", tool.name
        )
        return None


def task_to_input_messages(
    task: Task, context: str | None
) -> list[InputMessage]:
    parts: list[MessagePart] = [TextPart(content=task.description)]
    if task.expected_output:
        parts.append(TextPart(content=task.expected_output))
    if context:
        parts.append(TextPart(content=context))
    return [InputMessage(role=Role.USER.value, parts=parts)]


def kickoff_messages_to_input_messages(
    messages: str | Sequence[LLMMessage],
) -> list[InputMessage]:
    if isinstance(messages, str):
        return [
            InputMessage(
                role=Role.USER.value, parts=[TextPart(content=messages)]
            )
        ]
    result: list[InputMessage] = []
    for message in messages:
        converted = _to_input_message(message)
        if converted is not None:
            result.append(converted)
    return result


def _to_input_message(message: object) -> InputMessage | None:
    mapping = _mapping(message)
    if mapping is None:
        return None
    role = _str(mapping.get("role"))
    if role is None:
        return None
    content = mapping.get("content")
    if role == Role.TOOL.value:
        return InputMessage(
            role=role,
            parts=[
                ToolCallResponsePart(
                    response=object_to_any_value(content),
                    id=_str(mapping.get("tool_call_id")),
                )
            ],
        )
    parts = _content_parts(content)
    tool_calls = _sequence(mapping.get("tool_calls"))
    if tool_calls is not None:
        for tool_call in tool_calls:
            tool_call_mapping = _mapping(tool_call)
            if tool_call_mapping is not None:
                part = _tool_call_part(tool_call_mapping)
                if part is not None:
                    parts.append(part)
    return InputMessage(role=role, parts=parts, name=_str(mapping.get("name")))


def _mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value)
    return None


def _sequence(value: object) -> Sequence[object] | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return cast("Sequence[object]", value)
    return None


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _tool_call_part(tool_call: Mapping[str, object]) -> MessagePart | None:
    function = _mapping(tool_call.get("function"))
    if function is None:
        return None
    return ToolCallRequestPart(
        arguments=tool_arguments_to_any_value(function.get("arguments")),
        name=_str(function.get("name")) or "",
        id=_str(tool_call.get("id")),
    )


def _content_parts(content: object) -> list[MessagePart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextPart(content=content)]
    blocks = _sequence(content)
    if blocks is None:
        return []
    parts: list[MessagePart] = []
    for block in blocks:
        block_mapping = _mapping(block)
        if block_mapping is not None:
            part = _content_block_part(block_mapping)
            if part is not None:
                parts.append(part)
    return parts


def _content_block_part(block: Mapping[str, object]) -> MessagePart | None:
    block_type = block.get("type")
    if block_type == "text":
        text = _str(block.get("text"))
        return TextPart(content=text) if text is not None else None
    if block_type == "image_url":
        image_url = block.get("image_url")
        image_url_mapping = _mapping(image_url)
        url = _str(
            image_url_mapping.get("url")
            if image_url_mapping is not None
            else image_url
        )
        return image_from_url(url) if url is not None else None
    if block_type == "input_audio":
        audio = _mapping(block.get("input_audio"))
        data = _str(audio.get("data")) if audio is not None else None
        decoded = decode_base64(data) if data is not None else None
        if audio is None or decoded is None:
            return None
        audio_format = _str(audio.get("format"))
        return BlobPart(
            mime_type=f"audio/{audio_format}" if audio_format else None,
            modality=Modality.AUDIO,
            content=decoded,
        )
    if block_type == "file":
        file = _mapping(block.get("file"))
        if file is None:
            return None
        file_id = _str(file.get("file_id"))
        if file_id is not None:
            return FilePart(
                mime_type=None, modality=Modality.DOCUMENT, file_id=file_id
            )
        file_data = _str(file.get("file_data"))
        if file_data is not None:
            return image_from_url(file_data, modality=Modality.DOCUMENT)
        return None
    _logger.debug("Unsupported CrewAI content block type %r", block_type)
    return None


def agent_output_to_output_messages(result: object) -> list[OutputMessage]:
    raw = result.raw if isinstance(result, LiteAgentOutput) else result
    if raw is None:
        return []
    if isinstance(raw, BaseModel):
        text = raw.model_dump_json()
    elif isinstance(raw, str):
        text = raw
    else:
        text = str(raw)
    return [
        OutputMessage(
            role=Role.ASSISTANT.value, parts=[TextPart(content=text)]
        )
    ]
