# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    ToolDefinition,
)

if TYPE_CHECKING:
    from openai.types.responses import Tool


def get_tool_definitions(tools: Sequence[Tool]) -> list[ToolDefinition]:
    """Map Responses API ``Response.tools`` entries onto tool definitions."""
    definitions: list[ToolDefinition] = []
    for tool in tools:
        if tool.type == "function":
            definitions.append(
                FunctionToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.parameters,
                )
            )
            continue
        if tool.type == "mcp":
            name = tool.server_label
        elif tool.type == "custom" or tool.type == "namespace":
            name = tool.name
        else:
            name = tool.type
        definitions.append(GenericToolDefinition(name=name, type=tool.type))
    return definitions


class TurnTools(NamedTuple):
    """A turn's tools: the definitions we record, plus the names each
    namespace or MCP server makes available (recorded only as one name)."""

    definitions: list[ToolDefinition]
    available: list[tuple[str, ...] | None]


def get_turn_tools(tools: Sequence[Tool]) -> TurnTools:
    return TurnTools(
        get_tool_definitions(tools), [_available_tools(t) for t in tools]
    )


def _available_tools(tool: Tool) -> tuple[str, ...] | None:
    if tool.type == "namespace":
        return tuple(member.name for member in tool.tools)
    if tool.type != "mcp" or tool.allowed_tools is None:
        return None
    allowed = tool.allowed_tools
    if isinstance(allowed, list):
        return tuple(allowed)
    names = tuple(allowed.tool_names or ())
    return (*names, "<read_only>") if allowed.read_only else names
