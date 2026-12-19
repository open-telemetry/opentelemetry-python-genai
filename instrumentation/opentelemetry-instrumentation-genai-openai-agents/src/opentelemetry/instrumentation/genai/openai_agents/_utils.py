# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from openai.types.responses.tool import McpAllowedToolsMcpToolFilter

from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    ToolDefinition,
)

if TYPE_CHECKING:
    from openai.types.responses import Tool
    from openai.types.responses.namespace_tool import Tool as NamespaceMember


def get_tool_definitions(
    tools: Sequence[Tool | NamespaceMember],
) -> list[ToolDefinition]:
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
    """A turn's tools: the definitions we record, plus what each namespace
    or MCP server makes available (recorded only as one name)."""

    definitions: list[ToolDefinition]
    available: list[list[ToolDefinition] | McpAllowedToolsMcpToolFilter | None]


def get_turn_tools(tools: Sequence[Tool]) -> TurnTools:
    return TurnTools(
        get_tool_definitions(tools), [_available_tools(t) for t in tools]
    )


def _available_tools(
    tool: Tool,
) -> list[ToolDefinition] | McpAllowedToolsMcpToolFilter | None:
    if tool.type == "namespace":
        return get_tool_definitions(tool.tools)
    if tool.type == "mcp":
        if isinstance(tool.allowed_tools, list):
            return McpAllowedToolsMcpToolFilter(tool_names=tool.allowed_tools)
        return tool.allowed_tools
    return None
