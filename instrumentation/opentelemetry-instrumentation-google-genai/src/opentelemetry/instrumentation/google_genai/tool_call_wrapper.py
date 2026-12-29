# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    ParamSpec,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)

from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.utils import (
    bind_arguments,
    object_to_any_value,
)

if TYPE_CHECKING:
    from google.genai.types import Tool, ToolDict, ToolUnion

ToolFunction = Callable[..., Any]
ToolStartHook = Callable[[], AbstractContextManager[None]]
ToolInput: TypeAlias = "None | ToolFunction | Tool | ToolDict | ToolUnion | Sequence[ToolInput] | Mapping[str, ToolInput]"
_P = ParamSpec("_P")
_R = TypeVar("_R")
_ToolInputT = TypeVar("_ToolInputT", bound="ToolInput")


def _wrap_tool_function(
    tool_function: ToolFunction,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> ToolFunction:
    if inspect.iscoroutinefunction(tool_function):

        @functools.wraps(tool_function)
        async def async_wrapped_function(
            *args: object, **kwargs: object
        ) -> Any:
            with (
                on_tool_start()
                if on_tool_start is not None
                else nullcontext(),
                telemetry_handler.tool(
                    tool_function.__name__,
                    tool_type="function",
                    _attach_to_context=False,
                ) as tool_invocation,
            ):
                tool_invocation.tool_description = tool_function.__doc__
                # Snapshot before the call: the tool may mutate its inputs.
                if tool_invocation.should_capture_content:
                    tool_invocation.arguments = object_to_any_value(
                        bind_arguments(tool_function, args, kwargs)
                    )
                result = await tool_function(*args, **kwargs)
                if tool_invocation.should_capture_content:
                    tool_invocation.tool_result = object_to_any_value(result)
            return result

        return async_wrapped_function
    else:

        @functools.wraps(tool_function)
        def wrapped_function(*args: object, **kwargs: object) -> Any:
            with (
                on_tool_start()
                if on_tool_start is not None
                else nullcontext(),
                telemetry_handler.tool(
                    tool_function.__name__,
                    tool_type="function",
                    _attach_to_context=False,
                ) as tool_invocation,
            ):
                tool_invocation.tool_description = tool_function.__doc__
                # Snapshot before the call: the tool may mutate its inputs.
                if tool_invocation.should_capture_content:
                    tool_invocation.arguments = object_to_any_value(
                        bind_arguments(tool_function, args, kwargs)
                    )
                result = tool_function(*args, **kwargs)
                if tool_invocation.should_capture_content:
                    tool_invocation.tool_result = object_to_any_value(result)
            return result

    return wrapped_function


@overload
def wrapped_tool(
    tool_or_tools: None,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> None: ...


@overload
def wrapped_tool(
    tool_or_tools: Callable[_P, _R],
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> Callable[_P, _R]: ...


@overload
def wrapped_tool(
    tool_or_tools: Tool,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> Tool: ...


@overload
def wrapped_tool(
    tool_or_tools: ToolDict,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> ToolDict: ...


@overload
def wrapped_tool(
    tool_or_tools: ToolUnion,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> ToolUnion: ...


@overload
def wrapped_tool(
    tool_or_tools: list[_ToolInputT],
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> list[ToolInput]: ...


@overload
def wrapped_tool(
    tool_or_tools: dict[str, _ToolInputT],
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> dict[str, ToolInput]: ...


@overload
def wrapped_tool(
    tool_or_tools: ToolInput,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> ToolInput: ...


def wrapped_tool(
    tool_or_tools: ToolInput,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> ToolInput:
    if tool_or_tools is None:
        return None
    if isinstance(tool_or_tools, list):
        return [
            wrapped_tool(tool, telemetry_handler, on_tool_start=on_tool_start)
            for tool in cast("list[ToolInput]", tool_or_tools)
        ]
    if isinstance(tool_or_tools, dict):
        return {
            key: wrapped_tool(
                tool,
                telemetry_handler,
                on_tool_start=on_tool_start,
            )
            for (key, tool) in cast(
                "dict[str, ToolInput]", tool_or_tools
            ).items()
        }
    if callable(tool_or_tools):
        return _wrap_tool_function(
            tool_or_tools, telemetry_handler, on_tool_start=on_tool_start
        )
    return tool_or_tools
