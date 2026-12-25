# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast, overload

from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.utils import (
    bind_arguments,
    object_to_any_value,
)

if TYPE_CHECKING:
    from google.genai.types import Tool, ToolDict

ToolFunction = Callable[..., Any]
ToolStartHook = Callable[[], AbstractContextManager[None]]
_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")
_K = TypeVar("_K")
_V = TypeVar("_V")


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
    tool_or_tools: list[_T],
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> list[_T]: ...


@overload
def wrapped_tool(
    tool_or_tools: dict[_K, _V],
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> dict[_K, _V]: ...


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


def wrapped_tool(
    tool_or_tools: Any,
    telemetry_handler: TelemetryHandler,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> Any:
    if tool_or_tools is None:
        return None
    if isinstance(tool_or_tools, list):
        wrapped_list: list[Any] = [
            wrapped_tool(tool, telemetry_handler, on_tool_start=on_tool_start)
            for tool in cast(list[Any], tool_or_tools)
        ]
        return wrapped_list
    if isinstance(tool_or_tools, dict):
        wrapped_dict: dict[Any, Any] = {
            key: wrapped_tool(
                tool, telemetry_handler, on_tool_start=on_tool_start
            )
            for (key, tool) in cast(dict[Any, Any], tool_or_tools).items()
        }
        return wrapped_dict
    if callable(tool_or_tools):
        return _wrap_tool_function(
            tool_or_tools, telemetry_handler, on_tool_start=on_tool_start
        )
    return tool_or_tools
