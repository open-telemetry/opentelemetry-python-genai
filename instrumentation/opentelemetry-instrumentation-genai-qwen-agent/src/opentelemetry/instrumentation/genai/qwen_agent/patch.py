# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for qwen-agent methods.

- ``Agent.run()`` -> ``invoke_agent`` spans. ``Agent.run()`` returns a
  generator that yields the (growing) response message list; the span stays
  open until the caller drains the generator. ``Agent.run_nonstream()`` is
  not wrapped separately — it calls ``run()`` internally, so a single
  ``invoke_agent`` span is produced by this wrapper.
- ``Agent._call_tool()`` -> ``execute_tool`` spans.

LLM calls made by the agent are intentionally not instrumented here: the
underlying model client library (e.g. the OpenAI SDK) has its own
instrumentation, and wrapping ``BaseChatModel.chat()`` as well would emit
duplicate LLM spans when both are enabled.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.context import create_key, get_value, set_value
from opentelemetry.instrumentation.genai.qwen_agent.utils import (
    convert_to_final_output_messages,
    create_agent_invocation,
    find_tool_call_id,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import LocalAgentInvocation
from opentelemetry.util.genai.stream import SyncStreamWrapper
from opentelemetry.util.genai.utils import (
    bind_arguments,
    get_argument,
    object_to_any_value,
    tool_arguments_to_any_value,
)

_ACTIVE_AGENT_KEY = create_key("opentelemetry.genai.qwen_agent.active_agent")


@dataclass
class _ActiveAgentRef:
    """Mutable holder bound into an agent span's context before creation."""

    agent: object
    invocation: LocalAgentInvocation | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _record_agent_call(instance: object, *, is_tool: bool) -> None:
    ref = get_value(_ACTIVE_AGENT_KEY)
    if not (isinstance(ref, _ActiveAgentRef) and ref.agent is instance):
        return
    with ref.lock:
        agent_invocation = ref.invocation
        if agent_invocation is None:
            return
        if is_tool:
            agent_invocation.tool_calls = (
                agent_invocation.tool_calls or 0
            ) + 1
            if agent_invocation.inference_calls is None:
                agent_invocation.inference_calls = 0
        else:
            agent_invocation.inference_calls = (
                agent_invocation.inference_calls or 0
            ) + 1
            if agent_invocation.tool_calls is None:
                agent_invocation.tool_calls = 0


class _AgentRunStreamWrapper(SyncStreamWrapper[Any]):
    """Wraps the generator returned by ``Agent.run()``.

    Each yielded item is the (growing) response message list; the last item
    contains the full run output.
    """

    def __init__(
        self,
        stream: Any,
        invocation: LocalAgentInvocation,
        capture_content: bool,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_agent_invocation = invocation
        self._self_capture_content = capture_content
        self._self_last_response: Any = None

    def _process_chunk(self, chunk: Any) -> None:
        self._self_last_response = chunk

    def _on_stream_end(self) -> None:
        if self._self_capture_content and self._self_last_response:
            self._self_agent_invocation.output_messages = (
                convert_to_final_output_messages(self._self_last_response)
            )
        self._self_agent_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_agent_invocation.fail(error)


def wrap_agent_run(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    handler: TelemetryHandler,
) -> Any:
    """Wrapper for ``Agent.run()`` producing an ``invoke_agent`` span."""
    # Agent.run() is a generator function; calling it never raises.
    result = wrapped(*args, **kwargs)
    messages: Any = get_argument("messages", wrapped, args, kwargs, default=[])
    ref = _ActiveAgentRef(agent=instance)
    invocation = create_agent_invocation(
        handler,
        instance,
        messages,
        context=set_value(_ACTIVE_AGENT_KEY, ref),
    )
    # Leave inference_calls and tool_calls unset until this agent invokes
    # _call_llm() or _call_tool() so delegation-only agents (e.g. ArticleAgent)
    # and agents that invoke tools directly bypassing _call_tool() (e.g. Memory)
    # omit the metrics instead of reporting misleading zeros.
    ref.invocation = invocation
    return _AgentRunStreamWrapper(
        result, invocation, handler.should_capture_content()
    )


def wrap_agent_call_llm(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Wrapper for ``Agent._call_llm()`` counting inference calls on the active agent."""
    _record_agent_call(instance, is_tool=False)
    return wrapped(*args, **kwargs)


def wrap_agent_call_tool(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    handler: TelemetryHandler,
) -> Any:
    """Wrapper for ``Agent._call_tool()`` producing an ``execute_tool`` span."""
    _record_agent_call(instance, is_tool=True)
    bound = bind_arguments(wrapped, args, kwargs)
    tool_name = str(bound.get("tool_name") or "")
    tool_args: Any = bound.get("tool_args")
    tool = getattr(instance, "function_map", {}).get(tool_name)

    invocation = handler.tool(
        tool_name,
        tool_type="function",
        _attach_to_context=False,
    )
    messages_arg: Any = kwargs.get("messages") or bound.get("messages")
    invocation.tool_call_id = find_tool_call_id(messages_arg, tool_name)
    invocation.tool_description = getattr(tool, "description", None)
    if invocation.should_capture_content:
        invocation.arguments = tool_arguments_to_any_value(tool_args)

    with invocation:
        result = wrapped(*args, **kwargs)
        if invocation.should_capture_content:
            invocation.tool_result = object_to_any_value(result)
    return result
