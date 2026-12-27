# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for qwen-agent methods.

- ``Agent.run()`` -> ``invoke_agent`` spans. ``Agent.run()`` returns a
  generator that yields the (growing) response message list; the span stays
  open until the caller drains the generator. ``Agent.run_nonstream()`` is
  not wrapped separately — it calls ``run()`` internally, so a single
  ``invoke_agent`` span is produced by this wrapper.
- ``BaseChatModel._chat()`` (including ``qwen-agent`` retries) and
  ``BaseChatModel.raw_chat()`` (when available, for ``use_raw_api=True``) ->
  counts inference calls on the active ``invoke_agent`` invocation without
  creating LLM spans.
- ``Agent._call_tool()`` -> ``execute_tool`` spans and tool call counts on the
  active ``invoke_agent`` invocation.

LLM call spans (``chat``) are intentionally not emitted here: the underlying
model client library (e.g. the OpenAI SDK) has its own instrumentation, and
emitting spans from ``BaseChatModel`` as well would produce duplicate LLM spans
when both are enabled.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from qwen_agent.agent import Agent

_ACTIVE_AGENT_KEY = create_key("opentelemetry.genai.qwen_agent.active_agent")


@dataclass
class _ActiveAgentRef:
    """Mutable holder bound into an agent span's context."""

    agent: Agent
    inference_calls: int = 0
    tool_calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class _AgentRunStreamWrapper(SyncStreamWrapper[Any]):
    """Wraps the generator returned by ``Agent.run()``.

    Each yielded item is the (growing) response message list; the last item
    contains the full run output.
    """

    def __init__(
        self,
        stream: Any,
        invocation: LocalAgentInvocation,
        agent_ref: _ActiveAgentRef,
        capture_content: bool,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_agent_invocation = invocation
        self._self_agent_ref = agent_ref
        self._self_capture_content = capture_content
        self._self_last_response: Any = None

    def _apply_call_counts(self) -> None:
        with self._self_agent_ref.lock:
            inference_calls = self._self_agent_ref.inference_calls
            tool_calls = self._self_agent_ref.tool_calls
        if inference_calls or tool_calls:
            self._self_agent_invocation.inference_calls = inference_calls
            self._self_agent_invocation.tool_calls = tool_calls

    def _process_chunk(self, chunk: Any) -> None:
        self._self_last_response = chunk

    def _on_stream_end(self) -> None:
        if self._self_capture_content and self._self_last_response:
            self._self_agent_invocation.output_messages = (
                convert_to_final_output_messages(self._self_last_response)
            )
        self._apply_call_counts()
        self._self_agent_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._apply_call_counts()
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
    # Both counts stay unset when neither a model call nor a _call_tool() call
    # is observed (e.g. delegation-only agents such as ArticleAgent), so those
    # agents do not report misleading zeros. Otherwise both are recorded.
    return _AgentRunStreamWrapper(
        result, invocation, ref, handler.should_capture_content()
    )


def wrap_llm_chat(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Wrapper for ``BaseChatModel._chat()`` / ``raw_chat()`` counting inference calls."""
    ref = get_value(_ACTIVE_AGENT_KEY)
    if isinstance(ref, _ActiveAgentRef) and ref.agent.llm is instance:
        with ref.lock:
            ref.inference_calls += 1
    return wrapped(*args, **kwargs)


def wrap_agent_call_tool(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    handler: TelemetryHandler,
) -> Any:
    """Wrapper for ``Agent._call_tool()`` producing an ``execute_tool`` span."""
    ref = get_value(_ACTIVE_AGENT_KEY)
    if isinstance(ref, _ActiveAgentRef) and ref.agent is instance:
        with ref.lock:
            ref.tool_calls += 1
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
