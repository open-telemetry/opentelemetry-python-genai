# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import TypeAlias
from uuid import UUID

from opentelemetry.context import Context
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
    WorkflowInvocation,
)

__all__ = [
    "_DeferredChatModelStart",
    "_InvocationManager",
    "_PromptContext",
    "_defer_chat_model_start",
]


@dataclass(slots=True)
class _DeferredChatModelStart:
    invocations: _InvocationManager
    run_ids: list[UUID] = field(default_factory=lambda: list[UUID]())


_defer_chat_model_start: ContextVar[_DeferredChatModelStart | None] = (
    ContextVar("otel_langchain_defer_chat_model_start", default=None)
)

_AnyInvocation: TypeAlias = (
    InferenceInvocation
    | ToolInvocation
    | WorkflowInvocation
    | LocalAgentInvocation
    | RetrievalInvocation
)


@dataclass(frozen=True)
class _PromptContext:
    name: str | None
    variables: Mapping[str, object]


@dataclass
class _InvocationState:
    invocation: _AnyInvocation | None
    children: list[UUID] = field(default_factory=lambda: list())
    parent_run_id: UUID | None = None
    ended: bool = False
    agent_name: str | None = None
    prompt_context: _PromptContext | None = None
    pending_prompt_contexts: list[_PromptContext] = field(
        default_factory=lambda: list[_PromptContext]()
    )
    starter: Callable[[], InferenceInvocation] | None = None


class _InvocationManager:
    def __init__(self) -> None:
        # Map from run_id -> _InvocationState, to keep track of invocations and parent/child relationships
        # TODO: TTL cache to avoid memory leaks in long-running processes.
        self._invocations: dict[UUID, _InvocationState] = {}
        self._call_count_lock = Lock()

    def add_invocation_state(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        invocation: _AnyInvocation | None,
        agent_name: str | None = None,
    ) -> None:
        invocation_state = _InvocationState(
            invocation=invocation,
            agent_name=agent_name,
        )

        invocation_state.parent_run_id = parent_run_id
        if parent_run_id is not None and parent_run_id in self._invocations:
            parent_invocation_state = self._invocations[parent_run_id]
            parent_invocation_state.children.append(run_id)

        self._invocations[run_id] = invocation_state

    def add_pending_invocation(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        starter: Callable[[], InferenceInvocation],
    ) -> None:
        self.add_invocation_state(
            run_id=run_id,
            parent_run_id=parent_run_id,
            invocation=None,
        )
        self._invocations[run_id].starter = starter

    def has_pending_invocation(self, run_id: UUID) -> bool:
        state = self._invocations.get(run_id)
        return state is not None and state.starter is not None

    def start_pending_invocation(
        self, run_id: UUID
    ) -> InferenceInvocation | None:
        state = self._invocations.get(run_id)
        if state is None or state.starter is None:
            return None
        starter = state.starter
        state.starter = None
        invocation = starter()
        state.invocation = invocation
        return invocation

    def discard_pending_invocation(self, run_id: UUID) -> None:
        state = self._invocations.get(run_id)
        if state is None or state.invocation is not None:
            return
        state.starter = None
        self.delete_invocation_state(run_id)

    def get_invocation(self, run_id: UUID) -> _AnyInvocation | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.invocation if invocation_state else None

    def get_agent_name(self, run_id: UUID) -> str | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.agent_name if invocation_state else None

    def get_parent_run_id(self, run_id: UUID) -> UUID | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.parent_run_id if invocation_state else None

    def get_parent_context(self, parent_run_id: UUID | None) -> Context | None:
        current = parent_run_id
        while current is not None:
            invocation = self.get_invocation(current)
            if invocation is not None:
                return invocation.context
            current = self.get_parent_run_id(current)
        return None

    def record_agent_call(
        self, parent_run_id: UUID | None, *, tool_call: bool = False
    ) -> None:
        with self._call_count_lock:
            current = parent_run_id
            while current is not None:
                invocation = self.get_invocation(current)
                if isinstance(invocation, LocalAgentInvocation):
                    if tool_call:
                        if invocation.tool_calls is not None:
                            invocation.tool_calls += 1
                    elif invocation.inference_calls is not None:
                        invocation.inference_calls += 1
                    return
                if isinstance(
                    invocation,
                    (InferenceInvocation, ToolInvocation, RetrievalInvocation),
                ):
                    return
                current = self.get_parent_run_id(current)

    def set_prompt_context(
        self, run_id: UUID, prompt_context: _PromptContext
    ) -> None:
        invocation_state = self._invocations.get(run_id)
        if invocation_state is not None:
            invocation_state.prompt_context = prompt_context

    def publish_prompt_context(self, run_id: UUID) -> None:
        invocation_state = self._invocations.get(run_id)
        if invocation_state is None or invocation_state.prompt_context is None:
            return
        parent_run_id = invocation_state.parent_run_id
        parent_state = (
            self._invocations.get(parent_run_id)
            if parent_run_id is not None
            else None
        )
        if parent_state is not None:
            parent_state.pending_prompt_contexts.append(
                invocation_state.prompt_context
            )
        invocation_state.prompt_context = None

    def consume_prompt_context(
        self, parent_run_id: UUID | None
    ) -> _PromptContext | None:
        current_run_id = parent_run_id
        while current_run_id is not None:
            invocation_state = self._invocations.get(current_run_id)
            if invocation_state is None:
                return None
            if invocation_state.pending_prompt_contexts:
                prompt_context = invocation_state.pending_prompt_contexts[-1]
                invocation_state.pending_prompt_contexts.clear()
                return prompt_context
            current_run_id = invocation_state.parent_run_id
        return None

    def delete_invocation_state(self, run_id: UUID) -> None:
        invocation_state = self._invocations.get(run_id)
        if not invocation_state:
            return

        invocation_state.ended = True

        # Defer removal if any children are still live, so upward traversal
        # via _find_agent_context can still walk through this node.
        if any(c in self._invocations for c in invocation_state.children):
            return

        self._invocations.pop(run_id, None)

        # Propagate cleanup upward: if the parent has already ended and has no
        # more live children, it can now be removed too.
        if invocation_state.parent_run_id:
            parent_state = self._invocations.get(
                invocation_state.parent_run_id
            )
            if parent_state is not None and parent_state.ended:
                self.delete_invocation_state(invocation_state.parent_run_id)
