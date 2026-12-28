# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import TypeAlias, TypeGuard
from uuid import UUID

from langchain_core.outputs import ChatGenerationChunk

from opentelemetry.context import Context
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
)

__all__ = ["_InvocationManager", "_PromptContext", "_is_agent"]

_AnyInvocation: TypeAlias = (
    InferenceInvocation
    | ToolInvocation
    | LocalAgentInvocation
    | RetrievalInvocation
)
_INVOKE_WORKFLOW = GenAI.GenAiOperationNameValues.INVOKE_WORKFLOW.value


def _is_agent(
    invocation: _AnyInvocation | None,
) -> TypeGuard[LocalAgentInvocation]:
    return (
        isinstance(invocation, LocalAgentInvocation)
        and invocation.operation_name != _INVOKE_WORKFLOW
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
    usage_recorded: bool = False
    agent_name: str | None = None
    prompt_context: _PromptContext | None = None
    pending_prompt_contexts: list[_PromptContext] = field(
        default_factory=lambda: list[_PromptContext]()
    )
    accumulated_chunk: ChatGenerationChunk | None = None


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

    def get_invocation(self, run_id: UUID) -> _AnyInvocation | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.invocation if invocation_state else None

    def get_agent_name(self, run_id: UUID) -> str | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.agent_name if invocation_state else None

    def get_parent_run_id(self, run_id: UUID) -> UUID | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.parent_run_id if invocation_state else None

    def add_stream_chunk(
        self, run_id: UUID, chunk: ChatGenerationChunk
    ) -> None:
        invocation_state = self._invocations.get(run_id)
        if invocation_state is None:
            return
        invocation_state.accumulated_chunk = (
            chunk
            if invocation_state.accumulated_chunk is None
            else invocation_state.accumulated_chunk + chunk
        )

    def get_stream_chunk(self, run_id: UUID) -> ChatGenerationChunk | None:
        invocation_state = self._invocations.get(run_id)
        return invocation_state.accumulated_chunk if invocation_state else None

    def get_parent_context(self, parent_run_id: UUID | None) -> Context | None:
        current = parent_run_id
        while current is not None:
            invocation = self.get_invocation(current)
            if invocation is not None:
                return invocation.context
            current = self.get_parent_run_id(current)
        return None

    def _find_enclosing_agent(
        self, parent_run_id: UUID | None
    ) -> LocalAgentInvocation | None:
        current = parent_run_id
        while current is not None:
            invocation = self.get_invocation(current)
            if _is_agent(invocation):
                return invocation
            if isinstance(
                invocation,
                (InferenceInvocation, ToolInvocation, RetrievalInvocation),
            ):
                return None
            current = self.get_parent_run_id(current)
        return None

    def record_agent_call(
        self, parent_run_id: UUID | None, *, tool_call: bool = False
    ) -> None:
        with self._call_count_lock:
            invocation = self._find_enclosing_agent(parent_run_id)
            if invocation is None:
                return
            if tool_call:
                if invocation.tool_calls is not None:
                    invocation.tool_calls += 1
            elif invocation.inference_calls is not None:
                invocation.inference_calls += 1

    def record_inference_usage_for_agent(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        if input_tokens is None and output_tokens is None:
            return
        with self._call_count_lock:
            state = self._invocations.get(run_id)
            if state is not None:
                if state.usage_recorded:
                    return
                state.usage_recorded = True
            invocation = self._find_enclosing_agent(parent_run_id)
            if invocation is None or invocation.inference_calls is None:
                return
            if isinstance(input_tokens, int) and not isinstance(
                input_tokens, bool
            ):
                prev_in = (
                    invocation.input_tokens
                    if isinstance(invocation.input_tokens, int)
                    and not isinstance(invocation.input_tokens, bool)
                    else 0
                )
                invocation.input_tokens = prev_in + input_tokens
            if isinstance(output_tokens, int) and not isinstance(
                output_tokens, bool
            ):
                prev_out = (
                    invocation.output_tokens
                    if isinstance(invocation.output_tokens, int)
                    and not isinstance(invocation.output_tokens, bool)
                    else 0
                )
                invocation.output_tokens = prev_out + output_tokens

    def pending_agent_inferences(
        self, agent_run_id: UUID
    ) -> list[tuple[UUID, InferenceInvocation, ChatGenerationChunk | None]]:
        """Return unrecorded descendant inference states directly owned by an agent."""
        with self._call_count_lock:
            root = self._invocations.get(agent_run_id)
            if root is None:
                return []
            result: list[
                tuple[UUID, InferenceInvocation, ChatGenerationChunk | None]
            ] = []
            stack = list(reversed(root.children))
            while stack:
                child_id = stack.pop()
                child_state = self._invocations.get(child_id)
                if child_state is None:
                    continue
                inv = child_state.invocation
                if isinstance(inv, InferenceInvocation):
                    if not child_state.usage_recorded:
                        result.append(
                            (child_id, inv, child_state.accumulated_chunk)
                        )
                    continue
                if isinstance(
                    inv,
                    (
                        LocalAgentInvocation,
                        ToolInvocation,
                        RetrievalInvocation,
                    ),
                ):
                    continue
                stack.extend(reversed(child_state.children))
            return result

    def record_agent_usage(
        self,
        parent_run_id: UUID | None,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        if input_tokens is None and output_tokens is None:
            return
        with self._call_count_lock:
            invocation = self._find_enclosing_agent(parent_run_id)
            if invocation is None or invocation.inference_calls is None:
                return
            if isinstance(input_tokens, int) and not isinstance(
                input_tokens, bool
            ):
                prev_in = (
                    invocation.input_tokens
                    if isinstance(invocation.input_tokens, int)
                    and not isinstance(invocation.input_tokens, bool)
                    else 0
                )
                invocation.input_tokens = prev_in + input_tokens
            if isinstance(output_tokens, int) and not isinstance(
                output_tokens, bool
            ):
                prev_out = (
                    invocation.output_tokens
                    if isinstance(invocation.output_tokens, int)
                    and not isinstance(invocation.output_tokens, bool)
                    else 0
                )
                invocation.output_tokens = prev_out + output_tokens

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
