# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridges agents-library tracing callbacks to opentelemetry-util-genai.

The agents library exposes a public extension API
(:func:`agents.tracing.add_trace_processor`) for plugging custom
:class:`TracingProcessor` implementations into its own tracing system.
``Trace.start()`` / ``Span.start()`` invoke the registered processors'
``on_*_start`` callbacks *synchronously* on whichever asyncio task
started the agents-library span:

* Workflow (``Trace``) and agent (``AgentSpanData``) spans start in the
  ``Runner.run`` task itself.
* Function tool (``FunctionSpanData``) spans start inside the per-tool
  ``asyncio.Task`` the agents library creates for tool dispatch. That
  sub-task inherits a snapshot of the run-loop context (so workflow +
  agent are already active in OTel contextvars).

Because every ``*_end`` callback fires on the same task as its
matching ``*_start``, util-genai's auto-``attach()`` / ``detach()`` of
OTel context is balanced and no context tokens leak across tasks.
OTel's natural parent tracking nests the tree:

    workflow > invoke_agent > [chat from openai instrumentation,
                               execute_tool]

LLM-level spans (``chat`` / ``responses`` / ``embeddings``) are not
emitted here — ``opentelemetry-instrumentation-genai-openai`` patches
the openai SDK directly and produces those.
"""

from __future__ import annotations

import weakref
from typing import Any

from agents import Agent, ModelResponse, RunContextWrapper, RunHooks, Usage
from agents.tracing import Span, Trace, TracingProcessor, get_current_span
from agents.tracing.span_data import (
    AgentSpanData,
    FunctionSpanData,
    GenerationSpanData,
    ResponseSpanData,
)

from opentelemetry.semconv._incubating.attributes.error_attributes import (
    ErrorTypeValues,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    LocalAgentInvocation,
    ToolInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import Error
from opentelemetry.util.genai.utils import (
    object_to_any_value,
    tool_arguments_to_any_value,
)

from ._utils import TurnTools, get_turn_tools

# ``RunConfig.workflow_name`` default; not a user-provided workflow name.
_DEFAULT_WORKFLOW_NAME = "Agent workflow"


class GenAITracingProcessor(TracingProcessor):
    """Translate agents-library tracing into util-genai invocations.

    Stateful only for span lifetime: each in-flight Trace/Span has one
    entry in a :class:`weakref.WeakKeyDictionary` keyed by the
    agents-library object itself. Entries are removed on ``*_end`` or
    garbage-collected with the agents-library span/trace if the library
    drops it before ``end`` (which it shouldn't, but the weak reference
    is belt-and-suspenders against any future leak).
    """

    def __init__(self, handler: TelemetryHandler, provider: str) -> None:
        self._handler = handler
        self._provider = provider
        self._invocations: weakref.WeakKeyDictionary[
            Any, WorkflowInvocation | LocalAgentInvocation | ToolInvocation
        ] = weakref.WeakKeyDictionary()
        self._agent_spans: weakref.WeakValueDictionary[str, Span[Any]] = (
            weakref.WeakValueDictionary()
        )
        self._turn_spans: weakref.WeakValueDictionary[str, Span[Any]] = (
            weakref.WeakValueDictionary()
        )
        self._first_turn_tools: weakref.WeakKeyDictionary[
            LocalAgentInvocation, TurnTools | None
        ] = weakref.WeakKeyDictionary()
        self._turn_results: weakref.WeakKeyDictionary[
            Span[Any], TurnTools | None
        ] = weakref.WeakKeyDictionary()
        self._shutdown = False

    def on_trace_start(self, trace: Trace) -> None:
        if self._shutdown:
            return
        # ``trace.name`` comes from ``RunConfig.workflow_name`` (default
        # "Agent workflow"). Callers customize it via the agents library's
        # own ``Runner.run(..., run_config=RunConfig(workflow_name=...))``;
        # we don't expose a second knob.
        #
        # ``group_id`` is public on ``TraceImpl`` but not declared on the
        # ``Trace`` ABC, hence the getattr.
        group_id: str | None = getattr(trace, "group_id", None)
        invocation = self._handler.workflow(
            name=None if trace.name == _DEFAULT_WORKFLOW_NAME else trace.name,
            conversation_id=group_id,
        )
        self._invocations[trace] = invocation

    def on_trace_end(self, trace: Trace) -> None:
        invocation = self._invocations.pop(trace, None)
        if invocation is not None:
            invocation.stop()

    def on_span_start(self, span: Span[Any]) -> None:
        if self._shutdown:
            return
        span_data = span.span_data
        if isinstance(span_data, AgentSpanData):
            invocation = self._handler.invoke_local_agent(
                agent_name=span_data.name,
            )
            self._invocations[span] = invocation
            self._agent_spans[span.span_id] = span
            return
        agent_span: Span[Any] | None = None
        if span.parent_id is not None:
            agent_span = self._agent_spans.get(span.parent_id)
            if agent_span is not None:
                self._agent_spans[span.span_id] = agent_span
                if (
                    span.parent_id == agent_span.span_id
                    and span_data.type == "turn"
                ):
                    self._turn_spans[span.span_id] = span
        if isinstance(span_data, FunctionSpanData):
            agent_name = (
                agent_span.span_data.name
                if agent_span is not None
                and isinstance(agent_span.span_data, AgentSpanData)
                else None
            )
            invocation = self._handler.tool(
                name=span_data.name,
                tool_type="function",
                agent_name=agent_name,
            )
            self._invocations[span] = invocation
            return
        # Other span_data types (Response/GenerationSpanData, HandoffSpanData,
        # GuardrailSpanData, Speech/TranscriptionSpanData) create no
        # invocation. LLM-level spans come from the openai instrumentation;
        # the rest have no semconv yet.

    def on_function_tool_call_id(
        self, span: Span[FunctionSpanData], call_id: str
    ) -> None:
        invocation = self._invocations.get(span)
        if isinstance(invocation, ToolInvocation):
            invocation.tool_call_id = call_id

    def on_span_end(self, span: Span[Any]) -> None:
        if isinstance(
            span.span_data, (ResponseSpanData, GenerationSpanData)
        ) and self._is_agent_turn(span):
            self._record_attempt(span, span.span_data)
        elif (turn := self._turn_spans.get(span.span_id)) is not None:
            if turn in self._turn_results:
                self._record_turn(span.span_id, self._turn_results.pop(turn))
        self._agent_spans.pop(span.span_id, None)
        self._turn_spans.pop(span.span_id, None)
        invocation = self._invocations.pop(span, None)
        if invocation is None:
            return
        if (
            isinstance(invocation, ToolInvocation)
            and isinstance(span.span_data, FunctionSpanData)
            and invocation.should_capture_content
        ):
            arguments = span.span_data.input
            if arguments:
                invocation.arguments = tool_arguments_to_any_value(arguments)
            invocation.tool_result = object_to_any_value(span.span_data.output)
        # SpanError is a mapping, not a raised exception, so it never
        # reaches util-genai's exception path on its own.
        span_error = getattr(span, "error", None)
        if span_error is not None:
            invocation.fail(
                Error(
                    type=ErrorTypeValues.OTHER.value,
                    message=str(span_error),
                )
            )
            return
        invocation.stop()

    def _is_agent_turn(self, span: Span[Any]) -> bool:
        """Whether a model-call span is one of its agent's own turns."""
        agent_span = self._agent_spans.get(span.span_id)
        return agent_span is not None and (
            span.parent_id == agent_span.span_id
            or span.parent_id in self._turn_spans
        )

    def _record_attempt(
        self,
        span: Span[Any],
        span_data: ResponseSpanData | GenerationSpanData,
    ) -> None:
        """Records one model-call attempt of an agent turn."""
        invocation = self._get_agent(span.span_id)
        if invocation is None or not invocation.should_capture_content:
            return
        response = (
            span_data.response
            if isinstance(span_data, ResponseSpanData)
            else None
        )
        turn_tools = (
            None if response is None else get_turn_tools(response.tools)
        )
        turn = (
            self._turn_spans.get(span.parent_id)
            if span.parent_id is not None
            else None
        )
        if turn is None:
            self._record_turn(span.span_id, turn_tools)
        elif getattr(span, "error", None) is not None:
            self._turn_results.setdefault(turn, None)
        else:
            self._turn_results[turn] = turn_tools

    def _record_turn(self, span_id: str, turn_tools: TurnTools | None) -> None:
        """Compares one turn's tools with the agent's first turn."""
        invocation = self._get_agent(span_id)
        if invocation is None or not invocation.should_capture_content:
            return
        if invocation not in self._first_turn_tools:
            self._first_turn_tools[invocation] = turn_tools
            if turn_tools is not None and turn_tools.definitions:
                invocation.tool_definitions = turn_tools.definitions
        elif turn_tools != self._first_turn_tools[invocation]:
            invocation.tool_definitions = None

    def _get_agent(self, span_id: str) -> LocalAgentInvocation | None:
        agent_span = self._agent_spans.get(span_id)
        invocation = (
            self._invocations.get(agent_span)
            if agent_span is not None
            else None
        )
        return (
            invocation
            if isinstance(invocation, LocalAgentInvocation)
            else None
        )

    def _get_current_agent(self) -> LocalAgentInvocation | None:
        span = get_current_span()
        return self._get_agent(span.span_id) if span is not None else None

    def shutdown(self) -> None:
        self._shutdown = True
        for invocation in list(self._invocations.values()):
            try:
                invocation.stop()
            except Exception:  # pylint: disable=broad-except
                pass
        self._invocations.clear()
        self._agent_spans.clear()
        self._turn_spans.clear()
        self._first_turn_tools.clear()
        self._turn_results.clear()

    def force_flush(self) -> None:  # pragma: no cover - nothing to flush
        pass


def _llm_response(
    context: RunContextWrapper[Any],
    agent: Agent[Any],
    response: ModelResponse,
    *_args: Any,
    **_kwargs: Any,
) -> ModelResponse:
    return response


class GenAIRunHooks(RunHooks[Any]):
    """Record call counts and token usage while forwarding lifecycle hooks."""

    def __init__(
        self,
        hooks: RunHooks[Any] | None,
        processor: GenAITracingProcessor,
    ) -> None:
        self._hooks = hooks if hooks is not None else RunHooks()
        self._processor = processor
        self._unreported_usage: weakref.WeakSet[LocalAgentInvocation] = (
            weakref.WeakSet()
        )

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("on_") and name not in GenAIRunHooks.__dict__:
            return getattr(object.__getattribute__(self, "_hooks"), name)
        return object.__getattribute__(self, name)

    def _get_invocation(self) -> LocalAgentInvocation | None:
        invocation = self._processor._get_current_agent()
        if invocation is not None:
            if invocation.inference_calls is None:
                invocation.inference_calls = 0
            if invocation.tool_calls is None:
                invocation.tool_calls = 0
        return invocation

    async def on_agent_start(self, *args: Any, **kwargs: Any) -> None:
        self._get_invocation()
        await self._hooks.on_agent_start(*args, **kwargs)

    async def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        invocation = self._get_invocation()
        if invocation is not None:
            invocation.inference_calls = (invocation.inference_calls or 0) + 1
        await self._hooks.on_llm_start(*args, **kwargs)

    async def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        invocation = self._processor._get_current_agent()
        if invocation is not None:
            self._record_usage(
                invocation, _llm_response(*args, **kwargs).usage
            )
        await self._hooks.on_llm_end(*args, **kwargs)

    def _record_usage(
        self, invocation: LocalAgentInvocation, usage: Usage
    ) -> None:
        if invocation in self._unreported_usage:
            return
        # The SDK reports an all-zero Usage when the provider omits it, so
        # the agent's total is unknown from then on.
        tokens = (usage.input_tokens, usage.output_tokens, usage.total_tokens)
        if tokens == (0, 0, 0):
            self._unreported_usage.add(invocation)
            invocation.input_tokens = None
            invocation.output_tokens = None
            return
        invocation.input_tokens = (
            invocation.input_tokens or 0
        ) + usage.input_tokens
        invocation.output_tokens = (
            invocation.output_tokens or 0
        ) + usage.output_tokens

    async def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
        invocation = self._get_invocation()
        if invocation is not None:
            invocation.tool_calls = (invocation.tool_calls or 0) + 1
        await self._hooks.on_tool_start(*args, **kwargs)
