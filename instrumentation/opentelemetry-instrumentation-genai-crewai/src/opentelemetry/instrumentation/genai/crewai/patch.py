# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""wrapt wrapper factories for CrewAI instrumentation.

- ``Crew.kickoff`` / ``akickoff`` and ``Flow.kickoff_async`` -> ``invoke_workflow``
  span. The other kickoff variants delegate to these.
- ``Agent.execute_task`` / ``aexecute_task`` / ``kickoff`` / ``kickoff_async``
  -> ``invoke_agent`` span.
- ``BaseTool.run`` / ``arun``, ``Tool.run`` / ``arun`` (native function calling
  and direct calls) and ``CrewStructuredTool.invoke`` / ``ainvoke`` (ReAct)
  -> ``execute_tool`` span.
- The executors' native tool-call methods only expose the provider's tool call
  id to the tool wrapper.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, cast

from crewai import Crew
from crewai.llms.base_llm import BaseLLM
from crewai.task import Task
from crewai.tools.base_tool import Tool
from crewai.tools.structured_tool import CrewStructuredTool
from crewai.tools.tool_failure import ToolFailure
from crewai.utilities.agent_utils import (
    extract_tool_call_info,
    is_inside_event_loop,
)

from opentelemetry.context import attach, detach
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    LocalAgentInvocation,
    ToolInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import Error
from opentelemetry.util.genai.utils import (
    bind_arguments,
    object_to_any_value,
    tool_arguments_to_any_value,
)

from ._messages import (
    CrewAITool,
    agent_output_to_output_messages,
    kickoff_messages_to_input_messages,
    task_to_input_messages,
    tool_definitions,
    tool_description,
    tool_name,
)

if TYPE_CHECKING:
    from crewai import Agent, Flow
    from crewai.agents.agent_executor import AgentExecutor
    from crewai.tools.base_tool import BaseTool
    from crewai.tools.tool_usage import ToolUsage
    from crewai.utilities.types import LLMMessage

_InstanceT = TypeVar("_InstanceT")

_Wrapper: TypeAlias = Callable[
    [Callable[..., Any], _InstanceT, tuple[Any, ...], dict[str, Any]], Any
]


@dataclass(frozen=True)
class _AgentCall:
    agent: Agent
    task: Task | None


_CURRENT_AGENT_CALL: ContextVar[_AgentCall | None] = ContextVar(
    "opentelemetry_crewai_agent_call", default=None
)
_NATIVE_TOOL_CALL_ID: ContextVar[str | None] = ContextVar(
    "opentelemetry_crewai_native_tool_call_id", default=None
)


@dataclass
class _ReactCall:
    """One ReAct tool call, covering CrewAI's internal retries of it."""

    usage: ToolUsage
    tool: CrewStructuredTool | None
    invocation: ToolInvocation | None = None
    error: BaseException | None = None
    result: object = None


_REACT_CALL: ContextVar[_ReactCall | None] = ContextVar(
    "opentelemetry_crewai_react_call", default=None
)


@contextmanager
def _agent_scope(agent: Agent, task: Task | None) -> Iterator[None]:
    token = _CURRENT_AGENT_CALL.set(_AgentCall(agent, task))
    try:
        yield
    finally:
        _CURRENT_AGENT_CALL.reset(token)


def _is_retry(agent: Agent, task: object) -> bool:
    current = _CURRENT_AGENT_CALL.get()
    return (
        current is not None and current.agent is agent and current.task is task
    )


def _request_model(agent: Agent) -> str | None:
    llm = agent.llm
    if not isinstance(llm, BaseLLM) or not llm.model:
        return None
    if llm.is_litellm and "/" in llm.model:
        return llm.model.partition("/")[2]
    return llm.model


def _start_agent(
    handler: TelemetryHandler, agent: Agent
) -> LocalAgentInvocation:
    invocation = handler.invoke_local_agent(
        agent_name=agent.role or None,
        request_model=_request_model(agent),
        _attach_to_context=False,
    )
    invocation.agent_description = agent.goal or None
    return invocation


def _record_agent_output(
    invocation: LocalAgentInvocation, result: object
) -> None:
    if invocation.should_capture_content:
        invocation.output_messages = agent_output_to_output_messages(result)


def _populate_execute_task(
    invocation: LocalAgentInvocation, agent: Agent, bound: dict[str, Any]
) -> None:
    if not invocation.should_capture_content:
        return
    tools = bound.get("tools")
    invocation.tool_definitions = tool_definitions(
        tools if tools is not None else agent.tools or []
    )
    task = bound.get("task")
    context = bound.get("context")
    if isinstance(task, Task):
        invocation.input_messages = task_to_input_messages(
            task, context if isinstance(context, str) else None
        )


def agent_execute_task(handler: TelemetryHandler) -> _Wrapper[Agent]:
    def wrapper(
        wrapped: Callable[..., Any],
        instance: Agent,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        bound = bind_arguments(wrapped, args, kwargs)
        task = bound.get("task")
        if _is_retry(instance, task):
            return wrapped(*args, **kwargs)
        invocation = _start_agent(handler, instance)
        with (
            invocation,
            _agent_scope(instance, task if isinstance(task, Task) else None),
        ):
            _populate_execute_task(invocation, instance, bound)
            result = wrapped(*args, **kwargs)
            _record_agent_output(invocation, result)
        return result

    return wrapper


def agent_aexecute_task(handler: TelemetryHandler) -> _Wrapper[Agent]:
    async def wrapper(
        wrapped: Callable[..., Any],
        instance: Agent,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        bound = bind_arguments(wrapped, args, kwargs)
        task = bound.get("task")
        if _is_retry(instance, task):
            return await wrapped(*args, **kwargs)
        invocation = _start_agent(handler, instance)
        with (
            invocation,
            _agent_scope(instance, task if isinstance(task, Task) else None),
        ):
            _populate_execute_task(invocation, instance, bound)
            result = await wrapped(*args, **kwargs)
            _record_agent_output(invocation, result)
        return result

    return wrapper


def _restores_checkpoint(bound: dict[str, Any]) -> bool:
    # ``from_checkpoint`` (a ``CheckpointConfig``) is absent on older CrewAI.
    checkpoint = bound.get("from_checkpoint")
    return getattr(checkpoint, "restore_from", None) is not None


def _populate_kickoff(
    invocation: LocalAgentInvocation, agent: Agent, bound: dict[str, Any]
) -> None:
    if not invocation.should_capture_content:
        return
    invocation.tool_definitions = tool_definitions(agent.tools or [])
    messages = bound.get("messages")
    if isinstance(messages, (str, list)):
        invocation.input_messages = kickoff_messages_to_input_messages(
            cast("str | list[LLMMessage]", messages)
        )


def agent_kickoff(handler: TelemetryHandler) -> _Wrapper[Agent]:
    def wrapper(
        wrapped: Callable[..., Any],
        instance: Agent,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        bound = bind_arguments(wrapped, args, kwargs)
        if _restores_checkpoint(bound) or is_inside_event_loop():
            return wrapped(*args, **kwargs)
        invocation = _start_agent(handler, instance)
        with invocation, _agent_scope(instance, None):
            _populate_kickoff(invocation, instance, bound)
            result = wrapped(*args, **kwargs)
            _record_agent_output(invocation, result)
        return result

    return wrapper


def agent_kickoff_async(handler: TelemetryHandler) -> _Wrapper[Agent]:
    async def wrapper(
        wrapped: Callable[..., Any],
        instance: Agent,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        bound = bind_arguments(wrapped, args, kwargs)
        if _restores_checkpoint(bound):
            return await wrapped(*args, **kwargs)
        invocation = _start_agent(handler, instance)
        with invocation, _agent_scope(instance, None):
            _populate_kickoff(invocation, instance, bound)
            result = await wrapped(*args, **kwargs)
            _record_agent_output(invocation, result)
        return result

    return wrapper


_DEFAULT_CREW_NAME = Crew.model_fields["name"].default


def _crew_name(crew: Crew) -> str | None:
    name = crew.name
    return name if name and name != _DEFAULT_CREW_NAME else None


def _skips_workflow(instance: Crew | Flow[Any], bound: dict[str, Any]) -> bool:
    # A streaming or checkpoint-restoring kickoff calls kickoff again
    # internally; only that inner call is recorded.
    return instance.stream or _restores_checkpoint(bound)


def _start_workflow(
    handler: TelemetryHandler, name: str | None
) -> WorkflowInvocation:
    return handler.workflow(name, _attach_to_context=False)


def crew_kickoff(handler: TelemetryHandler) -> _Wrapper[Crew]:
    def wrapper(
        wrapped: Callable[..., Any],
        instance: Crew,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _skips_workflow(instance, bind_arguments(wrapped, args, kwargs)):
            return wrapped(*args, **kwargs)
        with _start_workflow(handler, _crew_name(instance)):
            return wrapped(*args, **kwargs)

    return wrapper


def crew_akickoff(handler: TelemetryHandler) -> _Wrapper[Crew]:
    async def wrapper(
        wrapped: Callable[..., Any],
        instance: Crew,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _skips_workflow(instance, bind_arguments(wrapped, args, kwargs)):
            return await wrapped(*args, **kwargs)
        with _start_workflow(handler, _crew_name(instance)):
            return await wrapped(*args, **kwargs)

    return wrapper


def flow_kickoff_async(
    handler: TelemetryHandler, internal_flows: tuple[type, ...]
) -> _Wrapper[Flow[Any]]:
    """``internal_flows`` are CrewAI's own ``Flow`` subclasses, such as the
    agent executor, which are part of an ``invoke_agent`` span."""

    async def wrapper(
        wrapped: Callable[..., Any],
        instance: Flow[Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if isinstance(instance, internal_flows) or _skips_workflow(
            instance, bind_arguments(wrapped, args, kwargs)
        ):
            return await wrapped(*args, **kwargs)
        with _start_workflow(handler, instance.name):
            return await wrapped(*args, **kwargs)

    return wrapper


def flow_resume(
    wrapped: Callable[..., Any],
    instance: Flow[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """TBD: ``Flow.resume`` semantics are pending semconv-genai#445."""
    return wrapped(*args, **kwargs)


async def flow_resume_async(
    wrapped: Callable[..., Any],
    instance: Flow[Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """TBD: ``Flow.resume_async`` semantics are pending semconv-genai#445."""
    return await wrapped(*args, **kwargs)


def on_checkpoint_restore(instance: Crew | Flow[Any]) -> None:
    """TBD: checkpoint restore semantics are pending semconv-genai#445."""


@contextmanager
def _consume_native_tool_call_id() -> Iterator[str | None]:
    call_id = _NATIVE_TOOL_CALL_ID.get()
    token = _NATIVE_TOOL_CALL_ID.set(None)
    try:
        yield call_id
    finally:
        _NATIVE_TOOL_CALL_ID.reset(token)


def _start_tool(
    handler: TelemetryHandler, tool: CrewAITool, tool_call_id: str | None
) -> ToolInvocation:
    current = _CURRENT_AGENT_CALL.get()
    invocation = handler.tool(
        tool_name(tool),
        tool_type="function",
        agent_name=(current.agent.role or None) if current else None,
        _attach_to_context=False,
    )
    invocation.tool_call_id = tool_call_id
    invocation.tool_description = tool_description(tool)
    return invocation


def _record_tool_result(invocation: ToolInvocation, result: object) -> None:
    if invocation.should_capture_content:
        invocation.tool_result = object_to_any_value(result)
    if isinstance(result, ToolFailure):
        invocation.fail(Error(type=result.reason.value, message=None))


def _start_run(
    handler: TelemetryHandler,
    tool: BaseTool,
    tool_call_id: str | None,
    implementation: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ToolInvocation:
    invocation = _start_tool(handler, tool, tool_call_id)
    if invocation.should_capture_content:
        if isinstance(tool, Tool):
            implementation = tool.func
        invocation.arguments = object_to_any_value(
            bind_arguments(implementation, args, kwargs) if args else kwargs
        )
    return invocation


def tool_run(handler: TelemetryHandler) -> _Wrapper[BaseTool]:
    def wrapper(
        wrapped: Callable[..., Any],
        instance: BaseTool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _consume_native_tool_call_id() as tool_call_id:
            invocation = _start_run(
                handler, instance, tool_call_id, instance._run, args, kwargs
            )
            with invocation:
                result = wrapped(*args, **kwargs)
                _record_tool_result(invocation, result)
        return result

    return wrapper


def tool_arun(handler: TelemetryHandler) -> _Wrapper[BaseTool]:
    async def wrapper(
        wrapped: Callable[..., Any],
        instance: BaseTool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _consume_native_tool_call_id() as tool_call_id:
            invocation = _start_run(
                handler, instance, tool_call_id, instance._arun, args, kwargs
            )
            with invocation:
                result = await wrapped(*args, **kwargs)
                _record_tool_result(invocation, result)
        return result

    return wrapper


def _start_invoke(
    handler: TelemetryHandler,
    tool: CrewStructuredTool,
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ToolInvocation:
    invocation = _start_tool(handler, tool, None)
    if invocation.should_capture_content:
        bound = bind_arguments(wrapped, args, kwargs)
        invocation.arguments = tool_arguments_to_any_value(bound.get("input"))
    return invocation


def _current_react_call(tool: CrewStructuredTool) -> _ReactCall | None:
    call = _REACT_CALL.get()
    return call if call is not None and call.tool is tool else None


@contextmanager
def _react_attempt(
    handler: TelemetryHandler,
    call: _ReactCall,
    tool: CrewStructuredTool,
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Iterator[None]:
    """
    The first attempt starts the span. A failed attempt is remembered, not
    ended, since CrewAI may retry it.
    """
    if call.invocation is None:
        call.invocation = _start_invoke(handler, tool, wrapped, args, kwargs)
    token = attach(call.invocation.context)
    try:
        yield
    except BaseException as error:
        call.error = error
        raise
    finally:
        detach(token)


def structured_tool_invoke(
    handler: TelemetryHandler,
) -> _Wrapper[CrewStructuredTool]:
    def wrapper(
        wrapped: Callable[..., Any],
        instance: CrewStructuredTool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        call = _current_react_call(instance)
        if call is not None:
            with _react_attempt(
                handler, call, instance, wrapped, args, kwargs
            ):
                result = wrapped(*args, **kwargs)
            call.error, call.result = None, result
            return result
        invocation = _start_invoke(handler, instance, wrapped, args, kwargs)
        with invocation:
            result = wrapped(*args, **kwargs)
            _record_tool_result(invocation, result)
        return result

    return wrapper


def structured_tool_ainvoke(
    handler: TelemetryHandler,
) -> _Wrapper[CrewStructuredTool]:
    async def wrapper(
        wrapped: Callable[..., Any],
        instance: CrewStructuredTool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        call = _current_react_call(instance)
        if call is not None:
            with _react_attempt(
                handler, call, instance, wrapped, args, kwargs
            ):
                result = await wrapped(*args, **kwargs)
            call.error, call.result = None, result
            return result
        invocation = _start_invoke(handler, instance, wrapped, args, kwargs)
        with invocation:
            result = await wrapped(*args, **kwargs)
            _record_tool_result(invocation, result)
        return result

    return wrapper


def _is_react_retry(usage: ToolUsage) -> bool:
    call = _REACT_CALL.get()
    return call is not None and call.usage is usage


@contextmanager
def _react_call(
    usage: ToolUsage, bound: dict[str, Any]
) -> Iterator[_ReactCall]:
    tool = bound.get("tool")
    call = _ReactCall(
        usage,
        tool if isinstance(tool, CrewStructuredTool) else None,
    )
    token = _REACT_CALL.set(call)
    try:
        yield call
    finally:
        _REACT_CALL.reset(token)


def _finish_react_call(call: _ReactCall, error: BaseException | None) -> None:
    invocation = call.invocation
    if invocation is None:
        return
    error = error or call.error
    if error is not None:
        invocation.fail(error)
    else:
        _record_tool_result(invocation, call.result)
        invocation.stop()


def tool_usage_use(
    wrapped: Callable[..., Any],
    instance: ToolUsage,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """
    CrewAI swallows the final error and returns it to the agent as text, so
    the span's outcome comes from the last ``invoke`` attempt.
    """
    if _is_react_retry(instance):
        return wrapped(*args, **kwargs)
    bound = bind_arguments(wrapped, args, kwargs)
    with _react_call(instance, bound) as call:
        try:
            result = wrapped(*args, **kwargs)
        except BaseException as error:
            _finish_react_call(call, error)
            raise
        _finish_react_call(call, None)
    return result


async def tool_usage_ause(
    wrapped: Callable[..., Any],
    instance: ToolUsage,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Wrap ``ToolUsage._ause``; see ``tool_usage_use``."""
    if _is_react_retry(instance):
        return await wrapped(*args, **kwargs)
    bound = bind_arguments(wrapped, args, kwargs)
    with _react_call(instance, bound) as call:
        try:
            result = await wrapped(*args, **kwargs)
        except BaseException as error:
            _finish_react_call(call, error)
            raise
        _finish_react_call(call, None)
    return result


@contextmanager
def _native_tool_call_id(call_id: str | None) -> Iterator[None]:
    token = _NATIVE_TOOL_CALL_ID.set(call_id)
    try:
        yield
    finally:
        _NATIVE_TOOL_CALL_ID.reset(token)


def native_tool_call(
    wrapped: Callable[..., Any],
    instance: AgentExecutor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Wrap ``AgentExecutor._execute_single_native_tool_call(tool_call)``."""
    tool_call = bind_arguments(wrapped, args, kwargs).get("tool_call")
    info = extract_tool_call_info(tool_call)
    call_id = info[0] if info is not None else None
    if call_id == f"call_{id(tool_call)}":
        call_id = None
    with _native_tool_call_id(call_id):
        return wrapped(*args, **kwargs)


def crew_native_tool_call(
    wrapped: Callable[..., Any],
    instance: object,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Wrap ``CrewAgentExecutor._execute_single_native_tool_call(*, call_id)``."""
    call_id = kwargs.get("call_id")
    with _native_tool_call_id(call_id if isinstance(call_id, str) else None):
        return wrapped(*args, **kwargs)
