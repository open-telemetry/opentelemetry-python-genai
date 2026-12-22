# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import timeit
from dataclasses import dataclass, field

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.trace import SpanKind, Tracer
from opentelemetry.util.genai._agent_context import get_ambient_agent_name
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    Error,
    GenAIInvocation,
)
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    object_to_any_value,
)
from opentelemetry.util.types import AnyValue, AttributeValue


@dataclass
class ToolData:
    """Typed data container for a tool invocation."""

    tool_name: str | None = None
    tool_type: str | None = None
    agent_name: str | None = None
    tool_call_id: str | None = None
    tool_description: str | None = None
    tool_call_arguments: AnyValue | None = None
    tool_call_result: AnyValue | None = None
    attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )
    metric_attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )


class ToolInvocation(GenAIInvocation):
    """Represents a tool call invocation for execute_tool span tracking.

    Not used as a message part — use ToolCallRequestPart for that purpose.

    Use handler.tool(name) rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md#span-gen_aiexecute_tool

    Semantic convention attributes for execute_tool spans:
    - gen_ai.operation.name: "execute_tool" (Required)
    - gen_ai.tool.name: Name of the tool (Recommended)
    - gen_ai.agent.name: Human-readable name of the agent executing the tool
      (Conditionally Required "When applicable"; set at span start from
      ``agent_name`` or inherited from the enclosing ``invoke_agent`` or
      ``invoke_workflow`` context)
    - gen_ai.conversation.id: Unique identifier for a conversation (Conditionally
      Required "If available"; span only, not set on metrics)
    - gen_ai.tool.call.id: Tool call identifier (Recommended if available)
    - gen_ai.tool.type: Type classification - "function", "extension", or "datastore" (Recommended if available)
    - gen_ai.tool.description: Tool description (Recommended if available)
    - gen_ai.tool.call.arguments: Parameters passed to tool (Opt-In, may contain sensitive data)
    - gen_ai.tool.call.result: Result returned by the tool call, including error results (Opt-In, may contain sensitive data)
    - error.type: Error type if the tool call failed or its result indicates an error (Conditionally Required)
    """

    _exception_event_name = "gen_ai.execute_tool.exception"
    _supports_legacy_completion_hook = False

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        name: str,
        *,
        completion_hook: CompletionHook | None = None,
        tool_type: str | None = None,
        agent_name: str | None = None,
        tool_call_id: str | None = None,
        tool_description: str | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        """Use handler.tool(name) instead of calling this directly.

        .. deprecated:: 1.2b0
            Passing ``tool_call_id`` or ``tool_description`` to the constructor
            is deprecated. Set ``invocation.tool_call_id`` and
            ``invocation.tool_description`` on the returned invocation instead.
        """
        _operation_name = GenAI.GenAiOperationNameValues.EXECUTE_TOOL.value
        resolved_agent_name = (
            (agent_name or None)
            if agent_name is not None
            else get_ambient_agent_name(context)
        )
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_TOOL_NAME, name),
                (GenAI.GEN_AI_TOOL_TYPE, tool_type),
                (GenAI.GEN_AI_AGENT_NAME, resolved_agent_name),
            )
            if v is not None
        }
        self._data: ToolData = ToolData(
            tool_name=name,
            tool_type=tool_type,
            agent_name=resolved_agent_name,
            tool_call_id=tool_call_id,
            tool_description=tool_description,
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook
            if completion_hook is not None
            else _NoOpCompletionHook(),
            operation_name=_operation_name,
            span_name=f"{_operation_name} {name}" if name else _operation_name,
            span_kind=SpanKind.INTERNAL,
            start_attributes=start_attributes,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
            content_capturing_mode=content_capturing_mode,
            attributes=self._data.attributes,
            metric_attributes=self._data.metric_attributes,
        )
        self._name: str = name
        self._tool_type: str | None = tool_type
        self._agent_name: str | None = resolved_agent_name
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

    @property
    def name(self) -> str | None:
        return self._data.tool_name

    @property
    def tool_type(self) -> str | None:
        return self._data.tool_type

    @property
    def agent_name(self) -> str | None:
        return self._data.agent_name

    @property
    def tool_call_id(self) -> str | None:
        return self._data.tool_call_id

    @tool_call_id.setter
    def tool_call_id(self, value: str | None) -> None:
        self._data.tool_call_id = value

    @property
    def tool_description(self) -> str | None:
        return self._data.tool_description

    @tool_description.setter
    def tool_description(self, value: str | None) -> None:
        self._data.tool_description = value

    @property
    def arguments(self) -> AnyValue | None:
        return self._data.tool_call_arguments

    @arguments.setter
    def arguments(self, value: AnyValue | None) -> None:
        self._data.tool_call_arguments = value

    @property
    def tool_result(self) -> AnyValue | None:
        return self._data.tool_call_result

    @tool_result.setter
    def tool_result(self, value: AnyValue | None) -> None:
        self._data.tool_call_result = value

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_TOOL_NAME: self._data.tool_name or self._name,
        }
        if self._data.tool_type is not None:
            attrs[GenAI.GEN_AI_TOOL_TYPE] = self._data.tool_type
        if self._data.agent_name is not None:
            attrs[GenAI.GEN_AI_AGENT_NAME] = self._data.agent_name
        attrs.update(self.metric_attributes)
        return attrs

    def _get_content_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (
                GenAI.GEN_AI_TOOL_CALL_ARGUMENTS,
                object_to_any_value(self.arguments),
            ),
            (
                GenAI.GEN_AI_TOOL_CALL_RESULT,
                object_to_any_value(self.tool_result),
            ),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes
        base_attributes: dict[str, AttributeValue] = {}
        if self.span.is_recording():
            optional_attrs = (
                (GenAI.GEN_AI_TOOL_TYPE, self._data.tool_type),
                (GenAI.GEN_AI_TOOL_CALL_ID, self._data.tool_call_id),
                (GenAI.GEN_AI_TOOL_DESCRIPTION, self._data.tool_description),
                (GenAI.GEN_AI_CONVERSATION_ID, self.conversation_id or None),
            )
            base_attributes = {
                k: v for k, v in optional_attrs if v is not None
            }
        self._apply_attributes_and_hook(
            base_attributes,
            build_content_attributes=self._get_content_attributes,
        )
        self._record_metrics()

    def _record_metrics(self) -> None:
        duration_seconds = max(
            timeit.default_timer() - self._monotonic_start_s,
            0.0,
        )
        self._instruments.execute_tool_duration.record(
            duration_seconds,
            attributes=self._get_metric_attributes(),
            context=self._span_context,
        )

    def _on_stream_chunk(self, chunk_at: float) -> None:
        """A streamed tool result only scopes context; the conventions define no chunk timing metrics for tools."""
