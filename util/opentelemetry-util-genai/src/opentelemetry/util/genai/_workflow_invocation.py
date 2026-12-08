# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import timeit
from collections.abc import Sequence
from dataclasses import dataclass, field

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.trace import SpanKind, Tracer
from opentelemetry.util.genai._agent_invocation_context import (
    GEN_AI_AGENT_INVOCATION_ROOT,
    has_active_agent_invocation,
    with_active_agent_invocation,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    Error,
    GenAIInvocation,
)
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    InputMessage,
    OutputMessage,
)
from opentelemetry.util.genai.utils import ContentCapturingMode
from opentelemetry.util.types import AttributeValue


@dataclass
class WorkflowData:
    """Typed data container for a workflow invocation."""

    workflow_name: str | None = None
    conversation_id: str | None = None
    input_messages: Sequence[InputMessage] | None = None
    output_messages: Sequence[OutputMessage] | None = None
    attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )
    metric_attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )


class WorkflowInvocation(GenAIInvocation):
    """
    Represents a predetermined sequence of operations (e.g. agent, LLM, tool,
    and retrieval invocations). A workflow groups multiple operations together,
    accepting input(s) and producing final output(s).

    Sets ``gen_ai.agent.invocation.root`` to ``True`` on the span (at creation
    time) and on the duration metric when no in-process agent or workflow
    invocation is already active in the parent Context; leaves it unset when
    nested. Marks this invocation's Context as having an active in-process
    agent invocation regardless of span sampling.

    Use handler.workflow(name) rather than constructing this directly.
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        name: str | None,
        *,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        """Use handler.workflow(name) rather than calling this directly."""
        _operation_name = GenAI.GenAiOperationNameValues.INVOKE_WORKFLOW.value
        self._is_root: bool = not has_active_agent_invocation(context)
        start_attributes: dict[str, AttributeValue] = (
            {GenAI.GEN_AI_WORKFLOW_NAME: name} if name is not None else {}
        )
        if self._is_root:
            start_attributes[GEN_AI_AGENT_INVOCATION_ROOT] = True
        self._data: WorkflowData = WorkflowData(
            workflow_name=name,
            conversation_id=conversation_id,
            input_messages=[],
            output_messages=[],
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook,
            operation_name=_operation_name,
            span_name=f"{_operation_name} {name}" if name else _operation_name,
            span_kind=SpanKind.INTERNAL,
            start_attributes=start_attributes,
            context=context,
            conversation_id=conversation_id,
            content_capturing_mode=content_capturing_mode,
            _attach_to_context=_attach_to_context,
            attributes=self._data.attributes,
            metric_attributes=self._data.metric_attributes,
        )
        self._name: str | None = name
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

    @property
    def workflow_name(self) -> str | None:
        """The workflow name provided at construction time."""
        return self._data.workflow_name

    @property
    def input_messages(self) -> list[InputMessage]:
        if isinstance(self._data.input_messages, list):
            return self._data.input_messages
        messages = (
            list(self._data.input_messages)
            if self._data.input_messages
            else []
        )
        self._data.input_messages = messages
        return messages

    @input_messages.setter
    def input_messages(self, value: Sequence[InputMessage]) -> None:
        self._data.input_messages = value

    @property
    def output_messages(self) -> list[OutputMessage]:
        if isinstance(self._data.output_messages, list):
            return self._data.output_messages
        messages = (
            list(self._data.output_messages)
            if self._data.output_messages
            else []
        )
        self._data.output_messages = messages
        return messages

    @output_messages.setter
    def output_messages(self, value: Sequence[OutputMessage]) -> None:
        self._data.output_messages = value

    def _get_messages_for_span(self) -> dict[str, AttributeValue]:
        if not self._should_capture_content_on_span:
            return {}
        optional_attrs = (
            (
                GenAI.GEN_AI_INPUT_MESSAGES,
                self.input_messages or None,
            ),
            (
                GenAI.GEN_AI_OUTPUT_MESSAGES,
                self.output_messages or None,
            ),
        )
        return {
            key: value for key, value in optional_attrs if value is not None
        }

    def _build_span_context(self, context: Context) -> Context:
        if self._is_root:
            return with_active_agent_invocation(context)
        return context

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs: dict[str, AttributeValue] = {}
        if self._data.workflow_name is not None:
            attrs[GenAI.GEN_AI_WORKFLOW_NAME] = self._data.workflow_name
        if self._is_root:
            attrs[GEN_AI_AGENT_INVOCATION_ROOT] = True
        attrs.update(self.metric_attributes)
        return attrs

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes
        attributes: dict[str, AttributeValue] = self._get_messages_for_span()
        conv_id = self.conversation_id or self._data.conversation_id
        if conv_id is not None:
            attributes[GenAI.GEN_AI_CONVERSATION_ID] = conv_id
        if self._data.workflow_name is not None:
            attributes[GenAI.GEN_AI_WORKFLOW_NAME] = self._data.workflow_name
        attributes.update(self.attributes)
        self.span.set_attributes(attributes)
        self._call_completion_hook(
            inputs=self.input_messages,
            outputs=self.output_messages,
        )
        self._record_metrics()

    def _record_metrics(self) -> None:
        duration_seconds = max(
            timeit.default_timer() - self._monotonic_start_s,
            0.0,
        )
        self._instruments.invoke_workflow_duration.record(
            duration_seconds,
            attributes=self._get_metric_attributes(),
            context=self._span_context,
        )
