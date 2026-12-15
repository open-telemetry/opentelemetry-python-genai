# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import timeit
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.metrics import Histogram
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import server_attributes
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
    get_content_attributes,
)
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    SystemInstructionPart,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import ContentCapturingMode
from opentelemetry.util.types import AttributeValue

_GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: Final = (
    "gen_ai.usage.cache_write.input_tokens"
)
_GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID: Final = (
    "gen_ai.request.previous_response.id"
)


@dataclass
class AgentData:
    """Typed data container for an agent invocation."""

    agent_id: str | None = None
    agent_name: str | None = None
    agent_description: str | None = None
    agent_version: str | None = None
    conversation_id: str | None = None
    data_source_id: str | None = None
    input_messages: Sequence[InputMessage] | None = None
    output_messages: Sequence[OutputMessage] | None = None
    output_type: str | None = None
    provider_name: str | None = None
    request_choice_count: int | None = None
    request_frequency_penalty: float | None = None
    request_max_tokens: int | None = None
    request_model: str | None = None
    request_presence_penalty: float | None = None
    request_previous_response_id: str | None = None
    request_seed: int | None = None
    request_stop_sequences: list[str] | None = None
    request_stream: bool | None = None
    request_temperature: float | None = None
    request_top_p: float | None = None
    response_finish_reasons: list[str] | None = None
    server_address: str | None = None
    server_port: int | None = None
    system_instructions: (
        Sequence[SystemInstructionPart] | Sequence[MessagePart] | None
    ) = None
    tool_definitions: list[ToolDefinition] | None = None
    usage_cache_read_input_tokens: int | None = None
    usage_cache_write_input_tokens: int | None = None
    usage_input_tokens: int | None = None
    usage_output_tokens: int | None = None
    attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )
    metric_attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )


class AgentInvocation(GenAIInvocation, ABC):
    """Base class representing a GenAI agent invocation (invoke_agent span).

    Use handler.invoke_local_agent() or handler.invoke_remote_agent()
    rather than constructing this directly.

    Reference:
        Client span: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md#invoke-agent-client-span
        Internal span: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md#invoke-agent-internal-span
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        *,
        span_kind: SpanKind,
        operation_name: str = GenAI.GenAiOperationNameValues.INVOKE_AGENT.value,
        start_attributes: dict[str, AttributeValue] | None = None,
        request_model: str | None = None,
        agent_name: str | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        merged_start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_REQUEST_MODEL, request_model),
                (GenAI.GEN_AI_AGENT_NAME, agent_name),
            )
            if v is not None
        }
        if start_attributes:
            merged_start_attributes.update(start_attributes)
        self._data: AgentData = AgentData(
            agent_name=agent_name,
            request_model=request_model,
            conversation_id=conversation_id,
            input_messages=[],
            output_messages=[],
            system_instructions=[],
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook,
            operation_name=operation_name,
            span_name=f"{operation_name} {agent_name}"
            if agent_name
            else operation_name,
            span_kind=span_kind,
            start_attributes=merged_start_attributes,
            context=context,
            conversation_id=conversation_id,
            content_capturing_mode=content_capturing_mode,
            _attach_to_context=_attach_to_context,
            attributes=self._data.attributes,
            metric_attributes=self._data.metric_attributes,
        )
        self._request_model: str | None = request_model
        self._agent_name: str | None = agent_name
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

    @property
    def agent_name(self) -> str | None:
        """The agent name provided at construction time."""
        return self._data.agent_name

    @property
    def request_model(self) -> str | None:
        """The request model provided at construction time."""
        return self._data.request_model

    @property
    def agent_description(self) -> str | None:
        return self._data.agent_description

    @agent_description.setter
    def agent_description(self, value: str | None) -> None:
        self._data.agent_description = value

    @property
    def data_source_id(self) -> str | None:
        return self._data.data_source_id

    @data_source_id.setter
    def data_source_id(self, value: str | None) -> None:
        self._data.data_source_id = value

    @property
    def output_type(self) -> str | None:
        return self._data.output_type

    @output_type.setter
    def output_type(self, value: str | None) -> None:
        self._data.output_type = value

    @property
    def temperature(self) -> float | None:
        return self._data.request_temperature

    @temperature.setter
    def temperature(self, value: float | None) -> None:
        self._data.request_temperature = value

    @property
    def top_p(self) -> float | None:
        return self._data.request_top_p

    @top_p.setter
    def top_p(self, value: float | None) -> None:
        self._data.request_top_p = value

    @property
    def frequency_penalty(self) -> float | None:
        return self._data.request_frequency_penalty

    @frequency_penalty.setter
    def frequency_penalty(self, value: float | None) -> None:
        self._data.request_frequency_penalty = value

    @property
    def presence_penalty(self) -> float | None:
        return self._data.request_presence_penalty

    @presence_penalty.setter
    def presence_penalty(self, value: float | None) -> None:
        self._data.request_presence_penalty = value

    @property
    def max_tokens(self) -> int | None:
        return self._data.request_max_tokens

    @max_tokens.setter
    def max_tokens(self, value: int | None) -> None:
        self._data.request_max_tokens = value

    @property
    def stop_sequences(self) -> list[str] | None:
        return self._data.request_stop_sequences

    @stop_sequences.setter
    def stop_sequences(self, value: Sequence[str] | None) -> None:
        self._data.request_stop_sequences = (
            list(value) if value is not None else None
        )

    @property
    def seed(self) -> int | None:
        return self._data.request_seed

    @seed.setter
    def seed(self, value: int | None) -> None:
        self._data.request_seed = value

    @property
    def choice_count(self) -> int | None:
        return self._data.request_choice_count

    @choice_count.setter
    def choice_count(self, value: int | None) -> None:
        self._data.request_choice_count = value

    @property
    def finish_reasons(self) -> list[str] | None:
        return self._data.response_finish_reasons

    @finish_reasons.setter
    def finish_reasons(self, value: Sequence[str] | None) -> None:
        self._data.response_finish_reasons = (
            list(value) if value is not None else None
        )

    @property
    def input_tokens(self) -> int | None:
        return self._data.usage_input_tokens

    @input_tokens.setter
    def input_tokens(self, value: int | None) -> None:
        self._data.usage_input_tokens = value

    @property
    def output_tokens(self) -> int | None:
        return self._data.usage_output_tokens

    @output_tokens.setter
    def output_tokens(self, value: int | None) -> None:
        self._data.usage_output_tokens = value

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

    @property
    def system_instruction(
        self,
    ) -> list[SystemInstructionPart] | list[MessagePart]:
        if isinstance(self._data.system_instructions, list):
            return self._data.system_instructions
        instructions = (
            list(self._data.system_instructions)
            if self._data.system_instructions
            else []
        )
        self._data.system_instructions = instructions
        return instructions

    @system_instruction.setter
    def system_instruction(
        self, value: Sequence[SystemInstructionPart] | Sequence[MessagePart]
    ) -> None:
        self._data.system_instructions = value

    @property
    def tool_definitions(self) -> list[ToolDefinition] | None:
        return self._data.tool_definitions

    @tool_definitions.setter
    def tool_definitions(self, value: Sequence[ToolDefinition] | None) -> None:
        self._data.tool_definitions = (
            list(value) if value is not None else None
        )

    def _get_agent_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs = (
            (GenAI.GEN_AI_AGENT_DESCRIPTION, self.agent_description),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_request_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs = (
            (
                GenAI.GEN_AI_CONVERSATION_ID,
                self.conversation_id or self._data.conversation_id,
            ),
            (GenAI.GEN_AI_DATA_SOURCE_ID, self.data_source_id),
            (GenAI.GEN_AI_OUTPUT_TYPE, self.output_type),
            (GenAI.GEN_AI_REQUEST_TEMPERATURE, self.temperature),
            (GenAI.GEN_AI_REQUEST_TOP_P, self.top_p),
            (GenAI.GEN_AI_REQUEST_FREQUENCY_PENALTY, self.frequency_penalty),
            (GenAI.GEN_AI_REQUEST_PRESENCE_PENALTY, self.presence_penalty),
            (GenAI.GEN_AI_REQUEST_MAX_TOKENS, self.max_tokens),
            (GenAI.GEN_AI_REQUEST_STOP_SEQUENCES, self.stop_sequences),
            (GenAI.GEN_AI_REQUEST_SEED, self.seed),
            (GenAI.GEN_AI_REQUEST_CHOICE_COUNT, self.choice_count),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_response_attributes(self) -> dict[str, AttributeValue]:
        if self.finish_reasons:
            return {GenAI.GEN_AI_RESPONSE_FINISH_REASONS: self.finish_reasons}
        return {}

    def _get_usage_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs = (
            (GenAI.GEN_AI_USAGE_INPUT_TOKENS, self._data.usage_input_tokens),
            (GenAI.GEN_AI_USAGE_OUTPUT_TOKENS, self._data.usage_output_tokens),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_content_attributes_for_span(self) -> dict[str, AttributeValue]:
        return get_content_attributes(
            input_messages=self.input_messages,
            output_messages=self.output_messages,
            system_instruction=self.system_instruction,
            tool_definitions=self.tool_definitions,
            for_span=True,
            content_capturing_mode=self._content_capturing_mode,
        )

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)

        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes
        attributes: dict[str, AttributeValue] = {}
        attributes.update(self._get_agent_attributes())
        attributes.update(self._get_request_attributes())
        attributes.update(self._get_response_attributes())
        attributes.update(self._get_usage_attributes())
        attributes.update(self._get_content_attributes_for_span())
        attributes.update(self.attributes)
        self.span.set_attributes(attributes)
        self._call_completion_hook(
            inputs=self.input_messages,
            outputs=self.output_messages,
            system_instruction=self.system_instruction,
            tool_definitions=self.tool_definitions,
        )
        self._record_metrics()

    @abstractmethod
    def _record_metrics(self) -> None:
        """Record invocation metrics."""


class _InternalAgentInvocation(AgentInvocation):
    """In-process agent or workflow invocation (INTERNAL span kind).

    Reference:
        https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md#invoke-agent-internal-span
    """

    _exception_event_name = "gen_ai.invoke_agent.exception"

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        *,
        operation_name: str = GenAI.GenAiOperationNameValues.INVOKE_AGENT.value,
        request_model: str | None = None,
        agent_name: str | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        self._is_root: bool = not has_active_agent_invocation(context)
        start_attributes: dict[str, AttributeValue] | None = (
            {GEN_AI_AGENT_INVOCATION_ROOT: True} if self._is_root else None
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook,
            span_kind=SpanKind.INTERNAL,
            operation_name=operation_name,
            start_attributes=start_attributes,
            request_model=request_model,
            agent_name=agent_name,
            content_capturing_mode=content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )
        self.inference_calls: int | None = None
        self.tool_calls: int | None = None

    def _build_span_context(self, context: Context) -> Context:
        if self._is_root:
            return with_active_agent_invocation(context)
        return context

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
        }
        if self._data.agent_name is not None:
            attrs[GenAI.GEN_AI_AGENT_NAME] = self._data.agent_name
        if self._data.request_model is not None:
            attrs[GenAI.GEN_AI_REQUEST_MODEL] = self._data.request_model
        if self._is_root:
            attrs[GEN_AI_AGENT_INVOCATION_ROOT] = True
        attrs.update(self.metric_attributes)
        return attrs

    def _record_call_metrics(
        self, attributes: dict[str, AttributeValue]
    ) -> None:
        if self.inference_calls is not None:
            self._instruments.invoke_agent_inference_calls.record(
                self.inference_calls,
                attributes=attributes,
                context=self._span_context,
            )
        if self.tool_calls is not None:
            self._instruments.invoke_agent_tool_calls.record(
                self.tool_calls,
                attributes=attributes,
                context=self._span_context,
            )

    def _record_metrics(self) -> None:
        duration_seconds = max(
            timeit.default_timer() - self._monotonic_start_s,
            0.0,
        )
        attributes = self._get_metric_attributes()
        self._instruments.invoke_agent_duration.record(
            duration_seconds,
            attributes=attributes,
            context=self._span_context,
        )
        call_attributes: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
        }
        if self._agent_name is not None:
            call_attributes[GenAI.GEN_AI_AGENT_NAME] = self._agent_name
        self._record_call_metrics(call_attributes)


class LocalAgentInvocation(_InternalAgentInvocation):
    """Represents an in-process agent invocation (INTERNAL span kind).

    Sets ``gen_ai.agent.invocation.root`` on the outermost in-process agent
    or workflow invocation.

    Use handler.invoke_local_agent() rather than constructing this directly.

    Reference:
        https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md#invoke-agent-internal-span
    """


# A sibling of LocalAgentInvocation, not an alias: released instrumentations
# tell workflows from agents with isinstance checks between the two classes.
class WorkflowInvocation(_InternalAgentInvocation):
    """Represents a workflow invocation: a predetermined sequence of
    operations (e.g. agent, LLM, tool, and retrieval invocations) that
    accepts input(s) and produces final output(s).

    Recorded as an ``invoke_agent`` INTERNAL span with
    ``gen_ai.operation.name`` set to ``invoke_workflow`` and the workflow name
    as ``gen_ai.agent.name``.

    Sets ``gen_ai.agent.invocation.root`` on the outermost in-process agent
    or workflow invocation.

    Use handler.workflow(name) rather than constructing this directly.

    Reference:
        https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md#invoke-agent-internal-span
    """

    @property
    def workflow_name(self) -> str | None:
        """The workflow name provided at construction time.

        .. deprecated:: 1.4b0
            Use :attr:`agent_name` instead.
        """
        return self.agent_name


class RemoteAgentInvocation(AgentInvocation):
    """Represents a remote agent invocation (CLIENT span kind).

    Use handler.invoke_remote_agent() rather than constructing this directly.

    ``gen_ai.provider.name`` is set at span creation and recorded on metrics
    only when ``provider`` is provided.

    Records ``gen_ai.request.stream`` on the span when ``request_stream`` is
    ``True`` (omitted for non-streaming requests and excluded from metrics).

    Reference:
        https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-invoke-agent.md
    """

    _exception_event_name = "gen_ai.client.invoke_agent.exception"

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        provider: str | None = None,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        agent_name: str | None = None,
        request_stream: bool | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (server_attributes.SERVER_ADDRESS, server_address),
                (server_attributes.SERVER_PORT, server_port),
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
            )
            if v is not None
        }
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook,
            span_kind=SpanKind.CLIENT,
            request_model=request_model,
            agent_name=agent_name,
            start_attributes=start_attributes,
            content_capturing_mode=content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )
        self._provider: str | None = provider
        self._server_address: str | None = server_address
        self._server_port: int | None = server_port
        self._data.provider_name = provider
        self._data.server_address = server_address
        self._data.server_port = server_port
        self._data.request_stream = request_stream

    @property
    def provider(self) -> str | None:
        """The provider name provided at construction time."""
        return self._data.provider_name or self._provider

    @property
    def server_address(self) -> str | None:
        """The server address provided at construction time."""
        return self._data.server_address

    @property
    def server_port(self) -> int | None:
        """The server port provided at construction time."""
        return self._data.server_port

    @property
    def agent_id(self) -> str | None:
        return self._data.agent_id

    @agent_id.setter
    def agent_id(self, value: str | None) -> None:
        self._data.agent_id = value

    @property
    def agent_version(self) -> str | None:
        return self._data.agent_version

    @agent_version.setter
    def agent_version(self, value: str | None) -> None:
        self._data.agent_version = value

    @property
    def previous_response_id(self) -> str | None:
        return self._data.request_previous_response_id

    @previous_response_id.setter
    def previous_response_id(self, value: str | None) -> None:
        self._data.request_previous_response_id = value

    @property
    def request_stream(self) -> bool | None:
        """Whether the remote agent request was made in streaming mode.

        Recorded as ``gen_ai.request.stream`` on the span only when ``True``.
        """
        return self._data.request_stream

    @request_stream.setter
    def request_stream(self, value: bool | None) -> None:
        self._data.request_stream = value

    @property
    def cache_write_input_tokens(self) -> int | None:
        """The number of cache write input tokens."""
        return self._data.usage_cache_write_input_tokens

    @cache_write_input_tokens.setter
    def cache_write_input_tokens(self, value: int | None) -> None:
        self._data.usage_cache_write_input_tokens = value

    @property
    def cache_creation_input_tokens(self) -> int | None:
        """The number of cache creation input tokens.

        .. deprecated:: 1.3b0
            Use :attr:`cache_write_input_tokens` instead.
        """
        return self._data.usage_cache_write_input_tokens

    @cache_creation_input_tokens.setter
    def cache_creation_input_tokens(self, value: int | None) -> None:
        self._data.usage_cache_write_input_tokens = value

    @property
    def cache_read_input_tokens(self) -> int | None:
        return self._data.usage_cache_read_input_tokens

    @cache_read_input_tokens.setter
    def cache_read_input_tokens(self, value: int | None) -> None:
        self._data.usage_cache_read_input_tokens = value

    def _get_agent_attributes(self) -> dict[str, AttributeValue]:
        attrs = super()._get_agent_attributes()
        optional_attrs = (
            (GenAI.GEN_AI_AGENT_ID, self._data.agent_id),
            (GenAI.GEN_AI_AGENT_VERSION, self._data.agent_version),
        )
        attrs.update({k: v for k, v in optional_attrs if v is not None})
        return attrs

    def _get_request_attributes(self) -> dict[str, AttributeValue]:
        attrs = super()._get_request_attributes()
        optional_attrs = (
            (
                GenAI.GEN_AI_PROVIDER_NAME,
                self._data.provider_name or self._provider,
            ),
            (
                GenAI.GEN_AI_REQUEST_STREAM,
                True if self.request_stream else None,
            ),
            (server_attributes.SERVER_ADDRESS, self._data.server_address),
            (server_attributes.SERVER_PORT, self._data.server_port),
        )
        attrs.update({k: v for k, v in optional_attrs if v is not None})
        if self._data.request_previous_response_id is not None:
            attrs[_GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID] = (
                self._data.request_previous_response_id
            )
        return attrs

    def _get_usage_attributes(self) -> dict[str, AttributeValue]:
        attrs = super()._get_usage_attributes()
        if self._data.usage_cache_write_input_tokens:
            attrs[_GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] = (
                self._data.usage_cache_write_input_tokens
            )
        if self._data.usage_cache_read_input_tokens:
            attrs[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = (
                self._data.usage_cache_read_input_tokens
            )
        return attrs

    def _get_duration_histogram(self) -> Histogram:
        return self._instruments.client_invoke_agent_duration

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs = (
            (
                GenAI.GEN_AI_PROVIDER_NAME,
                self._data.provider_name or self._provider,
            ),
            (
                GenAI.GEN_AI_AGENT_NAME,
                self._data.agent_name or self._agent_name,
            ),
            (
                GenAI.GEN_AI_REQUEST_MODEL,
                self._data.request_model or self._request_model,
            ),
            (
                server_attributes.SERVER_ADDRESS,
                self._data.server_address or self._server_address,
            ),
            (
                server_attributes.SERVER_PORT,
                self._data.server_port or self._server_port,
            ),
        )
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
            **{k: v for k, v in optional_attrs if v is not None},
        }
        attrs.update(self.metric_attributes)
        return attrs

    def _get_metric_token_counts(self) -> dict[str, int]:
        # gen_ai.client.token.usage requires gen_ai.provider.name; suppress
        # token metric samples when provider is unknown (semconv #707 only
        # relaxed provider on the client invoke_agent span and duration metric).
        if not self.provider:
            return {}
        counts: dict[str, int] = {}
        if self._data.usage_input_tokens is not None:
            counts[GenAI.GenAiTokenTypeValues.INPUT.value] = (
                self._data.usage_input_tokens
            )
        if self._data.usage_output_tokens is not None:
            counts[GenAI.GenAiTokenTypeValues.OUTPUT.value] = (
                self._data.usage_output_tokens
            )
        return counts

    def _record_metrics(self) -> None:
        attributes = self._get_metric_attributes()
        duration_seconds = max(
            timeit.default_timer() - self._monotonic_start_s,
            0.0,
        )
        self._get_duration_histogram().record(
            duration_seconds,
            attributes=attributes,
            context=self._span_context,
        )

        token_counts = self._get_metric_token_counts()
        if token_counts:
            # gen_ai.client.token.usage does not include gen_ai.agent.name;
            # keep token metric attributes compatible until token metrics are
            # removed from remote agent invocations.
            token_attributes = {
                k: v
                for k, v in attributes.items()
                if k != GenAI.GEN_AI_AGENT_NAME or k in self.metric_attributes
            }
            for token_type, token_count in token_counts.items():
                self._instruments.token_usage.record(
                    token_count,
                    attributes=token_attributes
                    | {GenAI.GEN_AI_TOKEN_TYPE: token_type},
                    context=self._span_context,
                )
