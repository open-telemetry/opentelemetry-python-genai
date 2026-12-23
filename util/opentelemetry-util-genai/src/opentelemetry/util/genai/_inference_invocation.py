# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import timeit
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.context import Context, get_value
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.metrics import Counter, Histogram
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.trace import (
    SpanKind,
    Tracer,
)
from opentelemetry.util.genai._inference_base import (
    _BaseInferenceInvocation,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    _GEN_AI_RESPONSE_CACHED,
    ContextData,
    Error,
    _is_active_completion_hook,
    _resolve_suppressed_content_and_hook,
    _strip_cached_usage_attributes,
    get_content_attributes,
)
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    ErrorTypeResolver,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    SystemInstructionPart,
    ToolDefinition,
)
from opentelemetry.util.types import AttributeValue

_GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID: Final = (
    "gen_ai.request.previous_response.id"
)
_GEN_AI_CONVERSATION_COMPACTED: Final = "gen_ai.conversation.compacted"
_GEN_AI_PROMPT_VERSION: Final = "gen_ai.prompt.version"
_GEN_AI_REQUEST_SERVICE_TIER: Final = "gen_ai.request.service_tier"
_GEN_AI_RESPONSE_SERVICE_TIER: Final = "gen_ai.response.service_tier"
_GEN_AI_TOKEN_MODALITY: Final = "gen_ai.token.modality"


CLIENT_INFERENCE_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.inference.context"
)


@dataclass
class InferenceData(ContextData):
    """Typed data passed from inner inference invocations to the outer invocation."""

    conversation_id: str | None = None
    conversation_compacted: bool | None = None
    error_type: str | None = None
    input_messages: Sequence[InputMessage] | None = None
    operation_name: str | None = None
    output_messages: Sequence[OutputMessage] | None = None
    output_type: str | None = None
    prompt_name: str | None = None
    prompt_variable: Mapping[str, object] | None = None
    prompt_version: str | None = None
    provider_name: str | None = None
    request_choice_count: int | None = None
    request_frequency_penalty: float | None = None
    request_max_tokens: int | None = None
    request_model: str | None = None
    request_presence_penalty: float | None = None
    request_previous_response_id: str | None = None
    request_reasoning_level: str | None = None
    request_seed: int | None = None
    request_stop_sequences: list[str] | None = None
    request_stream: bool | None = None
    request_temperature: float | None = None
    request_top_k: int | None = None
    request_top_p: float | None = None
    response_finish_reasons: list[str] | None = None
    response_id: str | None = None
    response_model: str | None = None
    response_time_to_first_chunk: float | None = None
    server_address: str | None = None
    server_port: int | None = None
    system_instructions: (
        Sequence[SystemInstructionPart] | Sequence[MessagePart] | None
    ) = None
    tool_definitions: list[ToolDefinition] | None = None
    usage_audio_cache_read_input_tokens: int | None = None
    usage_audio_input_tokens: int | None = None
    usage_audio_output_tokens: int | None = None
    usage_cache_read_input_tokens: int | None = None
    usage_cache_write_input_tokens: int | None = None
    usage_image_cache_read_input_tokens: int | None = None
    usage_image_input_tokens: int | None = None
    usage_image_output_tokens: int | None = None
    usage_input_tokens: int | None = None
    usage_output_tokens: int | None = None
    usage_reasoning_output_tokens: int | None = None
    usage_text_cache_read_input_tokens: int | None = None
    usage_text_input_tokens: int | None = None
    usage_text_output_tokens: int | None = None
    request_service_tier: str | None = None
    response_service_tier: str | None = None
    response_cached: Literal[True] | None = None


class InferenceInvocation(_BaseInferenceInvocation):
    """Represents a single LLM chat/completion call.

    Use handler.inference(provider) rather than constructing this directly.
    """

    _exception_event_name = "gen_ai.client.inference.exception"

    # Set once the invocation is handed to a stream wrapper.
    _request_stream: bool | None = None
    _ttfc_seconds: float | None = None
    _stream_last_chunk_at: float | None = None
    _stream_response_service_tier: str | None = None

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        operation_name: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        start_span: bool = True,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        operation_name = (
            operation_name or GenAI.GenAiOperationNameValues.CHAT.value
        )
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
                (GenAI.GEN_AI_REQUEST_MODEL, request_model),
                (server_attributes.SERVER_ADDRESS, server_address),
                (server_attributes.SERVER_PORT, server_port),
            )
            if v is not None
        }
        self.data: InferenceData = InferenceData(
            provider_name=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            conversation_id=conversation_id,
            operation_name=operation_name,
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
            span_name=f"{operation_name} {request_model}"
            if request_model
            else operation_name,
            span_kind=SpanKind.CLIENT,
            error_type_resolver=error_type_resolver,
            start_attributes=start_attributes,
            context=context,
            conversation_id=conversation_id,
            content_capturing_mode=content_capturing_mode,
            start_span=start_span,
            _attach_to_context=_attach_to_context,
            attributes=self.data.attributes,
            metric_attributes=self.data.metric_attributes,
            context_key=CLIENT_INFERENCE_CONTEXT_KEY,
            dataclass_class_object=InferenceData,
        )
        self._provider: str = provider
        self._request_model: str | None = request_model
        self._server_address: str | None = server_address
        self._server_port: int | None = server_port
        self.data.attributes = self.attributes
        self.data.metric_attributes = self.metric_attributes
        self._emit_event: bool = self._logger.enabled(
            context=self._span_context,
            severity_number=SeverityNumber.DEBUG,
            event_name="gen_ai.client.inference.operation.details",
        )

    @property
    def _inference_data(self) -> InferenceData:
        return self.data

    @property
    def temperature(self) -> float | None:
        return self.data.request_temperature

    @temperature.setter
    def temperature(self, value: float | None) -> None:
        self.data.request_temperature = value

    @property
    def top_p(self) -> float | None:
        return self.data.request_top_p

    @top_p.setter
    def top_p(self, value: float | None) -> None:
        self.data.request_top_p = value

    @property
    def top_k(self) -> int | None:
        return self.data.request_top_k

    @top_k.setter
    def top_k(self, value: int | None) -> None:
        self.data.request_top_k = value

    @property
    def frequency_penalty(self) -> float | None:
        return self.data.request_frequency_penalty

    @frequency_penalty.setter
    def frequency_penalty(self, value: float | None) -> None:
        self.data.request_frequency_penalty = value

    @property
    def presence_penalty(self) -> float | None:
        return self.data.request_presence_penalty

    @presence_penalty.setter
    def presence_penalty(self, value: float | None) -> None:
        self.data.request_presence_penalty = value

    @property
    def stop_sequences(self) -> list[str] | None:
        return self.data.request_stop_sequences

    @stop_sequences.setter
    def stop_sequences(self, value: Sequence[str] | None) -> None:
        self.data.request_stop_sequences = (
            list(value) if value is not None else None
        )

    @property
    def seed(self) -> int | None:
        return self.data.request_seed

    @seed.setter
    def seed(self, value: int | None) -> None:
        self.data.request_seed = value

    @property
    def request_choice_count(self) -> int | None:
        return self.data.request_choice_count

    @request_choice_count.setter
    def request_choice_count(self, value: int | None) -> None:
        self.data.request_choice_count = value

    @property
    def request_stream(self) -> bool | None:
        return (
            self._request_stream
            if self._request_stream is not None
            else self.data.request_stream
        )

    @request_stream.setter
    def request_stream(self, value: bool | None) -> None:
        self._request_stream = value
        self.data.request_stream = value

    @property
    def request_service_tier(self) -> str | None:
        """Service tier passed to the provider, recorded as ``gen_ai.request.service_tier``."""
        return self.data.request_service_tier

    @request_service_tier.setter
    def request_service_tier(self, value: str | None) -> None:
        self.data.request_service_tier = value

    @property
    def response_service_tier(self) -> str | None:
        """Service tier returned by the provider, recorded as ``gen_ai.response.service_tier``.

        Also recorded on inference metrics. Streaming timing metrics only carry
        it when it is set by the time the first chunk is recorded.
        """
        return self.data.response_service_tier

    @response_service_tier.setter
    def response_service_tier(self, value: str | None) -> None:
        self.data.response_service_tier = value

    @property
    def response_cached(self) -> bool:
        """Whether the entire response was served from a response cache.

        Set to ``True`` only for full-response cache hits, not partial hits or
        prompt/prefix caching. When ``True``, records
        ``gen_ai.response.cached`` as ``True`` on the span, details event,
        duration, and per-operation token histograms, records ``0`` on those
        token histograms, and omits ``gen_ai.usage.*`` attributes and
        ``gen_ai.client.inference.usage.*`` counters.

        ``False`` and ``None`` are not emitted and do not override a nested
        invocation's ``True``. Streaming timing metrics are skipped for chunks
        recorded while this (or the active inference context) is ``True``, so
        set it by the first chunk to omit them all;
        ``gen_ai.response.time_to_first_chunk`` is still recorded when a chunk
        arrives.
        """
        return bool(self.data.response_cached)

    @response_cached.setter
    def response_cached(self, value: bool | None) -> None:
        # Store None for False so ContextData.merge never lets an outer or
        # middle cache miss overwrite an inner cache hit.
        self.data.response_cached = True if value else None

    @property
    def ttfc_seconds(self) -> float | None:
        return self.data.response_time_to_first_chunk

    @ttfc_seconds.setter
    def ttfc_seconds(self, value: float | None) -> None:
        self.data.response_time_to_first_chunk = value

    @property
    def cache_creation_input_tokens(self) -> int | None:
        """
        .. deprecated:: 1.3b0
            Use :attr:`cache_write_input_tokens` instead.
        """
        return self.data.usage_cache_write_input_tokens

    @cache_creation_input_tokens.setter
    def cache_creation_input_tokens(self, value: int | None) -> None:
        self.data.usage_cache_write_input_tokens = value

    @property
    def previous_response_id(self) -> str | None:
        return self.data.request_previous_response_id

    @previous_response_id.setter
    def previous_response_id(self, value: str | None) -> None:
        self.data.request_previous_response_id = value

    @property
    def conversation_compacted(self) -> bool | None:
        return self.data.conversation_compacted

    @conversation_compacted.setter
    def conversation_compacted(self, value: bool | None) -> None:
        self.data.conversation_compacted = value

    @property
    def prompt_name(self) -> str | None:
        return self.data.prompt_name

    @prompt_name.setter
    def prompt_name(self, value: str | None) -> None:
        self.data.prompt_name = value

    @property
    def prompt_version(self) -> str | None:
        return self.data.prompt_version

    @prompt_version.setter
    def prompt_version(self, value: str | None) -> None:
        self.data.prompt_version = value

    @property
    def prompt_variables(self) -> Mapping[str, object] | None:
        """Variables passed to the prompt template.

        Recorded as the structured ``gen_ai.prompt.variables`` attribute when
        content capturing is enabled.
        """
        return self.data.prompt_variable

    @prompt_variables.setter
    def prompt_variables(self, value: Mapping[str, object] | None) -> None:
        self.data.prompt_variable = value

    def _get_message_attributes(
        self, *, for_span: bool
    ) -> dict[str, AttributeValue]:
        return get_content_attributes(
            input_messages=self.input_messages,
            output_messages=self.output_messages,
            system_instruction=self.system_instruction,
            tool_definitions=self.tool_definitions,
            prompt_variables=self.prompt_variables,
            for_span=for_span,
            content_capturing_mode=self._content_capturing_mode,
        )

    def record_stream_chunk(self) -> None:
        """Mark the request as streamed and record one output chunk arriving."""
        if self._finished:
            return
        self._request_stream = True
        self._on_stream_chunk(timeit.default_timer())

    def _on_stream_chunk(self, chunk_at: float) -> None:
        """Record streaming timing for one output chunk as it arrives.

        The first chunk's delta from the invocation start is the
        time-to-first-chunk; each later chunk's delta from the previous one is
        the inter-chunk gap.

        Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md#metric-gen_aiclientoperationtime_to_first_chunk
        """
        last_chunk_at = (
            self._stream_last_chunk_at
            if self._stream_last_chunk_at is not None
            else self._monotonic_start_s
        )

        self._stream_last_chunk_at = chunk_at
        delta = max(chunk_at - last_chunk_at, 0.0)
        is_first_chunk = self._ttfc_seconds is None
        if is_first_chunk:
            self._ttfc_seconds = delta
            self._stream_response_service_tier = (
                self.data.response_service_tier
            )
        self.data.request_stream = True
        self.data.response_time_to_first_chunk = self._ttfc_seconds

        if not self._start_span or self._is_response_cached():
            return

        attributes = self._get_metric_attributes()
        # Streaming timing metrics keep the tier known at the first chunk so
        # all measurements from one stream share the same value.
        attributes.pop(_GEN_AI_RESPONSE_SERVICE_TIER, None)
        if self._stream_response_service_tier is not None:
            attributes[_GEN_AI_RESPONSE_SERVICE_TIER] = (
                self._stream_response_service_tier
            )
        if is_first_chunk:
            self._instruments.time_to_first_chunk.record(
                delta,
                attributes=attributes,
                context=self._span_context,
            )
        else:
            self._instruments.time_per_output_chunk.record(
                delta,
                attributes=attributes,
                context=self._span_context,
            )

    def _is_response_cached(self) -> bool:
        if self.data.response_cached:
            return True
        ctx_data = get_value(
            CLIENT_INFERENCE_CONTEXT_KEY, context=self._span_context
        )
        return isinstance(ctx_data, InferenceData) and bool(
            ctx_data.response_cached
        )

    def _get_token_usage_attributes(self) -> dict[str, AttributeValue]:
        if self.data.response_cached:
            return {}
        return super()._get_token_usage_attributes()

    def _get_attributes(self) -> dict[str, AttributeValue]:
        attrs = self._get_common_attributes()
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (
                GenAI.GEN_AI_CONVERSATION_ID,
                self.conversation_id or self.data.conversation_id,
            ),
            (GenAI.GEN_AI_REQUEST_STREAM, self.request_stream),
            (GenAI.GEN_AI_REQUEST_TEMPERATURE, self.data.request_temperature),
            (GenAI.GEN_AI_REQUEST_TOP_P, self.data.request_top_p),
            (GenAI.GEN_AI_REQUEST_TOP_K, self.data.request_top_k),
            (
                GenAI.GEN_AI_REQUEST_FREQUENCY_PENALTY,
                self.data.request_frequency_penalty,
            ),
            (
                GenAI.GEN_AI_REQUEST_PRESENCE_PENALTY,
                self.data.request_presence_penalty,
            ),
            (
                GenAI.GEN_AI_REQUEST_STOP_SEQUENCES,
                self.data.request_stop_sequences,
            ),
            (GenAI.GEN_AI_REQUEST_SEED, self.data.request_seed),
            (_GEN_AI_REQUEST_SERVICE_TIER, self.data.request_service_tier),
            (_GEN_AI_RESPONSE_SERVICE_TIER, self.data.response_service_tier),
            (
                GenAI.GEN_AI_REQUEST_CHOICE_COUNT,
                self.data.request_choice_count,
            ),
            (
                _GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID,
                self.data.request_previous_response_id,
            ),
            (
                _GEN_AI_CONVERSATION_COMPACTED,
                True if self.data.conversation_compacted else None,
            ),
            (
                GenAI.GEN_AI_PROMPT_NAME,
                self.data.prompt_name,
            ),
            (
                _GEN_AI_PROMPT_VERSION,
                self.data.prompt_version,
            ),
            (
                GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK,
                self.data.response_time_to_first_chunk,
            ),
            (
                _GEN_AI_RESPONSE_CACHED,
                True if self.data.response_cached else None,
            ),
        )
        attrs.update({k: v for k, v in optional_attrs if v is not None})
        return attrs

    def _enrich_from_context(self, data: InferenceData) -> None:
        """Enrich invocation attributes from context data published by inner invocations.

        Outer (root) attributes take precedence over inner values. Inner
        invocations never override content capture fields unless explicitly enabled.
        """
        input_messages = self.data.input_messages
        output_messages = self.data.output_messages
        system_instructions = self.data.system_instructions
        prompt_variable = self.data.prompt_variable
        tool_definitions = self.data.tool_definitions

        self._merge_context_data(self.data, data)

        if data.capture_content:
            self.data.input_messages = (
                input_messages if input_messages else data.input_messages
            )
            self.data.output_messages = (
                output_messages if output_messages else data.output_messages
            )
            self.data.system_instructions = (
                system_instructions
                if system_instructions
                else data.system_instructions
            )
            self.data.prompt_variable = (
                prompt_variable if prompt_variable else data.prompt_variable
            )
            self.data.tool_definitions = (
                tool_definitions if tool_definitions else data.tool_definitions
            )
        else:
            self.data.input_messages = input_messages
            self.data.output_messages = output_messages
            self.data.system_instructions = system_instructions
            self.data.prompt_variable = prompt_variable
            self.data.tool_definitions = tool_definitions

    def _get_duration_histogram(self) -> Histogram:
        return self._instruments.inference_duration

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs = dict(self._start_attributes)
        if self.data.provider_name is not None:
            attrs[GenAI.GEN_AI_PROVIDER_NAME] = self.data.provider_name
        if self.data.request_model is not None:
            attrs[GenAI.GEN_AI_REQUEST_MODEL] = self.data.request_model
        if self.data.response_model is not None:
            attrs[GenAI.GEN_AI_RESPONSE_MODEL] = self.data.response_model
        if self.data.response_service_tier is not None:
            attrs[_GEN_AI_RESPONSE_SERVICE_TIER] = (
                self.data.response_service_tier
            )
        if self.data.response_cached:
            attrs[_GEN_AI_RESPONSE_CACHED] = True
        if self.data.server_address is not None:
            attrs[server_attributes.SERVER_ADDRESS] = self.data.server_address
        if self.data.server_port is not None:
            attrs[server_attributes.SERVER_PORT] = self.data.server_port
        attrs.update(self.metric_attributes)
        return attrs

    def _record_token_metrics(
        self, attributes: dict[str, AttributeValue]
    ) -> None:
        """Record aggregate histograms and positive modality-aware usage counters."""
        if self.data.response_cached:
            for histogram in (
                self._instruments.inference_input_tokens,
                self._instruments.inference_output_tokens,
            ):
                histogram.record(
                    0,
                    attributes=attributes,
                    context=self._span_context,
                )
            return
        input_tokens = self.input_tokens
        if input_tokens is None:
            input_tokens = sum(
                count
                for count in (
                    self.text_input_tokens,
                    self.image_input_tokens,
                    self.audio_input_tokens,
                )
                if count is not None and count > 0
            )
        output_tokens = self.output_tokens
        if output_tokens is None:
            output_tokens = sum(
                count
                for count in (
                    self.text_output_tokens,
                    self.image_output_tokens,
                    self.audio_output_tokens,
                )
                if count is not None and count > 0
            )
        self._instruments.inference_input_tokens.record(
            input_tokens,
            attributes=attributes,
            context=self._span_context,
        )
        self._instruments.inference_output_tokens.record(
            output_tokens,
            attributes=attributes,
            context=self._span_context,
        )
        for counter, total, modalities in (
            (
                self._instruments.inference_usage_input_tokens,
                self.input_tokens,
                (
                    (Modality.TEXT, self.text_input_tokens),
                    (Modality.IMAGE, self.image_input_tokens),
                    (Modality.AUDIO, self.audio_input_tokens),
                ),
            ),
            (
                self._instruments.inference_usage_output_tokens,
                self.output_tokens,
                (
                    (Modality.TEXT, self.text_output_tokens),
                    (Modality.IMAGE, self.image_output_tokens),
                    (Modality.AUDIO, self.audio_output_tokens),
                ),
            ),
            (
                self._instruments.inference_usage_cache_read_input_tokens,
                self.cache_read_input_tokens,
                (
                    (Modality.TEXT, self.text_cache_read_input_tokens),
                    (Modality.IMAGE, self.image_cache_read_input_tokens),
                    (Modality.AUDIO, self.audio_cache_read_input_tokens),
                ),
            ),
            (
                self._instruments.inference_usage_cache_write_input_tokens,
                self.cache_write_input_tokens,
                (),
            ),
        ):
            self._record_token_usage(counter, total, modalities, attributes)
        if self.thinking_tokens is not None and self.thinking_tokens > 0:
            self._instruments.inference_usage_reasoning_output_tokens.add(
                self.thinking_tokens,
                attributes=attributes,
                context=self._span_context,
            )

    def _record_token_usage(
        self,
        counter: Counter,
        total: int | None,
        modalities: tuple[tuple[str, int | None], ...],
        attributes: dict[str, AttributeValue],
    ) -> None:
        if (
            total is not None
            and sum(
                count
                for _, count in modalities
                if count is not None and count > 0
            )
            > total
        ):
            modalities = ()
        known_tokens = 0
        for modality, count in modalities:
            if count is not None and count > 0:
                counter.add(
                    count,
                    attributes=attributes | {_GEN_AI_TOKEN_MODALITY: modality},
                    context=self._span_context,
                )
                known_tokens += count
        if total is not None and total > known_tokens:
            counter.add(
                total - known_tokens,
                attributes=attributes | {_GEN_AI_TOKEN_MODALITY: "unknown"},
                context=self._span_context,
            )

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        ctx_data = get_value(
            CLIENT_INFERENCE_CONTEXT_KEY, context=self._span_context
        )
        if isinstance(ctx_data, InferenceData):
            self._enrich_from_context(ctx_data)
        self.data.attributes = self.attributes
        self.data.metric_attributes = self.metric_attributes
        if self._request_stream is not None:
            self.data.request_stream = self._request_stream
        attributes: dict[str, AttributeValue] = {}
        attributes.update(self._get_attributes())
        attributes.update(self._get_message_attributes(for_span=True))
        attributes.update(self.attributes)
        if self.data.response_cached:
            attributes = _strip_cached_usage_attributes(attributes)
        start_keys = set(self._start_attributes)
        span_attributes = {
            k: v for k, v in attributes.items() if k not in start_keys
        }
        self.span.set_attributes(span_attributes)
        self._record_client_metrics()
        log_record = self._maybe_create_event()
        self._call_completion_hook(
            inputs=self.input_messages,
            outputs=self.output_messages,
            system_instruction=self.system_instruction,
            tool_definitions=self.tool_definitions,
            log_record=log_record,
        )
        if log_record is not None:
            self._logger.emit(log_record)

    def _maybe_create_event(self) -> LogRecord | None:
        """Emit a gen_ai.client.inference.operation.details event.

        For more details, see the semantic convention documentation:
        https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-events.md#event-eventgen_aiclientinferenceoperationdetails
        """
        if not self._emit_event:
            return None

        attributes: dict[str, AttributeValue] = {}
        attributes.update(self._start_attributes)
        attributes.update(self._get_attributes())
        attributes.update(self._get_message_attributes(for_span=False))
        attributes.update(self.attributes)
        if self.data.response_cached:
            attributes = _strip_cached_usage_attributes(attributes)
        if _is_active_completion_hook(self._completion_hook):
            # Hooks run before emission and may mutate the content models.
            attributes = dict(BoundedAttributes(attributes=attributes))
        return LogRecord(
            event_name="gen_ai.client.inference.operation.details",
            attributes=attributes,
            context=self._span_context,
            severity_number=SeverityNumber.DEBUG,
        )


class SuppressedInferenceInvocation(InferenceInvocation):
    """Represents an inference invocation running inside an active inference context.

    Suppresses span creation, metrics, and events. On stop or fail, publishes its
    attributes to the active inference context.
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        operation_name: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> None:
        ctx_data = get_value(CLIENT_INFERENCE_CONTEXT_KEY, context=context)
        (
            self._capture_content_to_context,
            self._upload_completion,
            effective_content_mode,
            effective_completion_hook,
        ) = _resolve_suppressed_content_and_hook(
            ctx_data, content_capturing_mode, completion_hook
        )

        super().__init__(
            tracer,
            instruments,
            logger,
            effective_completion_hook,
            provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            operation_name=operation_name,
            error_type_resolver=error_type_resolver,
            content_capturing_mode=effective_content_mode,
            start_span=False,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    @property
    def response_cached(self) -> bool:
        return super().response_cached

    @response_cached.setter
    def response_cached(self, value: bool | None) -> None:
        self.data.response_cached = True if value else None
        if value:
            ctx_data = get_value(
                CLIENT_INFERENCE_CONTEXT_KEY, context=self._span_context
            )
            if isinstance(ctx_data, InferenceData):
                ctx_data.response_cached = True

    def _on_stream_chunk(self, chunk_at: float) -> None:
        super()._on_stream_chunk(chunk_at)
        self.data.request_stream = True
        self.data.response_time_to_first_chunk = self._ttfc_seconds

    def publish_to_context(self, data: InferenceData) -> None:
        """Publish invocation attributes to the active inference context."""
        # Sync fields managed on base GenAIInvocation onto self.data before merging.
        self.data.conversation_id = self.conversation_id
        self.data.attributes = self.attributes
        self.data.metric_attributes = self.metric_attributes
        if self._request_stream is not None:
            self.data.request_stream = self._request_stream

        # Prevent inner content from merging into context when content capture is off,
        # such as when messages were populated only for completion hook upload.
        if not self._capture_content_to_context:
            self.data.input_messages = None
            self.data.output_messages = None
            self.data.system_instructions = None
            self.data.tool_definitions = None
            self.data.prompt_variable = None

        # Overwrite so later inner invocations update the context; the root invocation enriches with overwrite=False.
        data.merge(self.data, overwrite=True)

    def _finish(self, error: Error | None = None) -> None:
        if self._finished:
            return
        self._finished = True

        if self.data.response_finish_reasons is None:
            self.data.response_finish_reasons = self._get_finish_reasons()

        if self._upload_completion:
            self._call_completion_hook(
                inputs=self.input_messages,
                outputs=self.output_messages,
                system_instruction=self.system_instruction,
                tool_definitions=self.tool_definitions,
                log_record=None,
            )

        ctx_data = get_value(
            CLIENT_INFERENCE_CONTEXT_KEY, context=self._span_context
        )
        if isinstance(ctx_data, InferenceData):
            self.publish_to_context(ctx_data)

    def _apply_finish(self, error: Error | None = None) -> None:
        pass


@dataclass
class LLMInvocation:
    """Deprecated compatibility data container for an LLM invocation.

    Use ``handler.inference()`` to create an ``InferenceInvocation`` instead.
    """

    request_model: str | None = None
    input_messages: list[InputMessage] = field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    output_messages: list[OutputMessage] = field(default_factory=list)  # pyright: ignore[reportUnknownVariableType]
    system_instruction: (  # pyright: ignore[reportUnknownVariableType]
        list[SystemInstructionPart] | list[MessagePart]
    ) = field(default_factory=list)
    provider: str | None = None
    response_model_name: str | None = None
    response_id: str | None = None
    finish_reasons: list[str] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    attributes: dict[str, AttributeValue] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]
    """Additional attributes to set on spans and/or events. Not set on metrics."""
    metric_attributes: dict[str, AttributeValue] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]
    """Additional attributes to set on metrics. Must be low cardinality. Not set on spans or events."""
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    stop_sequences: list[str] | None = None
    seed: int | None = None
    server_address: str | None = None
    server_port: int | None = None
