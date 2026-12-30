# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from opentelemetry.context import Context, get_value
from opentelemetry.logs import Logger
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.trace import SpanKind, Tracer
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    ContextData,
    Error,
    GenAIInvocation,
    _resolve_suppressed_content_and_hook,
)
from opentelemetry.util.genai.completion_hook import (
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.types import MemoryRecord
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    object_to_any_value,
)
from opentelemetry.util.types import AttributeValue

CLIENT_MEMORY_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.memory.context"
)

_GEN_AI_MEMORY_STORE_ID: Final = "gen_ai.memory.store.id"
_GEN_AI_MEMORY_RECORD_ID: Final = "gen_ai.memory.record.id"
_GEN_AI_MEMORY_RECORD_COUNT: Final = "gen_ai.memory.record.count"
_GEN_AI_MEMORY_QUERY_TEXT: Final = "gen_ai.memory.query.text"
_GEN_AI_MEMORY_RECORDS: Final = "gen_ai.memory.records"


@dataclass
class MemoryData(ContextData):
    """Typed data passed from inner memory invocations to the outer invocation."""

    store_id: str | None = None
    record_id: str | None = None
    record_count: int | None = None
    provider_name: str | None = None
    server_address: str | None = None
    server_port: int | None = None
    query_text: str | None = None
    records: Sequence[MemoryRecord] | None = None


class MemoryInvocation(GenAIInvocation):
    """Represents a single GenAI memory client invocation (`gen_ai.memory.client`).

    Use ``handler.memory(operation_name, ...)`` rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-memory-spans.md

    Semantic convention attributes for memory spans:
    - ``gen_ai.operation.name``: Operation name (Required; e.g., ``create_memory_store``,
      ``delete_memory_store``, ``search_memory``, ``create_memory``, ``update_memory``,
      ``upsert_memory``, ``delete_memory``).
    - ``error.type``: Error type if the operation failed (Conditionally Required).
    - ``gen_ai.memory.store.id``: Memory store identifier (set only when ``store_id`` is provided).
    - ``gen_ai.memory.record.id``: Memory record identifier (set only when ``record_id`` is provided).
    - ``gen_ai.memory.record.count``: Number of memory records (set only when ``record_count`` is provided).
    - ``gen_ai.provider.name``: Provider name (set only when ``provider`` is provided).
    - ``server.address``: Server address (set only when ``server_address`` is provided).
    - ``server.port``: Server port (set only when ``server_port`` is provided).
    - ``gen_ai.memory.query.text``: Query text (Opt-In, set on recording spans only when
      ``query_text`` is provided and span content capture is enabled).
    - ``gen_ai.memory.records``: Memory records (Opt-In, set on recording spans only when
      ``records`` is provided and span content capture is enabled).

    Content capturing modes:
    - ``NO_CONTENT``: Neither ``gen_ai.memory.query.text`` nor ``gen_ai.memory.records`` is captured.
    - ``SPAN_ONLY`` / ``SPAN_AND_EVENT``: ``query_text`` and ``records`` are recorded as span
      attributes when the span is recording.
    - ``EVENT_ONLY``: Drops both ``query_text`` and ``records`` without emitting a content event
      (memory spans do not emit content events).
    """

    _exception_event_name = "gen_ai.client.operation.exception"

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        operation_name: str,
        *,
        store_id: str | None = None,
        record_id: str | None = None,
        record_count: int | None = None,
        provider: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        query_text: str | None = None,
        records: Sequence[MemoryRecord] | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        start_span: bool = True,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> None:
        """Use handler.memory() instead of calling this directly."""
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (_GEN_AI_MEMORY_STORE_ID, store_id),
                (_GEN_AI_MEMORY_RECORD_ID, record_id),
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
                (server_attributes.SERVER_ADDRESS, server_address),
                (server_attributes.SERVER_PORT, server_port),
            )
            if v is not None
        }
        self._data: MemoryData = MemoryData(
            store_id=store_id,
            record_id=record_id,
            record_count=record_count,
            provider_name=provider,
            server_address=server_address,
            server_port=server_port,
            query_text=query_text,
            records=records,
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            _NoOpCompletionHook(),
            operation_name=operation_name,
            span_name=operation_name,
            span_kind=SpanKind.CLIENT,
            start_attributes=start_attributes,
            content_capturing_mode=content_capturing_mode,
            start_span=start_span,
            context=context,
            _attach_to_context=_attach_to_context,
            attributes=self._data.attributes,
            metric_attributes=self._data.metric_attributes,
            context_key=CLIENT_MEMORY_CONTEXT_KEY,
            dataclass_class_object=lambda: MemoryData(
                capture_content=self._should_capture_content_on_span
            ),
        )
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

    @property
    def store_id(self) -> str | None:
        return self._data.store_id

    @store_id.setter
    def store_id(self, value: str | None) -> None:
        self._data.store_id = value

    @property
    def record_id(self) -> str | None:
        return self._data.record_id

    @record_id.setter
    def record_id(self, value: str | None) -> None:
        self._data.record_id = value

    @property
    def record_count(self) -> int | None:
        return self._data.record_count

    @record_count.setter
    def record_count(self, value: int | None) -> None:
        self._data.record_count = value

    @property
    def provider(self) -> str | None:
        return self._data.provider_name

    @property
    def server_address(self) -> str | None:
        return self._data.server_address

    @property
    def server_port(self) -> int | None:
        return self._data.server_port

    @property
    def query_text(self) -> str | None:
        return self._data.query_text

    @query_text.setter
    def query_text(self, value: str | None) -> None:
        self._data.query_text = value

    @property
    def records(self) -> Sequence[MemoryRecord] | None:
        return self._data.records

    @records.setter
    def records(self, value: Sequence[MemoryRecord] | None) -> None:
        self._data.records = value

    def _enrich_from_context(self, data: MemoryData) -> None:
        """Enrich invocation attributes from context data published by inner invocations."""
        self._merge_content_context_data(
            self._data, data, ("query_text", "records")
        )

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
        }
        if self._data.provider_name is not None:
            attrs[GenAI.GEN_AI_PROVIDER_NAME] = self._data.provider_name
        if self._data.server_address is not None:
            attrs[server_attributes.SERVER_ADDRESS] = self._data.server_address
        if self._data.server_port is not None:
            attrs[server_attributes.SERVER_PORT] = self._data.server_port
        attrs.update(self.metric_attributes)
        return attrs

    def _get_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (GenAI.GEN_AI_OPERATION_NAME, self._operation_name),
            (_GEN_AI_MEMORY_STORE_ID, self._data.store_id),
            (_GEN_AI_MEMORY_RECORD_ID, self._data.record_id),
            (
                _GEN_AI_MEMORY_RECORD_COUNT,
                int(self._data.record_count)
                if self._data.record_count is not None
                else None,
            ),
            (GenAI.GEN_AI_PROVIDER_NAME, self._data.provider_name),
            (server_attributes.SERVER_ADDRESS, self._data.server_address),
            (server_attributes.SERVER_PORT, self._data.server_port),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_content_attributes_for_span(self) -> dict[str, AttributeValue]:
        if (
            not self.span.is_recording()
            or not self._should_capture_content_on_span
        ):
            return {}
        converted_records: AttributeValue | None = None
        if self._data.records is not None:
            converted_records = object_to_any_value(list(self._data.records))
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (_GEN_AI_MEMORY_QUERY_TEXT, self._data.query_text),
            (_GEN_AI_MEMORY_RECORDS, converted_records),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _apply_finish(self, error: Error | None = None) -> None:
        self._apply_finish_with_context(
            self._data, self._enrich_from_context, error
        )


class SuppressedMemoryInvocation(MemoryInvocation):
    """Represents a memory invocation running inside an active memory context."""

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        operation_name: str,
        *,
        store_id: str | None = None,
        record_id: str | None = None,
        record_count: int | None = None,
        provider: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        query_text: str | None = None,
        records: Sequence[MemoryRecord] | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> None:
        ctx_data = get_value(CLIENT_MEMORY_CONTEXT_KEY, context=context)
        (
            self._capture_content_to_context,
            _upload_completion,
            effective_content_mode,
            _,
        ) = _resolve_suppressed_content_and_hook(
            ctx_data, content_capturing_mode, None
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            operation_name,
            store_id=store_id,
            record_id=record_id,
            record_count=record_count,
            provider=provider,
            server_address=server_address,
            server_port=server_port,
            query_text=query_text,
            records=records,
            content_capturing_mode=effective_content_mode,
            start_span=False,
            context=context,
            _attach_to_context=_attach_to_context,
        )
        self._capture_content_to_context = (
            self._capture_content_to_context
            and self._should_capture_content_on_span
        )

    def publish_to_context(self, data: MemoryData) -> None:
        """Publish invocation attributes to the active memory context."""
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

        if (
            not self._capture_content_to_context
            or not self._should_capture_content_on_span
        ):
            self._data.query_text = None
            self._data.records = None

        data.merge(self._data, overwrite=True)

    def _finish(self, error: Error | None = None) -> None:
        self._finish_suppressed_with_context(
            CLIENT_MEMORY_CONTEXT_KEY, MemoryData, self.publish_to_context
        )

    def _apply_finish(self, error: Error | None = None) -> None:
        pass
