# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.trace import SpanKind, Tracer
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._invocation import (
    Error,
    GenAIInvocation,
    _serialize_scored_mappings,
)
from opentelemetry.util.genai.completion_hook import (
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.types import MemoryRecord
from opentelemetry.util.genai.utils import ContentCapturingMode
from opentelemetry.util.types import AttributeValue

_GEN_AI_MEMORY_STORE_ID: Final = "gen_ai.memory.store.id"
_GEN_AI_MEMORY_RECORD_ID: Final = "gen_ai.memory.record.id"
_GEN_AI_MEMORY_RECORD_COUNT: Final = "gen_ai.memory.record.count"
_GEN_AI_MEMORY_QUERY_TEXT: Final = "gen_ai.memory.query.text"
_GEN_AI_MEMORY_RECORDS: Final = "gen_ai.memory.records"


class MemoryInvocation(GenAIInvocation):
    """Represents a single GenAI memory client invocation (`gen_ai.memory.client`).

    Use ``handler.memory(operation_name, ...)`` rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-memory.md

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
        provider: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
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
        self.store_id: str | None = store_id
        self.record_id: str | None = record_id
        self.record_count: int | None = None
        self.provider: str | None = provider
        self.server_address: str | None = server_address
        self.server_port: int | None = server_port
        self.query_text: str | None = None
        self.records: Sequence[MemoryRecord] | None = None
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
            context=context,
            _attach_to_context=_attach_to_context,
        )

    @property
    def should_capture_content(self) -> bool:
        """Return True when memory content should be captured on the span."""
        return (
            self._should_capture_content_on_span and self.span.is_recording()
        )

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
        }
        if self.provider is not None:
            attrs[GenAI.GEN_AI_PROVIDER_NAME] = self.provider
        if self.server_address is not None:
            attrs[server_attributes.SERVER_ADDRESS] = self.server_address
        if self.server_port is not None:
            attrs[server_attributes.SERVER_PORT] = self.server_port
        attrs.update(self.metric_attributes)
        return attrs

    def _get_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (GenAI.GEN_AI_OPERATION_NAME, self._operation_name),
            (_GEN_AI_MEMORY_STORE_ID, self.store_id),
            (_GEN_AI_MEMORY_RECORD_ID, self.record_id),
            (
                _GEN_AI_MEMORY_RECORD_COUNT,
                int(self.record_count)
                if self.record_count is not None
                else None,
            ),
            (GenAI.GEN_AI_PROVIDER_NAME, self.provider),
            (server_attributes.SERVER_ADDRESS, self.server_address),
            (server_attributes.SERVER_PORT, self.server_port),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_content_attributes_for_span(self) -> dict[str, AttributeValue]:
        if (
            not self.span.is_recording()
            or not self._should_capture_content_on_span
        ):
            return {}
        records: list[AttributeValue] | None = (
            _serialize_scored_mappings(self.records)
            if self.records is not None
            else None
        )
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (_GEN_AI_MEMORY_QUERY_TEXT, self.query_text),
            (_GEN_AI_MEMORY_RECORDS, records),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        if self.span.is_recording():
            attributes = self._get_attributes()
            attributes.update(self._get_content_attributes_for_span())
            attributes.update(self.attributes)
            self.span.set_attributes(attributes)
        self._record_client_metrics()
