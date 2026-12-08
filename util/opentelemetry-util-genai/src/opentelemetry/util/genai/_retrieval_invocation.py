# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    CompletionHook,
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.types import RetrievalDocument
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    object_to_any_value,
)
from opentelemetry.util.types import AttributeValue

CLIENT_RETRIEVAL_CONTEXT_KEY: Final[str] = (
    "opentelemetry.genai.client.retrieval.context"
)
_GEN_AI_RETRIEVAL_TOP_K: Final = "gen_ai.retrieval.top_k"


@dataclass
class RetrievalData(ContextData):
    """Typed data passed from inner retrieval invocations to the outer invocation."""

    data_source_id: str | None = None
    provider_name: str | None = None
    request_model: str | None = None
    server_address: str | None = None
    server_port: int | None = None
    retrieval_top_k: int | None = None
    retrieval_query_text: str | None = None
    retrieval_documents: (
        Sequence[RetrievalDocument | Mapping[str, object]] | None
    ) = None


class RetrievalInvocation(GenAIInvocation):
    """Represents a single retrieval invocation (retrieval span).

    Use handler.retrieval() rather than constructing this directly.

    Reference: https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-spans.md#retrievals

    Semantic convention attributes for retrieval spans:
    - gen_ai.operation.name: "retrieval" (Required)
    - error.type: Error type if operation failed (Conditionally Required)
    - gen_ai.data_source.id: Data source identifier (Conditionally Required, when applicable)
    - gen_ai.provider.name: Provider name (Conditionally Required, when applicable)
    - gen_ai.request.model: Model name if applicable (Conditionally Required, if available)
    - server.port: Server port (Conditionally Required, if server.address is set)
    - gen_ai.retrieval.top_k: Maximum number of documents to return (Recommended)
    - server.address: Server address (Recommended)
    - gen_ai.retrieval.documents: Retrieved documents (Opt-In, may contain sensitive data)
    - gen_ai.retrieval.query.text: Query text (Opt-In, may contain sensitive data)
    """

    _exception_event_name = "gen_ai.client.operation.exception"
    _supports_legacy_completion_hook = False

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        *,
        completion_hook: CompletionHook | None = None,
        data_source_id: str | None = None,
        provider: str | None = None,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        start_span: bool = True,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> None:
        """Use handler.retrieval() instead of calling this directly."""
        _operation_name = GenAI.GenAiOperationNameValues.RETRIEVAL.value
        start_attributes: dict[str, AttributeValue] = {
            k: v
            for k, v in (
                (GenAI.GEN_AI_DATA_SOURCE_ID, data_source_id),
                (GenAI.GEN_AI_PROVIDER_NAME, provider),
                (GenAI.GEN_AI_REQUEST_MODEL, request_model),
                (server_attributes.SERVER_ADDRESS, server_address),
                (server_attributes.SERVER_PORT, server_port),
            )
            if v is not None
        }
        self._data: RetrievalData = RetrievalData(
            data_source_id=data_source_id,
            provider_name=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
        )
        super().__init__(
            tracer,
            instruments,
            logger,
            completion_hook
            if completion_hook is not None
            else _NoOpCompletionHook(),
            operation_name=_operation_name,
            span_name=f"{_operation_name} {data_source_id}"
            if data_source_id
            else _operation_name,
            span_kind=SpanKind.CLIENT,
            start_attributes=start_attributes,
            content_capturing_mode=content_capturing_mode,
            start_span=start_span,
            context=context,
            _attach_to_context=_attach_to_context,
            attributes=self._data.attributes,
            metric_attributes=self._data.metric_attributes,
            context_key=CLIENT_RETRIEVAL_CONTEXT_KEY,
            dataclass_class_object=RetrievalData,
        )
        self._data_source_id: str | None = data_source_id
        self._provider: str | None = provider
        self._request_model: str | None = request_model
        self._server_address: str | None = server_address
        self._server_port: int | None = server_port
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

    @property
    def data_source_id(self) -> str | None:
        return self._data.data_source_id

    @property
    def provider(self) -> str | None:
        return self._data.provider_name

    @property
    def request_model(self) -> str | None:
        return self._data.request_model

    @property
    def server_address(self) -> str | None:
        return self._data.server_address

    @property
    def server_port(self) -> int | None:
        return self._data.server_port

    @property
    def top_k(self) -> int | None:
        return self._data.retrieval_top_k

    @top_k.setter
    def top_k(self, value: int | None) -> None:
        self._data.retrieval_top_k = value

    @property
    def query_text(self) -> str | None:
        return self._data.retrieval_query_text

    @query_text.setter
    def query_text(self, value: str | None) -> None:
        self._data.retrieval_query_text = value

    @property
    def documents(
        self,
    ) -> Sequence[RetrievalDocument | Mapping[str, object]] | None:
        """Retrieved document models, captured only in span content modes.

        Passing mappings is deprecated; use ``RetrievalDocument`` instead.
        Legacy mappings are still serialized unchanged.
        """
        return self._data.retrieval_documents

    @documents.setter
    def documents(
        self,
        value: Sequence[RetrievalDocument | Mapping[str, object]] | None,
    ) -> None:
        self._data.retrieval_documents = value

    def _enrich_from_context(self, data: RetrievalData) -> None:
        """Enrich invocation attributes from context data published by inner invocations.

        Outer (root) attributes take precedence over inner values. Inner
        invocations never override content capture fields unless explicitly enabled.
        """
        retrieval_query_text = self._data.retrieval_query_text
        retrieval_documents = self._data.retrieval_documents

        self._merge_context_data(self._data, data)

        if data.capture_content:
            self._data.retrieval_query_text = (
                retrieval_query_text
                if retrieval_query_text is not None
                else data.retrieval_query_text
            )
            self._data.retrieval_documents = (
                retrieval_documents
                if retrieval_documents is not None
                else data.retrieval_documents
            )
        else:
            self._data.retrieval_query_text = retrieval_query_text
            self._data.retrieval_documents = retrieval_documents

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        # data_source_id intentionally excluded — high cardinality
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (GenAI.GEN_AI_PROVIDER_NAME, self._data.provider_name),
            (GenAI.GEN_AI_REQUEST_MODEL, self._data.request_model),
            (server_attributes.SERVER_ADDRESS, self._data.server_address),
            (server_attributes.SERVER_PORT, self._data.server_port),
        )
        attrs: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: self._operation_name,
            **{k: v for k, v in optional_attrs if v is not None},
        }
        attrs.update(self.metric_attributes)
        return attrs

    def _get_attributes(self) -> dict[str, AttributeValue]:
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (GenAI.GEN_AI_DATA_SOURCE_ID, self._data.data_source_id),
            (GenAI.GEN_AI_PROVIDER_NAME, self._data.provider_name),
            (GenAI.GEN_AI_REQUEST_MODEL, self._data.request_model),
            (server_attributes.SERVER_ADDRESS, self._data.server_address),
            (server_attributes.SERVER_PORT, self._data.server_port),
            (
                _GEN_AI_RETRIEVAL_TOP_K,
                int(self._data.retrieval_top_k)
                if self._data.retrieval_top_k is not None
                else None,
            ),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _get_content_attributes(self) -> dict[str, AttributeValue]:
        documents: list[AttributeValue] | None = None
        if self._data.retrieval_documents is not None:
            documents = []
            for document in self._data.retrieval_documents:
                if isinstance(document, RetrievalDocument):
                    if (
                        document.score is not None
                        and object_to_any_value(document.score) is None
                    ):
                        documents.append(
                            {
                                key: document[key]
                                for key in document
                                if key != "score"
                            }
                        )
                    else:
                        documents.append(document)
                else:
                    converted = object_to_any_value(document)
                    if converted is not None:
                        documents.append(converted)
        optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
            (
                GenAI.GEN_AI_RETRIEVAL_QUERY_TEXT,
                self._data.retrieval_query_text,
            ),
            (
                GenAI.GEN_AI_RETRIEVAL_DOCUMENTS,
                documents,
            ),
        )
        return {k: v for k, v in optional_attrs if v is not None}

    def _apply_finish(self, error: Error | None = None) -> None:
        if error is not None:
            self._apply_error_attributes(error)
        ctx_data = get_value(
            CLIENT_RETRIEVAL_CONTEXT_KEY, context=self._span_context
        )
        if isinstance(ctx_data, RetrievalData):
            self._enrich_from_context(ctx_data)
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes
        self._record_client_metrics()
        self._apply_attributes_and_hook(
            self._get_attributes() if self.span.is_recording() else {},
            build_content_attributes=self._get_content_attributes,
        )


class SuppressedRetrievalInvocation(RetrievalInvocation):
    """Represents a retrieval invocation running inside an active retrieval context.

    Suppresses span creation and metrics. On stop or fail, publishes its
    attributes to the active retrieval context.
    """

    def __init__(
        self,
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        *,
        completion_hook: CompletionHook | None = None,
        data_source_id: str | None = None,
        provider: str | None = None,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> None:
        ctx_data = get_value(CLIENT_RETRIEVAL_CONTEXT_KEY, context=context)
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
            completion_hook=effective_completion_hook,
            data_source_id=data_source_id,
            provider=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            content_capturing_mode=effective_content_mode,
            start_span=False,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def publish_to_context(self, data: RetrievalData) -> None:
        """Publish invocation attributes to the active retrieval context."""
        self._data.attributes = self.attributes
        self._data.metric_attributes = self.metric_attributes

        # Prevent inner content from merging into context when content capture is off.
        if not self._capture_content_to_context:
            self._data.retrieval_query_text = None
            self._data.retrieval_documents = None

        data.merge(self._data, overwrite=True)

    def _finish(self, error: Error | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        if self._upload_completion:
            self._call_completion_hook(
                build_content_attributes=self._get_content_attributes
            )
        ctx_data = get_value(
            CLIENT_RETRIEVAL_CONTEXT_KEY, context=self._span_context
        )
        if isinstance(ctx_data, RetrievalData):
            self.publish_to_context(ctx_data)

    def _apply_finish(self, error: Error | None = None) -> None:
        pass
