# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""
Telemetry handler for GenAI invocations.

This module exposes the `TelemetryHandler` class, which manages the lifecycle of
GenAI (Generative AI) invocations and emits telemetry data (spans and related attributes).

Classes:
    - TelemetryHandler: Manages GenAI invocation lifecycles and emits telemetry.

Functions:

Usage:
    handler = TelemetryHandler(
        instrumentation_scope_name=__name__,
        instrumentation_scope_version=__version__,
    )

    # Context manager form: the span is current inside the block and exception
    # handling is automatic.
    # Pass ``_attach_to_context=False`` so the span is current only inside
    # ``with invocation:``, ``invocation.activate()`` and stream reads. Attaching
    # on creation is the legacy default and will be removed.
    with handler.inference(
        "my-provider", request_model="my-model", _attach_to_context=False
    ) as invocation:
        invocation.input_messages = [...]
        # ... call the underlying library ...
        invocation.output_messages = [...]

    # Explicit form: make the span current only around work that belongs to it.
    invocation = handler.inference(
        "my-provider", request_model="my-model", _attach_to_context=False
    )
    invocation.input_messages = [...]
    try:
        with invocation.activate():
            stream = client.stream(...)
    except Exception as exc:
        invocation.fail(exc)
        raise
    # Stream wrappers make the span current around each read and stop or fail
    # the invocation when the stream ends.
    return MyStreamWrapper(stream, invocation)
"""

from __future__ import annotations

from collections.abc import Sequence

from opentelemetry.context import Context, get_value
from opentelemetry.logs import (
    LoggerProvider,
    get_logger,
)
from opentelemetry.metrics import Meter, MeterProvider, get_meter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.trace import (
    TracerProvider,
    get_tracer,
)
from opentelemetry.util.genai._embedding_invocation import (
    SuppressedEmbeddingInvocation,
)
from opentelemetry.util.genai._fetch_response_invocation import (
    SuppressedFetchResponseInvocation,
)
from opentelemetry.util.genai._inference_invocation import (
    SuppressedInferenceInvocation,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._memory_invocation import (
    SuppressedMemoryInvocation,
)
from opentelemetry.util.genai._realtime_invocation import (
    emit_realtime_session_ended_event,
    emit_realtime_session_started_event,
)
from opentelemetry.util.genai._retrieval_invocation import (
    SuppressedRetrievalInvocation,
)
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
    _SafeCompletionHook,
)
from opentelemetry.util.genai.invocation import (
    CLIENT_EMBEDDING_CONTEXT_KEY,
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
    CLIENT_INFERENCE_CONTEXT_KEY,
    CLIENT_MEMORY_CONTEXT_KEY,
    CLIENT_RETRIEVAL_CONTEXT_KEY,
    EmbeddingData,
    EmbeddingInvocation,
    Error,
    FetchResponseData,
    FetchResponseInvocation,
    InferenceData,
    InferenceInvocation,
    LocalAgentInvocation,
    MemoryData,
    MemoryInvocation,
    RealtimeInferenceInvocation,
    RemoteAgentInvocation,
    RetrievalData,
    RetrievalInvocation,
    ToolInvocation,
    UserSpeechInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    ErrorTypeResolver,
    MemoryRecord,
)
from opentelemetry.util.genai.utils import get_content_capturing_mode
from opentelemetry.util.genai.version import __version__

_SCHEMA_URL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"


class TelemetryHandler:
    """
    High-level handler managing GenAI invocation lifecycles and emitting
    them as spans, metrics, and events.
    """

    def __init__(
        self,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        logger_provider: LoggerProvider | None = None,
        completion_hook: CompletionHook | None = None,
        instrumentation_scope_name: str | None = None,
        instrumentation_scope_version: str | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
    ):
        """Creates a new telemetry handler.

        Args:
            instrumentation_scope_name: the name of the instrumentation library
                emitting the telemetry, reported as the instrumentation scope
                name. Instrumentations must pass their dotted package path so
                telemetry is attributable to them; it defaults to this module for
                backwards compatibility.
            instrumentation_scope_version: the version of the instrumentation
                library, reported as the instrumentation scope version.
            content_capturing_mode: overrides the environment-configured
                content-capturing mode. When None, the value is read from
                OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT.
        """
        # The scope name and version must describe the same library, so a
        # version passed without a name is dropped rather than pinned onto the
        # util's own scope name.
        if instrumentation_scope_name is None:
            instrumentation_scope_name = __name__
            instrumentation_scope_version = __version__
        version = instrumentation_scope_version or ""
        self._tracer = get_tracer(
            instrumentation_scope_name,
            version,
            tracer_provider,
            schema_url=_SCHEMA_URL,
        )
        meter: Meter = get_meter(
            instrumentation_scope_name,
            version,
            meter_provider=meter_provider,
            schema_url=_SCHEMA_URL,
        )
        self._instruments = _Instruments(meter)
        self._logger = get_logger(
            instrumentation_scope_name,
            version=version,
            logger_provider=logger_provider,
            schema_url=_SCHEMA_URL,
        )
        self._content_capturing_mode = (
            get_content_capturing_mode()
            if content_capturing_mode is None
            else content_capturing_mode
        )
        if completion_hook is None or isinstance(
            completion_hook, (_NoOpCompletionHook, _SafeCompletionHook)
        ):
            self._completion_hook: CompletionHook = (
                completion_hook or _NoOpCompletionHook()
            )
        else:
            self._completion_hook = _SafeCompletionHook(completion_hook)
        self._capture_content = (
            self._content_capturing_mode
            in (
                ContentCapturingMode.SPAN_ONLY,
                ContentCapturingMode.EVENT_ONLY,
                ContentCapturingMode.SPAN_AND_EVENT,
            )
        ) or not isinstance(self._completion_hook, _NoOpCompletionHook)

    def should_capture_content(self) -> bool:
        """Returns True when message content should be captured by the instrumentation library.

        Message content includes the following attributes:
            - input_messages
            - output_messages
            - system_instructions
            - For tool invocations: tool args and results
            - For tool definitions: tool args and description

        The util library will decide when and where the message content will be
        added to the telemetry data.

        Content should be captured when the content capturing mode requires it, or
        when a real completion hook is configured (not a no-op).
        """
        return self._capture_content

    def retrieval(
        self,
        *,
        data_source_id: str | None = None,
        provider: str | None = None,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> RetrievalInvocation:
        """Returns a Retrieval invocation. Starts span when called.

        Args:
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        invocation_cls: type[RetrievalInvocation] = (
            SuppressedRetrievalInvocation
            if isinstance(
                get_value(CLIENT_RETRIEVAL_CONTEXT_KEY, context=context),
                RetrievalData,
            )
            else RetrievalInvocation
        )
        return invocation_cls(
            self._tracer,
            self._instruments,
            self._logger,
            data_source_id=data_source_id,
            provider=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def memory(
        self,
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
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> MemoryInvocation:
        """Returns a Memory invocation (`gen_ai.memory.client`). Starts span when called.

        Reference: https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-memory-spans.md

        Optional attributes (``store_id``, ``record_id``, ``record_count``, ``provider``,
        ``server_address``, ``server_port``) are set only when provided (non-``None``).

        Content capture behavior for ``query_text`` and ``records``:
        - ``NO_CONTENT``: neither ``query_text`` nor ``records`` is captured.
        - ``SPAN_ONLY`` / ``SPAN_AND_EVENT``: ``query_text`` and ``records`` are recorded on the
          span when the span is recording.
        - ``EVENT_ONLY``: drops both ``query_text`` and ``records`` without emitting a content
          event (memory spans do not emit content events).

        Args:
            operation_name: The memory operation name (e.g., ``create_memory_store``,
                ``delete_memory_store``, ``search_memory``, ``create_memory``,
                ``update_memory``, ``upsert_memory``, ``delete_memory``).
            store_id: Optional memory store identifier (``gen_ai.memory.store.id``).
            record_id: Optional memory record identifier (``gen_ai.memory.record.id``).
            record_count: Optional number of memory records (``gen_ai.memory.record.count``).
            provider: Optional provider name (``gen_ai.provider.name``).
            server_address: Optional server address (``server.address``).
            server_port: Optional server port (``server.port``).
            query_text: Optional query text (``gen_ai.memory.query.text``), captured only in
                span content modes.
            records: Optional sequence of ``MemoryRecord`` items (``gen_ai.memory.records``),
                captured only in span content modes.
            context: An optional OpenTelemetry Context to parent the span.
        """
        invocation_cls: type[MemoryInvocation] = (
            SuppressedMemoryInvocation
            if isinstance(
                get_value(CLIENT_MEMORY_CONTEXT_KEY, context=context),
                MemoryData,
            )
            else MemoryInvocation
        )
        return invocation_cls(
            self._tracer,
            self._instruments,
            self._logger,
            operation_name,
            store_id=store_id,
            record_id=record_id,
            record_count=record_count,
            provider=provider,
            server_address=server_address,
            server_port=server_port,
            query_text=query_text,
            records=records,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def inference(
        self,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        operation_name: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> InferenceInvocation:
        """Returns an Inference invocation. Starts span when called.

        Args:
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        ``context`` parents the span and becomes the base of the invocation's
        own context. ``conversation_id`` overrides the one inherited from it.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        invocation_cls: type[InferenceInvocation] = (
            SuppressedInferenceInvocation
            if isinstance(
                get_value(CLIENT_INFERENCE_CONTEXT_KEY, context=context),
                InferenceData,
            )
            else InferenceInvocation
        )
        return invocation_cls(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            provider=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            operation_name=operation_name,
            error_type_resolver=error_type_resolver,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    def realtime_inference(
        self,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        realtime_session_id: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        context: Context | None = None,
        _attach_to_context: bool = False,
        conversation_id: str | None = None,
    ) -> RealtimeInferenceInvocation:
        """Returns a ``realtime_inference`` invocation. Starts span when called.

        Does not attach the span to the current context on creation; use
        ``with invocation:`` or ``invocation.activate()`` to make it current.
        """
        return RealtimeInferenceInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            provider=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            realtime_session_id=realtime_session_id,
            error_type_resolver=error_type_resolver,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    def user_speech(
        self,
        *,
        provider: str | None = None,
        realtime_session_id: str | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        context: Context | None = None,
        _attach_to_context: bool = False,
    ) -> UserSpeechInvocation:
        """Returns a ``user_speech`` invocation (INTERNAL span kind). Starts span when called.

        Does not attach the span to the current context on creation; use
        ``with invocation:`` or ``invocation.activate()`` to make it current.
        """
        return UserSpeechInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            provider=provider,
            realtime_session_id=realtime_session_id,
            error_type_resolver=error_type_resolver,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def emit_realtime_session_started(
        self,
        provider: str,
        *,
        request_model: str | None = None,
        realtime_session_id: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        context: Context | None = None,
    ) -> None:
        """Emit a ``gen_ai.client.realtime_session.started`` event."""
        emit_realtime_session_started_event(
            self._logger,
            provider,
            request_model=request_model,
            realtime_session_id=realtime_session_id,
            server_address=server_address,
            server_port=server_port,
            context=context,
        )

    def emit_realtime_session_ended(
        self,
        provider: str,
        *,
        request_model: str | None = None,
        realtime_session_id: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        error: Error | BaseException | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        context: Context | None = None,
    ) -> None:
        """Emit a ``gen_ai.client.realtime_session.ended`` event."""
        emit_realtime_session_ended_event(
            self._logger,
            provider,
            request_model=request_model,
            realtime_session_id=realtime_session_id,
            server_address=server_address,
            server_port=server_port,
            error=error,
            error_type_resolver=error_type_resolver,
            context=context,
        )

    def embedding(
        self,
        provider: str,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> EmbeddingInvocation:
        """Returns an Embedding invocation. Starts span when called.

        Args:
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        invocation_cls: type[EmbeddingInvocation] = (
            SuppressedEmbeddingInvocation
            if isinstance(
                get_value(CLIENT_EMBEDDING_CONTEXT_KEY, context=context),
                EmbeddingData,
            )
            else EmbeddingInvocation
        )
        return invocation_cls(
            self._tracer,
            self._instruments,
            self._logger,
            provider=provider,
            request_model=request_model,
            server_address=server_address,
            server_port=server_port,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def fetch_response(
        self,
        provider: str,
        *,
        response_id: str,
        request_stream: bool | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
    ) -> FetchResponseInvocation:
        """Returns a Fetch Response invocation. Starts span when called.

        Describes fetching a previously generated model response by its
        identifier. No inference is performed and no tokens are consumed, so
        the fetched response's token counts must not be recorded here.

        Args:
            request_stream: Set to ``True`` when the fetch request is made in
                streaming mode (recorded as ``gen_ai.request.stream`` on the
                span only when ``True``).
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        invocation_cls: type[FetchResponseInvocation] = (
            SuppressedFetchResponseInvocation
            if isinstance(
                get_value(CLIENT_FETCH_RESPONSE_CONTEXT_KEY, context=context),
                FetchResponseData,
            )
            else FetchResponseInvocation
        )
        return invocation_cls(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            provider=provider,
            response_id=response_id,
            request_stream=request_stream,
            server_address=server_address,
            server_port=server_port,
            error_type_resolver=error_type_resolver,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
        )

    def tool(
        self,
        name: str,
        *,
        tool_type: str | None = None,
        agent_name: str | None = None,
        tool_call_id: str | None = None,
        tool_description: str | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> ToolInvocation:
        """Returns a Tool invocation. Starts span when called.

        .. deprecated:: 1.2b0
            Passing ``tool_call_id`` or ``tool_description`` as keyword
            arguments is deprecated. Set ``invocation.tool_call_id`` and
            ``invocation.tool_description`` on the returned invocation instead.

        Args:
            agent_name: Name of the agent executing the tool. Defaults to the
                name of the enclosing agent or workflow invocation in ``context``
                (or the current context). Pass ``""`` to suppress inheritance
                and omit ``gen_ai.agent.name``.
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        ``context`` parents the span and becomes the base of the invocation's
        own context. ``conversation_id`` overrides the one inherited from it.

        Only set data attributes on the invocation object, do not modify the span or context.
        Recommended to set ``invocation.arguments`` and ``invocation.tool_result`` on the
        invocation object but only if `invocation.should_capture_content` is True.
        """
        return ToolInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            name,
            tool_type=tool_type,
            agent_name=agent_name,
            tool_call_id=tool_call_id,
            tool_description=tool_description,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    def invoke_local_agent(
        self,
        *,
        request_model: str | None = None,
        agent_name: str | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> LocalAgentInvocation:
        """Returns an agent invocation (INTERNAL span kind). Starts span when called.

        Args:
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Use for agents running within the same process (e.g. LangChain, CrewAI).

        Sets ``gen_ai.agent.invocation.root`` on the outermost in-process agent
        or workflow invocation.

        ``context`` parents the span and becomes the base of the invocation's
        own context. ``conversation_id`` overrides the one inherited from it.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        return LocalAgentInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            request_model=request_model,
            agent_name=agent_name,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    def invoke_remote_agent(
        self,
        provider: str | None = None,
        *,
        request_model: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        agent_name: str | None = None,
        request_stream: bool | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> RemoteAgentInvocation:
        """Returns an agent invocation (CLIENT span kind). Starts span when called.

        Args:
            provider: Optional GenAI provider name of the remote agent service
                (e.g. ``"openai"``, ``"aws.bedrock"``). Omit when the provider
                is unknown (such as self-hosted A2A endpoints); do not set it
                to a protocol or framework name. Recorded as
                ``gen_ai.provider.name`` on the span and metrics only when
                provided.
            request_stream: Set to ``True`` when the remote agent request is
                made in streaming mode (recorded as ``gen_ai.request.stream``
                on the span only when ``True``).
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Use for agents invoked over a remote service (e.g. OpenAI Assistants, AWS Bedrock, A2A).

        ``context`` parents the span and becomes the base of the invocation's
        own context. ``conversation_id`` overrides the one inherited from it.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        return RemoteAgentInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            provider=provider,
            request_model=request_model,
            agent_name=agent_name,
            request_stream=request_stream,
            server_address=server_address,
            server_port=server_port,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )

    def workflow(
        self,
        name: str | None = None,
        *,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
    ) -> WorkflowInvocation:
        """Returns a Workflow invocation. Starts a span when called.

        Args:
            name: The workflow name, recorded as ``gen_ai.agent.name``. It must
                have low cardinality; leave it unset rather than passing a
                framework default or type name.
            context: An optional OpenTelemetry Context to parent the span.

        Returned object can be used as a ContextManager which automatically calls `stop` or `fail`
        to finalize the span upon exiting. If not used as a ContextManager, the caller is
        responsible for calling `stop` or `fail` to finalize the span.

        Sets ``gen_ai.agent.invocation.root`` on the outermost in-process agent
        or workflow invocation.

        ``context`` parents the span and becomes the base of the invocation's
        own context. ``conversation_id`` overrides the one inherited from it.

        Only set data attributes on the invocation object, do not modify the span or context.
        """
        return WorkflowInvocation(
            self._tracer,
            self._instruments,
            self._logger,
            self._completion_hook,
            operation_name=GenAI.GenAiOperationNameValues.INVOKE_WORKFLOW.value,
            agent_name=name,
            content_capturing_mode=self._content_capturing_mode,
            context=context,
            _attach_to_context=_attach_to_context,
            conversation_id=conversation_id,
        )


def get_telemetry_handler(
    tracer_provider: TracerProvider | None = None,
    meter_provider: MeterProvider | None = None,
    logger_provider: LoggerProvider | None = None,
    completion_hook: CompletionHook | None = None,
) -> TelemetryHandler:
    """
    Returns a singleton TelemetryHandler instance.

    .. deprecated::1.2b0
        Construct a :class:`TelemetryHandler` directly instead.
    """
    handler: TelemetryHandler | None = getattr(
        get_telemetry_handler, "_default_handler", None
    )
    if handler is None:
        handler = TelemetryHandler(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            completion_hook=completion_hook,
        )
        setattr(get_telemetry_handler, "_default_handler", handler)
    return handler
