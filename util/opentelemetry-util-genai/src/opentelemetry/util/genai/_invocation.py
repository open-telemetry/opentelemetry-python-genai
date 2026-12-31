# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import timeit
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import Token
from dataclasses import dataclass, field, fields
from types import TracebackType
from typing import Any, ClassVar, Final, Self, TypeAlias, TypeVar, cast

from opentelemetry.context import (
    Context,
    attach,
    detach,
    get_current,
    get_value,
    set_value,
)
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.metrics import Histogram
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import (
    Span,
    SpanKind,
    Tracer,
    get_current_span,
    set_span_in_context,
)
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.util.genai._conversation_context import (
    get_ambient_conversation_id,
    with_conversation_id,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
    _SafeCompletionHook,
)
from opentelemetry.util.genai.types import (
    Error,
    ErrorTypeResolver,
    InputMessage,
    MessagePart,
    OutputMessage,
    SystemInstructionPart,
    ToolDefinition,
    _AnyValueMapping,
    _convert_generic_parts,
)
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    get_content_capturing_mode,
    object_to_any_value,
)
from opentelemetry.util.types import AttributeValue

_GEN_AI_PROMPT_VARIABLES: Final = "gen_ai.prompt.variables"
_GEN_AI_RESPONSE_CACHED: Final = "gen_ai.response.cached"


ContextToken: TypeAlias = Token[Context]
_ContextDataT = TypeVar("_ContextDataT", bound="ContextData")

__all__ = [
    "_GEN_AI_RESPONSE_CACHED",
    "ContextData",
    "ContextToken",
    "GenAIInvocation",
    "_is_active_completion_hook",
    "_resolve_suppressed_content_and_hook",
    "_serialize_scored_mappings",
    "_strip_cached_usage_attributes",
    "get_content_attributes",
]


def _serialize_scored_mappings(
    items: Sequence[_AnyValueMapping | Mapping[str, object]],
) -> list[AttributeValue]:
    """Serialize ``_AnyValueMapping`` or mapping items for span attributes.

    ``_AnyValueMapping`` items are passed directly (preserving lazy sanitization)
    with non-finite ``score`` values omitted; other mappings are converted via
    ``object_to_any_value``.
    """
    result: list[AttributeValue] = []
    for item in items:
        if isinstance(item, _AnyValueMapping):
            score = getattr(item, "score", None)
            if score is not None and object_to_any_value(score) is None:
                result.append(
                    {key: item[key] for key in item if key != "score"}
                )
            else:
                result.append(item)
        else:
            converted = object_to_any_value(item)
            if converted is not None:
                result.append(converted)
    return result


@dataclass
class ContextData:
    """Base class for invocation context data containers."""

    _CONTENT_FIELDS: ClassVar[frozenset[str]] = frozenset()

    capture_content: bool = False
    upload_completion: bool = False
    attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )
    metric_attributes: dict[str, AttributeValue] = field(
        default_factory=dict[str, AttributeValue]
    )

    def merge(self: Self, other: Self, *, overwrite: bool = True) -> None:
        """Merge another context data instance into this one.

        Args:
            other: The context data to merge from.
            overwrite: If True, values from ``other`` overwrite existing values
                (used when inner invocations publish to context). If False,
                existing non-None values in ``self`` are preserved (used when
                the root invocation enriches from context).
        """
        for f in fields(cast(Any, self)):
            if f.name in (
                "attributes",
                "metric_attributes",
                "capture_content",
                "upload_completion",
            ):
                continue
            if (
                not overwrite
                and not other.capture_content
                and f.name in self._CONTENT_FIELDS
            ):
                continue
            val = getattr(other, f.name)
            if val is not None and (
                overwrite or getattr(self, f.name) is None
            ):
                setattr(self, f.name, val)

        if overwrite:
            self.attributes.update(other.attributes)
            self.metric_attributes.update(other.metric_attributes)
        else:
            for k, v in other.attributes.items():
                self.attributes.setdefault(k, v)
            for k, v in other.metric_attributes.items():
                self.metric_attributes.setdefault(k, v)


def _strip_cached_usage_attributes(
    attributes: dict[str, AttributeValue],
) -> dict[str, AttributeValue]:
    """Drop raw ``gen_ai.usage.*`` attributes on cached invocations."""
    return {
        k: v
        for k, v in attributes.items()
        if not k.startswith("gen_ai.usage.")
    }


def _is_active_completion_hook(hook: CompletionHook | None) -> bool:
    if hook is None:
        return False
    if isinstance(hook, _NoOpCompletionHook):
        return False
    if isinstance(hook, _SafeCompletionHook) and isinstance(
        hook._wrapped, _NoOpCompletionHook
    ):
        return False
    return True


def _resolve_suppressed_content_and_hook(
    context_data: object | None,
    content_capturing_mode: ContentCapturingMode | None,
    completion_hook: CompletionHook | None,
) -> tuple[bool, bool, ContentCapturingMode, CompletionHook]:
    """Resolve content capturing and completion hook behavior for suppressed invocations.

    Returns:
        A tuple of:
        - capture_content_to_context (bool): Whether inner content can be published to context.
        - upload_completion (bool): Whether inner completion hook upload should be executed.
        - effective_content_mode (ContentCapturingMode): Effective mode passed to super().__init__.
        - effective_completion_hook (CompletionHook): Effective hook passed to super().__init__.
    """
    resolved_content_mode = (
        get_content_capturing_mode()
        if content_capturing_mode is None
        else content_capturing_mode
    )
    is_context_data = isinstance(context_data, ContextData)
    allow_content_capture = is_context_data and context_data.capture_content
    env_allows_content_capture = (
        resolved_content_mode != ContentCapturingMode.NO_CONTENT
    )
    capture_content_to_context = (
        allow_content_capture and env_allows_content_capture
    )
    allow_upload = is_context_data and context_data.upload_completion
    env_allows_upload = _is_active_completion_hook(completion_hook)
    upload_completion = allow_upload and env_allows_upload

    effective_content_mode = (
        resolved_content_mode
        if capture_content_to_context
        else ContentCapturingMode.NO_CONTENT
    )
    effective_completion_hook: CompletionHook = (
        completion_hook
        if upload_completion and completion_hook is not None
        else _NoOpCompletionHook()
    )
    return (
        capture_content_to_context,
        upload_completion,
        effective_content_mode,
        effective_completion_hook,
    )


class GenAIInvocation(AbstractContextManager["GenAIInvocation"]):
    """
    Base class for all GenAI invocation types. Manages the lifecycle of a single
    GenAI operation (LLM call, embedding, tool execution, workflow, etc.).

    Use the factory methods on TelemetryHandler (inference, embedding,
    workflow, tool) rather than constructing invocations directly.
    """

    _exception_event_name: ClassVar[str | None] = None
    """Name of the event emitted when the operation fails with an exception, if any."""

    def __init__(
        self,
        # Individual components instead of TelemetryHandler to avoid a circular
        # import between handler.py and the invocation modules.
        tracer: Tracer,
        instruments: _Instruments,
        logger: Logger,
        completion_hook: CompletionHook,
        operation_name: str,
        span_name: str,
        span_kind: SpanKind = SpanKind.CLIENT,
        attributes: dict[str, AttributeValue] | None = None,
        metric_attributes: dict[str, AttributeValue] | None = None,
        error_type_resolver: ErrorTypeResolver | None = None,
        *,
        start_attributes: dict[str, AttributeValue] | None = None,
        context: Context | None = None,
        _attach_to_context: bool = True,
        conversation_id: str | None = None,
        content_capturing_mode: ContentCapturingMode | None = None,
        start_span: bool = True,
        context_key: str | None = None,
        dataclass_class_object: Callable[[], ContextData] | None = None,
    ) -> None:
        self._context_key: str | None = context_key
        self._dataclass_class_object: Callable[[], ContextData] | None = (
            dataclass_class_object
        )
        self._tracer = tracer
        self._instruments: _Instruments = instruments
        self._logger = logger
        self._completion_hook = completion_hook
        self._error_type_resolver = error_type_resolver
        self._operation_name: str = operation_name
        self._content_capturing_mode: ContentCapturingMode = (
            get_content_capturing_mode()
            if content_capturing_mode is None
            else content_capturing_mode
        )
        self.attributes: dict[str, AttributeValue] = (
            {} if attributes is None else attributes
        )
        """Additional attributes to set on spans and/or events. Not set on metrics."""
        self.metric_attributes: dict[str, AttributeValue] = (
            {} if metric_attributes is None else metric_attributes
        )
        """Additional attributes to set on metrics. Must be low cardinality. Not set on spans or events."""
        self.conversation_id: str | None = (
            conversation_id
            if conversation_id is not None
            else get_ambient_conversation_id(context)
        )
        """Emitted as ``gen_ai.conversation.id`` by the operations semconv
        defines it on: inference, invoke_agent, invoke_workflow, execute_tool."""
        if self.conversation_id:
            context = with_conversation_id(
                self.conversation_id, context=context
            )
        self._start_attributes: dict[str, AttributeValue] = {
            GenAI.GEN_AI_OPERATION_NAME: operation_name,
            **(start_attributes or {}),
        }
        self._start_span: bool = start_span
        if start_span:
            self.span: Span = self._tracer.start_span(
                name=span_name,
                kind=span_kind,
                attributes=self._start_attributes,
                context=context,
            )
            ctx = set_span_in_context(self.span, context)
            if (
                self._context_key is not None
                and self._dataclass_class_object is not None
            ):
                ctx = set_value(
                    self._context_key,
                    self._dataclass_class_object(),
                    context=ctx,
                )
            self._span_context: Context = self._build_span_context(ctx)
            self._context_token: ContextToken | None = (
                attach(self._span_context) if _attach_to_context else None
            )
        else:
            ctx = get_current() if context is None else context
            self.span = get_current_span(context=ctx)
            self._span_context = ctx
            self._context_token = None
        # Owned by __enter__/__exit__; stop()/fail() can run inside nested
        # scopes, where detaching it would restore contexts out of order.
        self._with_token: ContextToken | None = None
        self._monotonic_start_s: float = timeit.default_timer()
        self._end_time_ns: int | None = None
        self._finished: bool = False

    @property
    def operation_name(self) -> str:
        """The ``gen_ai.operation.name`` this invocation records, e.g. ``invoke_agent`` or ``invoke_workflow``."""
        return self._operation_name

    @property
    def should_capture_content(self) -> bool:
        """Return True when message content should be captured for this invocation."""
        return self._content_capturing_mode in (
            ContentCapturingMode.SPAN_ONLY,
            ContentCapturingMode.EVENT_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        ) or not isinstance(self._completion_hook, _NoOpCompletionHook)

    @property
    def _should_capture_content_on_span(self) -> bool:
        return self._content_capturing_mode in (
            ContentCapturingMode.SPAN_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        )

    @property
    def context(self) -> Context:
        """The OpenTelemetry Context containing this invocation's span."""
        return self._span_context

    @property
    def _needs_activation(self) -> bool:
        """True when this invocation owns a span that was not attached on creation.

        Stream wrappers activate such an invocation around each read. One that
        is still attached is left alone: activating it around the read that
        finishes it would reinstate the ended span after ``stop`` detached it.
        """
        return self._start_span and self._context_token is None

    def suspend(self) -> None:
        """Detach this invocation's span if it was attached when the invocation started.

        Idempotent, and a no-op when nothing is attached.

        .. deprecated:: 1.4b0
            Create the invocation with ``_attach_to_context=False`` and scope
            work with ``with invocation:`` or ``invocation.activate()``. Stream
            wrappers make such an invocation current around each read.
        """
        self._detach()

    def _detach(self) -> None:
        token, self._context_token = self._context_token, None
        # Finishing inside a still-active nested scope: detaching here would
        # replace that scope's context with the caller's while it runs.
        if token is not None and get_current() is self._span_context:
            detach(token)

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Make this invocation's span the current span inside the block.

        Restores the previous context on exit. An exception escaping the block
        fails the invocation, except ``StopIteration`` and
        ``StopAsyncIteration``: they pass through untouched, so code that raises
        them inside the block must stop or fail the invocation itself. Leaving
        the block normally does not stop it. Does not change the context once
        the invocation has finished, while it is attached on creation, or when
        it does not own a span.
        """
        token = (
            attach(self.context)
            if self._needs_activation and not self._finished
            else None
        )
        try:
            yield
        # Stream wrappers read inside this block: end of iteration is not a
        # failure, and the wrapper finishes the invocation itself.
        except (StopIteration, StopAsyncIteration):
            raise
        except BaseException as error:
            self.fail(error)
            raise
        finally:
            if token is not None:
                detach(token)

    def _build_span_context(self, context: Context) -> Context:  # pylint: disable=no-self-use
        """Customize the Context exposed by this invocation after ``start_span``."""
        return context

    def _get_attributes(self) -> dict[str, AttributeValue]:  # pylint: disable=no-self-use
        """Return typed attributes for span/event recording."""
        return {}

    def _get_content_attributes_for_span(self) -> dict[str, AttributeValue]:  # pylint: disable=no-self-use
        """Return span-only content attributes for this invocation."""
        return {}

    def _finalize_span_attributes(
        self, attributes: dict[str, AttributeValue]
    ) -> dict[str, AttributeValue]:
        """Hook for subclasses to post-process span attributes before recording."""
        return attributes

    def _apply_finish_with_context(
        self,
        data: _ContextDataT,
        enrich: Callable[[_ContextDataT], None],
        error: Error | None = None,
    ) -> None:
        """Finalize an invocation that enriches its typed data from context."""
        if error is not None:
            self._apply_error_attributes(error)
        if self._context_key is not None:
            ctx_data = get_value(self._context_key, context=self._span_context)
            if isinstance(ctx_data, type(data)):
                enrich(ctx_data)
        data.attributes = self.attributes
        data.metric_attributes = self.metric_attributes
        if self.span.is_recording():
            attributes = self._get_attributes()
            attributes.update(self._get_content_attributes_for_span())
            attributes.update(self.attributes)
            attributes = self._finalize_span_attributes(attributes)
            self.span.set_attributes(attributes)
        self._record_client_metrics()

    def _get_metric_attributes(self) -> dict[str, AttributeValue]:
        """Return low-cardinality attributes for metric recording."""
        return self.metric_attributes

    def _merge_context_data(
        self, target: ContextData, source: ContextData
    ) -> None:
        """Merge inner context data into ``target`` while preserving outer precedence.

        Inner raw ``attributes`` and ``metric_attributes`` are ignored for keys
        already set on the outer invocation via either typed fields or raw dicts.
        """
        outer_typed_attrs = (
            self._start_attributes.keys() | self._get_attributes().keys()
        ) - self.attributes.keys()
        outer_typed_metric_attrs = (
            self._get_metric_attributes().keys()
            - self.metric_attributes.keys()
        )
        target.merge(source, overwrite=False)
        for k in outer_typed_attrs:
            self.attributes.pop(k, None)
        for k in outer_typed_metric_attrs:
            self.metric_attributes.pop(k, None)

    def _finish_suppressed_with_context(
        self,
        data_type: type[_ContextDataT],
        publish: Callable[[_ContextDataT], None],
    ) -> None:
        """Finalize a suppressed invocation once by publishing to active context."""
        if self._finished:
            return
        self._finished = True
        if self._context_key is None:
            return
        ctx_data = get_value(self._context_key, context=self._span_context)
        if isinstance(ctx_data, data_type):
            publish(ctx_data)

    def _record_token_metrics(
        self, attributes: dict[str, AttributeValue]
    ) -> None:
        """Record token metrics for operations with token instruments."""

    def record_stream_chunk(self) -> None:
        """Record one output chunk arriving.

        .. deprecated:: 1.4b0
            Only ``InferenceInvocation`` records stream chunks. On other
            invocation types this is a no-op, since semconv defines chunk
            timing for inference only.
        """

    def _get_duration_histogram(self) -> Histogram:
        """Return the duration histogram for this invocation."""
        return self._instruments.operation_duration

    def _record_client_metrics(self) -> None:
        """Record duration and operation-specific token metrics."""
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

        self._record_token_metrics(attributes)

    def _apply_error_attributes(self, error: Error) -> None:
        """Apply error status and error.type attribute to the span, events, and metrics."""
        self.span.set_status(Status(StatusCode.ERROR, error.message))
        self.attributes[error_attributes.ERROR_TYPE] = error.type
        self.metric_attributes[error_attributes.ERROR_TYPE] = error.type

    def _call_completion_hook(
        self,
        *,
        inputs: list[InputMessage] | None = None,
        outputs: list[OutputMessage] | None = None,
        system_instruction: list[SystemInstructionPart]
        | list[MessagePart]
        | None = None,
        tool_definitions: list[ToolDefinition] | None = None,
        log_record: LogRecord | None = None,
    ) -> None:
        """Invoke the completion hook with the invocation's content.

        Subclasses pass whichever content fields they carry; the wrapper substitutes []
        for unspecified list fields
        """
        # stop()/fail() of an unattached invocation can run outside activate().
        token = attach(self._span_context)
        try:
            self._completion_hook.on_completion(
                inputs=inputs or [],
                outputs=outputs or [],
                system_instruction=cast(
                    "list[MessagePart]", system_instruction or []
                ),
                tool_definitions=tool_definitions,
                span=self.span,
                log_record=log_record,
            )
        finally:
            detach(token)

    @abstractmethod
    def _apply_finish(self, error: Error | None = None) -> None:
        """Apply finish telemetry (attributes, metrics, events)."""

    def _finish(self, error: Error | None = None) -> None:
        """Apply finish telemetry and end the span. Finishes at most once."""
        if self._finished:
            return
        # Set up front so a nested or repeated finish is a no-op even if
        # _apply_finish raises.
        self._finished = True
        try:
            self._apply_finish(error)
            if error is not None:
                self._emit_exception_event(error)
        finally:
            self._detach()
            if self._end_time_ns is not None:
                self.span.end(end_time=self._end_time_ns)
            else:
                self.span.end()
            if self._context_key is not None:
                self._span_context = set_value(
                    self._context_key, None, context=self._span_context
                )

    def _emit_exception_event(self, error: Error) -> None:
        """Emit the invocation's exception event for a raised exception.

        Only invocations with an ``_exception_event_name`` report it. Errors
        built without an exception have nothing to report, and, as in the SDK's
        ``use_span``, a ``BaseException`` that is not an ``Exception`` (such as
        cancellation) is not treated as one. The SDK fills ``exception.type``,
        ``exception.message`` and ``exception.stacktrace`` from the exception.

        For more details, see the semantic convention documentation:
        https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-exceptions.md
        """
        event_name = self._exception_event_name
        exception = error.exception
        if event_name is None or not isinstance(exception, Exception):
            return
        if not self._logger.enabled(
            context=self._span_context,
            severity_number=SeverityNumber.WARN,
            event_name=event_name,
        ):
            return
        self._logger.emit(
            event_name=event_name,
            exception=exception,
            context=self._span_context,
            severity_number=SeverityNumber.WARN,
        )

    def stop(self) -> None:
        """Finalize the invocation successfully and end its span."""
        self._finish()

    def fail(self, error: Error | BaseException) -> None:
        """Fail the invocation and end its span with error status."""
        if isinstance(error, BaseException):
            error = Error.from_exception(error, self._error_type_resolver)
        self._finish(error)

    def __enter__(self) -> Self:
        if (
            self._needs_activation
            and not self._finished
            and self._with_token is None
        ):
            self._with_token = attach(self._span_context)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exc_value is not None:
                self.fail(exc_value)
            else:
                self.stop()
        finally:
            token, self._with_token = self._with_token, None
            if token is not None:
                detach(token)


def get_content_attributes(
    *,
    input_messages: Sequence[InputMessage],
    output_messages: Sequence[OutputMessage],
    system_instruction: Sequence[SystemInstructionPart | MessagePart],
    tool_definitions: Sequence[ToolDefinition] | None,
    prompt_variables: Mapping[str, object] | None = None,
    for_span: bool,
    content_capturing_mode: ContentCapturingMode | None = None,
) -> dict[str, AttributeValue]:
    """Build structured content attributes for spans or events.

    Args:
        input_messages: Input messages to convert.
        output_messages: Output messages to convert.
        system_instruction: System instructions to convert. Passing ``MessagePart``
            is deprecated; use ``SystemInstructionPart``.
        tool_definitions: Tool definitions to convert (may be None).
        prompt_variables: Prompt template variables to record as
            ``gen_ai.prompt.variables`` (may be None).
        for_span: If True, check span content capturing modes;
                  if False, check event content capturing modes.
        content_capturing_mode: Configured content capturing mode; if None,
                                reads from environment.
    """
    mode = (
        get_content_capturing_mode()
        if content_capturing_mode is None
        else content_capturing_mode
    )
    allowed_modes = (
        (
            ContentCapturingMode.SPAN_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        )
        if for_span
        else (
            ContentCapturingMode.EVENT_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        )
    )

    if mode not in allowed_modes:
        return {}

    optional_attrs = (
        (
            GenAI.GEN_AI_INPUT_MESSAGES,
            input_messages or None,
        ),
        (
            GenAI.GEN_AI_OUTPUT_MESSAGES,
            output_messages or None,
        ),
        (
            GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
            _convert_generic_parts(system_instruction)
            if system_instruction
            else None,
        ),
        (
            GenAI.GEN_AI_TOOL_DEFINITIONS,
            tool_definitions or None,
        ),
        (
            _GEN_AI_PROMPT_VARIABLES,
            (object_to_any_value(prompt_variables) or None)
            if prompt_variables
            else None,
        ),
    )
    return {key: value for key, value in optional_attrs if value is not None}
