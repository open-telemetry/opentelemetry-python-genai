# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Protocol,
    TypeVar,
    cast,
)

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib

from anthropic.types import (
    InputJSONDelta,
    RawContentBlockDeltaEvent,
    RawMessageStartEvent,
)
from anthropic.types.beta import (
    BetaInputJSONDelta,
    BetaRawContentBlockDeltaEvent,
    BetaRawMessageStartEvent,
)

from opentelemetry.util.genai.stream import (
    AsyncStreamManagerWrapper,
    AsyncStreamWrapper,
    SyncStreamManagerWrapper,
    SyncStreamWrapper,
)
from opentelemetry.util.genai.types import (
    MessagePart,
    OutputMessage,
    ServerToolCallPart,
    ToolCallRequestPart,
)

from .messages_extractors import (
    get_input_messages,
    get_system_instruction,
    get_tool_definitions,
    set_invocation_response_attributes,
    set_response_service_tier,
)
from .utils import (
    StreamBlockState,
    _convert_content_block_to_part,
    create_stream_block_state,
    stream_block_state_input,
    stream_block_state_to_part,
    update_stream_block_state,
)

_logger = logging.getLogger(__name__)

try:
    from anthropic.lib.streaming._messages import (  # pylint: disable=no-name-in-module
        accumulate_event as _sdk_accumulate_event,
    )
except ImportError:
    _sdk_accumulate_event = None

try:
    from anthropic.lib.streaming._beta_messages import (  # pylint: disable=no-name-in-module
        accumulate_event as _sdk_beta_accumulate_event,
    )
except ImportError:
    _sdk_beta_accumulate_event = None

if TYPE_CHECKING:
    from anthropic._streaming import AsyncStream, Stream
    from anthropic.lib.streaming._beta_messages import (  # pylint: disable=no-name-in-module
        BetaAsyncMessageStream,
        BetaAsyncMessageStreamManager,
        BetaMessageStream,
        BetaMessageStreamManager,
    )
    from anthropic.lib.streaming._beta_types import (  # pylint: disable=no-name-in-module
        ParsedBetaMessageStreamEvent,
    )
    from anthropic.lib.streaming._messages import (  # pylint: disable=no-name-in-module
        AsyncMessageStream,
        AsyncMessageStreamManager,
        MessageStream,
        MessageStreamManager,
    )
    from anthropic.lib.streaming._types import (  # pylint: disable=no-name-in-module
        ParsedMessageStreamEvent,
    )
    from anthropic.types import (
        Message,
        RawMessageStreamEvent,
    )
    from anthropic.types.beta import (
        BetaMessage,
        BetaRawMessageStreamEvent,
    )
    from anthropic.types.beta.parsed_beta_message import ParsedBetaMessage
    from anthropic.types.parsed_message import ParsedMessage

    from opentelemetry.util.genai.invocation import InferenceInvocation
    from opentelemetry.util.genai.iterator_capture import IteratorCapture


ResponseFormatT = TypeVar("ResponseFormatT")
_EventT = TypeVar("_EventT")
_EventT_co = TypeVar("_EventT_co", covariant=True)
accumulate_event = cast("Callable[..., Message] | None", _sdk_accumulate_event)
beta_accumulate_event = cast(
    "Callable[..., ParsedBetaMessage[Any]] | None", _sdk_beta_accumulate_event
)

_accumulate_takes_json_bufs = False
if accumulate_event is not None:
    try:
        _accumulate_takes_json_bufs = (
            "json_bufs" in inspect.signature(accumulate_event).parameters
        )
    except (ValueError, TypeError):
        _accumulate_takes_json_bufs = False

_beta_accumulate_accepts_headers = False
_beta_accumulate_takes_json_bufs = False
if beta_accumulate_event is not None:
    try:
        _beta_accumulate_parameters = inspect.signature(
            beta_accumulate_event
        ).parameters
        _beta_accumulate_accepts_headers = (
            "request_headers" in _beta_accumulate_parameters
        )
        _beta_accumulate_takes_json_bufs = (
            "json_bufs" in _beta_accumulate_parameters
        )
    except (ValueError, TypeError):
        pass

_accumulation_disabled = False


class _ReadScope(Protocol):
    def _execution_context(self) -> AbstractContextManager[None]: ...

    def _finalize_success(self) -> None: ...

    def _finalize_failure(self, error: BaseException) -> None: ...


class _StreamWrapperWithStream(Protocol):
    @property
    def stream(self) -> object: ...


class _SdkEventStream(Protocol[_EventT_co]):
    _iterator: Iterator[_EventT_co]


class _AsyncSdkEventStream(Protocol[_EventT_co]):
    _iterator: AsyncIterator[_EventT_co]


def _scope_sdk_events(
    stream: _SdkEventStream[_EventT], wrapper: _ReadScope
) -> None:
    """Read ``MessageStream``'s own event iterator under the invocation.

    ``text_stream``, ``until_done()`` and ``get_final_*()`` drain that iterator
    on the SDK object directly, bypassing the wrapper's scoped reads, so the
    invocation also ends here once the iterator is exhausted.
    """
    try:
        events = stream._iterator
    except AttributeError:
        # Private SDK attribute: leave other stream shapes alone.
        return

    def scoped() -> Iterator[_EventT]:
        while True:
            with wrapper._execution_context():
                try:
                    event = next(events)
                except StopIteration:
                    wrapper._finalize_success()
                    return
                except BaseException as error:
                    # Before ``activate()`` fails it, so partial output is kept.
                    wrapper._finalize_failure(error)
                    raise
            yield event

    stream._iterator = scoped()


def _ascope_sdk_events(
    stream: _AsyncSdkEventStream[_EventT], wrapper: _ReadScope
) -> None:
    """Async counterpart of ``_scope_sdk_events``."""
    try:
        events = stream._iterator
    except AttributeError:
        return

    async def scoped() -> AsyncIterator[_EventT]:
        while True:
            with wrapper._execution_context():
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    wrapper._finalize_success()
                    return
                except BaseException as error:
                    wrapper._finalize_failure(error)
                    raise
            yield event

    stream._iterator = scoped()


def _set_response_attributes(
    invocation: InferenceInvocation,
    result: (
        Message
        | BetaMessage
        | ParsedMessage[Any]
        | ParsedBetaMessage[Any]
        | None
    ),
    capture_content: bool,
) -> None:
    set_invocation_response_attributes(invocation, result, capture_content)


class MessageWrapper:
    """Wrapper for non-streaming Message response that handles telemetry."""

    def __init__(self, message: Message | BetaMessage, capture_content: bool):
        self._message = message
        self._capture_content = capture_content

    def extract_into(self, invocation: InferenceInvocation) -> None:
        """Extract response data into the invocation."""
        set_invocation_response_attributes(
            invocation, self._message, self._capture_content
        )

    @property
    def message(self) -> Message | BetaMessage:
        """Return the wrapped Message object."""
        return self._message


class _MessagesStreamMixin(Generic[ResponseFormatT]):
    _self_invocation: InferenceInvocation
    _self_message: (
        Message
        | BetaMessage
        | ParsedMessage[ResponseFormatT]
        | ParsedBetaMessage[ResponseFormatT]
        | None
    )
    _self_capture_content: bool
    _self_message_telemetry_finalized: bool
    _self_json_bufs: dict[int, bytes]
    _self_malformed_tool_inputs: set[int]
    _self_is_beta: bool
    _self_beta_accumulation_disabled: bool
    _self_block_states: dict[int, StreamBlockState]
    _self_seen_message_stop: bool
    _self_stop_reason: str | None

    def _is_incomplete_response(self) -> bool:
        stop_reason = self._self_stop_reason
        if stop_reason is None and self._self_message is not None:
            stop_reason = self._self_message.stop_reason
        return (
            self._self_message is not None
            and not self._self_seen_message_stop
            and stop_reason is None
        )

    def _partial_output_messages(self) -> list[OutputMessage] | None:
        indices: dict[int, MessagePart | None] = {
            index: stream_block_state_to_part(state)
            for index, state in self._self_block_states.items()
        }
        if self._self_message is not None:
            content = self._self_message.content
            last_index = len(content) - 1
            for index, block in enumerate(content):
                # Earlier blocks are complete. The last tool block may hold a
                # partial parse of unfinished JSON, so only text/thinking are
                # taken from it.
                if index < last_index or block.type in (
                    "text",
                    "thinking",
                    "redacted_thinking",
                ):
                    indices[index] = _convert_content_block_to_part(block)

        parts = [
            part for _, part in sorted(indices.items()) if part is not None
        ]
        if not parts:
            return None

        return [
            OutputMessage(
                role="assistant",
                parts=parts,
                finish_reason="error",
            )
        ]

    def _prepare_finish(self) -> None:
        # text_stream and the get_final_* helpers bypass _process_chunk, so the
        # snapshot can be the only record of the response.
        self._adopt_sdk_snapshot()
        incomplete_response = self._is_incomplete_response()
        _set_response_attributes(
            self._self_invocation,
            self._self_message,
            self._self_capture_content and not incomplete_response,
        )
        if incomplete_response:
            self._self_invocation.finish_reasons = ["error"]
            if (
                self._self_capture_content
                and (output_messages := self._partial_output_messages())
                is not None
            ):
                self._self_invocation.output_messages = output_messages
        self._restore_malformed_tool_inputs()

    def _restore_malformed_tool_inputs(self) -> None:
        """Record what the model sent instead of a partially parsed input."""
        if not self._self_malformed_tool_inputs:
            return
        inputs = {
            state.tool_id: stream_block_state_input(state)
            for index, state in self._self_block_states.items()
            if index in self._self_malformed_tool_inputs
        }
        for message in self._self_invocation.output_messages:
            for part in message.parts:
                if (
                    not isinstance(
                        part, (ToolCallRequestPart, ServerToolCallPart)
                    )
                    or part.id not in inputs
                ):
                    continue
                if isinstance(part, ToolCallRequestPart):
                    part.arguments = inputs[part.id]
                elif part.server_tool_call["type"] == "mcp_tool_use":
                    part.server_tool_call["arguments"] = inputs[part.id]
                else:
                    part.server_tool_call["input"] = inputs[part.id]

    def _stop(self) -> None:
        if self._self_message_telemetry_finalized:
            return
        self._prepare_finish()
        self._self_invocation.stop()
        self._self_message_telemetry_finalized = True

    def _fail(self, exc: BaseException) -> None:
        if self._self_message_telemetry_finalized:
            return
        self._prepare_finish()
        self._self_invocation.fail(exc)
        self._self_message_telemetry_finalized = True

    def _on_stream_end(self) -> None:
        self._stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._fail(error)

    def _adopt_sdk_snapshot(self) -> bool:
        """Adopt the SDK stream's accumulated message, when it keeps one.

        ``MessageStream`` updates ``current_message_snapshot`` as the response
        arrives, whichever accessor the caller reads it through. A plain
        ``Stream`` has no snapshot and leaves accumulation to us.
        """
        stream = cast(_StreamWrapperWithStream, self).stream
        try:
            snapshot = cast(
                "ParsedMessage[ResponseFormatT] | None",
                getattr(stream, "current_message_snapshot", None),
            )
        except AssertionError:
            # The property asserts the snapshot is set, so an unconsumed stream
            # raises rather than answering None.
            return False
        if snapshot is None:
            return False
        self._self_message = snapshot
        return True

    def _process_chunk(
        self,
        chunk: (
            RawMessageStreamEvent
            | BetaRawMessageStreamEvent
            | ParsedMessageStreamEvent[ResponseFormatT]
            | ParsedBetaMessageStreamEvent[ResponseFormatT]
        ),
    ) -> None:
        """Accumulate a final message snapshot from a streaming chunk."""
        global _accumulation_disabled
        self._track_partial_response(chunk)
        if isinstance(chunk, (RawMessageStartEvent, BetaRawMessageStartEvent)):
            # Set eagerly so streaming timing metrics carry it.
            set_response_service_tier(
                self._self_invocation, chunk.message.usage
            )
        if self._adopt_sdk_snapshot():
            return
        tool_input_index = (
            chunk.index
            if isinstance(
                chunk,
                (RawContentBlockDeltaEvent, BetaRawContentBlockDeltaEvent),
            )
            and isinstance(chunk.delta, (InputJSONDelta, BetaInputJSONDelta))
            else None
        )
        if tool_input_index in self._self_malformed_tool_inputs:
            return

        stream = cast(_StreamWrapperWithStream, self).stream
        is_beta = self._self_is_beta or getattr(
            chunk.__class__, "__module__", ""
        ).startswith("anthropic.types.beta")
        if (
            is_beta
            and beta_accumulate_event is not None
            and not self._self_beta_accumulation_disabled
        ):
            beta_kwargs: dict[str, Any] = {
                "event": chunk,
                "current_snapshot": self._self_message,
            }
            if _beta_accumulate_takes_json_bufs:
                beta_kwargs["json_bufs"] = self._self_json_bufs
            if _beta_accumulate_accepts_headers:
                response = getattr(stream, "response", None)
                request = getattr(response, "request", None)
                headers = getattr(request, "headers", None)
                beta_kwargs["request_headers"] = (
                    headers if headers is not None else _http_lib.Headers()
                )
            try:
                self._self_message = beta_accumulate_event(**beta_kwargs)
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                if tool_input_index is not None and isinstance(
                    exc, ValueError
                ):
                    # The model can stream invalid JSON as tool input; the SDK
                    # version is supported. The raw input is recorded instead.
                    self._self_malformed_tool_inputs.add(tool_input_index)
                    return
                self._self_beta_accumulation_disabled = True
                _logger.debug(
                    "Failed to accumulate beta stream event", exc_info=True
                )
            else:
                return

        if accumulate_event is None or _accumulation_disabled:
            return

        kwargs: dict[str, Any] = {
            "event": cast("RawMessageStreamEvent", chunk),
            "current_snapshot": cast(
                "ParsedMessage[ResponseFormatT] | None", self._self_message
            ),
        }
        if _accumulate_takes_json_bufs:
            kwargs["json_bufs"] = self._self_json_bufs

        try:
            self._self_message = accumulate_event(**kwargs)
        except BaseException as exc:
            if tool_input_index is not None and isinstance(exc, ValueError):
                # Invalid JSON from the model, as above.
                self._self_malformed_tool_inputs.add(tool_input_index)
                return
            _accumulation_disabled = True
            if not isinstance(exc, Exception):
                raise
            _logger.warning(
                "Failed to accumulate streaming content; this Anthropic SDK "
                "version is not supported. Future content accumulation is "
                "suppressed; please upgrade opentelemetry-instrumentation-genai-anthropic "
                "or report an issue.",
                exc_info=True,
            )

    def _track_partial_response(
        self,
        chunk: (
            RawMessageStreamEvent
            | BetaRawMessageStreamEvent
            | ParsedMessageStreamEvent[ResponseFormatT]
            | ParsedBetaMessageStreamEvent[ResponseFormatT]
        ),
    ) -> None:
        chunk_type = getattr(chunk, "type", None)
        if not self._self_capture_content and chunk_type in (
            "content_block_start",
            "content_block_delta",
        ):
            return
        if chunk_type == "content_block_start":
            index = getattr(chunk, "index", None)
            content_block = getattr(chunk, "content_block", None)
            if (
                isinstance(index, int)
                and content_block is not None
                and getattr(content_block, "type", None)
                in ("tool_use", "server_tool_use", "mcp_tool_use")
            ):
                self._self_block_states[index] = create_stream_block_state(
                    content_block
                )
            return

        if chunk_type == "content_block_delta":
            index = getattr(chunk, "index", None)
            delta = getattr(chunk, "delta", None)
            state = (
                self._self_block_states.get(index)
                if isinstance(index, int)
                else None
            )
            if state is not None and delta is not None:
                update_stream_block_state(state, delta)
            return

        if chunk_type == "message_delta":
            delta = getattr(chunk, "delta", None)
            if delta is not None:
                stop_reason = getattr(delta, "stop_reason", None)
                if isinstance(stop_reason, str):
                    self._self_stop_reason = stop_reason
            return

        if chunk_type == "message_stop":
            self._self_seen_message_stop = True


class MessagesStreamWrapper(
    _MessagesStreamMixin[ResponseFormatT],
    SyncStreamWrapper[
        "RawMessageStreamEvent | BetaRawMessageStreamEvent | ParsedMessageStreamEvent[ResponseFormatT] | ParsedBetaMessageStreamEvent[ResponseFormatT]"
    ],
    Generic[ResponseFormatT],
):
    """Wrapper for Anthropic Stream that handles telemetry."""

    def __init__(
        self,
        stream: (
            Stream[RawMessageStreamEvent]
            | Stream[BetaRawMessageStreamEvent]
            | MessageStream[ResponseFormatT]
            | BetaMessageStream[ResponseFormatT]
        ),
        invocation: InferenceInvocation,
        capture_content: bool,
        is_beta: bool = False,
    ):
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_message = None
        self._self_capture_content = capture_content
        self._self_message_telemetry_finalized = False
        self._self_json_bufs = {}
        self._self_malformed_tool_inputs = set()
        self._self_block_states = {}
        self._self_seen_message_stop = False
        self._self_stop_reason = None
        self._self_is_beta = is_beta
        self._self_beta_accumulation_disabled = False

    @property
    def response(self) -> _http_lib.Response:
        return self._finalize_on_close(self.stream.response)

    @property
    def stream(
        self,
    ) -> (
        Stream[RawMessageStreamEvent]
        | Stream[BetaRawMessageStreamEvent]
        | MessageStream[ResponseFormatT]
        | BetaMessageStream[ResponseFormatT]
    ):
        return self._self_stream

    @stream.setter
    def stream(
        self,
        stream: (
            Stream[RawMessageStreamEvent]
            | Stream[BetaRawMessageStreamEvent]
            | MessageStream[ResponseFormatT]
            | BetaMessageStream[ResponseFormatT]
        ),
    ) -> None:
        self._set_stream(stream)


class AsyncMessagesStreamWrapper(
    _MessagesStreamMixin[ResponseFormatT],
    AsyncStreamWrapper[
        "RawMessageStreamEvent | BetaRawMessageStreamEvent | ParsedMessageStreamEvent[ResponseFormatT] | ParsedBetaMessageStreamEvent[ResponseFormatT]"
    ],
    Generic[ResponseFormatT],
):
    """Wrapper for async Anthropic Stream that handles telemetry."""

    def __init__(
        self,
        stream: (
            AsyncStream[RawMessageStreamEvent]
            | AsyncStream[BetaRawMessageStreamEvent]
            | AsyncMessageStream[ResponseFormatT]
            | BetaAsyncMessageStream[ResponseFormatT]
        ),
        invocation: InferenceInvocation,
        capture_content: bool,
        is_beta: bool = False,
    ):
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_message = None
        self._self_capture_content = capture_content
        self._self_message_telemetry_finalized = False
        self._self_json_bufs = {}
        self._self_malformed_tool_inputs = set()
        self._self_block_states = {}
        self._self_seen_message_stop = False
        self._self_stop_reason = None
        self._self_is_beta = is_beta
        self._self_beta_accumulation_disabled = False

    @property
    def response(self) -> _http_lib.Response:
        return self._finalize_on_aclose(self.stream.response)

    @property
    def stream(
        self,
    ) -> (
        AsyncStream[RawMessageStreamEvent]
        | AsyncStream[BetaRawMessageStreamEvent]
        | AsyncMessageStream[ResponseFormatT]
        | BetaAsyncMessageStream[ResponseFormatT]
    ):
        return self._self_stream

    @stream.setter
    def stream(
        self,
        stream: (
            AsyncStream[RawMessageStreamEvent]
            | AsyncStream[BetaRawMessageStreamEvent]
            | AsyncMessageStream[ResponseFormatT]
            | BetaAsyncMessageStream[ResponseFormatT]
        ),
    ) -> None:
        self._set_stream(stream)


class MessagesStreamManagerWrapper(
    SyncStreamManagerWrapper[
        "MessageStream[ResponseFormatT] | BetaMessageStream[ResponseFormatT]",
        "InferenceInvocation",
        "MessagesStreamWrapper[ResponseFormatT]",
    ],
    Generic[ResponseFormatT],
):
    """Wrapper for sync Anthropic stream managers."""

    def __init__(
        self,
        manager: (
            MessageStreamManager[ResponseFormatT]
            | BetaMessageStreamManager[ResponseFormatT]
        ),
        invocation_factory: Callable[[], InferenceInvocation],
        capture_content: bool,
        *,
        messages_capture: IteratorCapture,
        system_capture: IteratorCapture,
        tools_capture: IteratorCapture,
        is_beta: bool = False,
    ):
        super().__init__(manager, invocation_factory)
        self._self_capture_content = capture_content
        self._self_is_beta = is_beta
        self._self_messages_capture = messages_capture
        self._self_system_capture = system_capture
        self._self_tools_capture = tools_capture

    def _enter_manager(
        self, invocation: InferenceInvocation
    ) -> MessageStream[ResponseFormatT] | BetaMessageStream[ResponseFormatT]:
        with invocation.activate():
            try:
                return super()._enter_manager(invocation)
            finally:
                invocation.input_messages = (
                    self._self_messages_capture.extract(get_input_messages)
                    or []
                )
                invocation.system_instruction = (
                    self._self_system_capture.extract(get_system_instruction)
                    or []
                )
                invocation.tool_definitions = self._self_tools_capture.extract(
                    get_tool_definitions
                )

    def _wrap_stream(
        self,
        stream: (
            MessageStream[ResponseFormatT] | BetaMessageStream[ResponseFormatT]
        ),
        invocation: InferenceInvocation,
    ) -> MessagesStreamWrapper[ResponseFormatT]:
        wrapper = MessagesStreamWrapper(
            stream,
            invocation,
            self._self_capture_content,
            is_beta=self._self_is_beta,
        )
        _scope_sdk_events(stream, wrapper)
        return wrapper


class AsyncMessagesStreamManagerWrapper(
    AsyncStreamManagerWrapper[
        "AsyncMessageStream[ResponseFormatT] | BetaAsyncMessageStream[ResponseFormatT]",
        "InferenceInvocation",
        "AsyncMessagesStreamWrapper[ResponseFormatT]",
    ],
    Generic[ResponseFormatT],
):
    """Wrapper for AsyncMessageStreamManager that handles telemetry.

    Wraps AsyncMessageStreamManager from the Anthropic SDK:
    https://github.com/anthropics/anthropic-sdk-python/blob/05220bc1c1079fe01f5c4babc007ec7a990859d9/src/anthropic/lib/streaming/_messages.py#L294
    """

    def __init__(
        self,
        manager: (
            AsyncMessageStreamManager[ResponseFormatT]
            | BetaAsyncMessageStreamManager[ResponseFormatT]
        ),
        invocation_factory: Callable[[], InferenceInvocation],
        capture_content: bool,
        *,
        messages_capture: IteratorCapture,
        system_capture: IteratorCapture,
        tools_capture: IteratorCapture,
        is_beta: bool = False,
    ):
        super().__init__(manager, invocation_factory)
        self._self_capture_content = capture_content
        self._self_is_beta = is_beta
        self._self_messages_capture = messages_capture
        self._self_system_capture = system_capture
        self._self_tools_capture = tools_capture

    async def _enter_manager(
        self, invocation: InferenceInvocation
    ) -> (
        AsyncMessageStream[ResponseFormatT]
        | BetaAsyncMessageStream[ResponseFormatT]
    ):
        with invocation.activate():
            try:
                return await super()._enter_manager(invocation)
            finally:
                invocation.input_messages = (
                    self._self_messages_capture.extract(get_input_messages)
                    or []
                )
                invocation.system_instruction = (
                    self._self_system_capture.extract(get_system_instruction)
                    or []
                )
                invocation.tool_definitions = self._self_tools_capture.extract(
                    get_tool_definitions
                )

    def _wrap_stream(
        self,
        stream: (
            AsyncMessageStream[ResponseFormatT]
            | BetaAsyncMessageStream[ResponseFormatT]
        ),
        invocation: InferenceInvocation,
    ) -> AsyncMessagesStreamWrapper[ResponseFormatT]:
        wrapper = AsyncMessagesStreamWrapper(
            stream,
            invocation,
            self._self_capture_content,
            is_beta=self._self_is_beta,
        )
        _ascope_sdk_events(stream, wrapper)
        return wrapper
