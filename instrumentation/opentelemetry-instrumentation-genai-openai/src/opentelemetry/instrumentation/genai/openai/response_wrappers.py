# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for OpenAI Responses API streams and stream managers."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from types import TracebackType
from typing import TYPE_CHECKING, Generic, TypeGuard, TypeVar, cast

from opentelemetry.util.genai.stream import (
    AsyncStreamManagerWrapper,
    AsyncStreamWrapper,
    SyncStreamManagerWrapper,
    SyncStreamWrapper,
)
from opentelemetry.util.genai.types import Error

try:
    from opentelemetry.instrumentation.genai.openai.response_extractors import (  # pylint: disable=no-name-in-module
        get_response_error,
        set_fetch_response_attributes,
        set_invocation_response_attributes,
        set_stream_event_attributes,
    )
except ImportError:
    get_response_error = None
    set_fetch_response_attributes = None
    set_invocation_response_attributes = None
    set_stream_event_attributes = None

try:
    from opentelemetry.instrumentation.genai.openai.utils import (  # pylint: disable=no-name-in-module
        get_served_model,
    )
except ImportError:
    get_served_model = None

if TYPE_CHECKING:
    from openai.lib.streaming.responses._events import (  # pylint: disable=no-name-in-module
        ResponseStreamEvent,
    )
    from openai.lib.streaming.responses._responses import (
        AsyncResponseStream,
        AsyncResponseStreamManager,
        ResponseStream,
        ResponseStreamManager,
    )  # pylint: disable=no-name-in-module
    from openai.types.responses import (  # pylint: disable=no-name-in-module
        ParsedResponse,
        Response,
    )

    from opentelemetry.util.genai.invocation import (
        FetchResponseInvocation,
        InferenceInvocation,
    )

    _ResponseInvocation = InferenceInvocation | FetchResponseInvocation

_logger = logging.getLogger(__name__)

TextFormatT = TypeVar("TextFormatT")
ResponseT = TypeVar("ResponseT")
ResponsesStreamContext = tuple["_ResponseInvocation", bool]

responses_stream_context: ContextVar[ResponsesStreamContext | None] = (
    ContextVar("responses_stream_context", default=None)
)


def _set_responses_stream_context(
    invocation: _ResponseInvocation, capture_content: bool
):
    """Mark the current ``Responses.stream`` manager entry.

    OpenAI's ``Responses.stream`` manager enters by calling the patched
    ``Responses.create(..., stream=True)`` method internally. This context
    marker lets the inner ``create`` wrapper return the SDK stream without
    creating a second telemetry invocation; the outer stream manager wrapper
    owns the span lifecycle.

    :returns: The ``ContextVar`` reset handle for restoring the previous
        context after the SDK manager has entered.
    """
    return responses_stream_context.set((invocation, capture_content))


def _set_response_attributes(
    invocation: _ResponseInvocation,
    result: ParsedResponse[TextFormatT] | Response | None,
    capture_content: bool,
) -> None:
    if set_invocation_response_attributes is None:
        return
    set_invocation_response_attributes(invocation, result, capture_content)


def _set_fetch_response_attributes(
    invocation: _ResponseInvocation,
    result: ParsedResponse[TextFormatT] | Response | None,
    capture_content: bool,
) -> None:
    if set_fetch_response_attributes is None:
        return
    set_fetch_response_attributes(invocation, result, capture_content)


def _get_stream_response(stream):
    try:
        return stream._response
    except AttributeError:
        try:
            return stream.response
        except AttributeError:
            return None


_RESPONSE_DELTA_EVENT_PAYLOAD_KINDS: dict[str, str] = {
    "response.output_text.delta": "text",
    "response.refusal.delta": "refusal",
    "response.reasoning_text.delta": "reasoning_text",
    "response.reasoning_summary_text.delta": "reasoning_summary",
    "response.audio.delta": "audio",
    "response.audio.transcript.delta": "audio_transcript",
    "response.function_call_arguments.delta": "arguments",
    "response.custom_tool_call_input.delta": "arguments",
    "response.code_interpreter_call_code.delta": "code",
    "response.mcp_call_arguments.delta": "arguments",
    "response.shell_call_command.delta": "commands",
}


def _is_non_empty_str(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value)


def _get_attr(obj: object, name: str) -> object:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _has_non_empty_str_item(values: object) -> bool:
    if not isinstance(values, Iterable) or isinstance(
        values, (str, bytes, bytearray)
    ):
        return False
    return any(_is_non_empty_str(value) for value in values)


def _response_content_part_output_kinds(part: object) -> set[str]:
    kinds: set[str] = set()
    if _is_non_empty_str(_get_attr(part, "text")):
        part_type = _get_attr(part, "type")
        kinds.add(
            "reasoning_text" if part_type == "reasoning_text" else "text"
        )
    if _is_non_empty_str(_get_attr(part, "refusal")):
        kinds.add("refusal")
    return kinds


def _web_search_action_has_output(action: object) -> bool:
    if action is None:
        return False
    return (
        _is_non_empty_str(_get_attr(action, "query"))
        or _has_non_empty_str_item(_get_attr(action, "queries"))
        or _is_non_empty_str(_get_attr(action, "url"))
        or _is_non_empty_str(_get_attr(action, "pattern"))
    )


def _response_item_output_kinds(item: object) -> set[str]:
    item_type = _get_attr(item, "type")
    kinds: set[str] = set()
    if item_type in ("function_call", "mcp_call", "mcp_approval_request"):
        if _is_non_empty_str(_get_attr(item, "name")):
            kinds.add("name")
        if _is_non_empty_str(_get_attr(item, "arguments")):
            kinds.add("arguments")
    elif item_type == "custom_tool_call":
        if _is_non_empty_str(_get_attr(item, "name")):
            kinds.add("name")
        if _is_non_empty_str(_get_attr(item, "input")):
            kinds.add("arguments")
    elif item_type == "computer_call":
        if _get_attr(item, "action") or _get_attr(item, "actions"):
            kinds.add("action")
    elif item_type == "web_search_call":
        if _web_search_action_has_output(_get_attr(item, "action")):
            kinds.add("arguments")
    elif item_type == "file_search_call":
        if _has_non_empty_str_item(_get_attr(item, "queries")):
            kinds.add("arguments")
    elif item_type in ("code_interpreter_call", "program"):
        if _is_non_empty_str(_get_attr(item, "code")):
            kinds.add("code")
    elif item_type == "tool_search_call":
        if _get_attr(item, "arguments"):
            kinds.add("arguments")
    elif item_type == "shell_call":
        action = _get_attr(item, "action")
        if action is not None and _has_non_empty_str_item(
            _get_attr(action, "commands")
        ):
            kinds.add("commands")
    elif item_type == "local_shell_call":
        action = _get_attr(item, "action")
        if action is not None and _has_non_empty_str_item(
            _get_attr(action, "command")
        ):
            kinds.add("commands")
    elif item_type == "apply_patch_call":
        operation = _get_attr(item, "operation")
        if operation is not None and (
            _is_non_empty_str(_get_attr(operation, "path"))
            or _is_non_empty_str(_get_attr(operation, "diff"))
        ):
            kinds.add("arguments")
    elif item_type == "image_generation_call":
        if _is_non_empty_str(_get_attr(item, "result")):
            kinds.add("image")
    elif item_type == "reasoning":
        if _is_non_empty_str(_get_attr(item, "encrypted_content")):
            kinds.add("reasoning_encrypted")
        summary = _get_attr(item, "summary")
        if isinstance(summary, Iterable) and any(
            _is_non_empty_str(_get_attr(block, "text")) for block in summary
        ):
            kinds.add("reasoning_summary")
        content = _get_attr(item, "content")
        if isinstance(content, Iterable) and any(
            _is_non_empty_str(_get_attr(block, "text")) for block in content
        ):
            kinds.add("reasoning_text")
    elif item_type == "message":
        content = _get_attr(item, "content")
        if isinstance(content, Iterable):
            for part in content:
                kinds.update(_response_content_part_output_kinds(part))
    return kinds


class _ResponseStreamMixin(Generic[TextFormatT]):
    _self_invocation: _ResponseInvocation
    _self_capture_content: bool
    _self_response_telemetry_finalized: bool
    _self_output_item_payloads: dict[int, set[str]]
    _self_last_partial_image_digests: dict[int, bytes]
    _self_chunk_has_output: bool

    def __init__(
        self,
        invocation: _ResponseInvocation,
        capture_content: bool,
    ) -> None:
        self._self_invocation = invocation
        self._self_capture_content = capture_content
        self._self_response_telemetry_finalized = False
        self._self_output_item_payloads = {}
        self._self_last_partial_image_digests = {}
        self._self_chunk_has_output = False

    def _stop(
        self, result: ParsedResponse[TextFormatT] | Response | None
    ) -> None:
        if self._self_response_telemetry_finalized:
            return
        self._apply_response_attributes(result)
        if get_served_model is not None:
            stream = getattr(self, "stream", None)
            if stream is not None:
                underlying = _get_stream_response(stream)
                served_model = get_served_model(
                    getattr(underlying, "headers", None)
                )
                if served_model:
                    self._self_invocation.response_model_name = served_model
        self._self_invocation.stop()
        self._self_response_telemetry_finalized = True

    def _apply_response_attributes(
        self, result: ParsedResponse[TextFormatT] | Response | None
    ) -> None:
        """Record the response on the invocation. Overridden per operation."""
        _set_response_attributes(
            self._self_invocation, result, self._self_capture_content
        )

    def _apply_stream_event(
        self, event: ResponseStreamEvent[TextFormatT]
    ) -> None:
        """Record what an event settles early. Overridden per operation."""
        if set_stream_event_attributes is not None:
            set_stream_event_attributes(self._self_invocation, event)

    def _on_response_failed(
        self, response: ParsedResponse[TextFormatT] | Response | None
    ) -> None:
        """Handle a ``response.failed`` event. Overridden per operation."""
        self._apply_response_attributes(response)
        error = get_response_error(response) if get_response_error else None
        self._fail(error or Error(type="response.failed", message=None))

    def _fail(self, error: Error) -> None:
        if self._self_response_telemetry_finalized:
            return
        self._self_invocation.fail(error)
        self._self_response_telemetry_finalized = True

    def _process_chunk(self, chunk: ResponseStreamEvent[TextFormatT]) -> None:
        self._self_chunk_has_output = self._track_chunk_output(chunk)
        self.process_event(chunk)

    def _track_chunk_output(
        self, chunk: ResponseStreamEvent[TextFormatT]
    ) -> bool:
        event_type = getattr(chunk, "type", None)
        if not isinstance(event_type, str):
            return False
        raw_index = getattr(chunk, "output_index", None)
        output_index = (
            raw_index
            if isinstance(raw_index, int) and not isinstance(raw_index, bool)
            else None
        )
        payload_kinds: set[str] = set()
        if (
            delta_kind := _RESPONSE_DELTA_EVENT_PAYLOAD_KINDS.get(event_type)
        ) is not None:
            if _is_non_empty_str(getattr(chunk, "delta", None)):
                payload_kinds.add(delta_kind)
        elif event_type == "response.shell_call_command.added":
            if _is_non_empty_str(getattr(chunk, "command", None)):
                payload_kinds.add("commands")
        elif event_type == "response.image_generation_call.partial_image":
            partial_image_b64 = getattr(chunk, "partial_image_b64", None)
            if _is_non_empty_str(partial_image_b64):
                payload_kinds.add("partial_image")
                if output_index is not None:
                    self._self_last_partial_image_digests[output_index] = (
                        hashlib.sha256(partial_image_b64.encode()).digest()
                    )
        elif event_type == "response.content_part.added":
            part = getattr(chunk, "part", None)
            if part is not None:
                payload_kinds = _response_content_part_output_kinds(part)
        elif event_type == "response.reasoning_summary_part.added":
            part = getattr(chunk, "part", None)
            if part is not None and _is_non_empty_str(_get_attr(part, "text")):
                payload_kinds.add("reasoning_summary")
        elif event_type == "response.output_item.added":
            item = getattr(chunk, "item", None)
            if item is not None:
                payload_kinds = _response_item_output_kinds(item)
        elif event_type == "response.output_item.done":
            item = getattr(chunk, "item", None)
            if item is not None:
                item_kinds = _response_item_output_kinds(item)
                seen = (
                    self._self_output_item_payloads.get(output_index)
                    if output_index is not None
                    else None
                )
                payload_kinds = item_kinds - seen if seen else item_kinds
                if (
                    "image" in payload_kinds
                    and output_index is not None
                    and output_index in self._self_last_partial_image_digests
                ):
                    result = _get_attr(item, "result")
                    if (
                        _is_non_empty_str(result)
                        and hashlib.sha256(result.encode()).digest()
                        == self._self_last_partial_image_digests[output_index]
                    ):
                        payload_kinds.discard("image")

        if payload_kinds and output_index is not None:
            self._self_output_item_payloads.setdefault(
                output_index, set()
            ).update(payload_kinds)
        return bool(payload_kinds)

    def _is_output_chunk(
        self, chunk: ResponseStreamEvent[TextFormatT]
    ) -> bool:
        return self._self_chunk_has_output

    def _on_stream_end(self) -> None:
        self._stop(None)

    def _on_stream_error(self, error: BaseException) -> None:
        if self._self_response_telemetry_finalized:
            return
        self._self_invocation.fail(error)
        self._self_response_telemetry_finalized = True

    def get_final_response(self) -> ParsedResponse[TextFormatT]:
        self.until_done()
        return self.stream.get_final_response()

    def until_done(self) -> ResponseStreamWrapper:
        for _ in self:
            pass
        return self

    def process_event(self, event: ResponseStreamEvent[TextFormatT]) -> None:
        # raw-response stream can be parsed into a caller-defined event type.
        event_type = getattr(event, "type", None)
        if not isinstance(event_type, str):
            _logger.debug(
                "Skipping telemetry for unrecognized response event type %s",
                type(event).__name__,
            )
            return

        response: ParsedResponse[TextFormatT] | Response | None = getattr(
            event, "response", None
        )

        # Unlike the model, the service tier isn't set eagerly: early events
        # report the requested tier (e.g. "auto"), only the final response
        # carries the tier that processed the request.
        if response and not self._self_invocation.response_model_name:
            model = getattr(response, "model", None)
            if model:
                self._self_invocation.response_model_name = model

        self._apply_stream_event(event)

        if event_type in {"response.completed", "response.incomplete"}:
            self._stop(response)
            return

        if event_type == "response.failed":
            self._on_response_failed(response)
            return

        if event.type == "error":
            error_type = event.code or "error"
            message = event.message or None
            self._fail(Error(type=error_type, message=message))


class ResponseStreamWrapper(
    _ResponseStreamMixin[TextFormatT],
    SyncStreamWrapper["ResponseStreamEvent[TextFormatT]"],
    Generic[TextFormatT],
):
    """Wrapper for OpenAI Responses API stream objects.

    Wraps ResponseStream from the OpenAI SDK:
    https://github.com/openai/openai-python/blob/656e3cab4a18262a49b961d41293367e45ee71b9/src/openai/_streaming.py#L55
    """

    def __init__(
        self,
        stream: ResponseStream[TextFormatT],
        invocation: _ResponseInvocation,
        capture_content: bool,
    ):
        SyncStreamWrapper.__init__(self, stream, invocation=invocation)
        # Marks streams already wrapped by the inner Responses.create path so
        # Responses.stream manager entry can return them without wrapping twice.
        self._self_is_response_stream_wrapper = True
        _ResponseStreamMixin.__init__(self, invocation, capture_content)

    @property
    def stream(self) -> ResponseStream[TextFormatT]:
        return self._self_stream

    @stream.setter
    def stream(self, stream: ResponseStream[TextFormatT]) -> None:
        self._set_stream(stream)

    @property
    def response(self):
        response = _get_stream_response(self.stream)
        if response is None:
            return None
        # A close through the HTTP response is stream cleanup too: run it and
        # the finalizer in the same context as the wrapper's own close.
        return self._finalize_on_close(response)


class _FetchResponseStreamMixin(Generic[TextFormatT]):
    """Finalization overrides for a streamed ``responses.retrieve``.

    The stream replays a response generated by an earlier operation, so the
    fetch-response attributes are recorded instead of the inference ones, and a
    replayed ``response.failed`` describes that original generation rather than
    a failure of this fetch. Replayed items, compaction included, likewise
    belong to that generation.
    """

    _self_invocation: FetchResponseInvocation
    _self_capture_content: bool

    def _apply_response_attributes(
        self, result: ParsedResponse[TextFormatT] | Response | None
    ) -> None:
        _set_fetch_response_attributes(
            self._self_invocation, result, self._self_capture_content
        )

    def _apply_stream_event(
        self, event: ResponseStreamEvent[TextFormatT]
    ) -> None:
        pass

    def _on_response_failed(
        self, response: ParsedResponse[TextFormatT] | Response | None
    ) -> None:
        self._stop(response)


class FetchResponseStreamWrapper(
    _FetchResponseStreamMixin[TextFormatT],
    ResponseStreamWrapper[TextFormatT],
    Generic[TextFormatT],
):
    """Wrapper for a streamed ``Responses.retrieve`` replay."""


class ResponseStreamManagerWrapper(
    SyncStreamManagerWrapper[
        "ResponseStream[TextFormatT]",
        "_ResponseInvocation",
        "ResponseStreamWrapper[TextFormatT]",
    ],
    Generic[TextFormatT],
):
    """Wrapper for OpenAI Responses API stream managers.

    Wraps ResponseStreamManager from the OpenAI SDK:
    https://github.com/openai/openai-python/blob/656e3cab4a18262a49b961d41293367e45ee71b9/src/openai/lib/streaming/responses/_responses.py#L95
    """

    def __init__(
        self,
        manager: ResponseStreamManager[TextFormatT],
        invocation_factory: Callable[[], _ResponseInvocation],
        capture_content: bool,
    ):
        super().__init__(manager, invocation_factory)
        self._self_capture_content = capture_content

    def _enter_manager(
        self, invocation: _ResponseInvocation
    ) -> ResponseStream[TextFormatT]:
        # The SDK manager enters by calling the patched Responses.create, which
        # this marker tells to return the SDK stream without opening a second
        # invocation.
        stream_context_reset = _set_responses_stream_context(
            invocation, self._self_capture_content
        )
        try:
            with invocation.activate():
                return cast(
                    "ResponseStream[TextFormatT]", self.__wrapped__.__enter__()
                )
        finally:
            responses_stream_context.reset(stream_context_reset)

    def _wrap_stream(
        self,
        stream: ResponseStream[TextFormatT],
        invocation: _ResponseInvocation,
    ) -> ResponseStreamWrapper[TextFormatT]:
        if getattr(stream, "_self_is_response_stream_wrapper", False):
            # Already wrapped by the inner patched create().
            return cast("ResponseStreamWrapper[TextFormatT]", stream)
        return ResponseStreamWrapper(
            stream, invocation, self._self_capture_content
        )

    def parse(self) -> ResponseStreamManagerWrapper[TextFormatT]:
        raise NotImplementedError(
            "ResponseStreamManagerWrapper.parse() is not implemented"
        )


class AsyncResponseStreamWrapper(
    _ResponseStreamMixin[TextFormatT],
    AsyncStreamWrapper["ResponseStreamEvent[TextFormatT]"],
    Generic[TextFormatT],
):
    """Wrapper for async OpenAI Responses API stream objects."""

    stream: AsyncResponseStream[TextFormatT]

    def __init__(
        self,
        stream: AsyncResponseStream[TextFormatT],
        invocation: _ResponseInvocation,
        capture_content: bool,
    ):
        AsyncStreamWrapper.__init__(self, stream, invocation=invocation)
        # Marks streams already wrapped by the inner AsyncResponses.create path
        # so AsyncResponses.stream manager entry avoids wrapping twice.
        self._self_is_response_stream_wrapper = True
        _ResponseStreamMixin.__init__(self, invocation, capture_content)

    async def __aenter__(self) -> AsyncResponseStreamWrapper[TextFormatT]:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        return await AsyncStreamWrapper.__aexit__(
            self, exc_type, exc_val, exc_tb
        )

    async def get_final_response(self) -> ParsedResponse[TextFormatT]:
        await self.until_done()
        return await self.stream.get_final_response()

    async def until_done(self) -> AsyncResponseStreamWrapper[TextFormatT]:
        async for _ in self:
            pass
        return self

    @property
    def stream(self) -> AsyncResponseStream[TextFormatT]:
        return self._self_stream

    @stream.setter
    def stream(self, stream: AsyncResponseStream[TextFormatT]) -> None:
        self._set_stream(stream)

    @property
    def response(self):
        response = _get_stream_response(self.stream)
        if response is None:
            return None
        # See ResponseStreamWrapper.response.
        return self._finalize_on_aclose(response)


class AsyncFetchResponseStreamWrapper(
    _FetchResponseStreamMixin[TextFormatT],
    AsyncResponseStreamWrapper[TextFormatT],
    Generic[TextFormatT],
):
    """Wrapper for a streamed ``AsyncResponses.retrieve`` replay."""


class AsyncResponseStreamManagerWrapper(
    AsyncStreamManagerWrapper[
        "AsyncResponseStream[TextFormatT]",
        "_ResponseInvocation",
        "AsyncResponseStreamWrapper[TextFormatT]",
    ],
    Generic[TextFormatT],
):
    """Wrapper for async OpenAI Responses API stream managers."""

    def __init__(
        self,
        manager: AsyncResponseStreamManager[TextFormatT],
        invocation_factory: Callable[[], _ResponseInvocation],
        capture_content: bool,
    ):
        super().__init__(manager, invocation_factory)
        self._self_capture_content = capture_content

    async def _enter_manager(
        self, invocation: _ResponseInvocation
    ) -> AsyncResponseStream[TextFormatT]:
        # See ResponseStreamManagerWrapper._enter_manager.
        stream_context_reset = _set_responses_stream_context(
            invocation, self._self_capture_content
        )
        try:
            with invocation.activate():
                return cast(
                    "AsyncResponseStream[TextFormatT]",
                    await self.__wrapped__.__aenter__(),
                )
        finally:
            responses_stream_context.reset(stream_context_reset)

    def _wrap_stream(
        self,
        stream: AsyncResponseStream[TextFormatT],
        invocation: _ResponseInvocation,
    ) -> AsyncResponseStreamWrapper[TextFormatT]:
        if getattr(stream, "_self_is_response_stream_wrapper", False):
            # Already wrapped by the inner patched create().
            return cast("AsyncResponseStreamWrapper[TextFormatT]", stream)
        return AsyncResponseStreamWrapper(
            stream, invocation, self._self_capture_content
        )

    def parse(self) -> AsyncResponseStreamManagerWrapper[TextFormatT]:
        raise NotImplementedError(
            "AsyncResponseStreamManagerWrapper.parse() is not implemented"
        )
