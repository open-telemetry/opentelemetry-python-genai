# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Wrappers for OpenAI Responses API streams and stream managers."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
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
    from typing import Protocol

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

    class _IncrementalHasher(Protocol):
        def update(self, data: bytes, /) -> None: ...
        def digest(self) -> bytes: ...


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


def _normalize_for_digest(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, Mapping):
        return {
            str(k): _normalize_for_digest(v)
            for k, v in cast(Mapping[object, object], value).items()
        }
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _normalize_for_digest(model_dump(exclude_none=True))
    if isinstance(value, Iterable):
        return [_normalize_for_digest(item) for item in value]
    return repr(value)


def _digest_payload(value: object) -> bytes:
    if isinstance(value, str):
        return hashlib.sha256(
            b"s:" + value.encode("utf-8", errors="surrogatepass")
        ).digest()
    encoded = json.dumps(
        _normalize_for_digest(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(b"j:" + encoded).digest()


def _digest_sequence(digests: Sequence[bytes]) -> bytes:
    return hashlib.sha256(b"".join(digests)).digest()


def _fold_part_digests(
    kind: str,
    part_digests: Sequence[bytes],
    fold_parts: Callable[[str, Sequence[bytes]], bytes] | None,
) -> bytes:
    if fold_parts is not None:
        return fold_parts(kind, part_digests)
    return _digest_sequence(part_digests)


def _response_content_part_payload_digests(part: object) -> dict[str, bytes]:
    digests: dict[str, bytes] = {}
    text = _get_attr(part, "text")
    if _is_non_empty_str(text):
        part_type = _get_attr(part, "type")
        kind = "reasoning_text" if part_type == "reasoning_text" else "text"
        digests[kind] = _digest_payload(text)
    refusal = _get_attr(part, "refusal")
    if _is_non_empty_str(refusal):
        digests["refusal"] = _digest_payload(refusal)
    return digests


def _web_search_action_payload(action: object) -> tuple[object, ...] | None:
    if action is None:
        return None
    query = _get_attr(action, "query")
    queries = _get_attr(action, "queries")
    url = _get_attr(action, "url")
    pattern = _get_attr(action, "pattern")
    if (
        _is_non_empty_str(query)
        or _has_non_empty_str_item(queries)
        or _is_non_empty_str(url)
        or _is_non_empty_str(pattern)
    ):
        return (query, queries, url, pattern)
    return None


def _response_item_payload_digests(
    item: object,
    *,
    fold_parts: Callable[[str, Sequence[bytes]], bytes] | None = None,
) -> dict[str, bytes]:
    item_type = _get_attr(item, "type")
    digests: dict[str, bytes] = {}
    if item_type in ("function_call", "mcp_call", "mcp_approval_request"):
        name = _get_attr(item, "name")
        if _is_non_empty_str(name):
            digests["name"] = _digest_payload(name)
        arguments = _get_attr(item, "arguments")
        if _is_non_empty_str(arguments):
            digests["arguments"] = _digest_payload(arguments)
    elif item_type == "custom_tool_call":
        name = _get_attr(item, "name")
        if _is_non_empty_str(name):
            digests["name"] = _digest_payload(name)
        tool_input = _get_attr(item, "input")
        if _is_non_empty_str(tool_input):
            digests["arguments"] = _digest_payload(tool_input)
    elif item_type == "computer_call":
        action = _get_attr(item, "action")
        actions = _get_attr(item, "actions")
        if action or actions:
            digests["action"] = _digest_payload((action, actions))
    elif item_type == "web_search_call":
        payload = _web_search_action_payload(_get_attr(item, "action"))
        if payload is not None:
            digests["arguments"] = _digest_payload(payload)
    elif item_type == "file_search_call":
        queries = _get_attr(item, "queries")
        if _has_non_empty_str_item(queries):
            digests["arguments"] = _digest_payload(queries)
    elif item_type in ("code_interpreter_call", "program"):
        code = _get_attr(item, "code")
        if _is_non_empty_str(code):
            digests["code"] = _digest_payload(code)
    elif item_type == "tool_search_call":
        arguments = _get_attr(item, "arguments")
        if arguments:
            digests["arguments"] = _digest_payload(arguments)
    elif item_type == "shell_call":
        action = _get_attr(item, "action")
        commands = (
            _get_attr(action, "commands") if action is not None else None
        )
        if _has_non_empty_str_item(commands):
            digests["commands"] = _digest_payload(commands)
    elif item_type == "local_shell_call":
        action = _get_attr(item, "action")
        command = _get_attr(action, "command") if action is not None else None
        if _has_non_empty_str_item(command):
            digests["commands"] = _digest_payload(command)
    elif item_type == "apply_patch_call":
        operation = _get_attr(item, "operation")
        if operation is not None:
            path = _get_attr(operation, "path")
            diff = _get_attr(operation, "diff")
            if _is_non_empty_str(path) or _is_non_empty_str(diff):
                digests["arguments"] = _digest_payload((path, diff))
    elif item_type == "image_generation_call":
        result = _get_attr(item, "result")
        if _is_non_empty_str(result):
            digests["image"] = _digest_payload(result)
    elif item_type == "reasoning":
        encrypted = _get_attr(item, "encrypted_content")
        if _is_non_empty_str(encrypted):
            digests["reasoning_encrypted"] = _digest_payload(encrypted)
        summary = _get_attr(item, "summary")
        if isinstance(summary, Iterable):
            summary_digests = [
                _digest_payload(text)
                for block in summary
                if _is_non_empty_str(text := _get_attr(block, "text"))
            ]
            if summary_digests:
                digests["reasoning_summary"] = _fold_part_digests(
                    "reasoning_summary", summary_digests, fold_parts
                )
        content = _get_attr(item, "content")
        if isinstance(content, Iterable):
            content_digests = [
                _digest_payload(text)
                for block in content
                if _is_non_empty_str(text := _get_attr(block, "text"))
            ]
            if content_digests:
                digests["reasoning_text"] = _fold_part_digests(
                    "reasoning_text", content_digests, fold_parts
                )
    elif item_type == "message":
        content = _get_attr(item, "content")
        if isinstance(content, Iterable):
            per_kind: dict[str, list[bytes]] = {}
            for part in content:
                for (
                    kind,
                    part_digest,
                ) in _response_content_part_payload_digests(part).items():
                    per_kind.setdefault(kind, []).append(part_digest)
            for kind, part_digests in per_kind.items():
                digests[kind] = _fold_part_digests(
                    kind, part_digests, fold_parts
                )
    return digests


class _ResponseStreamMixin(Generic[TextFormatT]):
    _self_invocation: _ResponseInvocation
    _self_capture_content: bool
    _self_response_telemetry_finalized: bool
    # Maps output_index -> {payload_kind: digest_or_none}, where None marks a
    # kind streamed via incremental deltas whose terminal snapshot is a recap.
    _self_output_item_payloads: dict[int, dict[str, bytes | None]]
    _self_output_item_part_hashers: dict[tuple[int, str], _IncrementalHasher]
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
        self._self_output_item_part_hashers = {}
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

    def _record_part_digests(
        self,
        output_index: int | None,
        kind: str,
        part_digests: Sequence[bytes],
    ) -> bytes:
        if output_index is None:
            return _digest_sequence(part_digests)
        key = (output_index, kind)
        hasher = self._self_output_item_part_hashers.get(key)
        if hasher is None:
            hasher = hashlib.sha256()
            self._self_output_item_part_hashers[key] = hasher
        for part_digest in part_digests:
            hasher.update(part_digest)
        return hasher.digest()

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
        payload_digests: dict[str, bytes | None] = {}
        if (
            delta_kind := _RESPONSE_DELTA_EVENT_PAYLOAD_KINDS.get(event_type)
        ) is not None:
            if _is_non_empty_str(getattr(chunk, "delta", None)):
                payload_digests[delta_kind] = None
        elif event_type == "response.shell_call_command.added":
            if _is_non_empty_str(getattr(chunk, "command", None)):
                payload_digests["commands"] = None
        elif event_type == "response.image_generation_call.partial_image":
            partial_image_b64 = getattr(chunk, "partial_image_b64", None)
            if _is_non_empty_str(partial_image_b64):
                payload_digests["image"] = _digest_payload(partial_image_b64)
        elif event_type == "response.content_part.added":
            part = getattr(chunk, "part", None)
            if part is not None:
                for (
                    kind,
                    part_digest,
                ) in _response_content_part_payload_digests(part).items():
                    payload_digests[kind] = self._record_part_digests(
                        output_index, kind, (part_digest,)
                    )
        elif event_type == "response.reasoning_summary_part.added":
            part = getattr(chunk, "part", None)
            text = _get_attr(part, "text") if part is not None else None
            if _is_non_empty_str(text):
                payload_digests["reasoning_summary"] = (
                    self._record_part_digests(
                        output_index,
                        "reasoning_summary",
                        (_digest_payload(text),),
                    )
                )
        elif event_type == "response.output_item.added":
            item = getattr(chunk, "item", None)
            if item is not None:
                payload_digests.update(
                    _response_item_payload_digests(
                        item,
                        fold_parts=lambda kind, part_digests: (
                            self._record_part_digests(
                                output_index, kind, part_digests
                            )
                        ),
                    )
                )
        elif event_type == "response.output_item.done":
            item = getattr(chunk, "item", None)
            if item is not None:
                item_digests = _response_item_payload_digests(item)
                seen = (
                    self._self_output_item_payloads.get(output_index)
                    if output_index is not None
                    else None
                )
                for kind, digest in item_digests.items():
                    if (
                        seen is None
                        or kind not in seen
                        or (seen[kind] is not None and seen[kind] != digest)
                    ):
                        payload_digests[kind] = digest

        if payload_digests and output_index is not None:
            seen_for_index = self._self_output_item_payloads.setdefault(
                output_index, {}
            )
            for kind, digest in payload_digests.items():
                if (
                    digest is None
                    or seen_for_index.get(kind) is not None
                    or kind not in seen_for_index
                ):
                    seen_for_index[kind] = digest
        return bool(payload_digests)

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
    """Stream overrides for a streamed ``responses.retrieve``.

    The stream replays a response generated by an earlier operation, so the
    fetch-response attributes are recorded instead of the inference ones, a
    replayed ``response.failed`` describes that original generation rather than
    a failure of this fetch, and chunk-output tracking is skipped because chunk
    timing applies only to inference. Replayed items, compaction included,
    likewise belong to that generation.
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

    def _track_chunk_output(
        self, chunk: ResponseStreamEvent[TextFormatT]
    ) -> bool:
        return False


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
