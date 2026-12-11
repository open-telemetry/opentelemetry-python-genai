# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Transparent proxy for streaming ``with_raw_response`` results."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    Union,
    runtime_checkable,
)

try:
    import httpx as _http_lib
except ImportError:
    import httpx2 as _http_lib
from openai import AsyncStream, Stream
from wrapt import ObjectProxy

from .utils import get_served_model

if TYPE_CHECKING:
    from opentelemetry.util.genai.invocation import (
        FetchResponseInvocation,
        InferenceInvocation,
    )

    _StreamingInvocation = InferenceInvocation | FetchResponseInvocation

_logger = logging.getLogger(__name__)

AnyStream = Union[Stream[Any], AsyncStream[Any]]


@runtime_checkable
class ParsableResponse(Protocol):
    """A ``with_raw_response`` result whose payload is behind ``parse()``.

    Structural rather than nominal: the SDK's response classes
    (``LegacyAPIResponse``, ``APIResponse``, ``AsyncAPIResponse``) all match,
    but they live in private modules, so matching on shape keeps us working
    across SDK versions without importing private names.
    """

    def parse(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class RawResponseLike(ParsableResponse, Protocol):
    """A parsable response we can also drive to completion.

    Adds the underlying httpx response, which the streaming path needs to
    finalize the span when the caller never calls ``parse()``.
    """

    http_response: _http_lib.Response


class RawResponseStreamProxy(ObjectProxy):
    """Proxy for a streaming ``with_raw_response`` result.

    The OpenAI SDK returns a raw-response object (a ``LegacyAPIResponse``) from
    ``with_raw_response.create(stream=True)``; callers read response metadata
    (``headers``, ``request_id`` ...) off it and call ``parse()`` to obtain the
    stream. Wrapping that response (instead of the parsed stream) keeps every
    metadata attribute resolving natively while ``parse()`` returns an
    instrumented stream wrapper. Parsing is deferred until the caller asks for
    it and memoized so repeated calls share one span.

    ``parse()`` wraps the result only when it is an SDK ``Stream`` /
    ``AsyncStream`` we know how to drive. Anything else is handed back untouched
    (for example a custom non-stream parse target): we can't instrument it, so
    we just log and step aside. On the async client ``parse()`` is a coroutine,
    so we await it and wrap what it resolves to.

    Every path — draining the wrapper, reading the body directly, never parsing
    at all — ends by closing the underlying httpx response, so hooks on its
    ``close``/``aclose`` are what guarantee the span ends exactly once. A caller
    that parses and then walks away (an early ``break``, an exception inside the
    ``with`` block) leaves a wrapper nobody drove, so the hook closes it and the
    wrapper finalizes with what it saw.
    """

    def __init__(
        self,
        raw_response: RawResponseLike,
        wrap_stream: Callable[[AnyStream], object],
        finalize: Callable[[], Any],
    ) -> None:
        super().__init__(raw_response)
        self._self_wrap_stream = wrap_stream
        # Swapped for the wrapper's ``close`` once there is one.
        self._self_finalize: Callable[[], Any] | None = finalize
        self._self_parsed: object | None = None
        self._self_parse_returns_awaitable = False
        self._install_close_fallback(raw_response)

    def _install_close_fallback(self, raw_response: RawResponseLike) -> None:
        # httpx exposes a sync ``close`` and an async ``aclose``; wrap whichever
        # the underlying response has so the appropriate one finalizes the span.
        http_response = raw_response.http_response
        close = getattr(http_response, "close", None)
        if close is not None:
            http_response.close = self._wrap_sync_close(close)
        aclose = getattr(http_response, "aclose", None)
        if aclose is not None:
            http_response.aclose = self._wrap_async_close(aclose)

    def _wrap_sync_close(
        self, original: Callable[..., object]
    ) -> Callable[..., object]:
        @functools.wraps(original)
        def _close(*args: object, **kwargs: object) -> object:
            try:
                return original(*args, **kwargs)
            finally:
                self._finalize_close_fallback()

        return _close

    def _wrap_async_close(
        self, original: Callable[..., Awaitable[object]]
    ) -> Callable[..., Awaitable[object]]:
        @functools.wraps(original)
        async def _aclose(*args: object, **kwargs: object) -> object:
            try:
                return await original(*args, **kwargs)
            finally:
                await self._afinalize_close_fallback()

        return _aclose

    def _finalize_close_fallback(self) -> None:
        if inspect.iscoroutinefunction(self._self_finalize):
            return  # needs an await; ``aclose`` will run it
        self._finalize_once()

    async def _afinalize_close_fallback(self) -> None:
        await self._afinalize_once()

    def _take_finalize(self) -> Callable[[], Any] | None:
        # Clearing on take also stops the recursion: closing the wrapper closes
        # the SDK stream, which closes this response and re-enters the hook.
        finalize, self._self_finalize = self._self_finalize, None
        return finalize

    def _finalize_once(self) -> None:
        finalize = self._take_finalize()
        if finalize is None:
            return
        try:
            finalize()
        except Exception:  # pylint: disable=broad-exception-caught
            # The caller already walked away; nobody is left to raise at.
            _logger.debug(
                "error finalizing an abandoned raw response", exc_info=True
            )

    async def _afinalize_once(self) -> None:
        finalize = self._take_finalize()
        if finalize is None:
            return
        try:
            # ``invocation.stop`` returns None; an async wrapper's ``close``
            # returns a coroutine.
            result = finalize()
            if inspect.isawaitable(result):
                await result
        except Exception:  # pylint: disable=broad-exception-caught
            # See _finalize_once.
            _logger.debug(
                "error finalizing an abandoned raw response", exc_info=True
            )

    def parse(self, *args: Any, **kwargs: Any) -> object:
        # We memoize the first parse regardless of the arguments it was called
        # with, so calling parse() again with different args (e.g. a different
        # ``to=`` type) returns the same wrapper rather than re-parsing. This is
        # deliberate: one raw response backs one span, and re-parsing a stream
        # would consume it twice anyway.
        if self._self_parsed is not None:
            if self._self_parse_returns_awaitable:
                return self._parsed_as_awaitable()
            return self._self_parsed
        parsed = self.__wrapped__.parse(*args, **kwargs)
        if inspect.isawaitable(parsed):
            # Only ``AsyncAPIResponse`` (the async ``with_streaming_response``)
            # has a coroutine ``parse()``.
            self._self_parse_returns_awaitable = True
            return self._parse_awaited(parsed)
        return self._wrap_parsed(parsed)

    async def _parsed_as_awaitable(self) -> object:
        return self._self_parsed

    async def _parse_awaited(self, pending: Awaitable[Any]) -> object:
        stream = await pending
        # parse() can hand out several coroutines before any of them resolves,
        # so re-check the memo to keep one wrapper per response.
        if self._self_parsed is not None:
            return self._self_parsed
        return self._wrap_parsed(stream)

    def _wrap_parsed(self, stream: Any) -> object:
        if isinstance(stream, (Stream, AsyncStream)):
            if self._self_finalize is None:
                # Already ended while parse() was pending, so a wrapper would
                # collect attributes with nowhere left to record them.
                return stream
            wrapper = self._self_wrap_stream(stream)
            self._self_parsed = wrapper
            self._self_finalize = wrapper.close
            return wrapper
        # Not a stream we can drive; hand it back untouched. The close fallback
        # finalizes the span once the caller drains/closes the response body.
        _logger.debug(
            "with_raw_response.parse() returned %s, not an SDK stream; "
            "skipping stream instrumentation for this call",
            type(stream).__name__,
        )
        return stream


class StreamWrapperFactory(Protocol):
    """Constructor signature every stream wrapper class must satisfy."""

    def __call__(
        self,
        stream: AnyStream,
        invocation: _StreamingInvocation,
        capture_content: bool,
    ) -> object: ...


class _RawBodyState:
    __slots__ = ("exhausted", "failed")

    def __init__(self, *, exhausted: bool) -> None:
        self.exhausted = exhausted
        self.failed = False


class _TrackingByteStream(ObjectProxy):
    """Transparent proxy tracking whether an HTTP byte stream reaches EOF."""

    def __init__(self, stream: object, state: _RawBodyState) -> None:
        super().__init__(stream)
        self._self_state = state

    def __iter__(self) -> Iterator[bytes]:
        iterator = iter(self.__wrapped__)
        try:
            while True:
                try:
                    chunk = next(iterator)
                except StopIteration:
                    self._self_state.exhausted = True
                    return
                except BaseException:
                    self._self_state.failed = True
                    raise
                yield chunk
        finally:
            if isinstance(iterator, Generator):
                iterator.close()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        iterator = aiter(self.__wrapped__)
        try:
            while True:
                try:
                    chunk = await anext(iterator)
                except StopAsyncIteration:
                    self._self_state.exhausted = True
                    return
                except BaseException:
                    self._self_state.failed = True
                    raise
                yield chunk
        finally:
            if isinstance(iterator, AsyncGenerator):
                await iterator.aclose()


def _track_raw_body(http_response: _http_lib.Response) -> _RawBodyState:
    # httpx/httpx2 set is_stream_consumed when iteration starts, not at EOF;
    # observe EOF on the stream before iter_raw/aiter_raw/aiter_bytes calls close.
    state = _RawBodyState(exhausted=bool(http_response.is_stream_consumed))
    stream = getattr(http_response, "stream", None)
    if not state.exhausted and stream is not None:
        http_response.stream = _TrackingByteStream(stream, state)
    return state


def _stop_inside(
    invocation: _StreamingInvocation,
    body_state: _RawBodyState,
) -> None:
    # A response closed without parse() ends the span inside it, as a parsed
    # stream's cleanup does. Leave finish_reasons unset when the caller already
    # exhausted the raw HTTP body or when reading it failed.
    with invocation.activate():
        if (
            not body_state.exhausted
            and not body_state.failed
            and not invocation.finish_reasons
        ):
            invocation.finish_reasons = ["interrupted"]
        invocation.stop()


def wrap_stream_result(
    wrapper_cls: StreamWrapperFactory,
    result: RawResponseLike | AnyStream,
    invocation: _StreamingInvocation,
    capture_content: bool,
) -> object:
    """Wrap a streaming call's result, deferring ``parse()`` on raw responses.

    A ``with_raw_response`` result (matching ``RawResponseLike``) is wrapped so
    its metadata resolves natively and ``parse()`` is deferred; a plain SDK
    stream is wrapped directly.
    """
    if isinstance(result, RawResponseLike):
        served_model = get_served_model(getattr(result, "headers", None))
        if served_model:
            if hasattr(invocation, "response_model_name"):
                setattr(invocation, "response_model_name", served_model)
        body_state = _track_raw_body(result.http_response)
        return RawResponseStreamProxy(
            result,
            lambda stream: wrapper_cls(stream, invocation, capture_content),
            finalize=functools.partial(_stop_inside, invocation, body_state),
        )
    return wrapper_cls(result, invocation, capture_content)
