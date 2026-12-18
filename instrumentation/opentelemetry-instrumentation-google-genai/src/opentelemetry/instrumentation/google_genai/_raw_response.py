# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Transparent proxy for ``with_raw_response`` / ``with_streaming_response``."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterator,
)
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from opentelemetry.context import attach, detach
from opentelemetry.util.genai.stream import AsyncStreamWrapper

_RESPONSE_NOT_READ_ERRORS: tuple[type[BaseException], ...] = ()
for _http_mod_name in ("httpx", "httpx2"):
    try:
        _http_mod = __import__(_http_mod_name)
    except ImportError:
        continue
    _not_read = getattr(_http_mod, "ResponseNotRead", None)
    if isinstance(_not_read, type) and issubclass(_not_read, BaseException):
        _RESPONSE_NOT_READ_ERRORS = (*_RESPONSE_NOT_READ_ERRORS, _not_read)

if TYPE_CHECKING:

    class _ObjectProxy:
        __wrapped__: Any

        def __init__(self, wrapped: object) -> None: ...

else:
    from wrapt import ObjectProxy as _ObjectProxy


_logger = logging.getLogger(__name__)

# Distinguishes "a body read owns finalization, stand down" from "no stream
# wrapper to finalize", which are both falsy but call for opposite handling.
_SUPPRESSED = object()


def _body_was_read(http_response: Any) -> bool:
    """Return whether ``http_response`` already holds the response body."""
    if http_response is None:
        return False
    if _RESPONSE_NOT_READ_ERRORS:
        try:
            http_response.content  # pylint: disable=pointless-statement
        except _RESPONSE_NOT_READ_ERRORS:
            return False
        except Exception:  # pylint: disable=broad-exception-caught
            return False
        return True
    return bool(getattr(http_response, "is_closed", False))


def _is_async_stream_wrapper(wrapper: object) -> bool:
    # Avoid isinstance(wrapper, AsyncStreamWrapper): ObjectProxy overrides
    # __class__, which triggers wrapt's __subclasscheck__ TypeError on ABCs.
    return AsyncStreamWrapper in type(wrapper).__mro__


class RawResponseProxy(_ObjectProxy):
    """Proxy for an open ``with_raw_response`` / ``with_streaming_response``
    result.

    Wrapping the raw response defers span finalization until the caller either
    parses the body (non-streaming or ``Stream``/``AsyncStream``), reads the
    HTTP body directly, or closes the underlying response.
    """

    def __init__(
        self,
        raw_response: Any,
        invocation: Any,
        *,
        apply_interaction: Callable[[Any], bool],
        wrap_stream: Callable[[Any], object | None],
        deserialize_body: Callable[[Any], Any | None],
    ) -> None:
        super().__init__(raw_response)
        self._self_invocation = invocation
        self._self_apply_interaction = apply_interaction
        self._self_wrap_stream = wrap_stream
        self._self_deserialize_body = deserialize_body
        self._self_span_open = True
        self._self_dispatched = False
        self._self_parsing = False
        self._self_reading = False
        self._self_stream_wrapper: Any = None
        self._install_hooks(raw_response)

    @contextmanager
    def _current(self) -> Iterator[None]:
        if not self._self_span_open:
            yield
            return
        ctx = getattr(self._self_invocation, "context", None)
        token = attach(ctx) if ctx is not None else None
        try:
            yield
        except BaseException as exc:
            self._fail(exc)
            raise
        finally:
            if token is not None:
                detach(token)

    def _fail(self, error: BaseException) -> None:
        """Finalize this response or its wrapped stream with a failure once."""
        if self._self_stream_wrapper is not None:
            self._self_stream_wrapper._finalize_failure(error)
            return
        if self._self_span_open:
            self._self_span_open = False
            self._self_dispatched = True
            self._self_invocation.fail(error)

    def _install_hooks(self, raw_response: Any) -> None:
        http_response = getattr(raw_response, "http_response", None)
        if http_response is None:
            return
        for name, wrap in (
            ("read", self._wrap_sync_read),
            ("aread", self._wrap_async_read),
            ("close", self._wrap_sync_close),
            ("aclose", self._wrap_async_close),
            ("iter_raw", self._wrap_sync_iter),
            ("aiter_raw", self._wrap_async_iter),
            ("aiter_bytes", self._wrap_async_iter),
        ):
            original = getattr(http_response, name, None)
            if original is not None:
                setattr(http_response, name, wrap(original))

    def _wrap_sync_iter(
        self, original: Callable[..., Generator[bytes, None, None]]
    ) -> Callable[..., Generator[bytes, None, None]]:
        def _scoped(
            iterator: Generator[bytes, None, None],
        ) -> Generator[bytes, None, None]:
            try:
                while True:
                    with self._current():
                        try:
                            chunk = next(iterator)
                        except StopIteration:
                            return
                    yield chunk
            finally:
                with self._current():
                    iterator.close()

        @functools.wraps(original)
        def _iter(
            *args: object, **kwargs: object
        ) -> Generator[bytes, None, None]:
            return _scoped(original(*args, **kwargs))

        return _iter

    def _wrap_async_iter(
        self, original: Callable[..., AsyncGenerator[bytes, None]]
    ) -> Callable[..., AsyncGenerator[bytes, None]]:
        async def _scoped(
            iterator: AsyncGenerator[bytes, None],
        ) -> AsyncGenerator[bytes, None]:
            try:
                while True:
                    with self._current():
                        try:
                            chunk = await anext(iterator)
                        except StopAsyncIteration:
                            return
                    yield chunk
            finally:
                with self._current():
                    await iterator.aclose()

        @functools.wraps(original)
        def _aiter(
            *args: object, **kwargs: object
        ) -> AsyncGenerator[bytes, None]:
            return _scoped(original(*args, **kwargs))

        return _aiter

    def _wrap_sync_read(
        self, original: Callable[..., Any]
    ) -> Callable[..., Any]:
        @functools.wraps(original)
        def _read(*args: object, **kwargs: object) -> Any:
            self._self_reading = True
            try:
                with self._current():
                    content = original(*args, **kwargs)
            finally:
                self._self_reading = False
            self._finalize_read_fallback()
            return content

        return _read

    def _wrap_async_read(
        self, original: Callable[..., Awaitable[Any]]
    ) -> Callable[..., Awaitable[Any]]:
        @functools.wraps(original)
        async def _aread(*args: object, **kwargs: object) -> Any:
            self._self_reading = True
            try:
                with self._current():
                    content = await original(*args, **kwargs)
            finally:
                self._self_reading = False
            self._finalize_read_fallback()
            return content

        return _aread

    def _finalize_read_fallback(self) -> None:
        if self._self_parsing or self._self_dispatched:
            return
        interaction = self._self_deserialize_body(
            getattr(self.__wrapped__, "http_response", None)
        )
        if interaction is not None:
            self._self_apply_interaction(interaction)
        self._self_dispatched = True
        self._finalize_once()

    def _wrap_sync_close(
        self, original: Callable[..., object]
    ) -> Callable[..., object]:
        @functools.wraps(original)
        def _close(*args: object, **kwargs: object) -> object:
            try:
                with self._current():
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
                with self._current():
                    return await original(*args, **kwargs)
            finally:
                await self._afinalize_close_fallback()

        return _aclose

    def _take_stream_wrapper(self) -> Any:
        if self._self_parsing or self._self_reading:
            return _SUPPRESSED
        wrapper = self._self_stream_wrapper
        self._self_stream_wrapper = None
        return wrapper

    def _finalize_close_fallback(self) -> None:
        wrapper = self._take_stream_wrapper()
        if wrapper is _SUPPRESSED:
            return
        if wrapper is None:
            self._finalize_once()
        elif _is_async_stream_wrapper(wrapper):
            self._self_stream_wrapper = wrapper
            _logger.debug(
                "sync close of an async raw-response stream; leaving "
                "finalization to aclose"
            )
        else:
            self._close_stream_wrapper(wrapper)

    async def _afinalize_close_fallback(self) -> None:
        wrapper = self._take_stream_wrapper()
        if wrapper is _SUPPRESSED:
            return
        if wrapper is None:
            self._finalize_once()
        elif _is_async_stream_wrapper(wrapper):
            try:
                closer = getattr(wrapper, "close", None) or getattr(
                    wrapper, "aclose", None
                )
                if closer is not None:
                    res = closer()
                    if inspect.isawaitable(res):
                        await res
            except Exception:  # pylint: disable=broad-exception-caught
                _logger.debug(
                    "error closing abandoned raw-response stream",
                    exc_info=True,
                )
        else:
            self._close_stream_wrapper(wrapper)

    def _close_stream_wrapper(self, wrapper: Any) -> None:
        try:
            wrapper.close()
        except Exception:  # pylint: disable=broad-exception-caught
            _logger.debug(
                "error closing abandoned raw-response stream", exc_info=True
            )

    def _finalize_once(self) -> None:
        if self._self_span_open:
            self._self_span_open = False
            self._self_invocation.stop()

    def parse(self, *args: Any, **kwargs: Any) -> object:
        cast_target = bool(args or kwargs)
        if not cast_target and self._self_stream_wrapper is not None:
            return self._replay(self._self_stream_wrapper)
        parsed = self._sdk_parse(cast_target, args, kwargs)
        if inspect.iscoroutine(parsed):
            return self._await_and_settle(
                parsed,
                self._settle_cast_parse if cast_target else self._dispatch,
                cast_target=cast_target,
            )
        if cast_target:
            return self._settle_cast_parse(parsed)
        return self._dispatch(parsed)

    def _settle_cast_parse(self, parsed: Any) -> object:
        if _body_was_read(getattr(self.__wrapped__, "http_response", None)):
            self._finalize_read_fallback()
        return parsed

    def _sdk_parse(
        self,
        cast_target: bool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        self._self_parsing = True
        try:
            return self.__wrapped__.parse(*args, **kwargs)
        except BaseException as exc:
            self._self_parsing = False
            self._handle_parse_error(exc, cast_target=cast_target)
            raise
        finally:
            self._self_parsing = False

    def _handle_parse_error(
        self, error: BaseException, *, cast_target: bool
    ) -> None:
        if not self._self_span_open:
            return
        # When a caller-selected ``parse(to=...)`` cast fails after the HTTP
        # body was already read cleanly, settle the HTTP telemetry rather than
        # failing the provider span. Transport errors in read/aread already
        # failed in _current(), and non-Exception BaseExceptions (e.g.
        # asyncio.CancelledError) always fail the span.
        if (
            cast_target
            and isinstance(error, Exception)
            and _body_was_read(getattr(self.__wrapped__, "http_response", None))
        ):
            self._finalize_read_fallback()
            return
        self._fail(error)

    def _replay(self, value: object) -> object:
        if inspect.iscoroutinefunction(
            getattr(self.__wrapped__, "parse", None)
        ):
            return self._replay_async(value)
        return value

    async def _replay_async(self, value: object) -> object:
        return value

    async def _await_and_settle(
        self,
        awaitable: Awaitable[Any],
        settle: Callable[[Any], object],
        *,
        cast_target: bool = False,
    ) -> object:
        self._self_parsing = True
        try:
            parsed = await awaitable
        except BaseException as exc:
            self._self_parsing = False
            self._handle_parse_error(exc, cast_target=cast_target)
            raise
        finally:
            self._self_parsing = False
        return settle(parsed)

    def _dispatch(self, parsed: Any) -> object:
        if self._self_dispatched:
            return parsed
        if self._self_apply_interaction(parsed):
            self._self_dispatched = True
            self._finalize_once()
            return parsed
        try:
            wrapped = self._self_wrap_stream(parsed)
        except Exception:  # pylint: disable=broad-exception-caught
            _logger.debug(
                "failed to wrap a parsed raw-response stream; "
                "returning it uninstrumented",
                exc_info=True,
            )
            wrapped = None
        if wrapped is not None:
            self._self_stream_wrapper = wrapped
            self._self_dispatched = True
            # Ownership of stopping the span moves to the stream wrapper.
            self._self_span_open = False
            return wrapped
        _logger.debug(
            "with_raw_response.parse() returned %s, which we cannot "
            "instrument; skipping response telemetry for this call",
            type(parsed).__name__,
        )
        self._self_dispatched = True
        self._finalize_once()
        return parsed


def wrap_raw_response(
    result: Any,
    invocation: Any,
    *,
    apply_interaction: Callable[[Any], bool],
    wrap_stream: Callable[[Any], object | None],
    deserialize_body: Callable[[Any], Any | None],
) -> Any:
    """Wrap a ``with_raw_response`` / ``with_streaming_response`` result.

    When the SDK has already read and closed the HTTP response, telemetry is
    extracted from the body immediately without altering ``result``; otherwise
    ``result`` is wrapped in ``RawResponseProxy`` until parsed or closed.
    """
    http_response = getattr(result, "http_response", None)
    if getattr(http_response, "is_closed", False):
        interaction = deserialize_body(http_response)
        if interaction is not None:
            apply_interaction(interaction)
        invocation.stop()
        return result

    return RawResponseProxy(
        result,
        invocation,
        apply_interaction=apply_interaction,
        wrap_stream=wrap_stream,
        deserialize_body=deserialize_body,
    )
