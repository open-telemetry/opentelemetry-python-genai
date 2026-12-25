# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncGenerator, Generator
from typing import Any

import pytest

from opentelemetry.test_util_genai.stream_parity import (
    assert_async_stream_parity,
    assert_stream_parity,
)
from opentelemetry.util.genai.stream import (
    AsyncStreamWrapper,
    SyncStreamWrapper,
)


def _stream_error() -> ConnectionError:
    error = ConnectionError("connection reset")
    error.__cause__ = OSError("socket closed")
    return error


class _SdkStream:
    """Shaped like an SDK stream: an iterator whose ``with`` block closes it."""

    def __init__(self, error: BaseException | None = None):
        self._items = ["a", "b"]
        self._error = error
        self.closed = False

    def __iter__(self) -> _SdkStream:
        return self

    def __next__(self) -> str:
        if self.closed:
            raise RuntimeError("stream is closed")
        if self._items:
            return self._items.pop(0)
        if self._error is not None:
            raise self._error
        raise StopIteration

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _SdkStream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _AsyncSdkStream:
    def __init__(self, error: BaseException | None = None):
        self._items = ["a", "b"]
        self._error = error
        self.closed = False

    def __aiter__(self) -> _AsyncSdkStream:
        return self

    async def __anext__(self) -> str:
        if self.closed:
            raise RuntimeError("stream is closed")
        if self._items:
            return self._items.pop(0)
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> _AsyncSdkStream:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


class _Wrapper(SyncStreamWrapper[Any]):
    def _process_chunk(self, chunk: Any) -> None:
        pass

    def _on_stream_end(self) -> None:
        pass

    def _on_stream_error(self, error: BaseException) -> None:
        pass


class _AsyncWrapper(AsyncStreamWrapper[Any]):
    def _process_chunk(self, chunk: Any) -> None:
        pass

    def _on_stream_end(self) -> None:
        pass

    def _on_stream_error(self, error: BaseException) -> None:
        pass


def _generator(
    error: BaseException | None = None,
) -> Generator[str, None, None]:
    yield "a"
    yield "b"
    if error is not None:
        raise error


async def _async_generator(
    error: BaseException | None = None,
) -> AsyncGenerator[str, None]:
    for item in _generator(error):
        await asyncio.sleep(0)
        yield item


@pytest.mark.parametrize("fails", [False, True], ids=["ends", "fails"])
def test_stream_wrapper_behaves_like_sdk_stream(fails: bool):
    streams: list[_SdkStream] = []

    def open_stream() -> _SdkStream:
        streams.append(_SdkStream(_stream_error() if fails else None))
        return streams[-1]

    assert_stream_parity(
        raw=open_stream,
        instrumented=lambda: _Wrapper(open_stream()),
        closed=lambda: streams[-1].closed,
    )


@pytest.mark.parametrize("fails", [False, True], ids=["ends", "fails"])
def test_async_stream_wrapper_behaves_like_sdk_stream(fails: bool):
    streams: list[_AsyncSdkStream] = []

    def open_stream() -> _AsyncSdkStream:
        streams.append(_AsyncSdkStream(_stream_error() if fails else None))
        return streams[-1]

    asyncio.run(
        assert_async_stream_parity(
            raw=open_stream,
            instrumented=lambda: _AsyncWrapper(open_stream()),
            closed=lambda: streams[-1].closed,
        )
    )


class _BufferedStream(_SdkStream):
    """Keeps serving buffered items after close, like a preloaded HTTP body."""

    def __next__(self) -> str:
        if self._items:
            return self._items.pop(0)
        raise StopIteration


class _SkipsClose(_Wrapper):
    def close(self) -> None:
        pass


def test_detects_stream_left_open():
    streams: list[_BufferedStream] = []

    def open_stream() -> _BufferedStream:
        streams.append(_BufferedStream())
        return streams[-1]

    with pytest.raises(AssertionError, match="  close:"):
        assert_stream_parity(
            raw=open_stream,
            instrumented=lambda: _SkipsClose(open_stream()),
            closed=lambda: streams[-1].closed,
        )


def test_stream_must_end_within_item_budget():
    assert_stream_parity(
        raw=lambda: iter(range(10_000)),
        instrumented=lambda: iter(range(10_000)),
    )
    with pytest.raises(AssertionError, match="did not end within 10000 items"):
        assert_stream_parity(
            raw=lambda: iter(range(10_001)), instrumented=itertools.count
        )


async def _endless() -> AsyncGenerator[int, None]:
    for item in itertools.count():
        yield item


def test_async_stream_must_end_within_item_budget():
    with pytest.raises(AssertionError, match="did not end within 10000 items"):
        asyncio.run(
            assert_async_stream_parity(raw=_endless, instrumented=_endless)
        )


def test_parity_holds_for_identical_generators():
    assert_stream_parity(raw=_generator, instrumented=_generator)
    asyncio.run(
        assert_async_stream_parity(
            raw=_async_generator, instrumented=_async_generator
        )
    )


class _Proxy:
    """A hand-written generator proxy; subclasses break it on purpose."""

    def __init__(self, stream: Generator[str, None, None]):
        self._stream = stream

    def __iter__(self) -> _Proxy:
        return self

    def __next__(self) -> str:
        return next(self._stream)

    def close(self) -> None:
        self._stream.close()

    def send(self, value: None) -> str:
        return self._stream.send(value)

    def throw(self, error: BaseException) -> str:
        return self._stream.throw(error)


def test_plain_proxy_behaves_like_generator():
    assert_stream_parity(
        raw=_generator, instrumented=lambda: _Proxy(_generator())
    )


class _AddsWith(_Proxy):
    def __enter__(self) -> _AddsWith:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def test_detects_with_added_to_generator():
    with pytest.raises(AssertionError, match="  with:"):
        assert_stream_parity(
            raw=_generator, instrumented=lambda: _AddsWith(_generator())
        )


class _DropsFirstItem(_Proxy):
    def __init__(self, stream: Generator[str, None, None]):
        super().__init__(stream)
        next(stream)


def test_detects_changed_items():
    with pytest.raises(AssertionError, match="  drain:"):
        assert_stream_parity(
            raw=_generator, instrumented=lambda: _DropsFirstItem(_generator())
        )


class _RewrapsErrors(_Proxy):
    def __next__(self) -> str:
        try:
            return super().__next__()
        except ConnectionError as error:
            raise RuntimeError("stream failed") from error


def test_detects_rewrapped_stream_error():
    def open_stream() -> Generator[str, None, None]:
        return _generator(_stream_error())

    with pytest.raises(AssertionError, match="  drain:"):
        assert_stream_parity(
            raw=open_stream, instrumented=lambda: _RewrapsErrors(open_stream())
        )


def _implicitly_chained_error() -> ConnectionError:
    error = ConnectionError("connection reset")
    error.__context__ = OSError("socket closed")
    return error


def test_detects_changed_exception_chaining():
    with pytest.raises(AssertionError, match="  drain:"):
        assert_stream_parity(
            raw=lambda: _generator(_stream_error()),
            instrumented=lambda: _generator(_implicitly_chained_error()),
        )


class _SuppressesStreamErrors(_SdkStream):
    def __exit__(self, *exc_info: object) -> bool:
        self.close()
        return exc_info[0] is ConnectionError


def test_detects_stream_error_suppressed_on_exit():
    with pytest.raises(AssertionError, match="  with, drained:"):
        assert_stream_parity(
            raw=lambda: _SdkStream(_stream_error()),
            instrumented=lambda: _SuppressesStreamErrors(_stream_error()),
        )


class _AsyncSuppressesStreamErrors(_AsyncSdkStream):
    async def __aexit__(self, *exc_info: object) -> bool:
        await self.close()
        return exc_info[0] is ConnectionError


def test_detects_stream_error_suppressed_on_async_exit():
    with pytest.raises(AssertionError, match="  async with, drained:"):
        asyncio.run(
            assert_async_stream_parity(
                raw=lambda: _AsyncSdkStream(_stream_error()),
                instrumented=lambda: _AsyncSuppressesStreamErrors(
                    _stream_error()
                ),
            )
        )


class _ReplacesCallerError(_SdkStream):
    def __exit__(self, *exc_info: object) -> None:
        self.close()
        if exc_info[0] is not None:
            raise RuntimeError("cleanup failed")


def test_detects_replaced_caller_error():
    with pytest.raises(AssertionError, match="  with, caller raises:"):
        assert_stream_parity(raw=_SdkStream, instrumented=_ReplacesCallerError)


class _AsyncProxy:
    def __init__(self, stream: AsyncGenerator[str, None]):
        self._stream = stream

    def __aiter__(self) -> _AsyncProxy:
        return self

    async def __anext__(self) -> str:
        return await anext(self._stream)

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def __aenter__(self) -> _AsyncProxy:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def test_detects_async_with_added_to_async_generator():
    with pytest.raises(AssertionError, match="  async with:"):
        asyncio.run(
            assert_async_stream_parity(
                raw=_async_generator,
                instrumented=lambda: _AsyncProxy(_async_generator()),
            )
        )


class _View:
    """What ``__enter__`` returns when it is not the stream itself."""

    def __init__(self, stream: Any, broken: bool):
        self._stream = stream
        self._broken = broken

    def __iter__(self) -> _View:
        return self

    def __next__(self) -> str:
        if self._broken:
            raise StopIteration
        return next(self._stream)

    def __aiter__(self) -> _View:
        return self

    async def __anext__(self) -> str:
        if self._broken:
            raise StopAsyncIteration
        return await anext(self._stream)


class _EntersView(_SdkStream):
    broken = False

    def __enter__(self) -> Any:
        return _View(self, self.broken)


class _EntersBrokenView(_EntersView):
    broken = True


def test_detects_broken_iterator_returned_by_enter():
    # Both streams return another object from ``__enter__``; only what the
    # application iterates inside the block differs.
    with pytest.raises(AssertionError, match="  with:"):
        assert_stream_parity(raw=_EntersView, instrumented=_EntersBrokenView)


class _AsyncEntersView(_AsyncSdkStream):
    broken = False

    async def __aenter__(self) -> Any:
        return _View(self, self.broken)


class _AsyncEntersBrokenView(_AsyncEntersView):
    broken = True


def test_detects_broken_iterator_returned_by_async_enter():
    with pytest.raises(AssertionError, match="  async with:"):
        asyncio.run(
            assert_async_stream_parity(
                raw=_AsyncEntersView, instrumented=_AsyncEntersBrokenView
            )
        )


class _IterFails(_SdkStream):
    def __iter__(self) -> _SdkStream:
        raise RuntimeError("stream already consumed")


def test_iter_failures_are_recorded_as_behavior():
    # The same failure on both sides is the same behavior, not a crash.
    assert_stream_parity(raw=_IterFails, instrumented=_IterFails)
    with pytest.raises(AssertionError, match="  close:"):
        assert_stream_parity(raw=_SdkStream, instrumented=_IterFails)


class _AsyncIterFails(_AsyncSdkStream):
    def __aiter__(self) -> _AsyncSdkStream:
        raise RuntimeError("stream already consumed")


def test_aiter_failures_are_recorded_as_behavior():
    asyncio.run(
        assert_async_stream_parity(
            raw=_AsyncIterFails, instrumented=_AsyncIterFails
        )
    )
    with pytest.raises(AssertionError, match="  close:"):
        asyncio.run(
            assert_async_stream_parity(
                raw=_AsyncSdkStream, instrumented=_AsyncIterFails
            )
        )
