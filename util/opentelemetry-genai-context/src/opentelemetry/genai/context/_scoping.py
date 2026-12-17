# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Internal context-scoping helpers built on ``opentelemetry.context``."""

from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Iterator,
)
from contextlib import contextmanager
from types import TracebackType
from typing import Never, Protocol, TypeVar, cast, overload, runtime_checkable

from opentelemetry.context import Context, attach, detach, get_current

_T = TypeVar("_T")
_S = TypeVar("_S")


@runtime_checkable
class _AsyncClosable(Protocol):
    async def aclose(self) -> None: ...


@contextmanager
def use_context(ctx: Context) -> Iterator[Context]:
    token = attach(ctx)
    try:
        yield ctx
    finally:
        detach(token)


def _materialize_exception(
    typ: type[BaseException] | BaseException,
    val: object,
    tb: TracebackType | None,
) -> BaseException:
    if isinstance(typ, BaseException):
        exc = typ
    elif isinstance(val, BaseException):
        exc = val
    elif val is None:
        exc = typ()
    else:
        exc = typ(val)
    if tb is not None:
        return exc.with_traceback(tb)
    return exc


class _ScopedAsyncGenerator(AsyncGenerator[_T, _S]):
    """AsyncGenerator wrapper attaching a Context only during each step."""

    __slots__ = ("_agen", "_aiter", "_closed", "_context")

    def __init__(
        self,
        agen: AsyncIterable[_T],
        context: Context,
    ) -> None:
        self._agen = agen
        self._aiter: AsyncIterator[_T] | None = None
        self._context = context
        self._closed = False

    def _ensure_aiter(self) -> AsyncIterator[_T]:
        if self._aiter is None:
            self._aiter = aiter(self._agen)
        return self._aiter

    async def asend(self, value: _S) -> _T:
        if self._closed:
            raise StopAsyncIteration
        token = attach(self._context)
        try:
            it = self._ensure_aiter()
            if isinstance(it, AsyncGenerator):
                gen = cast(AsyncGenerator[_T, _S], it)
                return await gen.asend(value)
            if value is not None:
                raise TypeError(
                    "can't send non-None value to a non-generator async "
                    "iterator"
                )
            return await anext(it)
        except StopAsyncIteration:
            self._closed = True
            raise
        finally:
            self._context = get_current()
            detach(token)

    @overload
    async def athrow(
        self,
        typ: type[BaseException],
        val: object = None,
        tb: TracebackType | None = None,
        /,
    ) -> _T: ...

    @overload
    async def athrow(
        self,
        typ: BaseException,
        val: None = None,
        tb: TracebackType | None = None,
        /,
    ) -> _T: ...

    async def athrow(
        self,
        typ: type[BaseException] | BaseException,
        val: object = None,
        tb: TracebackType | None = None,
        /,
    ) -> _T:
        exc = _materialize_exception(typ, val, tb)
        if self._closed:
            raise exc
        token = attach(self._context)
        try:
            it = self._ensure_aiter()
            if isinstance(it, AsyncGenerator):
                gen = cast(AsyncGenerator[_T, _S], it)
                return await gen.athrow(exc)
            self._closed = True
            if isinstance(it, _AsyncClosable):
                await it.aclose()
            raise exc
        except (StopAsyncIteration, GeneratorExit):
            self._closed = True
            raise
        finally:
            self._context = get_current()
            detach(token)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        target = self._aiter if self._aiter is not None else self._agen
        if not isinstance(target, _AsyncClosable):
            return
        token = attach(self._context)
        try:
            await target.aclose()
        finally:
            self._context = get_current()
            detach(token)


@overload
def wrap_async_generator(
    agen: AsyncGenerator[_T, _S],
    context: Context,
) -> AsyncGenerator[_T, _S]: ...


@overload
def wrap_async_generator(
    agen: AsyncIterable[_T],
    context: Context,
) -> AsyncGenerator[_T, None]: ...


def wrap_async_generator(
    agen: AsyncIterable[_T],
    context: Context,
) -> AsyncGenerator[_T, Never]:
    return _ScopedAsyncGenerator(agen, context)
