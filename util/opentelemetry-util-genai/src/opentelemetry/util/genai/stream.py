# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import logging
import timeit
from abc import ABCMeta, abstractmethod
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
)
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    cast,
)

from opentelemetry.semconv.attributes.error_attributes import ErrorTypeValues
from opentelemetry.util.genai._inference_invocation import InferenceInvocation
from opentelemetry.util.genai._invocation import GenAIInvocation
from opentelemetry.util.genai._tool_invocation import ToolInvocation
from opentelemetry.util.genai.utils import object_to_any_value

if TYPE_CHECKING:
    from opentelemetry.util.genai.types import Error

    class _ObjectProxy:
        __wrapped__: Any

        def __init__(self, wrapped: object) -> None: ...

else:
    try:
        from wrapt import ObjectProxy as _ObjectProxy
    except ModuleNotFoundError as exc:
        raise ImportError(
            "opentelemetry.util.genai.stream requires the 'wrapt' extra. "
            "Install it with: pip install 'opentelemetry-util-genai[wrapt]'"
        ) from exc


ChunkT = TypeVar("ChunkT")
WrappedT = TypeVar("WrappedT")
SyncStreamWrapperT = TypeVar(
    "SyncStreamWrapperT", bound="SyncStreamWrapper[Any]"
)
AsyncStreamWrapperT = TypeVar(
    "AsyncStreamWrapperT", bound="AsyncStreamWrapper[Any]"
)
StreamT = TypeVar("StreamT")
_ChunkT_co = TypeVar("_ChunkT_co", covariant=True)
_logger = logging.getLogger(__name__)


class _StreamInvocation(Protocol):
    def activate(self) -> AbstractContextManager[None]: ...


def _mark_streamed(invocation: _StreamInvocation | None) -> None:
    # Chunk timing is defined for inference only; other invocation types can
    # be passed to the wrappers for context scoping without emitting it.
    if isinstance(invocation, InferenceInvocation):
        invocation._request_stream = True


class _StreamingInvocation(_StreamInvocation, Protocol):
    def fail(self, error: Error | BaseException) -> None: ...


InvocationT = TypeVar("InvocationT", bound="_StreamingInvocation")


class _StreamWrapperMeta(ABCMeta, type(_ObjectProxy)):
    """Metaclass compatible with wrapt's proxy type and ABC hooks."""


class _SyncStream(Iterable[_ChunkT_co], Protocol[_ChunkT_co]):
    """Structural type for streams accepted by ``SyncStreamWrapper``."""

    def close(self) -> None: ...


class _AsyncStream(AsyncIterable[_ChunkT_co], Protocol[_ChunkT_co]):
    """Structural type for streams accepted by ``AsyncStreamWrapper``.

    No close method is required: SDK streams spell it ``close``, async
    generators spell it ``aclose``, and either is resolved at runtime by
    ``AsyncStreamWrapper._close_stream``.
    """


class AbandonedStreamError(Exception):
    """Raised when a stream is abandoned before being drained, closed, or exited."""

    _gen_ai_error_type: str = ErrorTypeValues.OTHER.value

    def __init__(self, message: str = "abandoned stream") -> None:
        super().__init__(message)


def _activation(
    invocation: _StreamInvocation | None,
) -> AbstractContextManager[None]:
    """Make an unattached invocation current; leave the context alone otherwise.

    Applies when the invocation was created with ``_attach_to_context=False``
    or was suspended. Invocations that are still attached, or that reuse the
    current span, leave the context alone.
    """
    if (
        isinstance(invocation, GenAIInvocation)
        and invocation._needs_activation
    ):
        return invocation.activate()
    return nullcontext()


class _StreamTelemetry(Generic[ChunkT], metaclass=ABCMeta):
    """Finalize-once bookkeeping and telemetry hooks shared by both wrappers."""

    _self_finalized: bool

    def _finalize_success(self) -> None:
        if self._self_finalized:
            return
        self._self_finalized = True
        self._on_stream_end()

    def _finalize_failure(self, error: BaseException) -> None:
        if self._self_finalized:
            return
        self._self_finalized = True
        self._on_stream_error(error)

    def __del__(self) -> None:
        """Finalize a stream that was never drained, closed, or exited.

        A caller that breaks out of iteration -- or raises inside the loop body --
        without a ``with`` block or ``close()`` hands the wrapper no other opportunity
        to end the span, so it would otherwise leak. An ``AbandonedStreamError`` is
        recorded with error.type ``_OTHER`` and description ``"abandoned stream"``.
        """
        # __del__ can run during interpreter shutdown or on an object whose
        # __init__ raised, so nothing here may assume state exists.
        if getattr(self, "_self_finalized", True):
            return
        try:
            self._finalize_failure(AbandonedStreamError())
        except BaseException:  # pylint: disable=broad-exception-caught
            _logger.debug(
                "GenAI stream finalization error for abandoned stream",
                exc_info=True,
            )

    @abstractmethod
    def _process_chunk(self, chunk: ChunkT) -> None:
        """Process one stream chunk for telemetry."""

    @abstractmethod
    def _on_stream_end(self) -> None:
        """Finalize the stream successfully."""

    @abstractmethod
    def _on_stream_error(self, error: BaseException) -> None:
        """Finalize the stream with failure."""


class SyncStreamWrapper(
    _StreamTelemetry[ChunkT],
    _ObjectProxy,
    Generic[ChunkT],
    metaclass=_StreamWrapperMeta,
):
    """Base class for synchronous instrumented stream wrappers.

    Subclass this when wrapping a provider SDK stream that is consumed with
    normal iteration. The subclass should pass the SDK stream to
    ``super().__init__(stream, invocation)`` and implement the three telemetry
    hooks: ``_process_chunk`` for per-chunk state, ``_on_stream_end`` for
    successful finalization, and ``_on_stream_error`` for failure finalization.
    ``_execution_context`` scopes each read and cleanup; by default it makes an
    unattached invocation current and can be overridden.

    Users should consume subclasses as normal streams, for example with
    ``for chunk in wrapper`` or ``with wrapper``. The hook methods are called
    internally by the wrapper lifecycle and are not part of the public API.
    """

    def __init__(
        self,
        stream: _SyncStream[ChunkT],
        invocation: _StreamInvocation | None = None,
    ):
        super().__init__(stream)
        self._self_finalized = False
        self._self_invocation = invocation
        _mark_streamed(invocation)
        self._bind_stream(stream)

    # The SDK stream, held loosely typed: subclasses re-expose it through a
    # ``stream`` property carrying the SDK's own type.
    _self_stream: Any

    def _execution_context(self) -> AbstractContextManager[None]:
        """Scope stream reads and cleanup, restoring context before returning a chunk."""
        return _activation(self._self_invocation)

    def _bind_stream(self, stream: _SyncStream[ChunkT]) -> None:
        self._self_stream = stream
        self._self_iterator = iter(stream)

    def _set_stream(self, stream: _SyncStream[ChunkT]) -> None:
        """Point the wrapper at ``stream``, rebinding proxy and iterator.

        Subclasses exposing a settable ``stream`` property (SDKs that swap the
        underlying stream after construction) delegate to this so the proxy
        target and the iterator driving ``__next__`` stay in sync.
        """
        self.__wrapped__ = stream
        self._bind_stream(stream)

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        with self._execution_context():
            if exc_val is not None:
                self._finalize_failure(exc_val)
                try:
                    self._self_stream.close()
                except Exception:  # pylint: disable=broad-exception-caught
                    # A stream that isn't a context manager (e.g. a generator)
                    # would never be closed here without instrumentation.
                    if hasattr(self._self_stream, "__exit__"):
                        raise
                    _logger.debug(
                        "GenAI stream close error after user exception",
                        exc_info=True,
                    )
                return False

            self.close()
            return False

    def _finalize_on_close(self, wrapped: WrappedT) -> WrappedT:
        """Proxy ``wrapped`` so closing it finalizes this wrapper."""
        return finalize_on_close(
            wrapped,
            self._finalize_success,
            execution_context=self._execution_context,
        )

    def close(self) -> None:
        with self._execution_context():
            try:
                self._self_stream.close()
            except BaseException as error:
                self._finalize_failure(error)
                raise
            self._finalize_success()

    def __iter__(self):
        # Override ``ObjectProxy.__iter__`` so iteration drives ``__next__``
        # below and runs ``_process_chunk`` per chunk; otherwise iteration
        # would be forwarded to the wrapped stream and bypass instrumentation.
        return self

    def __next__(self) -> ChunkT:
        return self._advance(lambda: next(self._self_iterator))

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            method = getattr(self.__wrapped__, name)
            if name not in ("send", "throw"):
                return method

            @wraps(method)
            def advance(*args: Any, **kwargs: Any) -> ChunkT:
                return self._advance(lambda: method(*args, **kwargs))

            return advance

    def _advance(self, read: Callable[[], ChunkT]) -> ChunkT:
        with self._execution_context():
            try:
                chunk = read()
            except StopIteration:
                self._finalize_success()
                raise
            except BaseException as error:
                self._finalize_failure(error)
                raise
            invocation = self._self_invocation
            if not isinstance(invocation, InferenceInvocation):
                self._process_chunk(chunk)
                return chunk
            chunk_at = timeit.default_timer()
            self._process_chunk(chunk)
            # Record after _process_chunk so response.model is on the metrics.
            invocation._on_stream_chunk(chunk_at)
            return chunk


class AsyncStreamWrapper(
    _StreamTelemetry[ChunkT],
    _ObjectProxy,
    Generic[ChunkT],
    metaclass=_StreamWrapperMeta,
):
    """Base class for asynchronous instrumented stream wrappers.

    Subclass this when wrapping a provider SDK stream that is consumed with
    async iteration. The subclass should pass the SDK stream to
    ``super().__init__(stream, invocation)`` and implement the three telemetry
    hooks: ``_process_chunk`` for per-chunk state, ``_on_stream_end`` for
    successful finalization, and ``_on_stream_error`` for failure finalization.
    ``_execution_context`` scopes each read and cleanup; by default it makes an
    unattached invocation current and can be overridden.

    Users should consume subclasses as normal async streams, for example with
    ``async for chunk in wrapper`` or ``async with wrapper``. The hook methods
    remain synchronous telemetry hooks; async stream reads and close handling
    are owned by this base class.
    """

    def __init__(
        self,
        stream: _AsyncStream[ChunkT],
        invocation: _StreamInvocation | None = None,
    ):
        super().__init__(stream)
        self._self_finalized = False
        self._self_invocation = invocation
        _mark_streamed(invocation)
        self._bind_stream(stream)

    # See ``SyncStreamWrapper._self_stream``.
    _self_stream: Any

    def _execution_context(self) -> AbstractContextManager[None]:
        """See ``SyncStreamWrapper._execution_context``."""
        return _activation(self._self_invocation)

    def _bind_stream(self, stream: _AsyncStream[ChunkT]) -> None:
        self._self_stream = stream
        self._self_aiter = aiter(stream)

    def _set_stream(self, stream: _AsyncStream[ChunkT]) -> None:
        """Point the wrapper at ``stream``, rebinding proxy and iterator.

        See ``SyncStreamWrapper._set_stream``.
        """
        self.__wrapped__ = stream
        self._bind_stream(stream)

    async def __aenter__(self):
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        with self._execution_context():
            if exc_val is not None:
                self._finalize_failure(exc_val)
                try:
                    await self._close_stream()
                except Exception:  # pylint: disable=broad-exception-caught
                    # See SyncStreamWrapper.__exit__.
                    if hasattr(self._self_stream, "__aexit__"):
                        raise
                    _logger.debug(
                        "GenAI stream close error after user exception",
                        exc_info=True,
                    )
                return False

            await self._close()
            return False

    async def _close_stream(self) -> None:
        """Close the wrapped stream, whichever close method it exposes.

        SDK streams (OpenAI's and Anthropic's ``AsyncStream``) expose an async
        ``close``; async generators -- what Google's async
        ``generate_content_stream`` hands back -- expose ``aclose`` instead;
        some async streams (such as ``aiobotocore``'s ``AioEventStream``)
        expose a synchronous ``close``. ``aclose`` is preferred for an object
        carrying both, because a pairing of the two names is how objects with a
        *sync* ``close`` spell their async one.

        A stream exposing neither is left alone; there is nothing to close, and
        the caller's iteration has already ended.
        """
        close = getattr(self._self_stream, "aclose", None)
        if close is None:
            close = getattr(self._self_stream, "close", None)
        if close is None:
            return
        res = close()
        if inspect.isawaitable(res):
            await res

    async def _close(self) -> None:
        """Close the stream and finalize telemetry.

        Reached through ``aclose`` or an async ``close`` on the wrapped stream;
        see ``__getattr__``.
        """
        with self._execution_context():
            try:
                await self._close_stream()
            except BaseException as error:
                self._finalize_failure(error)
                _logger.debug(
                    "GenAI stream close error during close",
                    exc_info=True,
                )
                raise
            self._finalize_success()

    async def _await_close(self, close_awaitable: Any) -> Any:
        with self._execution_context():
            try:
                res = await close_awaitable
            except BaseException as error:
                self._finalize_failure(error)
                _logger.debug(
                    "GenAI stream close error during close",
                    exc_info=True,
                )
                raise
            self._finalize_success()
            return res

    def _sync_close(self) -> Any:
        """Close a stream exposing a synchronous ``close`` and finalize telemetry."""
        with self._execution_context():
            try:
                res = self._self_stream.close()
            except BaseException as error:
                self._finalize_failure(error)
                _logger.debug(
                    "GenAI stream close error during close",
                    exc_info=True,
                )
                raise
            if inspect.isawaitable(res):
                return self._await_close(res)
            self._finalize_success()
            return res

    def _finalize_on_aclose(self, wrapped: WrappedT) -> WrappedT:
        """Proxy ``wrapped`` so async-closing it finalizes this wrapper."""
        return finalize_on_aclose(
            wrapped,
            self._finalize_success,
            execution_context=self._execution_context,
        )

    if TYPE_CHECKING:
        # Declared for type checkers only. Defining them for real would make
        # the wrapper advertise both names at runtime, and a ``__getattr__``
        # visible to the checker would type every forwarded attribute as
        # ``Any`` -- silently disabling attribute checking on every subclass.
        async def close(self) -> None: ...

        async def aclose(self) -> None: ...

    else:

        def __getattr__(self, name):
            # Forwards to the wrapped stream like
            # ``wrapt.ObjectProxy.__getattr__``, except for the close method the
            # stream itself exposes: that one is served from here so the call
            # finalizes telemetry instead of reaching the stream directly.
            # Serving it here rather than defining ``close`` / ``aclose`` on the
            # class keeps the wrapper from advertising the name its stream
            # doesn't have -- async streams are routinely duck-typed on exactly
            # that shape (an ``AsyncStream`` has ``close``, an async generator
            # has ``aclose``).
            wrapped = object.__getattribute__(self, "__wrapped__")
            if name == "aclose" and hasattr(wrapped, name):
                return self._close
            if name == "close" and hasattr(wrapped, name):
                if inspect.iscoroutinefunction(getattr(wrapped, name)):
                    return self._close
                return self._sync_close
            method = getattr(wrapped, name)
            if name in ("asend", "athrow"):

                @wraps(method)
                async def advance(*args: Any, **kwargs: Any) -> ChunkT:
                    return await self._advance(lambda: method(*args, **kwargs))

                return advance
            return method

    def __aiter__(self):
        # Override ``ObjectProxy.__aiter__`` so iteration drives ``__anext__``
        # below and runs ``_process_chunk`` per chunk; otherwise iteration
        # would be forwarded to the wrapped stream and bypass instrumentation.
        return self

    async def __anext__(self) -> ChunkT:
        return await self._advance(lambda: anext(self._self_aiter))

    async def _advance(self, read: Callable[[], Awaitable[ChunkT]]) -> ChunkT:
        with self._execution_context():
            try:
                chunk = await read()
            except StopAsyncIteration:
                self._finalize_success()
                raise
            except BaseException as error:
                self._finalize_failure(error)
                raise

            invocation = self._self_invocation
            if not isinstance(invocation, InferenceInvocation):
                self._process_chunk(chunk)
                return chunk
            chunk_at = timeit.default_timer()
            self._process_chunk(chunk)
            # Record after _process_chunk so response.model is on the metrics.
            invocation._on_stream_chunk(chunk_at)
            return chunk


class SyncToolStreamWrapper(SyncStreamWrapper[ChunkT]):
    """Stream wrapper for synchronous tool executions that return iterators/generators.

    Tool executions return an iterator or generator to the caller before it is
    drained. This wrapper restores the caller's context before returning, and
    makes the tool span current only while tool code runs -- producing a chunk,
    closing, or finalizing -- so caller work between chunks is not parented
    under the tool. Per-chunk content is accumulated and set on
    ``invocation.tool_result`` upon completion.
    """

    def __init__(
        self,
        stream: _SyncStream[ChunkT],
        invocation: ToolInvocation,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_tool_invocation = invocation
        invocation._detach()
        self._self_chunks: list[Any] = []

    def __del__(self) -> None:
        try:
            self._finalize_failure(
                GeneratorExit("Stream garbage collected before completion")
            )
        except BaseException:  # pylint: disable=broad-exception-caught
            pass

    def _process_chunk(self, chunk: ChunkT) -> None:
        if self._self_tool_invocation.should_capture_content:
            self._self_chunks.append(chunk)

    def _on_stream_end(self) -> None:
        if self._self_tool_invocation.should_capture_content:
            if all(isinstance(c, str) for c in self._self_chunks):
                self._self_tool_invocation.tool_result = "".join(
                    self._self_chunks
                )
            else:
                self._self_tool_invocation.tool_result = object_to_any_value(
                    self._self_chunks
                )
        self._self_tool_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_tool_invocation.fail(error)


class AsyncToolStreamWrapper(AsyncStreamWrapper[ChunkT]):
    """Stream wrapper for asynchronous tool executions that return async iterators/generators.

    Async counterpart of ``SyncToolStreamWrapper``; the same context scoping
    applies.
    """

    def __init__(
        self,
        stream: _AsyncStream[ChunkT],
        invocation: ToolInvocation,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_tool_invocation = invocation
        invocation._detach()
        self._self_chunks: list[Any] = []

    def __del__(self) -> None:
        try:
            self._finalize_failure(
                GeneratorExit("Stream garbage collected before completion")
            )
        except BaseException:  # pylint: disable=broad-exception-caught
            pass

    def _process_chunk(self, chunk: ChunkT) -> None:
        if self._self_tool_invocation.should_capture_content:
            self._self_chunks.append(chunk)

    def _on_stream_end(self) -> None:
        if self._self_tool_invocation.should_capture_content:
            if all(isinstance(c, str) for c in self._self_chunks):
                self._self_tool_invocation.tool_result = "".join(
                    self._self_chunks
                )
            else:
                self._self_tool_invocation.tool_result = object_to_any_value(
                    self._self_chunks
                )
        self._self_tool_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_tool_invocation.fail(error)


_ExecutionContextFactory = Callable[[], AbstractContextManager[None]]


class _CloseFinalizingProxy(_ObjectProxy):
    def __init__(
        self,
        wrapped: object,
        finalize: Callable[[], None],
        execution_context: _ExecutionContextFactory | None,
    ) -> None:
        super().__init__(wrapped)
        self._self_finalize = finalize
        self._self_execution_context = execution_context

    def _scope(self) -> AbstractContextManager[None]:
        if self._self_execution_context is None:
            return nullcontext()
        return self._self_execution_context()

    def close(self) -> None:
        with self._scope():
            try:
                self.__wrapped__.close()
            finally:
                self._self_finalize()


class _AcloseFinalizingProxy(_CloseFinalizingProxy):
    async def aclose(self) -> None:
        with self._scope():
            try:
                await self.__wrapped__.aclose()
            finally:
                self._self_finalize()


def finalize_on_close(
    wrapped: WrappedT,
    finalize: Callable[[], None],
    execution_context: _ExecutionContextFactory | None = None,
) -> WrappedT:
    """Proxy ``wrapped`` so closing it also finalizes telemetry.

    Used for objects an SDK stream exposes to callers as a way to end the
    operation early -- typically the underlying HTTP response behind
    ``stream.response`` -- where a ``close()`` means the caller is done and the
    invocation should be finalized. Everything but ``close`` forwards
    unchanged.

    ``execution_context`` is entered around the close and the finalizer, the
    same way the stream wrapper scopes its own ``close``; a stream wrapper
    passes its ``_execution_context`` so this cleanup path finalizes in the
    same context as the others.
    """
    return cast(
        WrappedT, _CloseFinalizingProxy(wrapped, finalize, execution_context)
    )


def finalize_on_aclose(
    wrapped: WrappedT,
    finalize: Callable[[], None],
    execution_context: _ExecutionContextFactory | None = None,
) -> WrappedT:
    """Async counterpart of ``finalize_on_close``, hooking ``aclose``."""
    return cast(
        WrappedT, _AcloseFinalizingProxy(wrapped, finalize, execution_context)
    )


class RawBodyState:
    """Exhaustion and failure state for a tracked HTTP response byte stream.

    Returned by :func:`track_raw_body` so a raw-response close hook can
    distinguish a caller-interrupted stream from one that drained to EOF or
    failed mid-read.
    """

    __slots__ = ("exhausted", "failed")
    exhausted: bool
    failed: bool

    def __init__(self, *, exhausted: bool = False) -> None:
        self.exhausted = exhausted
        self.failed = False


class _BaseTrackingByteStream(_ObjectProxy):
    """Transparent proxy base for tracking HTTP byte-stream EOF and errors."""

    def __init__(self, stream: object, state: RawBodyState) -> None:
        super().__init__(stream)
        self._self_state = state


class _SyncTrackingByteStream(_BaseTrackingByteStream):
    def __iter__(self) -> Iterator[bytes]:
        try:
            iterator = iter(self.__wrapped__)
        except BaseException:
            self._self_state.failed = True
            raise

        def _drive() -> Iterator[bytes]:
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

        return _drive()


class _AsyncTrackingByteStream(_BaseTrackingByteStream):
    # wrapt.ObjectProxy defines __iter__ unconditionally; hide it on async-only
    # streams so isinstance(..., Iterable) and iter() match the wrapped stream.
    if not TYPE_CHECKING:
        __iter__ = None

    def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            iterator = aiter(self.__wrapped__)
        except BaseException:
            self._self_state.failed = True
            raise

        async def _drive() -> AsyncIterator[bytes]:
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

        return _drive()


class _DualTrackingByteStream(
    _SyncTrackingByteStream, _AsyncTrackingByteStream
):
    pass


def track_raw_body(http_response: object) -> RawBodyState:
    """Track whether an HTTP response's byte stream reaches EOF or fails.

    Wraps ``http_response.stream`` in place when present and not already
    consumed (for example on ``httpx`` / ``httpx2`` responses, where
    ``is_stream_consumed`` flips when iteration starts rather than at EOF).
    """
    state = RawBodyState(
        exhausted=bool(getattr(http_response, "is_stream_consumed", False))
    )
    stream: object = getattr(http_response, "stream", None)
    if state.exhausted or stream is None:
        return state
    has_sync = callable(getattr(stream, "__iter__", None))
    has_async = callable(getattr(stream, "__aiter__", None))
    if has_sync and has_async:
        proxy: _BaseTrackingByteStream = _DualTrackingByteStream(stream, state)
    elif has_sync:
        proxy = _SyncTrackingByteStream(stream, state)
    elif has_async:
        proxy = _AsyncTrackingByteStream(stream, state)
    else:
        return state
    try:
        setattr(http_response, "stream", proxy)
    except (AttributeError, TypeError):
        pass
    return state


class SyncStreamManagerWrapper(
    _ObjectProxy,
    Generic[StreamT, InvocationT, SyncStreamWrapperT],
    metaclass=_StreamWrapperMeta,
):
    """Base class for wrappers of SDK stream *managers*.

    A stream manager is the context manager an SDK returns from a ``stream()``
    style API: entering it opens the HTTP request and yields the stream, and
    exiting it closes the stream. The invocation is created on entry -- not
    when the manager is constructed -- so a manager that is never entered opens
    no span.

    Subclasses implement ``_wrap_stream`` to return the instrumented stream
    wrapper for the SDK stream, and may override ``_enter_manager`` when the
    SDK's entry needs to run inside instrumentation-specific state. The type
    parameters are the SDK's stream type, the invocation type the factory
    produces, and the stream wrapper type, so neither hook needs a cast.
    """

    def __init__(
        self,
        manager: object,
        invocation_factory: Callable[[], InvocationT],
    ) -> None:
        super().__init__(manager)
        self._self_invocation_factory = invocation_factory
        self._self_invocation: InvocationT | None = None
        self._self_stream_wrapper: SyncStreamWrapperT | None = None

    def _enter_manager(self, invocation: InvocationT) -> StreamT:
        """Enter the wrapped SDK manager and return its stream."""
        return cast(StreamT, self.__wrapped__.__enter__())

    @abstractmethod
    def _wrap_stream(
        self, stream: StreamT, invocation: InvocationT
    ) -> SyncStreamWrapperT:
        """Return the instrumented wrapper for the SDK's stream."""

    def __enter__(self) -> SyncStreamWrapperT:
        invocation = self._self_invocation_factory()
        self._self_invocation = invocation
        try:
            stream = self._enter_manager(invocation)
        except BaseException as error:
            invocation.fail(error)
            raise
        stream_wrapper = self._wrap_stream(stream, invocation)
        self._self_stream_wrapper = stream_wrapper
        return stream_wrapper

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        stream_wrapper = self._self_stream_wrapper
        self._self_stream_wrapper = None
        # The SDK manager closes its stream on exit, so that runs in the
        # stream wrapper's execution context like every other cleanup.
        with (
            nullcontext()
            if stream_wrapper is None
            else stream_wrapper._execution_context()
        ):
            try:
                suppressed = self.__wrapped__.__exit__(
                    exc_type, exc_val, exc_tb
                )
            except BaseException as error:
                if stream_wrapper is not None:
                    stream_wrapper._finalize_failure(error)
                elif self._self_invocation is not None:
                    self._self_invocation.fail(error)
                raise
            if stream_wrapper is not None:
                # The manager already closed the stream. If it swallowed the
                # caller's exception, the stream ended successfully as far as
                # telemetry is concerned.
                if exc_val is not None and not suppressed:
                    stream_wrapper._finalize_failure(exc_val)
                else:
                    stream_wrapper._finalize_success()
            return suppressed


class AsyncStreamManagerWrapper(
    _ObjectProxy,
    Generic[StreamT, InvocationT, AsyncStreamWrapperT],
    metaclass=_StreamWrapperMeta,
):
    """Async counterpart of ``SyncStreamManagerWrapper``."""

    def __init__(
        self,
        manager: object,
        invocation_factory: Callable[[], InvocationT],
    ) -> None:
        super().__init__(manager)
        self._self_invocation_factory = invocation_factory
        self._self_invocation: InvocationT | None = None
        self._self_stream_wrapper: AsyncStreamWrapperT | None = None

    async def _enter_manager(self, invocation: InvocationT) -> StreamT:
        """Enter the wrapped SDK manager and return its stream."""
        return cast(StreamT, await self.__wrapped__.__aenter__())

    @abstractmethod
    def _wrap_stream(
        self, stream: StreamT, invocation: InvocationT
    ) -> AsyncStreamWrapperT:
        """Return the instrumented wrapper for the SDK's stream."""

    async def __aenter__(self) -> AsyncStreamWrapperT:
        invocation = self._self_invocation_factory()
        self._self_invocation = invocation
        try:
            stream = await self._enter_manager(invocation)
        except BaseException as error:
            invocation.fail(error)
            raise
        stream_wrapper = self._wrap_stream(stream, invocation)
        self._self_stream_wrapper = stream_wrapper
        return stream_wrapper

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        stream_wrapper = self._self_stream_wrapper
        self._self_stream_wrapper = None
        # See SyncStreamManagerWrapper.__exit__.
        with (
            nullcontext()
            if stream_wrapper is None
            else stream_wrapper._execution_context()
        ):
            try:
                suppressed = await self.__wrapped__.__aexit__(
                    exc_type, exc_val, exc_tb
                )
            except BaseException as error:
                if stream_wrapper is not None:
                    stream_wrapper._finalize_failure(error)
                elif self._self_invocation is not None:
                    self._self_invocation.fail(error)
                raise
            if stream_wrapper is not None:
                if exc_val is not None and not suppressed:
                    stream_wrapper._finalize_failure(exc_val)
                else:
                    stream_wrapper._finalize_success()
            return suppressed


__all__ = [
    "AbandonedStreamError",
    "AsyncStreamManagerWrapper",
    "AsyncStreamWrapper",
    "AsyncToolStreamWrapper",
    "RawBodyState",
    "SyncStreamManagerWrapper",
    "SyncStreamWrapper",
    "SyncToolStreamWrapper",
    "finalize_on_aclose",
    "finalize_on_close",
    "track_raw_body",
]
