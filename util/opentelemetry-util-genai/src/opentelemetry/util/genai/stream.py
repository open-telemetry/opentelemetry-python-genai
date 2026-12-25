# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import timeit
from abc import ABCMeta, abstractmethod
from collections.abc import (
    AsyncIterable,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
)
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import wraps
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Protocol,
    TypeVar,
    cast,
)

from opentelemetry.semconv.attributes.error_attributes import ErrorTypeValues
from opentelemetry.util.genai._agent_invocation import RemoteAgentInvocation
from opentelemetry.util.genai._fetch_response_invocation import (
    FetchResponseInvocation,
)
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


def _exit_suppressed(
    exc_type: type[BaseException] | None, result: object
) -> bool:
    # Python ignores the result on a clean exit.
    return exc_type is not None and bool(result)


def _exit_failure(
    exc_val: BaseException | None, error: BaseException
) -> BaseException:
    # The caller's error is what ended the stream; a cleanup error it led to
    # is secondary.
    return exc_val if exc_val is not None else error


_Reader = asyncio.Task[object] | int


def _async_reader() -> _Reader:
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return task if task is not None else threading.get_ident()


class _StreamTelemetry(Generic[ChunkT], metaclass=ABCMeta):
    """Finalize-once bookkeeping and telemetry hooks shared by both wrappers."""

    _reader: staticmethod[[], _Reader] = staticmethod(threading.get_ident)
    _self_reader: _Reader | None = None
    _self_close_requested: bool = False
    _self_finalized: bool

    def _init_telemetry(self, invocation: _StreamInvocation | None) -> None:
        self._self_finalized = False
        self._self_invocation = invocation
        # Chunk timing is defined for inference only, while gen_ai.request.stream
        # is defined for inference, fetch_response, and client invoke_agent spans.
        if isinstance(
            invocation,
            (
                InferenceInvocation,
                FetchResponseInvocation,
                RemoteAgentInvocation,
            ),
        ):
            invocation.request_stream = True

    @contextmanager
    def _reading(self) -> Iterator[None]:
        self._self_reader = self._reader()
        try:
            yield
        finally:
            self._self_reader = None

    def _finalize_success(self) -> None:
        if self._self_finalized:
            return
        # SDK cleanup can close the response inside a read before raising.
        # A close from another asyncio task or thread ends the stream immediately.
        reader = self._self_reader
        if reader is not None and reader == self._reader():
            self._self_close_requested = True
            return
        self._self_finalized = True
        self._on_stream_end()

    def _finish_chunk(self, chunk: ChunkT) -> ChunkT:
        invocation = self._self_invocation
        if isinstance(invocation, InferenceInvocation):
            chunk_at = timeit.default_timer()
            self._process_chunk(chunk)
            # Record after _process_chunk so response.model is on the metrics.
            if self._is_output_chunk(chunk):
                invocation._on_stream_chunk(chunk_at)
        else:
            self._process_chunk(chunk)
        if self._self_close_requested:
            self._finalize_success()
        return chunk

    def _finalize_failure(self, error: BaseException) -> None:
        if self._self_finalized:
            return
        self._self_finalized = True
        self._on_stream_error(error)

    def _finalize_exit(
        self, error: BaseException | None, suppressed: bool
    ) -> None:
        # A suppressed error ended the stream successfully as far as
        # telemetry is concerned.
        if error is not None and not suppressed:
            self._finalize_failure(error)
        else:
            self._finalize_success()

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

    def _is_output_chunk(self, chunk: ChunkT) -> bool:
        """Whether ``chunk`` carries new, non-empty model output.

        Subclasses for inference streams override this to return ``False`` for
        metadata-only events (empty start events, usage, roles, IDs,
        signatures, keep-alive events, progress/status updates, end markers,
        and synthetic SDK events) so they are excluded from
        time-to-first-chunk and time-per-output-chunk measurements. Defaults
        to ``True``.
        """
        return True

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

    Users consume subclasses exactly as they would the wrapped stream: ``with
    wrapper`` works only if the wrapped stream supports it, and the wrapper
    never closes a stream the caller didn't close. The hook methods are called
    internally by the wrapper lifecycle and are not part of the public API.
    """

    def __init__(
        self,
        stream: _SyncStream[ChunkT],
        invocation: _StreamInvocation | None = None,
    ):
        super().__init__(stream)
        self._init_telemetry(invocation)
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
        # Only offer ``with`` when the stream does, so instrumentation doesn't
        # change what the caller's code can do with it.
        stream_enter = getattr(self._self_stream, "__enter__", None)
        if stream_enter is None or not hasattr(self._self_stream, "__exit__"):
            raise TypeError(
                f"{type(self._self_stream).__name__!r} object does not "
                "support the context manager protocol"
            )
        with self._execution_context():
            try:
                stream_enter()
            except BaseException as error:
                self._finalize_failure(error)
                raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        with self._execution_context():
            # Called directly on a stream that isn't a context manager, this
            # only finalizes: closing the stream is the caller's decision.
            stream_exit = getattr(self._self_stream, "__exit__", None)
            suppressed = False
            if stream_exit is not None:
                try:
                    result = stream_exit(exc_type, exc_val, exc_tb)
                    suppressed = _exit_suppressed(exc_type, result)
                except BaseException as error:
                    self._finalize_failure(_exit_failure(exc_val, error))
                    raise
            self._finalize_exit(exc_val, suppressed)
            return suppressed

    def _finalize_on_close(self, wrapped: WrappedT) -> WrappedT:
        """Proxy ``wrapped`` so closing it closes this wrapper."""
        return cast(WrappedT, _CloseHookProxy(wrapped, self._close_with))

    def close(self) -> None:
        self._close_with(self._self_stream.close)

    def _close_with(self, close: Callable[[], object]) -> None:
        with self._execution_context():
            try:
                close()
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
                with self._reading():
                    chunk = read()
            except StopIteration:
                self._finalize_success()
                raise
            except BaseException as error:
                self._finalize_failure(error)
                raise
            return self._finish_chunk(chunk)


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

    Users consume subclasses exactly as they would the wrapped stream; see
    ``SyncStreamWrapper``. The hook methods
    remain synchronous telemetry hooks; async stream reads and close handling
    are owned by this base class.
    """

    _reader = staticmethod(_async_reader)

    def __init__(
        self,
        stream: _AsyncStream[ChunkT],
        invocation: _StreamInvocation | None = None,
    ):
        super().__init__(stream)
        self._init_telemetry(invocation)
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
        # See SyncStreamWrapper.__enter__.
        stream_enter = getattr(self._self_stream, "__aenter__", None)
        if stream_enter is None or not hasattr(self._self_stream, "__aexit__"):
            raise TypeError(
                f"{type(self._self_stream).__name__!r} object does not "
                "support the asynchronous context manager protocol"
            )
        with self._execution_context():
            try:
                await stream_enter()
            except BaseException as error:
                self._finalize_failure(error)
                raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        with self._execution_context():
            # See SyncStreamWrapper.__exit__.
            stream_exit = getattr(self._self_stream, "__aexit__", None)
            suppressed = False
            if stream_exit is not None:
                try:
                    result = await stream_exit(exc_type, exc_val, exc_tb)
                    suppressed = _exit_suppressed(exc_type, result)
                except BaseException as error:
                    self._finalize_failure(_exit_failure(exc_val, error))
                    raise
            self._finalize_exit(exc_val, suppressed)
            return suppressed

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
        return self._sync_close_with(self._self_stream.close)

    def _sync_close_with(self, close: Callable[[], Any]) -> Any:
        with self._execution_context():
            try:
                res = close()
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
        """Proxy ``wrapped`` so closing it closes this wrapper."""
        return cast(
            WrappedT,
            _AcloseHookProxy(
                wrapped, self._sync_close_with, self._await_close
            ),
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
                with self._reading():
                    chunk = await read()
            except StopAsyncIteration:
                self._finalize_success()
                raise
            except BaseException as error:
                self._finalize_failure(error)
                raise

            return self._finish_chunk(chunk)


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


class _CloseHookProxy(_ObjectProxy):
    """Routes ``close`` on ``wrapped`` through a stream wrapper's close path."""

    def __init__(
        self,
        wrapped: object,
        close_with: Callable[[Callable[[], Any]], Any],
    ) -> None:
        super().__init__(wrapped)
        self._self_close_with = close_with

    def close(self) -> Any:
        return self._self_close_with(self.__wrapped__.close)


class _AcloseHookProxy(_CloseHookProxy):
    def __init__(
        self,
        wrapped: object,
        close_with: Callable[[Callable[[], Any]], Any],
        await_close: Callable[[Awaitable[Any]], Awaitable[Any]],
    ) -> None:
        super().__init__(wrapped, close_with)
        self._self_await_close = await_close

    async def aclose(self) -> Any:
        return await self._self_await_close(self.__wrapped__.aclose())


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

    .. deprecated:: 1.4b0
        Use ``SyncStreamWrapper._finalize_on_close`` instead, which also
        records errors raised by ``close``.
    """
    return cast(
        WrappedT, _CloseFinalizingProxy(wrapped, finalize, execution_context)
    )


def finalize_on_aclose(
    wrapped: WrappedT,
    finalize: Callable[[], None],
    execution_context: _ExecutionContextFactory | None = None,
) -> WrappedT:
    """Async counterpart of ``finalize_on_close``, hooking ``aclose``.

    .. deprecated:: 1.4b0
        Use ``AsyncStreamWrapper._finalize_on_aclose`` instead, which also
        records errors raised by ``close`` / ``aclose``.
    """
    return cast(
        WrappedT, _AcloseFinalizingProxy(wrapped, finalize, execution_context)
    )


def _fail_manager_exit(
    stream_wrapper: _StreamTelemetry[Any] | None,
    invocation: _StreamingInvocation | None,
    error: BaseException,
) -> None:
    if stream_wrapper is not None:
        stream_wrapper._finalize_failure(error)
    elif invocation is not None:
        invocation.fail(error)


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
    ) -> bool:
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
                result = self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)
                suppressed = _exit_suppressed(exc_type, result)
            except BaseException as error:
                _fail_manager_exit(
                    stream_wrapper,
                    self._self_invocation,
                    _exit_failure(exc_val, error),
                )
                raise
            if stream_wrapper is not None:
                stream_wrapper._finalize_exit(exc_val, suppressed)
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
    ) -> bool:
        stream_wrapper = self._self_stream_wrapper
        self._self_stream_wrapper = None
        # See SyncStreamManagerWrapper.__exit__.
        with (
            nullcontext()
            if stream_wrapper is None
            else stream_wrapper._execution_context()
        ):
            try:
                result = await self.__wrapped__.__aexit__(
                    exc_type, exc_val, exc_tb
                )
                suppressed = _exit_suppressed(exc_type, result)
            except BaseException as error:
                _fail_manager_exit(
                    stream_wrapper,
                    self._self_invocation,
                    _exit_failure(exc_val, error),
                )
                raise
            if stream_wrapper is not None:
                stream_wrapper._finalize_exit(exc_val, suppressed)
            return suppressed


__all__ = [
    "AbandonedStreamError",
    "AsyncStreamManagerWrapper",
    "AsyncStreamWrapper",
    "AsyncToolStreamWrapper",
    "SyncStreamManagerWrapper",
    "SyncStreamWrapper",
    "SyncToolStreamWrapper",
    "finalize_on_aclose",
    "finalize_on_close",
]
