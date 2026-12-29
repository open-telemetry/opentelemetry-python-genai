# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=abstract-class-instantiated

import asyncio
import gc
import inspect
import timeit
from collections.abc import AsyncGenerator, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from opentelemetry.context import attach, detach, get_value
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.trace import get_current_span, set_span_in_context
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai._inference_invocation import (
    CLIENT_INFERENCE_CONTEXT_KEY,
    InferenceData,
    SuppressedInferenceInvocation,
)
from opentelemetry.util.genai._instruments import _Instruments
from opentelemetry.util.genai._tool_invocation import ToolInvocation
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.stream import (
    AbandonedStreamError,
    AsyncStreamManagerWrapper,
    AsyncStreamWrapper,
    AsyncToolStreamWrapper,
    SyncStreamManagerWrapper,
    SyncStreamWrapper,
    SyncToolStreamWrapper,
    finalize_on_aclose,
    finalize_on_close,
)
from opentelemetry.util.genai.types import ContentCapturingMode


def test_stream_wrapper_abstract_method_signatures_match():
    method_names = (
        "_process_chunk",
        "_on_stream_end",
        "_on_stream_error",
    )

    for method_name in method_names:
        assert inspect.signature(
            getattr(SyncStreamWrapper, method_name)
        ) == inspect.signature(getattr(AsyncStreamWrapper, method_name))


class _FakeSyncStream:
    def __init__(self, chunks=None, error=None, close_error=None):
        self._chunks = list(chunks or [])
        self._error = error
        self._close_error = close_error
        self.close_count = 0
        self.extra_attribute = "passthrough"

    def __iter__(self):
        return self

    def __next__(self):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error:
            raise self._error
        raise StopIteration

    def close(self):
        self.close_count += 1
        if self._close_error:
            raise self._close_error

    def __len__(self):
        return 42


class _FakeSyncIterable:
    def __init__(self, chunks=None):
        self.iterator = iter(chunks or [])
        self.close_count = 0

    def __iter__(self):
        return self.iterator

    def close(self):
        self.close_count += 1


class _TestSyncStreamWrapper(SyncStreamWrapper):
    def __init__(self, stream, invocation=None):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []
        self._self_stop_count = 0
        self._self_failures = []

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)

    def _on_stream_end(self):
        self._self_stop_count += 1
        if self._self_invocation is not None:
            self._self_invocation.stop()

    def _on_stream_error(self, error):
        self._self_failures.append(error)
        if self._self_invocation is not None:
            self._self_invocation.fail(error)


def test_sync_stream_wrapper_processes_chunks_and_stops():
    stream = _FakeSyncStream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    assert next(wrapper) == "chunk"
    assert wrapper._self_processed == ["chunk"]

    try:
        next(wrapper)
    except StopIteration:
        pass

    assert wrapper._self_stop_count == 1


def test_sync_stream_wrapper_processes_chunks_when_suppressed():
    invocation = MagicMock(spec=SuppressedInferenceInvocation)
    stream = _FakeSyncStream(chunks=["chunk1", "chunk2"])
    wrapper = _TestSyncStreamWrapper(stream, invocation=invocation)

    assert next(wrapper) == "chunk1"
    assert next(wrapper) == "chunk2"
    assert wrapper._self_processed == ["chunk1", "chunk2"]
    assert invocation._on_stream_chunk.call_count == 2


def test_sync_stream_wrapper_processes_iterables():
    stream = _FakeSyncIterable(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    assert next(wrapper) == "chunk"
    assert wrapper._self_processed == ["chunk"]

    with pytest.raises(StopIteration):
        next(wrapper)

    assert wrapper._self_stop_count == 1


def test_sync_stream_wrapper_fails_stream_errors():
    error = ValueError("boom")
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream(error=error))

    try:
        next(wrapper)
    except ValueError:
        pass

    assert wrapper._self_failures == [error]


def test_sync_stream_wrapper_fails_base_exception_stream_errors():
    error = asyncio.CancelledError()
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream(error=error))

    with pytest.raises(asyncio.CancelledError):
        next(wrapper)

    assert wrapper._self_failures == [error]


def test_close_during_nested_stream_read_preserves_error() -> None:
    error = ConnectionError("disconnected")

    class ClosingStream(_FakeSyncStream):
        def __next__(self) -> str:
            outer.close()
            raise error

    stream = ClosingStream()
    inner = _TestSyncStreamWrapper(stream)
    outer = _TestSyncStreamWrapper(inner)
    with pytest.raises(ConnectionError) as raised:
        next(outer)

    assert raised.value is error
    assert stream.close_count == 1
    for wrapper in (inner, outer):
        assert wrapper._self_stop_count == 0
        assert wrapper._self_failures == [error]


def test_sync_stream_wrapper_close_stops_once():
    stream = _FakeSyncStream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    wrapper.close()
    wrapper.close()

    assert stream.close_count == 2
    assert wrapper._self_stop_count == 1
    assert not wrapper._self_failures


def test_explicit_close_from_another_thread_ends_stream() -> None:
    class Stream(_FakeSyncStream):
        def __next__(self) -> str:
            worker.submit(wrapper.close).result()
            assert wrapper._self_stop_count == 1
            return "chunk"

    stream = Stream()
    wrapper = _TestSyncStreamWrapper(stream)
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert next(wrapper) == "chunk"
    assert stream.close_count == 1
    assert wrapper._self_stop_count == 1
    assert not wrapper._self_failures


def test_close_inside_read_finishes_after_processing_chunk() -> None:
    class ClosingStream(_FakeSyncStream):
        def __next__(self) -> str:
            wrapper.close()
            return "last chunk"

    class Wrapper(_TestSyncStreamWrapper):
        def _on_stream_end(self) -> None:
            assert self._self_processed == ["last chunk"]
            super()._on_stream_end()

    wrapper = Wrapper(ClosingStream())
    assert next(wrapper) == "last chunk"
    assert wrapper._self_stop_count == 1
    wrapper.close()
    assert wrapper._self_stop_count == 1


def test_sync_stream_wrapper_close_fails_with_close_error():
    error = RuntimeError("close failure")
    wrapper = _TestSyncStreamWrapper(
        _FakeSyncStream(chunks=["chunk"], close_error=error)
    )

    with pytest.raises(RuntimeError, match="close failure"):
        wrapper.close()

    assert wrapper._self_failures == [error]
    assert wrapper._self_stop_count == 0


def test_sync_stream_wrapper_close_fails_with_base_exception():
    error = asyncio.CancelledError()
    wrapper = _TestSyncStreamWrapper(
        _FakeSyncStream(chunks=["chunk"], close_error=error)
    )

    with pytest.raises(asyncio.CancelledError):
        wrapper.close()

    assert wrapper._self_failures == [error]
    assert wrapper._self_stop_count == 0


def test_sync_stream_wrapper_exit_leaves_non_context_stream_open():
    stream = _FakeSyncStream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)
    error = RuntimeError("user failure")

    assert wrapper.__exit__(RuntimeError, error, None) is False

    assert stream.close_count == 0
    assert wrapper._self_stop_count == 0
    assert wrapper._self_failures == [error]


def test_sync_stream_wrapper_rejects_with_on_non_context_stream():
    stream = _FakeSyncStream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    with pytest.raises(TypeError, match="context manager protocol"):
        with wrapper:
            pass

    assert stream.close_count == 0
    assert wrapper._self_failures == []
    assert wrapper._self_stop_count == 0


class _FakeSyncContextStream(_FakeSyncStream):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def test_sync_stream_wrapper_with_enters_and_exits_wrapped_stream():
    entered = []

    class _Stream(_FakeSyncContextStream):
        def __enter__(self):
            entered.append(True)
            return super().__enter__()

    stream = _Stream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    with wrapper as entered_wrapper:
        assert entered_wrapper is wrapper
        assert list(entered_wrapper) == ["chunk"]

    assert entered == [True]
    assert stream.close_count == 1
    assert wrapper._self_stop_count == 1


def test_sync_stream_wrapper_exit_propagates_close_error_like_wrapped_stream():
    close_error = RuntimeError("close failure")
    wrapper = _TestSyncStreamWrapper(
        _FakeSyncContextStream(chunks=["chunk"], close_error=close_error)
    )
    user_error = ValueError("user failure")

    with pytest.raises(RuntimeError, match="close failure") as raised:
        with wrapper:
            raise user_error

    assert raised.value.__context__ is user_error
    assert wrapper._self_failures == [user_error]


class _FakeSuppressingSyncStream(_FakeSyncContextStream):
    def __exit__(self, exc_type, exc_val, exc_tb):
        super().__exit__(exc_type, exc_val, exc_tb)
        return True


def test_sync_stream_wrapper_exit_follows_wrapped_stream_suppression():
    stream = _FakeSuppressingSyncStream(chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream)

    with wrapper:
        raise ValueError("user failure")

    assert stream.close_count == 1
    assert wrapper._self_failures == []
    assert wrapper._self_stop_count == 1


def test_sync_stream_wrapper_getattr_passthrough():
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream())

    assert wrapper.extra_attribute == "passthrough"


def test_sync_stream_wrapper_exposes_wrapped_stream():
    stream = _FakeSyncStream()
    wrapper = _TestSyncStreamWrapper(stream)

    assert wrapper.__wrapped__ is stream


def test_sync_stream_wrapper_magic_method_passthrough():
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream())

    assert len(wrapper) == 42


def test_sync_stream_wrapper_stop_iteration_does_not_double_finalize():
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream())

    with pytest.raises(StopIteration):
        next(wrapper)
    wrapper.close()

    assert wrapper._self_stop_count == 1
    assert not wrapper._self_failures


def test_sync_stream_wrapper_finalizes_abandoned_stream():
    failures = []

    class _RecordingWrapper(_TestSyncStreamWrapper):
        def _on_stream_error(self, error):
            super()._on_stream_error(error)
            failures.append(error)

    wrapper = _RecordingWrapper(_FakeSyncStream(chunks=["a", "b"]))
    # A caller raising inside a bare ``for`` body reaches neither __exit__ nor
    # close(), so only __del__ is left to end the span.
    with pytest.raises(RuntimeError):
        for _ in wrapper:
            raise RuntimeError("caller error")

    del wrapper
    gc.collect()

    assert len(failures) == 1
    assert isinstance(failures[0], AbandonedStreamError)


def test_sync_stream_wrapper_finalizes_stream_abandoned_by_break():
    processed = []
    failures = []

    class _RecordingWrapper(_TestSyncStreamWrapper):
        def _on_stream_error(self, error):
            super()._on_stream_error(error)
            failures.append(error)

    def consume_first_chunk():
        wrapper = _RecordingWrapper(_FakeSyncStream(chunks=["a", "b", "c"]))
        for chunk in wrapper:
            processed.append(chunk)
            break

    consume_first_chunk()
    gc.collect()

    # Breaking leaves the remaining chunks unread, so the span is finalized
    # with only what the caller actually consumed.
    assert processed == ["a"]
    assert len(failures) == 1
    assert isinstance(failures[0], AbandonedStreamError)


def test_sync_stream_wrapper_abandon_does_not_refinalize_drained_stream():
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream(chunks=["a"]))
    assert list(wrapper) == ["a"]
    assert wrapper._self_stop_count == 1

    wrapper.__del__()

    assert wrapper._self_stop_count == 1
    assert not wrapper._self_failures


def test_sync_stream_wrapper_abandon_does_not_override_failure():
    error = ValueError("stream broke")
    wrapper = _TestSyncStreamWrapper(_FakeSyncStream(error=error))

    with pytest.raises(ValueError):
        next(wrapper)

    wrapper.__del__()

    assert wrapper._self_failures == [error]
    assert wrapper._self_stop_count == 0


class _FakeAsyncStream:
    def __init__(self, chunks=None, error=None, close_error=None):
        self._chunks = list(chunks or [])
        self._error = error
        self._close_error = close_error
        self.close_count = 0
        self.extra_attribute = "passthrough"

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error:
            raise self._error
        raise StopAsyncIteration

    async def close(self):
        self.close_count += 1
        if self._close_error:
            raise self._close_error

    def __len__(self):
        return 42


class _FakeAsyncIterable:
    def __init__(self, chunks=None):
        self.iterator = _FakeAsyncStream(chunks=chunks)
        self.close_count = 0

    def __aiter__(self):
        return self.iterator

    async def close(self):
        self.close_count += 1


class _TestAsyncStreamWrapper(AsyncStreamWrapper):
    def __init__(self, stream, invocation=None):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []
        self._self_stop_count = 0
        self._self_failures = []

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)

    def _on_stream_end(self):
        self._self_stop_count += 1
        if self._self_invocation is not None:
            self._self_invocation.stop()

    def _on_stream_error(self, error):
        self._self_failures.append(error)
        if self._self_invocation is not None:
            self._self_invocation.fail(error)


def test_async_stream_wrapper_processes_chunks_and_stops():
    async def exercise():
        wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream(chunks=["chunk"]))

        assert await anext(wrapper) == "chunk"
        assert wrapper._self_processed == ["chunk"]

        try:
            await anext(wrapper)
        except StopAsyncIteration:
            pass

        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_stream_wrapper_processes_chunks_when_suppressed():
    async def exercise():
        invocation = MagicMock(spec=SuppressedInferenceInvocation)
        stream = _FakeAsyncStream(chunks=["chunk1", "chunk2"])
        wrapper = _TestAsyncStreamWrapper(stream, invocation=invocation)

        assert await anext(wrapper) == "chunk1"
        assert await anext(wrapper) == "chunk2"
        assert wrapper._self_processed == ["chunk1", "chunk2"]
        assert invocation._on_stream_chunk.call_count == 2

    asyncio.run(exercise())


def test_async_stream_wrapper_processes_async_iterables():
    async def exercise():
        stream = _FakeAsyncIterable(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)

        assert await anext(wrapper) == "chunk"
        assert wrapper._self_processed == ["chunk"]

        with pytest.raises(StopAsyncIteration):
            await anext(wrapper)

        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_stream_wrapper_fails_stream_errors():
    async def exercise():
        error = ValueError("boom")
        wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream(error=error))

        with pytest.raises(ValueError):
            await anext(wrapper)

        assert wrapper._self_failures == [error]

    asyncio.run(exercise())


def test_async_stream_wrapper_fails_base_exception_stream_errors():
    async def exercise():
        error = asyncio.CancelledError()
        wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream(error=error))

        with pytest.raises(asyncio.CancelledError):
            await anext(wrapper)

        assert wrapper._self_failures == [error]

    asyncio.run(exercise())


def test_async_stream_wrapper_close_stops_once():
    async def exercise():
        stream = _FakeAsyncStream(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)

        await wrapper.close()
        await wrapper.close()

        assert stream.close_count == 2
        assert wrapper._self_stop_count == 1
        assert not wrapper._self_failures

    asyncio.run(exercise())


@pytest.mark.asyncio
async def test_explicit_close_from_another_task_ends_stream() -> None:
    class Stream(_FakeAsyncStream):
        async def __anext__(self) -> str:
            await asyncio.create_task(wrapper.close())
            assert wrapper._self_stop_count == 1
            return "chunk"

    stream = Stream()
    wrapper = _TestAsyncStreamWrapper(stream)
    assert await anext(wrapper) == "chunk"
    assert stream.close_count == 1
    assert wrapper._self_stop_count == 1
    assert not wrapper._self_failures


def test_async_close_inside_read_finishes_after_processing_chunk() -> None:
    class ClosingStream(_FakeAsyncStream):
        async def __anext__(self) -> str:
            await wrapper.close()
            return "last chunk"

    class Wrapper(_TestAsyncStreamWrapper):
        def _on_stream_end(self) -> None:
            assert self._self_processed == ["last chunk"]
            super()._on_stream_end()

    async def exercise() -> None:
        assert await anext(wrapper) == "last chunk"
        assert wrapper._self_stop_count == 1
        await wrapper.close()
        assert wrapper._self_stop_count == 1

    wrapper = Wrapper(ClosingStream())
    asyncio.run(exercise())


def test_async_stream_wrapper_close_fails_with_close_error():
    async def exercise():
        error = RuntimeError("close failure")
        wrapper = _TestAsyncStreamWrapper(
            _FakeAsyncStream(chunks=["chunk"], close_error=error)
        )

        with pytest.raises(RuntimeError, match="close failure"):
            await wrapper.close()

        assert wrapper._self_failures == [error]
        assert wrapper._self_stop_count == 0

    asyncio.run(exercise())


def test_async_stream_wrapper_close_fails_with_base_exception():
    async def exercise():
        error = asyncio.CancelledError()
        wrapper = _TestAsyncStreamWrapper(
            _FakeAsyncStream(chunks=["chunk"], close_error=error)
        )

        with pytest.raises(asyncio.CancelledError):
            await wrapper.close()

        assert wrapper._self_failures == [error]
        assert wrapper._self_stop_count == 0

    asyncio.run(exercise())


def test_async_stream_wrapper_exit_leaves_non_context_stream_open():
    async def exercise():
        stream = _FakeAsyncStream(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)
        error = RuntimeError("user failure")

        assert await wrapper.__aexit__(RuntimeError, error, None) is False

        assert stream.close_count == 0
        assert wrapper._self_stop_count == 0
        assert wrapper._self_failures == [error]

    asyncio.run(exercise())


def test_async_stream_wrapper_rejects_async_with_on_non_context_stream():
    async def exercise():
        stream = _FakeAsyncStream(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)

        with pytest.raises(TypeError, match="context manager protocol"):
            async with wrapper:
                pass

        assert stream.close_count == 0
        assert wrapper._self_failures == []
        assert wrapper._self_stop_count == 0

    asyncio.run(exercise())


class _FakeAsyncContextStream(_FakeAsyncStream):
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


def test_async_stream_wrapper_exit_propagates_close_error_like_wrapped_stream():
    async def exercise():
        close_error = RuntimeError("close failure")
        wrapper = _TestAsyncStreamWrapper(
            _FakeAsyncContextStream(chunks=["chunk"], close_error=close_error)
        )
        user_error = ValueError("user failure")

        with pytest.raises(RuntimeError, match="close failure") as raised:
            async with wrapper:
                raise user_error

        assert raised.value.__context__ is user_error
        assert wrapper._self_failures == [user_error]

    asyncio.run(exercise())


class _FakeSuppressingAsyncStream(_FakeAsyncContextStream):
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await super().__aexit__(exc_type, exc_val, exc_tb)
        return True


def test_async_stream_wrapper_exit_follows_wrapped_stream_suppression():
    async def exercise():
        stream = _FakeSuppressingAsyncStream(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)

        async with wrapper:
            raise ValueError("user failure")

        assert stream.close_count == 1
        assert wrapper._self_failures == []
        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


class _FakeEnterFailingSyncStream(_FakeSyncContextStream):
    def __init__(self, enter_error, **kwargs):
        super().__init__(**kwargs)
        self.enter_error = enter_error
        self.exit_count = 0

    def __enter__(self):
        raise self.enter_error

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.exit_count += 1


def test_sync_stream_wrapper_enter_failure_finalizes_once():
    invocation = _suspended_tool_invocation()
    caller_span = get_current_span()
    error = ValueError("enter failure")
    stream = _FakeEnterFailingSyncStream(error, chunks=["chunk"])
    wrapper = _TestSyncStreamWrapper(stream, invocation)

    with pytest.raises(ValueError) as raised:
        with wrapper:
            pass

    assert raised.value is error
    assert wrapper._self_failures == [error]
    assert stream.exit_count == 0
    assert get_current_span() is caller_span


class _FakeEnterFailingAsyncStream(_FakeAsyncContextStream):
    def __init__(self, enter_error, **kwargs):
        super().__init__(**kwargs)
        self.enter_error = enter_error
        self.exit_count = 0

    async def __aenter__(self):
        raise self.enter_error

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.exit_count += 1


@pytest.mark.parametrize(
    "error", [ValueError("enter failure"), asyncio.CancelledError()]
)
def test_async_stream_wrapper_enter_failure_finalizes_once(error):
    async def exercise():
        invocation = _suspended_tool_invocation()
        caller_span = get_current_span()
        stream = _FakeEnterFailingAsyncStream(error, chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream, invocation)

        with pytest.raises(type(error)) as raised:
            async with wrapper:
                pass

        assert raised.value is error
        assert wrapper._self_failures == [error]
        assert stream.exit_count == 0
        assert get_current_span() is caller_span

    asyncio.run(exercise())


def test_async_stream_wrapper_async_with_enters_wrapped_stream_once():
    entered = []

    class _Stream(_FakeAsyncContextStream):
        async def __aenter__(self):
            entered.append(True)
            return await super().__aenter__()

    async def exercise():
        stream = _Stream(chunks=["chunk"])
        wrapper = _TestAsyncStreamWrapper(stream)

        async with wrapper as entered_wrapper:
            assert entered_wrapper is wrapper
            assert [chunk async for chunk in entered_wrapper] == ["chunk"]

        assert entered == [True]
        assert stream.close_count == 1
        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


class _Untestable:
    def __bool__(self):
        raise AssertionError("truth-tested")


def test_sync_stream_wrapper_clean_exit_ignores_exit_result():
    class _Stream(_FakeSyncContextStream):
        def __exit__(self, exc_type, exc_val, exc_tb):
            super().__exit__(exc_type, exc_val, exc_tb)
            return _Untestable()

    wrapper = _TestSyncStreamWrapper(_Stream(chunks=["chunk"]))

    with wrapper:
        pass

    assert wrapper._self_stop_count == 1


def test_async_stream_wrapper_clean_exit_ignores_exit_result():
    class _Stream(_FakeAsyncContextStream):
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            await super().__aexit__(exc_type, exc_val, exc_tb)
            return _Untestable()

    async def exercise():
        wrapper = _TestAsyncStreamWrapper(_Stream(chunks=["chunk"]))

        async with wrapper:
            pass

        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_sync_stream_wrapper_exit_result_truth_test_failure_finalizes():
    class _Stream(_FakeSyncContextStream):
        def __exit__(self, exc_type, exc_val, exc_tb):
            super().__exit__(exc_type, exc_val, exc_tb)
            return _Untestable()

    wrapper = _TestSyncStreamWrapper(_Stream(chunks=["chunk"]))
    user_error = ValueError("user failure")

    with pytest.raises(AssertionError, match="truth-tested"):
        with wrapper:
            raise user_error

    assert wrapper._self_failures == [user_error]


def test_async_stream_wrapper_exit_result_truth_test_failure_finalizes():
    class _Stream(_FakeAsyncContextStream):
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            await super().__aexit__(exc_type, exc_val, exc_tb)
            return _Untestable()

    async def exercise():
        wrapper = _TestAsyncStreamWrapper(_Stream(chunks=["chunk"]))
        user_error = ValueError("user failure")

        with pytest.raises(AssertionError, match="truth-tested"):
            async with wrapper:
                raise user_error

        assert wrapper._self_failures == [user_error]

    asyncio.run(exercise())


class _FalsyError(Exception):
    def __bool__(self):
        return False


def test_sync_stream_wrapper_exit_error_keeps_falsy_caller_error():
    close_error = RuntimeError("close failure")
    wrapper = _TestSyncStreamWrapper(
        _FakeSyncContextStream(chunks=["chunk"], close_error=close_error)
    )
    user_error = _FalsyError("user failure")

    with pytest.raises(RuntimeError, match="close failure"):
        with wrapper:
            raise user_error

    assert wrapper._self_failures == [user_error]


def test_async_stream_wrapper_exit_error_keeps_falsy_caller_error():
    async def exercise():
        close_error = RuntimeError("close failure")
        wrapper = _TestAsyncStreamWrapper(
            _FakeAsyncContextStream(chunks=["chunk"], close_error=close_error)
        )
        user_error = _FalsyError("user failure")

        with pytest.raises(RuntimeError, match="close failure"):
            async with wrapper:
                raise user_error

        assert wrapper._self_failures == [user_error]

    asyncio.run(exercise())


def test_async_stream_wrapper_getattr_passthrough():
    wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream())

    assert wrapper.extra_attribute == "passthrough"


def test_async_stream_wrapper_exposes_wrapped_stream():
    stream = _FakeAsyncStream()
    wrapper = _TestAsyncStreamWrapper(stream)

    assert wrapper.__wrapped__ is stream


def test_async_stream_wrapper_magic_method_passthrough():
    wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream())

    assert len(wrapper) == 42


def test_async_stream_wrapper_stop_iteration_does_not_double_finalize():
    async def exercise():
        wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream())

        with pytest.raises(StopAsyncIteration):
            await anext(wrapper)
        await wrapper.close()

        assert wrapper._self_stop_count == 1
        assert not wrapper._self_failures

    asyncio.run(exercise())


def test_async_stream_wrapper_finalizes_abandoned_stream():
    failures = []

    class _RecordingWrapper(_TestAsyncStreamWrapper):
        def _on_stream_error(self, error):
            super()._on_stream_error(error)
            failures.append(error)

    async def exercise():
        wrapper = _RecordingWrapper(_FakeAsyncStream(chunks=["a", "b"]))
        # Neither __aexit__ nor close() runs when the caller raises inside a
        # bare ``async for`` body, leaving __del__ to end the span.
        with pytest.raises(RuntimeError):
            async for _ in wrapper:
                raise RuntimeError("caller error")

    asyncio.run(exercise())
    gc.collect()

    assert len(failures) == 1
    assert isinstance(failures[0], AbandonedStreamError)


def test_async_stream_wrapper_finalizes_stream_abandoned_by_break():
    processed = []
    failures = []

    class _RecordingWrapper(_TestAsyncStreamWrapper):
        def _on_stream_error(self, error):
            super()._on_stream_error(error)
            failures.append(error)

    async def consume_first_chunk():
        wrapper = _RecordingWrapper(_FakeAsyncStream(chunks=["a", "b", "c"]))
        async for chunk in wrapper:
            processed.append(chunk)
            break

    asyncio.run(consume_first_chunk())
    gc.collect()

    # Breaking leaves the remaining chunks unread, so the span is finalized
    # with only what the caller actually consumed.
    assert processed == ["a"]
    assert len(failures) == 1
    assert isinstance(failures[0], AbandonedStreamError)


def test_async_stream_wrapper_abandon_does_not_override_failure():
    error = ValueError("stream broke")

    async def exercise():
        wrapper = _TestAsyncStreamWrapper(_FakeAsyncStream(error=error))

        with pytest.raises(ValueError):
            await anext(wrapper)

        wrapper.__del__()

        assert wrapper._self_failures == [error]
        assert wrapper._self_stop_count == 0

    asyncio.run(exercise())


# --- Streaming timing seam tests ---
#
# The wrapper does not compute TTFC/gaps itself: when an invocation is passed
# it reports each chunk's arrival time via invocation._on_stream_chunk, and the
# invocation turns those timestamps into metrics (covered by
# test_handler_metrics). These tests cover the wrapper's side of that seam.


def _timing_invocation():
    """A real inference invocation whose chunk timestamps are recorded on ``chunk_times``."""
    invocation = TelemetryHandler(tracer_provider=TracerProvider()).inference(
        "prov", request_model="model", _attach_to_context=False
    )
    invocation.chunk_times = []
    invocation._on_stream_chunk = invocation.chunk_times.append
    return invocation


class _TimingSyncWrapper(SyncStreamWrapper):
    def __init__(self, stream, invocation=None, process_hook=None):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []
        self._self_process_hook = process_hook

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)
        if self._self_process_hook is not None:
            self._self_process_hook()

    def _on_stream_end(self):
        pass

    def _on_stream_error(self, error):
        pass


class _TimingAsyncWrapper(AsyncStreamWrapper):
    def __init__(self, stream, invocation=None, process_hook=None):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []
        self._self_process_hook = process_hook

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)
        if self._self_process_hook is not None:
            self._self_process_hook()

    def _on_stream_end(self):
        pass

    def _on_stream_error(self, error):
        pass


def test_sync_wrapper_reports_each_chunk_arrival():
    invocation = _timing_invocation()
    stream = _FakeSyncStream(chunks=["a", "b", "c"])
    wrapper = _TimingSyncWrapper(stream, invocation=invocation)

    with patch(
        "timeit.default_timer", side_effect=iter([101.2, 101.8, 102.1])
    ):
        assert list(wrapper) == ["a", "b", "c"]

    assert invocation.chunk_times == pytest.approx([101.2, 101.8, 102.1])


def test_sync_wrapper_marks_request_stream():
    invocation = _timing_invocation()
    # The wrapper marks the request as streamed at construction, before any
    # chunk is read.
    _TimingSyncWrapper(_FakeSyncStream(chunks=["a"]), invocation=invocation)
    assert invocation._request_stream is True


def test_sync_wrapper_single_chunk_one_report():
    invocation = _timing_invocation()
    stream = _FakeSyncStream(chunks=["only"])
    wrapper = _TimingSyncWrapper(stream, invocation=invocation)

    with patch("timeit.default_timer", side_effect=iter([60.5])):
        assert list(wrapper) == ["only"]

    assert invocation.chunk_times == pytest.approx([60.5])


def test_sync_wrapper_without_invocation_skips_timing():
    stream = _FakeSyncStream(chunks=["a", "b"])
    wrapper = _TimingSyncWrapper(stream)

    with patch("timeit.default_timer") as timer:
        assert list(wrapper) == ["a", "b"]

    timer.assert_not_called()


def test_sync_wrapper_error_before_first_chunk_no_report():
    invocation = _timing_invocation()
    stream = _FakeSyncStream(error=RuntimeError("network"))
    wrapper = _TimingSyncWrapper(stream, invocation=invocation)

    with pytest.raises(RuntimeError, match="network"):
        next(wrapper)

    assert invocation.chunk_times == []


def test_sync_wrapper_captures_arrival_before_processing():
    """Arrival time is taken before _process_chunk, so per-chunk timing
    excludes the instrumentation's own processing of the chunk."""
    invocation = _timing_invocation()
    stream = _FakeSyncStream(chunks=["a"])
    # First clock read is the chunk arrival (100.0); the second is consumed
    # inside _process_chunk to simulate processing taking time.
    times = iter([100.0, 100.9])
    wrapper = _TimingSyncWrapper(
        stream,
        invocation=invocation,
        process_hook=lambda: timeit.default_timer(),
    )

    with patch("timeit.default_timer", side_effect=times):
        list(wrapper)

    assert invocation.chunk_times == pytest.approx([100.0])


def test_async_wrapper_reports_each_chunk_arrival():
    async def exercise():
        invocation = _timing_invocation()
        stream = _FakeAsyncStream(chunks=["x", "y", "z"])
        wrapper = _TimingAsyncWrapper(stream, invocation=invocation)

        with patch(
            "timeit.default_timer", side_effect=iter([201.3, 202.0, 202.2])
        ):
            chunks = [chunk async for chunk in wrapper]

        assert chunks == ["x", "y", "z"]
        assert invocation.chunk_times == pytest.approx([201.3, 202.0, 202.2])

    asyncio.run(exercise())


_CHUNK_METRICS = {
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
}

_NON_INFERENCE_INVOCATIONS = {
    "local_agent": lambda handler: handler.invoke_local_agent(
        agent_name="agent"
    ),
    "remote_agent": lambda handler: handler.invoke_remote_agent(
        "prov", agent_name="agent"
    ),
    "workflow": lambda handler: handler.workflow("flow"),
    "fetch_response": lambda handler: handler.fetch_response(
        "prov", response_id="resp-1"
    ),
}


def _handler_with_metric_reader():
    reader = InMemoryMetricReader()
    handler = TelemetryHandler(
        tracer_provider=TracerProvider(),
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    return handler, reader


def _metric_names(reader):
    data = reader.get_metrics_data()
    if data is None:
        return set()
    return {
        metric.name
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


class _AgentSyncWrapper(_TimingSyncWrapper):
    """Keeps the invocation in ``_self_invocation`` without passing it to the base."""

    def __init__(self, stream, invocation):
        super().__init__(stream)
        self._self_invocation = invocation

    def _on_stream_end(self):
        self._self_invocation.stop()


class _AgentAsyncWrapper(_TimingAsyncWrapper):
    def __init__(self, stream, invocation):
        super().__init__(stream)
        self._self_invocation = invocation

    def _on_stream_end(self):
        self._self_invocation.stop()


@pytest.mark.parametrize(
    "factory",
    _NON_INFERENCE_INVOCATIONS.values(),
    ids=_NON_INFERENCE_INVOCATIONS.keys(),
)
def test_sync_wrapper_records_no_chunk_metrics_for_non_inference_invocation(
    factory,
):
    handler, reader = _handler_with_metric_reader()
    invocation = factory(handler)
    wrapper = _TimingSyncWrapper(
        _FakeSyncStream(chunks=["a", "b"]), invocation=invocation
    )

    assert list(wrapper) == ["a", "b"]
    invocation.stop()

    assert not _metric_names(reader) & _CHUNK_METRICS


@pytest.mark.parametrize(
    "factory",
    _NON_INFERENCE_INVOCATIONS.values(),
    ids=_NON_INFERENCE_INVOCATIONS.keys(),
)
def test_sync_wrapper_records_no_chunk_metrics_when_subclass_holds_invocation(
    factory,
):
    handler, reader = _handler_with_metric_reader()
    invocation = factory(handler)
    wrapper = _AgentSyncWrapper(_FakeSyncStream(chunks=["a", "b"]), invocation)

    assert list(wrapper) == ["a", "b"]

    assert invocation._finished
    assert not _metric_names(reader) & _CHUNK_METRICS


@pytest.mark.parametrize(
    "factory",
    _NON_INFERENCE_INVOCATIONS.values(),
    ids=_NON_INFERENCE_INVOCATIONS.keys(),
)
def test_async_wrapper_records_no_chunk_metrics_for_non_inference_invocation(
    factory,
):
    async def exercise():
        handler, reader = _handler_with_metric_reader()
        invocation = factory(handler)
        wrapper = _TimingAsyncWrapper(
            _FakeAsyncStream(chunks=["a", "b"]), invocation=invocation
        )

        assert [chunk async for chunk in wrapper] == ["a", "b"]
        invocation.stop()

        assert not _metric_names(reader) & _CHUNK_METRICS

    asyncio.run(exercise())


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_wrapper_skips_chunk_metrics_when_cached_in_first_chunk(is_async):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    with patch("timeit.default_timer", return_value=100.0):
        invocation = handler.inference(
            "prov", request_model="model", _attach_to_context=False
        )

    def mark_cached() -> None:
        invocation.response_cached = True

    with patch("timeit.default_timer", side_effect=iter([100.05, 100.1])):
        if is_async:

            async def drain():
                wrapper = _TimingAsyncWrapper(
                    _FakeAsyncStream(chunks=["a", "b"]),
                    invocation=invocation,
                    process_hook=mark_cached,
                )
                return [chunk async for chunk in wrapper]

            assert asyncio.run(drain()) == ["a", "b"]
        else:
            wrapper = _TimingSyncWrapper(
                _FakeSyncStream(chunks=["a", "b"]),
                invocation=invocation,
                process_hook=mark_cached,
            )
            assert list(wrapper) == ["a", "b"]

    with patch("timeit.default_timer", return_value=100.2):
        invocation.stop()

    metric_names = _metric_names(reader)
    assert "gen_ai.client.inference.duration" in metric_names
    assert not metric_names & _CHUNK_METRICS
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.response.cached"] is True
    assert span.attributes[
        GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.05)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "source",
    ["context_data", "finished_suppressed", "open_suppressed"],
    ids=["context-data", "finished-suppressed", "open-suppressed"],
)
def test_wrapper_skips_chunk_metrics_when_inner_marks_cached(is_async, source):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    with patch("timeit.default_timer", return_value=100.0):
        outer = handler.inference(
            "outer-prov", request_model="model", _attach_to_context=False
        )

    inner = None
    if source == "finished_suppressed":
        with handler.inference(
            "inner-prov", request_model="model", context=outer.context
        ) as finished_inner:
            assert isinstance(finished_inner, SuppressedInferenceInvocation)
            finished_inner.response_cached = True
    elif source == "open_suppressed":
        inner = handler.inference(
            "inner-prov", request_model="model", context=outer.context
        )
        assert isinstance(inner, SuppressedInferenceInvocation)

    def mark_cached() -> None:
        if source == "context_data":
            ctx_data = get_value(
                CLIENT_INFERENCE_CONTEXT_KEY, context=outer.context
            )
            assert isinstance(ctx_data, InferenceData)
            ctx_data.response_cached = True
        elif source == "open_suppressed":
            assert inner is not None
            # Inner stream stays open while outer records chunks.
            inner.response_cached = True

    with patch("timeit.default_timer", side_effect=iter([100.05, 100.1])):
        if is_async:

            async def drain():
                wrapper = _TimingAsyncWrapper(
                    _FakeAsyncStream(chunks=["a", "b"]),
                    invocation=outer,
                    process_hook=mark_cached,
                )
                return [chunk async for chunk in wrapper]

            assert asyncio.run(drain()) == ["a", "b"]
        else:
            wrapper = _TimingSyncWrapper(
                _FakeSyncStream(chunks=["a", "b"]),
                invocation=outer,
                process_hook=mark_cached,
            )
            assert list(wrapper) == ["a", "b"]

    if inner is not None:
        inner.stop()
    with patch("timeit.default_timer", return_value=100.2):
        outer.stop()

    metric_names = _metric_names(reader)
    assert "gen_ai.client.inference.duration" in metric_names
    assert not metric_names & _CHUNK_METRICS
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.response.cached"] is True
    assert span.attributes[
        GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "factory",
    _NON_INFERENCE_INVOCATIONS.values(),
    ids=_NON_INFERENCE_INVOCATIONS.keys(),
)
def test_async_wrapper_records_no_chunk_metrics_when_subclass_holds_invocation(
    factory,
):
    async def exercise():
        handler, reader = _handler_with_metric_reader()
        invocation = factory(handler)
        wrapper = _AgentAsyncWrapper(
            _FakeAsyncStream(chunks=["a", "b"]), invocation
        )

        assert [chunk async for chunk in wrapper] == ["a", "b"]

        assert invocation._finished
        assert not _metric_names(reader) & _CHUNK_METRICS

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("name", "factory", "expected_stream"),
    [
        (
            "remote_agent",
            _NON_INFERENCE_INVOCATIONS["remote_agent"],
            True,
        ),
        (
            "fetch_response",
            _NON_INFERENCE_INVOCATIONS["fetch_response"],
            True,
        ),
        (
            "local_agent",
            _NON_INFERENCE_INVOCATIONS["local_agent"],
            False,
        ),
        (
            "workflow",
            _NON_INFERENCE_INVOCATIONS["workflow"],
            False,
        ),
        (
            "tool",
            lambda handler: handler.tool("get_weather", tool_type="function"),
            False,
        ),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_stream_wrapper_request_stream_attribute_by_operation(
    name: str,
    factory,
    expected_stream: bool,
    asynchronous: bool,
):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    invocation = factory(handler)

    if asynchronous:

        async def exercise():
            wrapper = _TimingAsyncWrapper(
                _FakeAsyncStream(chunks=["a", "b"]), invocation=invocation
            )
            assert [chunk async for chunk in wrapper] == ["a", "b"]

        asyncio.run(exercise())
    else:
        wrapper = _TimingSyncWrapper(
            _FakeSyncStream(chunks=["a", "b"]), invocation=invocation
        )
        assert list(wrapper) == ["a", "b"]

    invocation.stop()
    (span,) = exporter.get_finished_spans()
    assert span.attributes is not None
    if expected_stream:
        assert span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True, name
        assert isinstance(span.attributes[GenAI.GEN_AI_REQUEST_STREAM], bool)
    else:
        assert GenAI.GEN_AI_REQUEST_STREAM not in span.attributes, name
    assert not _metric_names(reader) & _CHUNK_METRICS


def test_sync_wrapper_records_chunk_metrics_for_inference_invocation():
    handler, reader = _handler_with_metric_reader()
    invocation = handler.inference("prov", request_model="model")
    wrapper = _TimingSyncWrapper(
        _FakeSyncStream(chunks=["a", "b"]), invocation=invocation
    )

    assert list(wrapper) == ["a", "b"]
    invocation.stop()

    assert _CHUNK_METRICS <= _metric_names(reader)


def _metric_points(reader):
    data = reader.get_metrics_data()
    if data is None:
        return {}
    return {
        metric.name: list(metric.data.data_points)
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


def _handler_with_span_and_metric_exporters():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=MeterProvider(metric_readers=[reader]),
    )
    return handler, exporter, reader


class _FilteringSyncWrapper(SyncStreamWrapper):
    def __init__(self, stream, invocation):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)
        if chunk.get("model"):
            self._self_invocation.response_model_name = chunk["model"]

    def _is_output_chunk(self, chunk) -> bool:
        return bool(chunk.get("text"))

    def _on_stream_end(self):
        self._self_invocation.stop()

    def _on_stream_error(self, error):
        self._self_invocation.fail(error)


class _FilteringAsyncWrapper(AsyncStreamWrapper):
    def __init__(self, stream, invocation):
        super().__init__(stream, invocation=invocation)
        self._self_processed = []

    def _process_chunk(self, chunk):
        self._self_processed.append(chunk)
        if chunk.get("model"):
            self._self_invocation.response_model_name = chunk["model"]

    def _is_output_chunk(self, chunk) -> bool:
        return bool(chunk.get("text"))

    def _on_stream_end(self):
        self._self_invocation.stop()

    def _on_stream_error(self, error):
        self._self_invocation.fail(error)


def test_sync_wrapper_excludes_metadata_chunks_from_ttfc_and_tpoc():
    handler, exporter, reader = _handler_with_span_and_metric_exporters()
    chunks = [
        {"model": "served-model"},
        {"text": ""},
        {"text": "Hello"},
        {"usage": {"input": 1}},
        {"text": " world"},
        {"finish_reason": "stop"},
    ]
    # start=100.0; chunks at 100.1, 100.2, 100.5 (output 1), 100.8 (meta),
    # 101.2 (output 2), 101.5 (meta); stop=102.0.
    times = iter([100.0, 100.1, 100.2, 100.5, 100.8, 101.2, 101.5, 102.0])
    with patch("timeit.default_timer", side_effect=times):
        invocation = handler.inference(
            "prov", request_model="req-model", _attach_to_context=False
        )
        wrapper = _FilteringSyncWrapper(
            _FakeSyncStream(chunks=chunks), invocation
        )
        assert list(wrapper) == chunks

    assert wrapper._self_processed == chunks
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.stream"] is True
    assert span.attributes[
        "gen_ai.response.time_to_first_chunk"
    ] == pytest.approx(0.5)

    points = _metric_points(reader)
    (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.5)
    assert ttfc.attributes["gen_ai.response.model"] == "served-model"

    (tpoc,) = points["gen_ai.client.inference.time_per_output_chunk"]
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.7)


def test_async_wrapper_excludes_metadata_chunks_from_ttfc_and_tpoc():
    async def exercise():
        handler, exporter, reader = _handler_with_span_and_metric_exporters()
        chunks = [
            {"model": "served-model"},
            {"text": "Hello"},
            {"usage": {"input": 1}},
            {"text": " world"},
            {"finish_reason": "stop"},
        ]
        times = iter([200.0, 200.1, 200.4, 200.6, 201.0, 201.3, 201.5])
        with patch("timeit.default_timer", side_effect=times):
            invocation = handler.inference(
                "prov", request_model="req-model", _attach_to_context=False
            )
            wrapper = _FilteringAsyncWrapper(
                _FakeAsyncStream(chunks=chunks), invocation
            )
            assert [chunk async for chunk in wrapper] == chunks

        (span,) = exporter.get_finished_spans()
        assert span.attributes["gen_ai.request.stream"] is True
        assert span.attributes[
            "gen_ai.response.time_to_first_chunk"
        ] == pytest.approx(0.4)

        points = _metric_points(reader)
        (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
        assert ttfc.count == 1
        assert ttfc.sum == pytest.approx(0.4)
        assert ttfc.attributes["gen_ai.response.model"] == "served-model"

        (tpoc,) = points["gen_ai.client.inference.time_per_output_chunk"]
        assert tpoc.count == 1
        assert tpoc.sum == pytest.approx(0.6)

    asyncio.run(exercise())


def test_sync_wrapper_omits_ttfc_and_tpoc_when_only_metadata_chunks_arrive():
    handler, exporter, reader = _handler_with_span_and_metric_exporters()
    chunks = [
        {"model": "served-model"},
        {"text": ""},
        {"finish_reason": "stop"},
    ]
    invocation = handler.inference(
        "prov", request_model="req-model", _attach_to_context=False
    )
    wrapper = _FilteringSyncWrapper(_FakeSyncStream(chunks=chunks), invocation)
    assert list(wrapper) == chunks

    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.stream"] is True
    assert "gen_ai.response.time_to_first_chunk" not in span.attributes

    points = _metric_points(reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in points
    assert "gen_ai.client.inference.time_per_output_chunk" not in points


def test_async_wrapper_omits_ttfc_and_tpoc_when_only_metadata_chunks_arrive():
    async def exercise():
        handler, exporter, reader = _handler_with_span_and_metric_exporters()
        chunks = [{"model": "served-model"}, {"finish_reason": "stop"}]
        invocation = handler.inference(
            "prov", request_model="req-model", _attach_to_context=False
        )
        wrapper = _FilteringAsyncWrapper(
            _FakeAsyncStream(chunks=chunks), invocation
        )
        assert [chunk async for chunk in wrapper] == chunks

        (span,) = exporter.get_finished_spans()
        assert span.attributes["gen_ai.request.stream"] is True
        assert "gen_ai.response.time_to_first_chunk" not in span.attributes

        points = _metric_points(reader)
        assert "gen_ai.client.inference.time_to_first_chunk" not in points
        assert "gen_ai.client.inference.time_per_output_chunk" not in points

    asyncio.run(exercise())


def test_sync_wrapper_single_output_chunk_with_metadata_omits_tpoc():
    handler, exporter, reader = _handler_with_span_and_metric_exporters()
    chunks = [
        {"model": "served-model"},
        {"text": "only"},
        {"finish_reason": "stop"},
    ]
    invocation = handler.inference(
        "prov", request_model="req-model", _attach_to_context=False
    )
    wrapper = _FilteringSyncWrapper(_FakeSyncStream(chunks=chunks), invocation)
    assert list(wrapper) == chunks

    (span,) = exporter.get_finished_spans()
    assert "gen_ai.response.time_to_first_chunk" in span.attributes

    points = _metric_points(reader)
    assert "gen_ai.client.inference.time_to_first_chunk" in points
    assert "gen_ai.client.inference.time_per_output_chunk" not in points


def test_sync_wrapper_skips_chunk_timing_when_process_chunk_finishes_invocation():
    handler, exporter, reader = _handler_with_span_and_metric_exporters()

    class _EarlyStopWrapper(SyncStreamWrapper):
        def _process_chunk(self, chunk):
            self._self_invocation.stop()

        def _on_stream_end(self):
            pass

        def _on_stream_error(self, error):
            pass

    invocation = handler.inference(
        "prov", request_model="req-model", _attach_to_context=False
    )
    wrapper = _EarlyStopWrapper(_FakeSyncStream(chunks=["end"]), invocation)
    assert list(wrapper) == ["end"]

    (span,) = exporter.get_finished_spans()
    assert "gen_ai.response.time_to_first_chunk" not in span.attributes
    points = _metric_points(reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in points
    assert "gen_ai.client.inference.time_per_output_chunk" not in points


def _assert_filtering_final_timing(
    exporter: InMemorySpanExporter,
    reader: InMemoryMetricReader,
    expected_ttfc: float | None,
    *,
    expect_error: bool,
) -> None:
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.stream"] is True
    if expect_error:
        assert span.status.status_code is StatusCode.ERROR
    else:
        assert span.status.status_code is not StatusCode.ERROR

    points = _metric_points(reader)
    if expected_ttfc is None:
        assert "gen_ai.response.time_to_first_chunk" not in span.attributes
        assert "gen_ai.client.inference.time_to_first_chunk" not in points
    else:
        assert span.attributes[
            "gen_ai.response.time_to_first_chunk"
        ] == pytest.approx(expected_ttfc)
        (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
        assert ttfc.count == 1
        assert ttfc.sum == pytest.approx(expected_ttfc)
        assert ttfc.attributes["gen_ai.response.model"] == "served-model"
    assert "gen_ai.client.inference.time_per_output_chunk" not in points


@pytest.mark.parametrize(
    ("chunks", "times", "expected_ttfc"),
    [
        pytest.param(
            [{"model": "served-model"}, {"text": ""}],
            [100.0, 100.1, 100.2, 100.5],
            None,
            id="metadata_only",
        ),
        pytest.param(
            [
                {"model": "served-model"},
                {"text": "Hello"},
                {"usage": {"input": 1}},
            ],
            [100.0, 100.1, 100.4, 100.6, 100.9],
            0.4,
            id="after_one_output",
        ),
    ],
)
def test_sync_wrapper_filtering_on_failure_preserves_or_omits_ttfc(
    chunks, times, expected_ttfc
):
    handler, exporter, reader = _handler_with_span_and_metric_exporters()
    with patch("timeit.default_timer", side_effect=iter(times)):
        invocation = handler.inference(
            "prov", request_model="req-model", _attach_to_context=False
        )
        wrapper = _FilteringSyncWrapper(
            _FakeSyncStream(
                chunks=chunks, error=RuntimeError("stream failed")
            ),
            invocation,
        )
        with pytest.raises(RuntimeError, match="stream failed"):
            list(wrapper)

    _assert_filtering_final_timing(
        exporter, reader, expected_ttfc, expect_error=True
    )


@pytest.mark.parametrize(
    ("chunks", "times", "expected_ttfc"),
    [
        pytest.param(
            [{"model": "served-model"}, {"text": ""}],
            [100.0, 100.1, 100.2, 100.5],
            None,
            id="metadata_only",
        ),
        pytest.param(
            [
                {"model": "served-model"},
                {"text": "Hello"},
                {"usage": {"input": 1}},
            ],
            [100.0, 100.1, 100.4, 100.6, 100.9],
            0.4,
            id="after_one_output",
        ),
    ],
)
def test_async_wrapper_filtering_on_failure_preserves_or_omits_ttfc(
    chunks, times, expected_ttfc
):
    async def exercise():
        handler, exporter, reader = _handler_with_span_and_metric_exporters()
        with patch("timeit.default_timer", side_effect=iter(times)):
            invocation = handler.inference(
                "prov", request_model="req-model", _attach_to_context=False
            )
            wrapper = _FilteringAsyncWrapper(
                _FakeAsyncStream(
                    chunks=chunks, error=RuntimeError("stream failed")
                ),
                invocation,
            )
            with pytest.raises(RuntimeError, match="stream failed"):
                _ = [chunk async for chunk in wrapper]

        _assert_filtering_final_timing(
            exporter, reader, expected_ttfc, expect_error=True
        )

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("chunks", "read_count", "times", "expected_ttfc"),
    [
        pytest.param(
            [{"model": "served-model"}, {"text": "later"}],
            1,
            [100.0, 100.1, 100.5],
            None,
            id="metadata_only",
        ),
        pytest.param(
            [{"model": "served-model"}, {"text": "Hello"}, {"text": "later"}],
            2,
            [100.0, 100.1, 100.4, 100.8],
            0.4,
            id="after_one_output",
        ),
    ],
)
def test_sync_wrapper_filtering_on_early_close_preserves_or_omits_ttfc(
    chunks, read_count, times, expected_ttfc
):
    handler, exporter, reader = _handler_with_span_and_metric_exporters()
    with patch("timeit.default_timer", side_effect=iter(times)):
        invocation = handler.inference(
            "prov", request_model="req-model", _attach_to_context=False
        )
        wrapper = _FilteringSyncWrapper(
            _FakeSyncStream(chunks=chunks), invocation
        )
        for _ in range(read_count):
            next(wrapper)
        wrapper.close()

    _assert_filtering_final_timing(
        exporter, reader, expected_ttfc, expect_error=False
    )


@pytest.mark.parametrize(
    ("chunks", "read_count", "times", "expected_ttfc"),
    [
        pytest.param(
            [{"model": "served-model"}, {"text": "later"}],
            1,
            [100.0, 100.1, 100.5],
            None,
            id="metadata_only",
        ),
        pytest.param(
            [{"model": "served-model"}, {"text": "Hello"}, {"text": "later"}],
            2,
            [100.0, 100.1, 100.4, 100.8],
            0.4,
            id="after_one_output",
        ),
    ],
)
def test_async_wrapper_filtering_on_early_close_preserves_or_omits_ttfc(
    chunks, read_count, times, expected_ttfc
):
    async def exercise():
        handler, exporter, reader = _handler_with_span_and_metric_exporters()
        with patch("timeit.default_timer", side_effect=iter(times)):
            invocation = handler.inference(
                "prov", request_model="req-model", _attach_to_context=False
            )
            wrapper = _FilteringAsyncWrapper(
                _FakeAsyncStream(chunks=chunks), invocation
            )
            for _ in range(read_count):
                await anext(wrapper)
            await wrapper.close()

        _assert_filtering_final_timing(
            exporter, reader, expected_ttfc, expect_error=False
        )

    asyncio.run(exercise())


def test_async_wrapper_without_invocation_skips_timing():
    async def exercise():
        stream = _FakeAsyncStream(chunks=["a", "b"])
        wrapper = _TimingAsyncWrapper(stream)

        with patch("timeit.default_timer") as timer:
            chunks = [chunk async for chunk in wrapper]

        assert chunks == ["a", "b"]
        timer.assert_not_called()

    asyncio.run(exercise())


class _FakeAcloseOnlyStream:
    """An async generator style stream: ``aclose``, no ``close``."""

    def __init__(self, chunks=None):
        self._chunks = list(chunks or [])
        self.aclose_count = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        raise StopAsyncIteration

    async def aclose(self):
        self.aclose_count += 1


def test_async_stream_wrapper_aclose_finalizes_telemetry():
    async def exercise():
        stream = _FakeAcloseOnlyStream(chunks=["a"])
        wrapper = _TestAsyncStreamWrapper(stream)

        await wrapper.aclose()

        assert stream.aclose_count == 1
        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_stream_wrapper_only_exposes_the_streams_own_close_method():
    close_only = _TestAsyncStreamWrapper(_FakeAsyncStream(chunks=["a"]))
    aclose_only = _TestAsyncStreamWrapper(_FakeAcloseOnlyStream(chunks=["a"]))

    assert not hasattr(close_only, "aclose")
    assert not hasattr(aclose_only, "close")


class _FakeBothCloseStream(_FakeAcloseOnlyStream):
    """A stream pairing a sync ``close`` with an async ``aclose``."""

    def __init__(self, chunks=None):
        super().__init__(chunks=chunks)
        self.close_count = 0

    def close(self):
        self.close_count += 1


class _FakeSyncCloseAsyncStream:
    """An async stream with a synchronous ``close()`` and no ``aclose()``."""

    def __init__(self, chunks=None, close_error=None):
        self._chunks = list(chunks or [])
        self._close_error = close_error
        self.close_count = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        raise StopAsyncIteration

    def close(self):
        self.close_count += 1
        if self._close_error is not None:
            raise self._close_error


def test_async_stream_wrapper_sync_close():
    async def exercise():
        stream = _FakeSyncCloseAsyncStream(chunks=["a"])
        wrapper = _TestAsyncStreamWrapper(stream)

        wrapper.close()

        assert stream.close_count == 1
        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_stream_wrapper_sync_close_fails_with_close_error():
    error = RuntimeError("sync close failure")
    stream = _FakeSyncCloseAsyncStream(chunks=["a"], close_error=error)
    wrapper = _TestAsyncStreamWrapper(stream)

    with pytest.raises(RuntimeError, match="sync close failure"):
        wrapper.close()

    assert wrapper._self_failures == [error]
    assert wrapper._self_stop_count == 0


def test_async_stream_wrapper_prefers_aclose_over_sync_close():
    async def exercise():
        stream = _FakeBothCloseStream(chunks=["a"])
        wrapper = _TestAsyncStreamWrapper(stream)

        await wrapper.aclose()

        assert stream.aclose_count == 1
        assert stream.close_count == 0
        assert wrapper._self_stop_count == 1

    asyncio.run(exercise())


class _FakeClosable:
    def __init__(self, close_error=None):
        self.close_count = 0
        self.attribute = "passthrough"
        self._close_error = close_error

    def close(self):
        self.close_count += 1
        if self._close_error is not None:
            raise self._close_error

    async def aclose(self):
        self.close_count += 1
        if self._close_error is not None:
            raise self._close_error


def test_finalize_on_close_finalizes_and_forwards():
    closable = _FakeClosable()
    finalized = []

    proxy = finalize_on_close(closable, lambda: finalized.append(True))

    assert proxy.attribute == "passthrough"
    proxy.close()

    assert closable.close_count == 1
    assert finalized == [True]


def test_finalize_on_close_finalizes_when_close_raises():
    closable = _FakeClosable(close_error=RuntimeError("close failure"))
    finalized = []

    proxy = finalize_on_close(closable, lambda: finalized.append(True))

    with pytest.raises(RuntimeError, match="close failure"):
        proxy.close()

    assert finalized == [True]


def test_finalize_on_aclose_finalizes_and_forwards():
    async def exercise():
        closable = _FakeClosable()
        finalized = []

        proxy = finalize_on_aclose(closable, lambda: finalized.append(True))

        assert proxy.attribute == "passthrough"
        await proxy.aclose()

        assert closable.close_count == 1
        assert finalized == [True]

    asyncio.run(exercise())


def test_finalize_on_aclose_finalizes_when_aclose_raises():
    async def exercise():
        closable = _FakeClosable(close_error=RuntimeError("close failure"))
        finalized = []

        proxy = finalize_on_aclose(closable, lambda: finalized.append(True))

        with pytest.raises(RuntimeError, match="close failure"):
            await proxy.aclose()

        assert finalized == [True]

    asyncio.run(exercise())


@pytest.mark.parametrize("close_error", [None, RuntimeError("close failure")])
def test_finalize_on_close_runs_inside_execution_context(close_error):
    active = ContextVar("active", default=False)
    seen: list[bool] = []

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class Closable(_FakeClosable):
        def close(self):
            seen.append(active.get())
            super().close()

    proxy = finalize_on_close(
        Closable(close_error=close_error),
        lambda: seen.append(active.get()),
        execution_context=scope,
    )

    with (
        pytest.raises(RuntimeError, match="close failure")
        if close_error
        else nullcontext()
    ):
        proxy.close()

    assert seen == [True, True]
    assert not active.get()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_error", [None, RuntimeError("close failure")])
async def test_finalize_on_aclose_runs_inside_execution_context(close_error):
    active = ContextVar("active", default=False)
    seen: list[bool] = []

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class Closable(_FakeClosable):
        async def aclose(self):
            seen.append(active.get())
            await super().aclose()

    proxy = finalize_on_aclose(
        Closable(close_error=close_error),
        lambda: seen.append(active.get()),
        execution_context=scope,
    )

    with (
        pytest.raises(RuntimeError, match="close failure")
        if close_error
        else nullcontext()
    ):
        await proxy.aclose()

    assert seen == [True, True]
    assert not active.get()


class _FakeInvocation:
    def __init__(self):
        self.stop_count = 0
        self.failures = []

    def stop(self):
        self.stop_count += 1

    def fail(self, error):
        self.failures.append(error)


class _FakeSyncManager:
    def __init__(
        self, stream, *, suppressed=False, enter_error=None, exit_error=None
    ):
        self._stream = stream
        self._suppressed = suppressed
        self._enter_error = enter_error
        self._exit_error = exit_error
        self.exit_args = None
        self.attribute = "passthrough"

    def __enter__(self):
        if self._enter_error is not None:
            raise self._enter_error
        return self._stream

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.exit_args = (exc_type, exc_val, exc_tb)
        if self._exit_error is not None:
            raise self._exit_error
        return self._suppressed


class _FakeAsyncManager(_FakeSyncManager):
    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return _FakeSyncManager.__exit__(self, exc_type, exc_val, exc_tb)


class _TestSyncManagerWrapper(SyncStreamManagerWrapper):
    def _wrap_stream(self, stream, invocation):
        return _TestSyncStreamWrapper(stream, invocation=invocation)


class _TestAsyncManagerWrapper(AsyncStreamManagerWrapper):
    def _wrap_stream(self, stream, invocation):
        return _TestAsyncStreamWrapper(stream, invocation=invocation)


class _ScopedEnterSyncManagerWrapper(_TestSyncManagerWrapper):
    """Runs the SDK entry inside instrumentation-owned state."""

    def _enter_manager(self, invocation):
        self._self_scope.append("enter")
        try:
            return super()._enter_manager(invocation)
        finally:
            self._self_scope.append("exit")


class _ScopedEnterAsyncManagerWrapper(_TestAsyncManagerWrapper):
    async def _enter_manager(self, invocation):
        self._self_scope.append("enter")
        try:
            return await super()._enter_manager(invocation)
        finally:
            self._self_scope.append("exit")


def test_sync_manager_wrapper_enters_and_finalizes_stream():
    stream = _FakeSyncStream(chunks=["a"])
    manager = _FakeSyncManager(stream)
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)

    with wrapper as stream_wrapper:
        assert stream_wrapper.__wrapped__ is stream

    assert manager.exit_args == (None, None, None)
    assert stream_wrapper._self_stop_count == 1


def test_sync_manager_wrapper_defers_invocation_until_enter():
    factory_calls = []

    def factory():
        factory_calls.append(True)
        return _FakeInvocation()

    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream()), factory
    )

    assert not factory_calls

    with wrapper:
        pass

    assert factory_calls == [True]


def test_sync_manager_wrapper_forwards_attributes():
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream()), _FakeInvocation
    )

    assert wrapper.attribute == "passthrough"


def test_sync_manager_wrapper_fails_invocation_when_enter_raises():
    error = RuntimeError("manager enter failure")
    invocation = _FakeInvocation()
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream(), enter_error=error),
        lambda: invocation,
    )

    with pytest.raises(RuntimeError, match="manager enter failure"):
        with wrapper:
            pass

    assert invocation.failures == [error]


def test_sync_manager_wrapper_fails_invocation_when_enter_is_cancelled():
    error = asyncio.CancelledError()
    invocation = _FakeInvocation()
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream(), enter_error=error),
        lambda: invocation,
    )

    with pytest.raises(asyncio.CancelledError):
        with wrapper:
            pass

    assert invocation.failures == [error]


def test_sync_manager_wrapper_forwards_caller_error_to_stream_wrapper():
    manager = _FakeSyncManager(_FakeSyncStream())
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)
    error = ValueError("caller failure")

    with pytest.raises(ValueError, match="caller failure"):
        with wrapper as stream_wrapper:
            raise error

    assert manager.exit_args[:2] == (ValueError, error)
    assert stream_wrapper._self_failures == [error]


def test_sync_manager_wrapper_does_not_close_stream_after_manager_exit():
    stream = _FakeSyncContextStream(close_error=RuntimeError("close failure"))
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(stream), _FakeInvocation
    )
    error = ValueError("caller failure")

    with pytest.raises(ValueError, match="caller failure"):
        with wrapper as stream_wrapper:
            raise error

    assert stream.close_count == 0
    assert stream_wrapper._self_failures == [error]


def test_sync_manager_wrapper_stops_stream_when_manager_suppresses():
    manager = _FakeSyncManager(_FakeSyncStream(), suppressed=True)
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)

    with wrapper as stream_wrapper:
        raise ValueError("suppressed")

    assert stream_wrapper._self_stop_count == 1
    assert not stream_wrapper._self_failures


def test_sync_manager_wrapper_finalizes_stream_when_exit_raises():
    manager_error = RuntimeError("manager failure")
    stream = _FakeSyncStream()
    manager = _FakeSyncManager(stream, exit_error=manager_error)
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)

    stream_wrapper = wrapper.__enter__()
    with pytest.raises(RuntimeError, match="manager failure"):
        wrapper.__exit__(None, None, None)

    assert stream_wrapper._self_failures == [manager_error]
    assert stream.close_count == 0


def test_sync_manager_wrapper_finalizes_stream_when_exit_is_cancelled():
    manager_error = asyncio.CancelledError()
    manager = _FakeSyncManager(_FakeSyncStream(), exit_error=manager_error)
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)

    stream_wrapper = wrapper.__enter__()
    with pytest.raises(asyncio.CancelledError):
        wrapper.__exit__(None, None, None)

    assert stream_wrapper._self_failures == [manager_error]


def test_sync_manager_wrapper_exit_error_keeps_caller_error():
    manager_error = RuntimeError("manager failure")
    manager = _FakeSyncManager(_FakeSyncStream(), exit_error=manager_error)
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)
    user_error = _FalsyError("user failure")

    with pytest.raises(RuntimeError, match="manager failure"):
        with wrapper as stream_wrapper:
            raise user_error

    assert stream_wrapper._self_failures == [user_error]


def test_sync_manager_wrapper_exit_result_truth_test_failure_finalizes():
    manager = _FakeSyncManager(_FakeSyncStream(), suppressed=_Untestable())
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)
    user_error = ValueError("user failure")

    with pytest.raises(AssertionError, match="truth-tested"):
        with wrapper as stream_wrapper:
            raise user_error

    assert stream_wrapper._self_failures == [user_error]


def test_sync_manager_wrapper_clean_exit_ignores_exit_result():
    manager = _FakeSyncManager(_FakeSyncStream(), suppressed=_Untestable())
    wrapper = _TestSyncManagerWrapper(manager, _FakeInvocation)

    with wrapper as stream_wrapper:
        pass

    assert stream_wrapper._self_stop_count == 1


def test_sync_manager_wrapper_fails_invocation_when_exit_raises_before_enter():
    manager_error = RuntimeError("manager failure")
    invocation = _FakeInvocation()
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream(), exit_error=manager_error),
        lambda: invocation,
    )
    wrapper._self_invocation = invocation

    with pytest.raises(RuntimeError, match="manager failure"):
        wrapper.__exit__(None, None, None)

    assert invocation.failures == [manager_error]


def test_async_manager_wrapper_enters_and_finalizes_stream():
    async def exercise():
        stream = _FakeAsyncStream(chunks=["a"])
        manager = _FakeAsyncManager(stream)
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)

        async with wrapper as stream_wrapper:
            assert stream_wrapper.__wrapped__ is stream

        assert manager.exit_args == (None, None, None)
        assert stream_wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_manager_wrapper_fails_invocation_when_enter_raises():
    async def exercise():
        error = RuntimeError("manager enter failure")
        invocation = _FakeInvocation()
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream(), enter_error=error),
            lambda: invocation,
        )

        with pytest.raises(RuntimeError, match="manager enter failure"):
            async with wrapper:
                pass

        assert invocation.failures == [error]

    asyncio.run(exercise())


def test_async_manager_wrapper_fails_invocation_when_enter_is_cancelled():
    async def exercise():
        error = asyncio.CancelledError()
        invocation = _FakeInvocation()
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream(), enter_error=error),
            lambda: invocation,
        )

        with pytest.raises(asyncio.CancelledError):
            async with wrapper:
                pass

        assert invocation.failures == [error]

    asyncio.run(exercise())


def test_async_manager_wrapper_forwards_caller_error_to_stream_wrapper():
    async def exercise():
        manager = _FakeAsyncManager(_FakeAsyncStream())
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)
        error = ValueError("caller failure")

        with pytest.raises(ValueError, match="caller failure"):
            async with wrapper as stream_wrapper:
                raise error

        assert manager.exit_args[:2] == (ValueError, error)
        assert stream_wrapper._self_failures == [error]

    asyncio.run(exercise())


def test_async_manager_wrapper_does_not_close_stream_after_manager_exit():
    async def exercise():
        stream = _FakeAsyncContextStream(
            close_error=RuntimeError("close failure")
        )
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(stream), _FakeInvocation
        )
        error = ValueError("caller failure")

        with pytest.raises(ValueError, match="caller failure"):
            async with wrapper as stream_wrapper:
                raise error

        assert stream.close_count == 0
        assert stream_wrapper._self_failures == [error]

    asyncio.run(exercise())


def test_async_manager_wrapper_stops_stream_when_manager_suppresses():
    async def exercise():
        manager = _FakeAsyncManager(_FakeAsyncStream(), suppressed=True)
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)

        async with wrapper as stream_wrapper:
            raise ValueError("suppressed")

        assert stream_wrapper._self_stop_count == 1
        assert not stream_wrapper._self_failures

    asyncio.run(exercise())


def test_async_manager_wrapper_finalizes_stream_when_exit_raises():
    async def exercise():
        manager_error = RuntimeError("manager failure")
        stream = _FakeAsyncStream()
        manager = _FakeAsyncManager(stream, exit_error=manager_error)
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)

        stream_wrapper = await wrapper.__aenter__()
        with pytest.raises(RuntimeError, match="manager failure"):
            await wrapper.__aexit__(None, None, None)

        assert stream_wrapper._self_failures == [manager_error]
        assert stream.close_count == 0

    asyncio.run(exercise())


def test_async_manager_wrapper_finalizes_stream_when_exit_is_cancelled():
    async def exercise():
        manager_error = asyncio.CancelledError()
        manager = _FakeAsyncManager(
            _FakeAsyncStream(), exit_error=manager_error
        )
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)

        stream_wrapper = await wrapper.__aenter__()
        with pytest.raises(asyncio.CancelledError):
            await wrapper.__aexit__(None, None, None)

        assert stream_wrapper._self_failures == [manager_error]

    asyncio.run(exercise())


def test_sync_manager_wrapper_hands_factory_invocation_to_stream_wrapper():
    invocation = _FakeInvocation()
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream(chunks=["a"])), lambda: invocation
    )

    with wrapper as stream_wrapper:
        assert stream_wrapper._self_invocation is invocation
        assert invocation.stop_count == 0

    assert invocation.stop_count == 1
    assert not invocation.failures


def test_sync_manager_wrapper_fails_factory_invocation_on_caller_error():
    invocation = _FakeInvocation()
    wrapper = _TestSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream()), lambda: invocation
    )
    error = ValueError("caller failure")

    with pytest.raises(ValueError, match="caller failure"):
        with wrapper:
            raise error

    assert invocation.failures == [error]
    assert invocation.stop_count == 0


def test_sync_manager_wrapper_scopes_custom_enter_manager():
    wrapper = _ScopedEnterSyncManagerWrapper(
        _FakeSyncManager(_FakeSyncStream()), _FakeInvocation
    )
    wrapper._self_scope = []

    with wrapper:
        pass

    assert wrapper._self_scope == ["enter", "exit"]


def test_sync_manager_wrapper_unscopes_custom_enter_manager_on_failure():
    wrapper = _ScopedEnterSyncManagerWrapper(
        _FakeSyncManager(
            _FakeSyncStream(), enter_error=RuntimeError("enter failure")
        ),
        _FakeInvocation,
    )
    wrapper._self_scope = []

    with pytest.raises(RuntimeError, match="enter failure"):
        wrapper.__enter__()

    assert wrapper._self_scope == ["enter", "exit"]


def test_async_manager_wrapper_hands_factory_invocation_to_stream_wrapper():
    async def exercise():
        invocation = _FakeInvocation()
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream(chunks=["a"])),
            lambda: invocation,
        )

        async with wrapper as stream_wrapper:
            assert stream_wrapper._self_invocation is invocation
            assert invocation.stop_count == 0

        assert invocation.stop_count == 1
        assert not invocation.failures

    asyncio.run(exercise())


def test_async_manager_wrapper_scopes_custom_enter_manager():
    async def exercise():
        wrapper = _ScopedEnterAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream()), _FakeInvocation
        )
        wrapper._self_scope = []

        async with wrapper:
            pass

        assert wrapper._self_scope == ["enter", "exit"]

    asyncio.run(exercise())


def test_async_manager_wrapper_unscopes_custom_enter_manager_on_failure():
    async def exercise():
        wrapper = _ScopedEnterAsyncManagerWrapper(
            _FakeAsyncManager(
                _FakeAsyncStream(), enter_error=RuntimeError("enter failure")
            ),
            _FakeInvocation,
        )
        wrapper._self_scope = []

        with pytest.raises(RuntimeError, match="enter failure"):
            await wrapper.__aenter__()

        assert wrapper._self_scope == ["enter", "exit"]

    asyncio.run(exercise())


def test_async_manager_wrapper_defers_invocation_until_enter():
    async def exercise():
        factory_calls = []

        def factory():
            factory_calls.append(True)
            return _FakeInvocation()

        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream()), factory
        )

        assert not factory_calls

        async with wrapper:
            pass

        assert factory_calls == [True]

    asyncio.run(exercise())


def test_async_manager_wrapper_forwards_attributes():
    wrapper = _TestAsyncManagerWrapper(
        _FakeAsyncManager(_FakeAsyncStream()), _FakeInvocation
    )

    assert wrapper.attribute == "passthrough"


def test_async_manager_wrapper_fails_factory_invocation_on_caller_error():
    async def exercise():
        invocation = _FakeInvocation()
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream()), lambda: invocation
        )
        error = ValueError("caller failure")

        with pytest.raises(ValueError, match="caller failure"):
            async with wrapper:
                raise error

        assert invocation.failures == [error]
        assert invocation.stop_count == 0

    asyncio.run(exercise())


def test_async_manager_wrapper_exit_error_keeps_caller_error():
    async def exercise():
        manager_error = RuntimeError("manager failure")
        manager = _FakeAsyncManager(
            _FakeAsyncStream(), exit_error=manager_error
        )
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)
        user_error = _FalsyError("user failure")

        with pytest.raises(RuntimeError, match="manager failure"):
            async with wrapper as stream_wrapper:
                raise user_error

        assert stream_wrapper._self_failures == [user_error]

    asyncio.run(exercise())


def test_async_manager_wrapper_exit_result_truth_test_failure_finalizes():
    async def exercise():
        manager = _FakeAsyncManager(
            _FakeAsyncStream(), suppressed=_Untestable()
        )
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)
        user_error = ValueError("user failure")

        with pytest.raises(AssertionError, match="truth-tested"):
            async with wrapper as stream_wrapper:
                raise user_error

        assert stream_wrapper._self_failures == [user_error]

    asyncio.run(exercise())


def test_async_manager_wrapper_clean_exit_ignores_exit_result():
    async def exercise():
        manager = _FakeAsyncManager(
            _FakeAsyncStream(), suppressed=_Untestable()
        )
        wrapper = _TestAsyncManagerWrapper(manager, _FakeInvocation)

        async with wrapper as stream_wrapper:
            pass

        assert stream_wrapper._self_stop_count == 1

    asyncio.run(exercise())


def test_async_manager_wrapper_fails_invocation_when_exit_raises_before_enter():
    async def exercise():
        manager_error = RuntimeError("manager failure")
        invocation = _FakeInvocation()
        wrapper = _TestAsyncManagerWrapper(
            _FakeAsyncManager(_FakeAsyncStream(), exit_error=manager_error),
            lambda: invocation,
        )
        wrapper._self_invocation = invocation

        with pytest.raises(RuntimeError, match="manager failure"):
            await wrapper.__aexit__(None, None, None)

        assert invocation.failures == [manager_error]

    asyncio.run(exercise())


def test_abandoned_stream_records_error_status_and_type():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.trace.status import StatusCode
    from opentelemetry.util.genai.handler import TelemetryHandler

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    handler = TelemetryHandler(tracer_provider=provider)

    invocation = handler.inference(
        provider="test-provider", request_model="test-model"
    )
    wrapper = _TestSyncStreamWrapper(
        _FakeSyncStream(chunks=["a", "b"]), invocation=invocation
    )
    wrapper.__del__()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "abandoned stream"
    assert span.attributes.get("error.type") == "_OTHER"


def test_abandoned_stream_catches_base_exception_in_del():
    class _BaseExceptionOnErrorWrapper(_TestSyncStreamWrapper):
        def _on_stream_error(self, error):
            raise asyncio.CancelledError("cancelled during cleanup")

    wrapper = _BaseExceptionOnErrorWrapper(_FakeSyncStream(chunks=["a"]))
    # Must not raise out of __del__
    wrapper.__del__()


def test_sync_tool_stream_wrapper_lifecycle():
    invocation, span_exporter = _started_tool_invocation()
    stream = _FakeSyncStream(chunks=["chunk1", "chunk2"])
    wrapper = SyncToolStreamWrapper(stream, invocation)

    assert next(wrapper) == "chunk1"
    assert next(wrapper) == "chunk2"

    with pytest.raises(StopIteration):
        next(wrapper)

    assert invocation.tool_result == "chunk1chunk2"
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is not StatusCode.ERROR


def test_sync_tool_stream_wrapper_error():
    invocation, span_exporter = _started_tool_invocation()
    error = ValueError("tool failed")
    stream = _FakeSyncStream(error=error)
    wrapper = SyncToolStreamWrapper(stream, invocation)

    with pytest.raises(ValueError, match="tool failed"):
        next(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["error.type"] == "ValueError"


def test_async_tool_stream_wrapper_lifecycle():
    async def exercise():
        invocation, span_exporter = _started_tool_invocation()
        stream = _FakeAsyncStream(chunks=["chunk1", "chunk2"])
        wrapper = AsyncToolStreamWrapper(stream, invocation)

        assert await wrapper.__anext__() == "chunk1"
        assert await wrapper.__anext__() == "chunk2"

        with pytest.raises(StopAsyncIteration):
            await wrapper.__anext__()

        assert invocation.tool_result == "chunk1chunk2"
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code is not StatusCode.ERROR

    asyncio.run(exercise())


def test_async_tool_stream_wrapper_error():
    async def exercise():
        invocation, span_exporter = _started_tool_invocation()
        error = ValueError("async tool failed")
        stream = _FakeAsyncStream(error=error)
        wrapper = AsyncToolStreamWrapper(stream, invocation)

        with pytest.raises(ValueError, match="async tool failed"):
            await wrapper.__anext__()

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].attributes["error.type"] == "ValueError"

    asyncio.run(exercise())


def _started_tool_invocation():
    """A real, started ToolInvocation plus the exporter its span lands in."""
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    invocation = ToolInvocation(
        tracer=tracer_provider.get_tracer(__name__),
        instruments=_Instruments(MeterProvider().get_meter(__name__)),
        logger=MagicMock(),
        name="streaming_tool",
        content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
    )
    return invocation, span_exporter


def test_sync_tool_stream_wrapper_non_string_chunks():
    invocation, span_exporter = _started_tool_invocation()
    chunks = [{"k1": "v1"}, {"k2": "v2"}]
    stream = _FakeSyncStream(chunks=chunks)
    wrapper = SyncToolStreamWrapper(stream, invocation)

    assert list(wrapper) == chunks

    assert invocation.tool_result == chunks
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["gen_ai.tool.call.result"] == tuple(chunks)


def test_tool_stream_wrapper_converts_model_chunks():
    class Model:
        def model_dump(self):
            return {"k": "v"}

    invocation, span_exporter = _started_tool_invocation()
    wrapper = SyncToolStreamWrapper(
        _FakeSyncStream(chunks=[Model(), {"n": 1}]), invocation
    )

    list(wrapper)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.tool.call.result"] == ({"k": "v"}, {"n": 1})


def test_async_tool_stream_wrapper_non_string_chunks():
    async def exercise():
        invocation, span_exporter = _started_tool_invocation()
        chunks = [{"k1": "v1"}, {"k2": "v2"}]
        stream = _FakeAsyncStream(chunks=chunks)
        wrapper = AsyncToolStreamWrapper(stream, invocation)

        assert [chunk async for chunk in wrapper] == chunks

        assert invocation.tool_result == chunks
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].attributes["gen_ai.tool.call.result"] == tuple(chunks)

    asyncio.run(exercise())


def test_sync_tool_stream_wrapper_scopes_context_to_tool_code():
    caller_span = get_current_span()
    invocation, span_exporter = _started_tool_invocation()
    assert get_current_span() is invocation.span

    inside = []

    def tool_body():
        inside.append(get_current_span())
        yield "a"
        inside.append(get_current_span())
        yield "b"

    wrapper = SyncToolStreamWrapper(tool_body(), invocation)
    assert get_current_span() is caller_span

    for _ in wrapper:
        # The caller holds control between chunks.
        assert get_current_span() is caller_span

    assert get_current_span() is caller_span
    # ...but the tool's own code runs under the tool span.
    assert inside == [invocation.span, invocation.span]
    assert len(span_exporter.get_finished_spans()) == 1


def test_async_tool_stream_wrapper_scopes_context_to_tool_code():
    async def exercise():
        caller_span = get_current_span()
        invocation, span_exporter = _started_tool_invocation()
        assert get_current_span() is invocation.span

        inside = []

        async def tool_body():
            inside.append(get_current_span())
            yield "a"
            inside.append(get_current_span())
            yield "b"

        wrapper = AsyncToolStreamWrapper(tool_body(), invocation)
        assert get_current_span() is caller_span

        async for _ in wrapper:
            # The caller holds control between chunks.
            assert get_current_span() is caller_span

        assert get_current_span() is caller_span
        # ...but the tool's own code runs under the tool span.
        assert inside == [invocation.span, invocation.span]
        assert len(span_exporter.get_finished_spans()) == 1

    asyncio.run(exercise())


def test_sync_tool_stream_wrapper_restores_context_on_error():
    caller_span = get_current_span()
    invocation, span_exporter = _started_tool_invocation()

    def tool_body():
        yield "a"
        raise ValueError("tool failed")

    wrapper = SyncToolStreamWrapper(tool_body(), invocation)
    assert next(wrapper) == "a"
    assert get_current_span() is caller_span

    with pytest.raises(ValueError, match="tool failed"):
        next(wrapper)

    assert get_current_span() is caller_span
    assert invocation._context_token is None
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["error.type"] == "ValueError"


def test_async_tool_stream_wrapper_restores_context_on_error():
    async def exercise():
        caller_span = get_current_span()
        invocation, span_exporter = _started_tool_invocation()

        async def tool_body():
            yield "a"
            raise ValueError("async tool failed")

        wrapper = AsyncToolStreamWrapper(tool_body(), invocation)
        assert await wrapper.__anext__() == "a"
        assert get_current_span() is caller_span

        with pytest.raises(ValueError, match="async tool failed"):
            await wrapper.__anext__()

        assert get_current_span() is caller_span
        assert invocation._context_token is None
        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].attributes["error.type"] == "ValueError"

    asyncio.run(exercise())


def test_sync_tool_stream_wrapper_restores_context_when_abandoned_via_close():
    caller_span = get_current_span()
    invocation, span_exporter = _started_tool_invocation()

    def tool_body():
        yield "a"
        yield "b"

    wrapper = SyncToolStreamWrapper(tool_body(), invocation)
    assert next(wrapper) == "a"
    assert get_current_span() is caller_span

    wrapper.close()

    assert get_current_span() is caller_span
    assert invocation._context_token is None
    assert len(span_exporter.get_finished_spans()) == 1


def test_sync_tool_stream_wrapper_finalizes_failure_on_del():
    invocation, span_exporter = _started_tool_invocation()
    stream = _FakeSyncStream(chunks=["a", "b"])
    wrapper = SyncToolStreamWrapper(stream, invocation)
    assert next(wrapper) == "a"

    wrapper.__del__()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is StatusCode.ERROR
    assert spans[0].attributes["error.type"] == "_OTHER"


def test_async_tool_stream_wrapper_finalizes_failure_on_del():
    async def exercise():
        invocation, span_exporter = _started_tool_invocation()
        stream = _FakeAsyncStream(chunks=["a", "b"])
        wrapper = AsyncToolStreamWrapper(stream, invocation)
        assert await wrapper.__anext__() == "a"

        wrapper.__del__()

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code is StatusCode.ERROR
        assert spans[0].attributes["error.type"] == "_OTHER"

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [False, True])
def test_sync_execution_scope_includes_send_throw_and_close(
    failure: bool,
) -> None:
    active = ContextVar("active", default=False)
    closed: list[bool] = []
    error = ConnectionError("stream failed")

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class ScopedWrapper(_TestSyncStreamWrapper):
        def _execution_context(self) -> AbstractContextManager[None]:
            return scope()

        def _process_chunk(self, chunk: Any) -> None:
            assert active.get()
            super()._process_chunk(chunk)

        def _on_stream_end(self) -> None:
            assert active.get()
            super()._on_stream_end()

        def _on_stream_error(self, error: BaseException) -> None:
            assert active.get()
            super()._on_stream_error(error)

    def produce() -> Generator[str, str, None]:
        assert active.get()
        try:
            value = yield "first"
            assert active.get()
            assert value == "sent"
            try:
                yield "second"
            except ConnectionError as caught:
                assert caught is error
                assert active.get()
                if failure:
                    raise
                yield "recovered"
        finally:
            assert active.get()
            closed.append(True)

    wrapper = ScopedWrapper(produce())
    assert next(wrapper) == "first"
    assert not active.get()
    assert wrapper.send("sent") == "second"
    assert not active.get()
    if failure:
        with pytest.raises(ConnectionError) as raised:
            wrapper.throw(error)
        assert raised.value is error
        assert wrapper._self_failures == [error]
    else:
        assert wrapper.throw(error) == "recovered"
    assert not active.get()
    wrapper.close()
    assert not active.get()
    assert closed == [True]
    assert wrapper._self_stop_count == (0 if failure else 1)
    assert not hasattr(ScopedWrapper(_FakeSyncStream()), "send")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_async_execution_scope_includes_asend_athrow_and_close(
    failure: bool,
) -> None:
    active = ContextVar("active", default=False)
    closed: list[bool] = []
    error = ConnectionError("stream failed")

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class ScopedWrapper(_TestAsyncStreamWrapper):
        def _execution_context(self) -> AbstractContextManager[None]:
            return scope()

        def _process_chunk(self, chunk: Any) -> None:
            assert active.get()
            super()._process_chunk(chunk)

        def _on_stream_end(self) -> None:
            assert active.get()
            super()._on_stream_end()

        def _on_stream_error(self, error: BaseException) -> None:
            assert active.get()
            super()._on_stream_error(error)

    async def produce() -> AsyncGenerator[str, str]:
        assert active.get()
        try:
            value = yield "first"
            assert active.get()
            assert value == "sent"
            try:
                yield "second"
            except ConnectionError as caught:
                assert caught is error
                assert active.get()
                if failure:
                    raise
                yield "recovered"
        finally:
            assert active.get()
            closed.append(True)

    wrapper = ScopedWrapper(produce())
    assert await anext(wrapper) == "first"
    assert not active.get()
    assert await wrapper.asend("sent") == "second"
    assert not active.get()
    if failure:
        with pytest.raises(ConnectionError) as raised:
            await wrapper.athrow(error)
        assert raised.value is error
        assert wrapper._self_failures == [error]
    else:
        assert await wrapper.athrow(error) == "recovered"
    assert not active.get()
    await wrapper.aclose()
    assert not active.get()
    assert closed == [True]
    assert wrapper._self_stop_count == (0 if failure else 1)
    assert not hasattr(ScopedWrapper(_FakeAsyncStream()), "asend")


@pytest.mark.parametrize("failure", [False, True])
def test_sync_manager_exit_runs_inside_stream_execution_scope(
    failure: bool,
) -> None:
    active = ContextVar("active", default=False)
    exits: list[bool] = []
    error = RuntimeError("exit failed")

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class ScopedWrapper(_TestSyncStreamWrapper):
        def _execution_context(self) -> AbstractContextManager[None]:
            return scope()

    class ScopedManagerWrapper(SyncStreamManagerWrapper):
        def _wrap_stream(self, stream, invocation):
            return ScopedWrapper(stream, invocation=invocation)

    class Manager(_FakeSyncManager):
        def __exit__(self, exc_type, exc_val, exc_tb):
            # The SDK closes its stream here, so this is stream cleanup.
            exits.append(active.get())
            return super().__exit__(exc_type, exc_val, exc_tb)

    stream = _FakeSyncStream(chunks=["a"])
    manager = Manager(stream, exit_error=error if failure else None)
    wrapper = ScopedManagerWrapper(manager, _FakeInvocation)
    invocation = None

    with pytest.raises(RuntimeError) if failure else nullcontext():
        with wrapper as stream_wrapper:
            invocation = stream_wrapper._self_invocation
            assert not active.get()
            assert next(stream_wrapper) == "a"
            assert not active.get()

    assert exits == [True]
    assert not active.get()
    assert invocation is not None
    if failure:
        assert invocation.failures == [error]
        assert invocation.stop_count == 0
    else:
        assert invocation.failures == []
        assert invocation.stop_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_async_manager_exit_runs_inside_stream_execution_scope(
    failure: bool,
) -> None:
    active = ContextVar("active", default=False)
    exits: list[bool] = []
    error = RuntimeError("exit failed")

    @contextmanager
    def scope() -> Iterator[None]:
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)

    class ScopedWrapper(_TestAsyncStreamWrapper):
        def _execution_context(self) -> AbstractContextManager[None]:
            return scope()

    class ScopedManagerWrapper(AsyncStreamManagerWrapper):
        def _wrap_stream(self, stream, invocation):
            return ScopedWrapper(stream, invocation=invocation)

    class Manager(_FakeAsyncManager):
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            exits.append(active.get())
            return await super().__aexit__(exc_type, exc_val, exc_tb)

    stream = _FakeAsyncStream(chunks=["a"])
    manager = Manager(stream, exit_error=error if failure else None)
    wrapper = ScopedManagerWrapper(manager, _FakeInvocation)
    invocation = None

    with pytest.raises(RuntimeError) if failure else nullcontext():
        async with wrapper as stream_wrapper:
            invocation = stream_wrapper._self_invocation
            assert not active.get()
            assert await anext(stream_wrapper) == "a"
            assert not active.get()

    assert exits == [True]
    assert not active.get()
    assert invocation is not None
    if failure:
        assert invocation.failures == [error]
        assert invocation.stop_count == 0
    else:
        assert invocation.failures == []
        assert invocation.stop_count == 1


def test_default_execution_context_ignores_non_genai_invocation():
    class Bare:
        def _on_stream_chunk(self, chunk_at: float) -> None:
            pass

        def stop(self) -> None:
            pass

        def fail(self, error: Any) -> None:
            pass

    wrapper = _TestSyncStreamWrapper(iter(["a"]), Bare())
    assert list(wrapper) == ["a"]


def _suspended_tool_invocation():
    """A real invocation started under a caller span, then suspended as a stream wrapper expects."""
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(InMemorySpanExporter())
    )
    invocation = ToolInvocation(
        tracer=tracer_provider.get_tracer(__name__),
        instruments=_Instruments(MeterProvider().get_meter(__name__)),
        logger=MagicMock(),
        name="abandoned_tool",
    )
    invocation.suspend()
    return invocation


@pytest.mark.parametrize(
    "wrapper_cls", [_TestSyncStreamWrapper, SyncToolStreamWrapper]
)
def test_abandoned_sync_stream_finalizes_without_leaking_context(
    wrapper_cls,
):
    invocation = _suspended_tool_invocation()
    spans_at_finalize = []

    class _RecordingWrapper(wrapper_cls):
        def _on_stream_error(self, error):
            spans_at_finalize.append(get_current_span())
            super()._on_stream_error(error)

    wrapper = _RecordingWrapper(iter(["a", "b"]), invocation)
    with pytest.raises(RuntimeError):
        for _ in wrapper:
            raise RuntimeError("caller error")

    del wrapper
    gc.collect()

    assert len(spans_at_finalize) == 1
    assert spans_at_finalize[0] is not invocation.span
    assert get_current_span() is not invocation.span
    span = invocation.span
    assert span.end_time is not None
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "_OTHER"


@pytest.mark.parametrize(
    "wrapper_cls", [_TestAsyncStreamWrapper, AsyncToolStreamWrapper]
)
def test_abandoned_async_stream_finalizes_without_leaking_context(
    wrapper_cls,
):
    invocation = _suspended_tool_invocation()
    spans_at_finalize = []

    class _RecordingWrapper(wrapper_cls):
        def _on_stream_error(self, error):
            spans_at_finalize.append(get_current_span())
            super()._on_stream_error(error)

    async def chunks():
        yield "a"
        yield "b"

    async def exercise():
        wrapper = _RecordingWrapper(chunks(), invocation)
        with pytest.raises(RuntimeError):
            async for _ in wrapper:
                raise RuntimeError("caller error")

    asyncio.run(exercise())
    gc.collect()

    assert len(spans_at_finalize) == 1
    assert spans_at_finalize[0] is not invocation.span
    assert get_current_span() is not invocation.span
    span = invocation.span
    assert span.end_time is not None
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "_OTHER"


def test_default_execution_context_leaves_suppressed_inference_invocation_alone():
    """A nested inference invocation never attached itself, so reads don't activate it."""
    from opentelemetry.util.genai._inference_invocation import (  # pylint: disable=import-outside-toplevel
        SuppressedInferenceInvocation,
    )
    from opentelemetry.util.genai.handler import (  # pylint: disable=import-outside-toplevel
        TelemetryHandler,
    )

    handler = TelemetryHandler(tracer_provider=TracerProvider())
    outer = handler.inference("openai", request_model="model")
    try:
        inner = handler.inference("openai", request_model="model")
        assert isinstance(inner, SuppressedInferenceInvocation)
        inner.suspend()
        assert not inner._needs_activation

        wrapper = _TestSyncStreamWrapper(iter(["a"]), inner)
        assert list(wrapper) == ["a"]
        assert wrapper._self_finalized
        assert get_current_span() is outer.span
    finally:
        outer.stop()


def _parent_and_attached_invocation():
    """A caller span made current, then a real invocation started under it and left attached."""
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(InMemorySpanExporter())
    )
    parent = tracer_provider.get_tracer(__name__).start_span("caller")
    token = attach(set_span_in_context(parent))
    invocation = ToolInvocation(
        tracer=tracer_provider.get_tracer(__name__),
        instruments=_Instruments(MeterProvider().get_meter(__name__)),
        logger=MagicMock(),
        name="attached_tool",
    )
    assert get_current_span() is invocation.span
    return parent, token, invocation


@pytest.mark.parametrize("ending", ["exhaust", "error", "close"])
def test_default_execution_context_leaves_unsuspended_invocation_alone(ending):
    """An instrumentation that never calls suspend() must still end with the parent current."""
    parent, token, invocation = _parent_and_attached_invocation()
    try:

        def chunks():
            yield "a"
            if ending == "error":
                raise RuntimeError("boom")
            yield "b"

        wrapper = _TestSyncStreamWrapper(chunks(), invocation)
        if ending == "exhaust":
            assert list(wrapper) == ["a", "b"]
        elif ending == "error":
            with pytest.raises(RuntimeError):
                list(wrapper)
        else:
            assert next(iter(wrapper)) == "a"
            wrapper.close()
        assert wrapper._self_finalized
        assert get_current_span() is parent
    finally:
        detach(token)
        parent.end()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["exhaust", "error", "close"])
async def test_default_execution_context_leaves_unsuspended_invocation_alone_async(
    ending,
):
    parent, token, invocation = _parent_and_attached_invocation()
    try:

        async def chunks():
            yield "a"
            if ending == "error":
                raise RuntimeError("boom")
            yield "b"

        wrapper = _TestAsyncStreamWrapper(chunks(), invocation)
        if ending == "exhaust":
            assert [c async for c in wrapper] == ["a", "b"]
        elif ending == "error":
            with pytest.raises(RuntimeError):
                _ = [c async for c in wrapper]
        else:
            assert await wrapper.__anext__() == "a"
            await wrapper.aclose()
        assert wrapper._self_finalized
        assert get_current_span() is parent
    finally:
        detach(token)
        parent.end()


def test_default_execution_context_activates_suspended_invocation():
    parent, token, invocation = _parent_and_attached_invocation()
    try:
        invocation.suspend()
        assert get_current_span() is parent
        seen: list[Any] = []

        class Wrapper(_TestSyncStreamWrapper):
            def _process_chunk(self, chunk: Any) -> None:
                seen.append(get_current_span())
                super()._process_chunk(chunk)

        wrapper = Wrapper(iter(["a", "b"]), invocation)
        for _ in wrapper:
            assert get_current_span() is parent
        assert seen == [invocation.span, invocation.span]
        assert get_current_span() is parent
    finally:
        detach(token)
        parent.end()


def test_tool_stream_wrapper_records_no_chunk_timing_metrics():
    reader = InMemoryMetricReader()
    invocation = ToolInvocation(
        tracer=TracerProvider().get_tracer(__name__),
        instruments=_Instruments(
            MeterProvider(metric_readers=[reader]).get_meter(__name__)
        ),
        logger=MagicMock(),
        name="metrics_tool",
    )
    assert list(SyncToolStreamWrapper(iter(["a", "b"]), invocation)) == [
        "a",
        "b",
    ]

    names: set[str] = set()
    data = reader.get_metrics_data()
    for resource_metrics in data.resource_metrics if data else []:
        for scope_metrics in resource_metrics.scope_metrics:
            names.update(m.name for m in scope_metrics.metrics)
    assert names == {"gen_ai.execute_tool.duration"}


def test_tool_stream_wrapper_activates_unattached_tool_invocation():
    caller_span = get_current_span()
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    invocation = ToolInvocation(
        tracer=tracer_provider.get_tracer(__name__),
        instruments=_Instruments(MeterProvider().get_meter(__name__)),
        logger=MagicMock(),
        name="detached_tool",
        _attach_to_context=False,
    )
    assert get_current_span() is caller_span
    inside: list[Any] = []

    def tool_body():
        inside.append(get_current_span())
        yield "a"

    assert list(SyncToolStreamWrapper(tool_body(), invocation)) == ["a"]
    assert inside == [invocation.span]
    assert get_current_span() is caller_span
    assert len(span_exporter.get_finished_spans()) == 1


def test_missing_wrapt_raises_helpful_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util  # pylint: disable=import-outside-toplevel
    import sys  # pylint: disable=import-outside-toplevel

    import opentelemetry.util.genai.stream as mod  # pylint: disable=import-outside-toplevel

    monkeypatch.setitem(sys.modules, "wrapt", None)
    spec = importlib.util.spec_from_file_location(
        "_test_stream_no_wrapt", mod.__file__
    )
    assert spec is not None and spec.loader is not None
    fresh_module = importlib.util.module_from_spec(spec)
    with pytest.raises(
        ImportError,
        match=r"opentelemetry\.util\.genai\.stream requires the 'wrapt' extra",
    ):
        spec.loader.exec_module(fresh_module)


def test_sync_stream_wrapper_finalize_on_close_binds_lifecycle_and_context():
    active = ContextVar("active", default=False)
    seen: list[bool] = []
    ends: list[bool] = []

    class Closable(_FakeClosable):
        def close(self):
            seen.append(active.get())
            super().close()

    class Stream:
        def __init__(self, response):
            self.response = response

        def __iter__(self):
            return iter(())

        def close(self):
            pass

    class Wrapper(SyncStreamWrapper[int]):
        @contextmanager
        def _execution_context(self) -> Iterator[None]:
            token = active.set(True)
            try:
                yield
            finally:
                active.reset(token)

        def _process_chunk(self, chunk: int) -> None:
            pass

        def _on_stream_end(self) -> None:
            ends.append(active.get())

        def _on_stream_error(self, error: BaseException) -> None:
            raise AssertionError(f"unexpected error: {error}")

        @property
        def response(self):
            return self._finalize_on_close(self._self_stream.response)

    closable = Closable()
    wrapper = Wrapper(Stream(closable))
    assert wrapper.response.attribute == "passthrough"

    wrapper.response.close()
    wrapper.close()

    assert closable.close_count == 1
    assert seen == [True]
    assert ends == [True]
    assert not active.get()


@pytest.mark.asyncio
async def test_async_stream_wrapper_finalize_on_aclose_binds_lifecycle_and_context():
    active = ContextVar("active", default=False)
    seen: list[bool] = []
    ends: list[bool] = []

    class Closable(_FakeClosable):
        async def aclose(self):
            seen.append(active.get())
            await super().aclose()

    class Stream:
        def __init__(self, response):
            self.response = response

        async def __aiter__(self):
            if False:
                yield 0

        async def aclose(self):
            pass

    class Wrapper(AsyncStreamWrapper[int]):
        @contextmanager
        def _execution_context(self) -> Iterator[None]:
            token = active.set(True)
            try:
                yield
            finally:
                active.reset(token)

        def _process_chunk(self, chunk: int) -> None:
            pass

        def _on_stream_end(self) -> None:
            ends.append(active.get())

        def _on_stream_error(self, error: BaseException) -> None:
            raise AssertionError(f"unexpected error: {error}")

        @property
        def response(self):
            return self._finalize_on_aclose(self._self_stream.response)

    closable = Closable()
    wrapper = Wrapper(Stream(closable))
    assert wrapper.response.attribute == "passthrough"

    await wrapper.response.aclose()
    await wrapper.aclose()

    assert closable.close_count == 1
    assert seen == [True]
    assert ends == [True]
    assert not active.get()


class _ResponseStream:
    def __init__(self, response):
        self.response = response

    def __iter__(self):
        return iter(())

    async def __aiter__(self):
        if False:
            yield 0

    def close(self):
        pass


def test_sync_stream_wrapper_finalize_on_close_records_close_error():
    errors: list[BaseException] = []
    close_error = RuntimeError("close failed")

    class Wrapper(SyncStreamWrapper[int]):
        def _process_chunk(self, chunk: int) -> None:
            pass

        def _on_stream_end(self) -> None:
            raise AssertionError("unexpected success")

        def _on_stream_error(self, error: BaseException) -> None:
            errors.append(error)

    wrapper = Wrapper(_ResponseStream(_FakeClosable(close_error)))
    response = wrapper._finalize_on_close(wrapper._self_stream.response)

    with pytest.raises(RuntimeError) as raised:
        response.close()

    assert raised.value is close_error
    assert errors == [close_error]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "close_error", [RuntimeError("close failed"), asyncio.CancelledError()]
)
async def test_async_stream_wrapper_finalize_on_aclose_records_close_error(
    close_error: BaseException,
):
    errors: list[BaseException] = []

    class Wrapper(AsyncStreamWrapper[int]):
        def _process_chunk(self, chunk: int) -> None:
            pass

        def _on_stream_end(self) -> None:
            raise AssertionError("unexpected success")

        def _on_stream_error(self, error: BaseException) -> None:
            errors.append(error)

    wrapper = Wrapper(_ResponseStream(_FakeClosable(close_error)))
    response = wrapper._finalize_on_aclose(wrapper._self_stream.response)

    with pytest.raises(type(close_error)) as raised:
        await response.aclose()

    assert raised.value is close_error
    assert errors == [close_error]
