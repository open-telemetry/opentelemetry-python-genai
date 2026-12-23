# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from opentelemetry.instrumentation.genai.anthropic.wrappers import (
    AsyncMessagesStreamManagerWrapper,
    AsyncMessagesStreamWrapper,
    MessagesStreamManagerWrapper,
    MessagesStreamWrapper,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.iterator_capture import IteratorCapture


def _make_invocation():
    return SimpleNamespace(
        attributes={},
        request_model=None,
        finish_reasons=None,
        stop=lambda: None,
        fail=lambda error: None,
        _on_stream_chunk=lambda chunk_at: None,
        activate=nullcontext,
    )


def _make_stream_wrapper(stream, *, is_beta=False):
    return MessagesStreamWrapper(
        stream=stream,
        invocation=_make_invocation(),
        capture_content=False,
        is_beta=is_beta,
    )


def _make_async_stream_wrapper(stream):
    return AsyncMessagesStreamWrapper(
        stream=stream,
        invocation=_make_invocation(),
        capture_content=False,
    )


class _FakeSyncStream:
    def __init__(
        self,
        *,
        events=None,
        error=None,
        close_error=None,
        current_message_snapshot=None,
    ):
        self._events = list(events or [])
        self._error = error
        self._close_error = close_error
        self.current_message_snapshot = current_message_snapshot
        self.close_calls = 0
        self.response = _FakeSyncResponse()

    def __iter__(self):
        return self

    def __next__(self):
        if self._events:
            return self._events.pop(0)
        if self._error is not None:
            raise self._error
        raise StopIteration

    def close(self):
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error

    # Like the SDK's ``Stream``, closes on exit.
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class _FakeAsyncStream:
    def __init__(
        self,
        *,
        events=None,
        error=None,
        close_error=None,
        current_message_snapshot=None,
    ):
        self._events = list(events or [])
        self._error = error
        self._close_error = close_error
        self.current_message_snapshot = current_message_snapshot
        self.close_calls = 0
        self.final_message = SimpleNamespace(id="msg_final")
        self.response = _FakeAsyncResponse()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._events:
            return self._events.pop(0)
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration

    async def close(self):
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error

    # Like the SDK's ``AsyncStream``, closes on exit.
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def get_final_message(self):
        return self.final_message


class _FakeSyncManager:
    def __init__(
        self, stream, suppressed=False, enter_error=None, exit_error=None
    ):
        self._stream = stream
        self._suppressed = suppressed
        self._enter_error = enter_error
        self._exit_error = exit_error
        self.exit_args = None

    def __enter__(self):
        if self._enter_error is not None:
            raise self._enter_error
        return self._stream

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.exit_args = (exc_type, exc_val, exc_tb)
        if self._exit_error is not None:
            raise self._exit_error
        return self._suppressed


class _FakeAsyncManager:
    def __init__(
        self, stream, suppressed=False, enter_error=None, exit_error=None
    ):
        self._stream = stream
        self._suppressed = suppressed
        self._enter_error = enter_error
        self._exit_error = exit_error
        self.exit_args = None

    async def __aenter__(self):
        if self._enter_error is not None:
            raise self._enter_error
        return self._stream

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.exit_args = (exc_type, exc_val, exc_tb)
        if self._exit_error is not None:
            raise self._exit_error
        return self._suppressed


class _FakeSyncResponse:
    def __init__(self):
        self.request_id = "req_sync"
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


class _FakeAsyncResponse:
    def __init__(self):
        self.request_id = "req_async"
        self.close_calls = 0
        self.aclose_calls = 0

    def close(self):
        self.close_calls += 1

    async def aclose(self):
        self.aclose_calls += 1


@pytest.mark.parametrize(
    ("wrapper_type", "stream_type"),
    [
        (MessagesStreamWrapper, _FakeSyncStream),
        (AsyncMessagesStreamWrapper, _FakeAsyncStream),
    ],
)
def test_stream_wrapper_finalization_records_thinking_tokens(
    wrapper_type,
    stream_type,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        instrumentation_scope_name=(
            "opentelemetry.instrumentation.genai.anthropic"
        ),
    )
    invocation = handler.inference(
        provider="anthropic",
        request_model="claude-sonnet-5-5",
    )
    snapshot = SimpleNamespace(
        id="msg_stream",
        model="claude-sonnet-5-5",
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            output_tokens_details=SimpleNamespace(thinking_tokens=12),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )
    wrapper = wrapper_type(
        stream=stream_type(current_message_snapshot=snapshot),
        invocation=invocation,
        capture_content=False,
    )

    wrapper._stop()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[
            GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
        ]
        == 12
    )


def test_sync_stream_wrapper_exit_closes_without_exception():
    stream = _FakeSyncStream()
    wrapper = _make_stream_wrapper(stream)
    stopped = []

    wrapper._stop = lambda: stopped.append(True)

    result = wrapper.__exit__(None, None, None)

    assert result is False
    assert stream.close_calls == 1
    assert stopped == [True]


def test_sync_stream_wrapper_exit_fails_and_closes_on_exception():
    stream = _FakeSyncStream()
    wrapper = _make_stream_wrapper(stream)
    stopped = []
    failures = []

    wrapper._stop = lambda: stopped.append(True)
    wrapper._fail = failures.append

    error = ValueError("boom")
    result = wrapper.__exit__(ValueError, error, None)

    assert result is False
    assert stream.close_calls == 1
    assert not stopped
    assert failures == [error]


def test_sync_stream_wrapper_close_failure_fails_and_reraises():
    error = RuntimeError("close failed")
    stream = _FakeSyncStream(close_error=error)
    wrapper = _make_stream_wrapper(stream)
    stopped = []
    failures = []

    wrapper._stop = lambda: stopped.append(True)
    wrapper._fail = failures.append

    with pytest.raises(RuntimeError, match="close failed"):
        wrapper.close()

    assert stream.close_calls == 1
    assert failures == [error]
    assert not stopped


def test_sync_stream_wrapper_processes_events_and_stops_on_completion():
    event = SimpleNamespace(type="message_start")
    stream = _FakeSyncStream(events=[event])
    wrapper = _make_stream_wrapper(stream)
    processed = []
    stopped = []

    wrapper._process_chunk = processed.append
    wrapper._stop = lambda: stopped.append(True)

    result = next(wrapper)

    assert result is event
    assert processed == [event]

    with pytest.raises(StopIteration):
        next(wrapper)

    assert stopped == [True]


def test_sync_stream_wrapper_uses_current_message_snapshot():
    event = SimpleNamespace(type="message_delta")
    snapshot = SimpleNamespace(id="msg_sync")
    stream = _FakeSyncStream(
        events=[event],
        current_message_snapshot=snapshot,
    )
    wrapper = _make_stream_wrapper(stream)

    result = next(wrapper)

    assert result is event
    assert wrapper._self_message is snapshot


def test_sync_stream_wrapper_fails_and_reraises_stream_errors():
    error = ValueError("boom")
    stream = _FakeSyncStream(error=error)
    wrapper = _make_stream_wrapper(stream)
    failures = []

    wrapper._fail = failures.append

    with pytest.raises(ValueError, match="boom"):
        next(wrapper)

    assert failures == [error]


def test_sync_stream_wrapper_getattr_passthrough():
    stream = _FakeSyncStream()
    wrapper = _make_stream_wrapper(stream)

    assert wrapper.response.request_id == "req_sync"


def test_sync_stream_response_close_finalizes_wrapper():
    stream = _FakeSyncStream()
    wrapper = _make_stream_wrapper(stream)
    stopped = []

    wrapper._stop = lambda: stopped.append(True)

    wrapper.response.close()

    assert stream.response.close_calls == 1
    assert stopped == [True]


def test_sync_manager_enter_constructs_stream_wrapper():
    stream = _FakeSyncStream()
    wrapper = MessagesStreamManagerWrapper(
        manager=_FakeSyncManager(stream=stream),
        invocation_factory=_make_invocation,
        capture_content=False,
        messages_capture=IteratorCapture.from_property(
            {}, "messages", enabled=False
        ),
        system_capture=IteratorCapture.from_property(
            {}, "system", enabled=False
        ),
        tools_capture=IteratorCapture.from_property(
            {}, "tools", enabled=False
        ),
    )

    with wrapper as result:
        assert isinstance(result, MessagesStreamWrapper)
        assert result.stream is stream


def test_sync_manager_does_not_create_invocation_until_enter():
    stream = _FakeSyncStream()
    factory_calls = []
    wrapper = MessagesStreamManagerWrapper(
        manager=_FakeSyncManager(stream=stream),
        invocation_factory=lambda: (
            factory_calls.append(True) or _make_invocation()
        ),
        capture_content=False,
        messages_capture=IteratorCapture.from_property(
            {}, "messages", enabled=False
        ),
        system_capture=IteratorCapture.from_property(
            {}, "system", enabled=False
        ),
        tools_capture=IteratorCapture.from_property(
            {}, "tools", enabled=False
        ),
    )

    assert not factory_calls

    with wrapper:
        pass

    assert factory_calls == [True]


@pytest.mark.asyncio
async def test_async_stream_wrapper_exit_closes_without_exception():
    stream = _FakeAsyncStream()
    wrapper = _make_async_stream_wrapper(stream)
    stopped = []

    wrapper._stop = lambda: stopped.append(True)

    result = await wrapper.__aexit__(None, None, None)

    assert result is False
    assert stream.close_calls == 1
    assert stopped == [True]


@pytest.mark.asyncio
async def test_async_stream_wrapper_exit_fails_and_closes_on_exception():
    stream = _FakeAsyncStream()
    wrapper = _make_async_stream_wrapper(stream)
    stopped = []
    failures = []

    wrapper._stop = lambda: stopped.append(True)
    wrapper._fail = failures.append

    error = ValueError("boom")
    result = await wrapper.__aexit__(ValueError, error, None)

    assert result is False
    assert stream.close_calls == 1
    assert not stopped
    assert failures == [error]


@pytest.mark.asyncio
async def test_async_stream_wrapper_close_uses_close_and_stops():
    stream = _FakeAsyncStream()
    wrapper = _make_async_stream_wrapper(stream)
    stopped = []

    wrapper._stop = lambda: stopped.append(True)

    await wrapper.close()

    assert stream.close_calls == 1
    assert stopped == [True]


@pytest.mark.asyncio
async def test_async_stream_wrapper_close_failure_fails_and_reraises():
    error = RuntimeError("close failed")
    stream = _FakeAsyncStream(close_error=error)
    wrapper = _make_async_stream_wrapper(stream)
    stopped = []
    failures = []

    wrapper._stop = lambda: stopped.append(True)
    wrapper._fail = failures.append

    with pytest.raises(RuntimeError, match="close failed"):
        await wrapper.close()

    assert stream.close_calls == 1
    assert failures == [error]
    assert not stopped


@pytest.mark.asyncio
async def test_async_stream_wrapper_processes_events_and_stops_on_completion():
    event = SimpleNamespace(type="message_start")
    stream = _FakeAsyncStream(events=[event])
    wrapper = _make_async_stream_wrapper(stream)
    processed = []
    stopped = []

    wrapper._process_chunk = processed.append
    wrapper._stop = lambda: stopped.append(True)

    result = await anext(wrapper)

    assert result is event
    assert processed == [event]

    with pytest.raises(StopAsyncIteration):
        await anext(wrapper)

    assert stopped == [True]


@pytest.mark.asyncio
async def test_async_stream_wrapper_uses_current_message_snapshot():
    event = SimpleNamespace(type="message_delta")
    snapshot = SimpleNamespace(id="msg_async")
    stream = _FakeAsyncStream(
        events=[event],
        current_message_snapshot=snapshot,
    )
    wrapper = _make_async_stream_wrapper(stream)

    result = await anext(wrapper)

    assert result is event
    assert wrapper._self_message is snapshot


@pytest.mark.asyncio
async def test_async_stream_wrapper_fails_and_reraises_stream_errors():
    error = ValueError("boom")
    stream = _FakeAsyncStream(error=error)
    wrapper = _make_async_stream_wrapper(stream)
    failures = []

    wrapper._fail = failures.append

    with pytest.raises(ValueError, match="boom"):
        await anext(wrapper)

    assert failures == [error]


@pytest.mark.asyncio
async def test_async_stream_wrapper_preserves_stream_helper_methods():
    stream = _FakeAsyncStream()
    wrapper = _make_async_stream_wrapper(stream)

    result = await wrapper.get_final_message()

    assert result is stream.final_message
    assert wrapper.response.request_id == "req_async"


@pytest.mark.asyncio
async def test_async_stream_response_aclose_finalizes_wrapper():
    stream = _FakeAsyncStream()
    wrapper = _make_async_stream_wrapper(stream)
    stopped = []

    wrapper._stop = lambda: stopped.append(True)

    await wrapper.response.aclose()

    assert stream.response.aclose_calls == 1
    assert stopped == [True]


@pytest.mark.asyncio
async def test_async_manager_enter_constructs_async_stream_wrapper():
    stream = _FakeAsyncStream()
    wrapper = AsyncMessagesStreamManagerWrapper(
        manager=_FakeAsyncManager(stream=stream),
        invocation_factory=_make_invocation,
        capture_content=False,
        messages_capture=IteratorCapture.from_property(
            {}, "messages", enabled=False
        ),
        system_capture=IteratorCapture.from_property(
            {}, "system", enabled=False
        ),
        tools_capture=IteratorCapture.from_property(
            {}, "tools", enabled=False
        ),
    )

    async with wrapper as result:
        assert isinstance(result, AsyncMessagesStreamWrapper)
        assert result.stream is stream


def test_stream_wrapper_accumulate_event_failure_logs_warning_and_disables(
    monkeypatch, caplog
):
    import logging

    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)

    calls = []

    def mock_accumulate(**kwargs):
        calls.append(kwargs)
        raise TypeError("Unexpected argument in new SDK version")

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeSyncStream(events=["chunk1", "chunk2"])
    wrapper = _make_stream_wrapper(stream)

    with caplog.at_level(logging.WARNING):
        list(wrapper)

    assert len(calls) == 1
    assert wrappers._accumulation_disabled is True
    assert (
        "Failed to accumulate streaming content; this Anthropic SDK version is not supported."
        in caplog.text
    )


def test_stream_wrapper_passes_json_bufs_when_supported(monkeypatch):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    monkeypatch.setattr(wrappers, "_accumulate_takes_json_bufs", True)

    captured_kwargs = []

    def mock_accumulate(**kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(
            model="claude-test",
            id="msg_1",
            usage=None,
            content=[],
            stop_reason=None,
        )

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeSyncStream(events=["chunk1"])
    wrapper = _make_stream_wrapper(stream)

    list(wrapper)

    assert len(captured_kwargs) == 1
    assert "json_bufs" in captured_kwargs[0]
    assert captured_kwargs[0]["json_bufs"] is wrapper._self_json_bufs


def test_stream_wrapper_does_not_pass_json_bufs_when_unsupported(monkeypatch):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    monkeypatch.setattr(wrappers, "_accumulate_takes_json_bufs", False)

    captured_kwargs = []

    def mock_accumulate(**kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(
            model="claude-test",
            id="msg_1",
            usage=None,
            content=[],
            stop_reason=None,
        )

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeSyncStream(events=["chunk1"])
    wrapper = _make_stream_wrapper(stream)

    list(wrapper)

    assert len(captured_kwargs) == 1
    assert "json_bufs" not in captured_kwargs[0]


def test_beta_accumulate_failure_disables_beta_and_falls_back_to_standard(
    monkeypatch,
):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    monkeypatch.setattr(wrappers, "_beta_accumulate_takes_json_bufs", True)
    monkeypatch.setattr(wrappers, "_beta_accumulate_accepts_headers", True)

    beta_calls = []
    standard_calls = []

    def mock_beta_accumulate(**kwargs):
        beta_calls.append(kwargs)
        raise TypeError("Unexpected beta event")

    def mock_accumulate(**kwargs):
        standard_calls.append(kwargs)
        return SimpleNamespace(
            model="claude-test",
            id="msg_1",
            usage=None,
            content=[],
            stop_reason=None,
        )

    monkeypatch.setattr(
        wrappers, "beta_accumulate_event", mock_beta_accumulate
    )
    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    wrapper = _make_stream_wrapper(
        _FakeSyncStream(events=["chunk1", "chunk2"]), is_beta=True
    )

    list(wrapper)

    assert len(beta_calls) == 1
    assert beta_calls[0]["json_bufs"] is wrapper._self_json_bufs
    assert "request_headers" in beta_calls[0]
    assert len(standard_calls) == 2
    assert wrapper._self_beta_accumulation_disabled


@pytest.mark.asyncio
async def test_async_stream_wrapper_accumulate_event_failure_logs_warning_and_disables(
    monkeypatch, caplog
):
    import logging

    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)

    calls = []

    def mock_accumulate(**kwargs):
        calls.append(kwargs)
        raise TypeError("Unexpected argument in new SDK version")

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeAsyncStream(events=["chunk1", "chunk2"])
    wrapper = _make_async_stream_wrapper(stream)

    with caplog.at_level(logging.WARNING):
        async for _ in wrapper:
            pass

    assert len(calls) == 1
    assert wrappers._accumulation_disabled is True
    assert (
        "Failed to accumulate streaming content; this Anthropic SDK version is not supported."
        in caplog.text
    )


def test_stream_wrapper_reraises_non_exception(monkeypatch):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)

    def mock_accumulate(**kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeSyncStream(events=["chunk1"])
    wrapper = _make_stream_wrapper(stream)

    with pytest.raises(KeyboardInterrupt):
        list(wrapper)

    assert wrappers._accumulation_disabled is True


@pytest.mark.asyncio
async def test_async_stream_wrapper_reraises_non_exception(monkeypatch):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)

    def mock_accumulate(**kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeAsyncStream(events=["chunk1"])
    wrapper = _make_async_stream_wrapper(stream)

    with pytest.raises(KeyboardInterrupt):
        async for _ in wrapper:
            pass

    assert wrappers._accumulation_disabled is True


@pytest.mark.asyncio
async def test_async_stream_wrapper_passes_json_bufs_when_supported(
    monkeypatch,
):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    monkeypatch.setattr(wrappers, "_accumulate_takes_json_bufs", True)

    captured_kwargs = []

    def mock_accumulate(**kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(
            model="claude-test",
            id="msg_1",
            usage=None,
            content=[],
            stop_reason=None,
        )

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeAsyncStream(events=["chunk1"])
    wrapper = _make_async_stream_wrapper(stream)

    async for _ in wrapper:
        pass

    assert len(captured_kwargs) == 1
    assert "json_bufs" in captured_kwargs[0]
    assert captured_kwargs[0]["json_bufs"] is wrapper._self_json_bufs


@pytest.mark.asyncio
async def test_async_stream_wrapper_does_not_pass_json_bufs_when_unsupported(
    monkeypatch,
):
    from opentelemetry.instrumentation.genai.anthropic import wrappers

    monkeypatch.setattr(wrappers, "_accumulation_disabled", False)
    monkeypatch.setattr(wrappers, "_accumulate_takes_json_bufs", False)

    captured_kwargs = []

    def mock_accumulate(**kwargs):
        captured_kwargs.append(kwargs)
        return SimpleNamespace(
            model="claude-test",
            id="msg_1",
            usage=None,
            content=[],
            stop_reason=None,
        )

    monkeypatch.setattr(wrappers, "accumulate_event", mock_accumulate)

    stream = _FakeAsyncStream(events=["chunk1"])
    wrapper = _make_async_stream_wrapper(stream)

    async for _ in wrapper:
        pass

    assert len(captured_kwargs) == 1
    assert "json_bufs" not in captured_kwargs[0]
