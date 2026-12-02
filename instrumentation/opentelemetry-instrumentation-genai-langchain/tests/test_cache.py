# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for skipping spans and metrics on LangChain client-side cache hits."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.caches import BaseCache, InMemoryCache
from langchain_core.callbacks import (
    AsyncCallbackHandler,
    BaseCallbackHandler,
    CallbackManager,
)
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from tests._api import FakeChatModel, invoke

from opentelemetry import context, trace
from opentelemetry.instrumentation.genai.langchain import (
    LangChainInstrumentor,
    _execution_context,
)
from opentelemetry.instrumentation.genai.langchain.callback_handler import (
    OpenTelemetryLangChainCallbackHandler,
)
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import (
    ReadableSpan,
    Span,
    SpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import ContentCapturingMode

_TIMEOUT = 5.0


class _CountingSpanProcessor(SpanProcessor):
    def __init__(self) -> None:
        self.started = 0
        self.ended = 0

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        self.started += 1

    def on_end(self, span: ReadableSpan) -> None:
        self.ended += 1


@pytest.fixture(autouse=True)
def _reset_global_llm_cache() -> Iterator[None]:
    previous = get_llm_cache()
    set_llm_cache(None)
    try:
        yield
    finally:
        set_llm_cache(previous)


@pytest.fixture(autouse=True)
def _no_detach_errors(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    yield
    assert not [
        record
        for phase in ("setup", "call", "teardown")
        for record in caplog.get_records(phase)
        if record.name == "opentelemetry.context" and record.levelno >= 40
    ]


def _active_handler() -> OpenTelemetryLangChainCallbackHandler:
    return next(
        handler
        for handler in CallbackManager.configure().handlers
        if isinstance(handler, OpenTelemetryLangChainCallbackHandler)
    )


def _assert_empty_invocations(
    handler: OpenTelemetryLangChainCallbackHandler | None = None,
) -> None:
    target = handler if handler is not None else _active_handler()
    assert target._invocation_manager._invocations == {}


def _make_model(
    *,
    cache: bool | BaseCache | None = None,
    count: int = 3,
    model_name: str = "test-model",
    error: Exception | None = None,
    chunks: list[ChatGenerationChunk] | None = None,
    stream_error: Exception | None = None,
) -> FakeChatModel:
    responses = [
        AIMessage(
            content=f"answer-{i}",
            id=f"resp-{i}",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )
        for i in range(count)
    ]
    return FakeChatModel(
        model_name=model_name,
        responses=responses,
        cache=cache,
        error=error,
        chunks=chunks,
        stream_error=stream_error,
    )


def _metrics_by_name(metric_reader: InMemoryMetricReader) -> dict[str, Any]:
    metrics_data = metric_reader.get_metrics_data()
    if metrics_data is None:
        return {}
    return {
        metric.name: metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


def _metric_totals(
    metric_reader: InMemoryMetricReader,
) -> tuple[int, int, float]:
    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name[
            gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION
        ].data.data_points
    )
    token_points = list(
        by_name[gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE].data.data_points
    )
    return (
        sum(p.count for p in duration_points),
        sum(p.count for p in token_points),
        sum(p.sum for p in token_points),
    )


def _assert_content_attributes(
    span: ReadableSpan,
    content_capture: ContentCapturingMode,
    *,
    expected_input: str,
    expected_output: str | None,
) -> None:
    assert span.attributes is not None
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert isinstance(input_messages, tuple)
        assert list(input_messages[0]["parts"]) == [
            {"type": "text", "content": expected_input}
        ]
        if expected_output is not None:
            output_messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
            assert isinstance(output_messages, tuple)
            assert list(output_messages[0]["parts"]) == [
                {"type": "text", "content": expected_output}
            ]
        else:
            assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_global_llm_cache_hit_skips_span_and_metrics(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    log_exporter: InMemoryLogRecordExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        before = context.get_current()
        model = _make_model()
        first = await invoke(model, "hello", asynchronous)
        second = await invoke(model, "hello", asynchronous)
        third = await invoke(model, "world", asynchronous)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert first.content == "answer-0"
    assert second.content == "answer-0"
    assert third.content == "answer-1"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert counter.started == 2
    assert counter.ended == 2
    for span, prompt_text, answer_text in zip(
        spans, ("hello", "world"), ("answer-0", "answer-1"), strict=True
    ):
        assert span.name == "chat test-model"
        assert span.attributes is not None
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
        _assert_content_attributes(
            span,
            content_capture,
            expected_input=prompt_text,
            expected_output=answer_text,
        )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    for log in logs:
        log_attrs = log.log_record.attributes or {}
        assert GenAI.GEN_AI_INPUT_MESSAGES not in log_attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in log_attrs
    duration_count, token_count, token_sum = _metric_totals(metric_reader)
    assert duration_count == 2
    assert token_count == 4
    assert token_sum == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_per_model_cache_hit_skips_span_and_metrics(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
) -> None:
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        model = _make_model(cache=InMemoryCache())
        first = await invoke(model, "cached question", asynchronous)
        second = await invoke(model, "cached question", asynchronous)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert first.content == "answer-0"
    assert second.content == "answer-0"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert counter.started == 1
    assert counter.ended == 1

    duration_count, token_count, token_sum = _metric_totals(metric_reader)
    assert duration_count == 1
    assert token_count == 2
    assert token_sum == 15


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_cache_false_still_emits_spans_when_global_cache_set(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        model = _make_model(cache=False)
        first = await invoke(model, "same prompt", asynchronous)
        second = await invoke(model, "same prompt", asynchronous)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert first.content == "answer-0"
    assert second.content == "answer-1"
    assert len(span_exporter.get_finished_spans()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_mixed_batch_emits_span_only_for_cache_misses(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        model = _make_model(count=4)
        # Prime cache for "warm".
        await invoke(model, "warm", asynchronous)
        assert len(span_exporter.get_finished_spans()) == 1
        span_exporter.clear()

        batch = [
            [HumanMessage(content="warm")],
            [HumanMessage(content="cold")],
        ]
        if asynchronous:
            result = await model.agenerate(batch)
        else:
            result = model.generate(batch)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert result.generations[0][0].text == "answer-0"
    assert result.generations[1][0].text == "answer-1"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert counter.started == 2
    assert counter.ended == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_cache_miss_attaches_inference_context_for_child_spans(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    set_llm_cache(InMemoryCache())

    class _ChildSpanChatModel(FakeChatModel):
        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            with tracer.start_as_current_span("downstream.http"):
                return super()._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        model = _ChildSpanChatModel(
            responses=[AIMessage(content="ok"), AIMessage(content="ok-2")]
        )
        await invoke(model, "first", asynchronous)
        await invoke(model, "first", asynchronous)
        assert context.get_current() is before
        _assert_empty_invocations()

    spans = span_exporter.get_finished_spans()
    chat_spans = [s for s in spans if s.name == "chat test-model"]
    child_spans = [s for s in spans if s.name == "downstream.http"]
    assert len(chat_spans) == 1
    assert len(child_spans) == 1
    assert child_spans[0].parent is not None
    assert child_spans[0].parent.span_id == chat_spans[0].context.span_id
    assert trace.get_current_span() is trace.INVALID_SPAN


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_cache_lookup_error_emits_no_span_and_cleans_up(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    class _BrokenCache(BaseCache):
        def lookup(self, prompt: str, llm_string: str) -> Any:
            raise RuntimeError("cache backend down")

        def update(
            self, prompt: str, llm_string: str, return_val: Any
        ) -> None:
            pass

        def clear(self, **kwargs: Any) -> None:
            pass

    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        model = _make_model(cache=_BrokenCache())
        with pytest.raises(RuntimeError, match="cache backend down"):
            await invoke(model, "hello", asynchronous)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert span_exporter.get_finished_spans() == ()
    assert counter.started == 0
    assert counter.ended == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_provider_error_on_cache_miss_finalizes_span_and_restores_context(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)
    provider_error = RuntimeError("provider unavailable")

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        before = context.get_current()
        model = _make_model(error=provider_error)
        with pytest.raises(RuntimeError) as raised:
            await invoke(model, "failing prompt", asynchronous)
        assert raised.value is provider_error
        assert context.get_current() is before
        _assert_empty_invocations()

    (span,) = span_exporter.get_finished_spans()
    assert counter.started == 1
    assert counter.ended == 1
    assert span.name == "chat test-model"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes[error_attributes.ERROR_TYPE] == "RuntimeError"
    _assert_content_attributes(
        span,
        content_capture,
        expected_input="failing prompt",
        expected_output=None,
    )
    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name[
            gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION
        ].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_streaming_generation_with_cache_skips_hit_and_records_miss(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)
    chunks = [
        ChatGenerationChunk(message=AIMessageChunk(content="hello ")),
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="world",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            ),
            generation_info={"finish_reason": "stop"},
        ),
    ]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        before = context.get_current()
        model = _make_model(chunks=chunks)
        if asynchronous:
            first = await model.ainvoke("stream me", stream=True)
            second = await model.ainvoke("stream me", stream=True)
        else:
            first = model.invoke("stream me", stream=True)
            second = model.invoke("stream me", stream=True)
        assert context.get_current() is before
        _assert_empty_invocations()

    assert first.content == "hello world"
    assert second.content == "hello world"

    (span,) = span_exporter.get_finished_spans()
    assert counter.started == 1
    assert counter.ended == 1
    assert span.name == "chat test-model"
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True
    ttfc = span.attributes[GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK]
    assert isinstance(ttfc, float)
    assert ttfc >= 0.0
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    _assert_content_attributes(
        span,
        content_capture,
        expected_input="stream me",
        expected_output="hello world",
    )

    duration_count, token_count, token_sum = _metric_totals(metric_reader)
    assert duration_count == 1
    assert token_count == 2
    assert token_sum == 15
    by_name = _metrics_by_name(metric_reader)
    ttfc_points = list(
        by_name[
            gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
        ].data.data_points
    )
    assert sum(p.count for p in ttfc_points) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_streaming_error_on_cache_miss_finalizes_span_and_restores_context(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)
    stream_error = ConnectionError("stream interrupted")
    chunks = [ChatGenerationChunk(message=AIMessageChunk(content="partial"))]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        before = context.get_current()
        model = _make_model(chunks=chunks, stream_error=stream_error)
        with pytest.raises(ConnectionError) as raised:
            if asynchronous:
                await model.ainvoke("stream fail", stream=True)
            else:
                model.invoke("stream fail", stream=True)
        assert raised.value is stream_error
        assert context.get_current() is before
        _assert_empty_invocations()

    (span,) = span_exporter.get_finished_spans()
    assert counter.started == 1
    assert counter.ended == 1
    assert span.name == "chat test-model"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[error_attributes.ERROR_TYPE] == "ConnectionError"
    _assert_content_attributes(
        span,
        content_capture,
        expected_input="stream fail",
        expected_output=None,
    )
    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name[
            gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION
        ].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1


@pytest.mark.asyncio
async def test_async_cancellation_after_cache_miss_finalizes_span_and_restores_context(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)
    in_generate = asyncio.Event()
    span_was_active = False

    class _HangingChatModel(FakeChatModel):
        async def _agenerate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            nonlocal span_was_active
            span_was_active = trace.get_current_span().is_recording()
            in_generate.set()
            await asyncio.Event().wait()

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        before = context.get_current()
        model = _HangingChatModel(responses=[AIMessage(content="unused")])
        task = asyncio.create_task(model.ainvoke("cancel me"))
        await asyncio.wait_for(in_generate.wait(), _TIMEOUT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _TIMEOUT)
        assert task.cancelled()
        assert context.get_current() is before
        _assert_empty_invocations()

    assert span_was_active
    (span,) = span_exporter.get_finished_spans()
    assert counter.started == 1
    assert counter.ended == 1
    assert span.name == "chat test-model"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    _assert_content_attributes(
        span,
        content_capture,
        expected_input="cancel me",
        expected_output=None,
    )
    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name[
            gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION
        ].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("hook", ["on_chat_model_start", "on_llm_end"])
async def test_nested_stream_in_generate_callback_emits_telemetry(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    hook: str,
) -> None:
    set_llm_cache(InMemoryCache())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    nested_chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="nested-reply",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            ),
            generation_info={"finish_reason": "stop"},
        )
    ]
    nested_model = _make_model(model_name="nested-model", chunks=nested_chunks)
    nested_outputs: list[str] = []

    class _SyncNestedStreamCallback(BaseCallbackHandler):
        def __init__(self) -> None:
            self._running = False

        def _trigger(self) -> None:
            if self._running:
                return
            self._running = True
            try:
                parts = [
                    str(chunk.content)
                    for chunk in nested_model.stream("nested prompt")
                ]
                nested_outputs.append("".join(parts))
            finally:
                self._running = False

        def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
            if hook == "on_chat_model_start":
                self._trigger()

        def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
            if hook == "on_llm_end":
                self._trigger()

    class _AsyncNestedStreamCallback(AsyncCallbackHandler):
        def __init__(self) -> None:
            self._running = False

        async def _trigger(self) -> None:
            if self._running:
                return
            self._running = True
            try:
                parts = [
                    str(chunk.content)
                    async for chunk in nested_model.astream("nested prompt")
                ]
                nested_outputs.append("".join(parts))
            finally:
                self._running = False

        async def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
            if hook == "on_chat_model_start":
                await self._trigger()

        async def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
            if hook == "on_llm_end":
                await self._trigger()

    callback: BaseCallbackHandler = (
        _AsyncNestedStreamCallback()
        if asynchronous
        else _SyncNestedStreamCallback()
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        before = context.get_current()
        outer_model = _make_model(model_name="outer-model")
        first = await invoke(
            outer_model,
            "outer prompt",
            asynchronous,
            config={"callbacks": [callback]},
        )
        second = await invoke(
            outer_model,
            "outer prompt",
            asynchronous,
            config={"callbacks": [callback]},
        )
        assert context.get_current() is before
        _assert_empty_invocations()

    assert first.content == "answer-0"
    assert second.content == "answer-0"
    assert nested_outputs == ["nested-reply", "nested-reply"]

    spans = span_exporter.get_finished_spans()
    outer_spans = [s for s in spans if s.name == "chat outer-model"]
    nested_spans = [s for s in spans if s.name == "chat nested-model"]
    assert len(spans) == 3
    assert len(outer_spans) == 1
    assert len(nested_spans) == 2
    assert counter.started == 3
    assert counter.ended == 3
    for nested_span in nested_spans:
        assert nested_span.attributes is not None
        assert nested_span.attributes[GenAI.GEN_AI_REQUEST_STREAM] is True

    duration_count, token_count, token_sum = _metric_totals(metric_reader)
    assert duration_count == 3
    assert token_count == 6
    assert token_sum == 45


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_explicit_callback_handler_emits_telemetry_on_cache_miss_when_instrumented(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    set_llm_cache(InMemoryCache())
    explicit_exporter = InMemorySpanExporter()
    explicit_tracer_provider = TracerProvider()
    explicit_tracer_provider.add_span_processor(
        SimpleSpanProcessor(explicit_exporter)
    )
    explicit_metric_reader = InMemoryMetricReader()
    explicit_meter_provider = MeterProvider(
        metric_readers=[explicit_metric_reader]
    )

    try:
        explicit_telemetry = TelemetryHandler(
            tracer_provider=explicit_tracer_provider,
            meter_provider=explicit_meter_provider,
            logger_provider=logger_provider,
            content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
        )
        explicit_handler = OpenTelemetryLangChainCallbackHandler(
            telemetry_handler=explicit_telemetry,
        )

        with instrument(
            LangChainInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            before = context.get_current()
            model = _make_model()
            result = await invoke(
                model,
                "explicit handler prompt",
                asynchronous,
                config={"callbacks": [explicit_handler]},
            )
            assert context.get_current() is before
            _assert_empty_invocations(explicit_handler)
            _assert_empty_invocations()

        assert result.content == "answer-0"
        assert span_exporter.get_finished_spans() == ()
        (span,) = explicit_exporter.get_finished_spans()
        assert span.name == "chat test-model"
        assert span.attributes is not None
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
        _assert_content_attributes(
            span,
            ContentCapturingMode.SPAN_ONLY,
            expected_input="explicit handler prompt",
            expected_output="answer-0",
        )
        duration_count, token_count, token_sum = _metric_totals(
            explicit_metric_reader
        )
        assert duration_count == 1
        assert token_count == 2
        assert token_sum == 15
    finally:
        explicit_tracer_provider.shutdown()
        explicit_meter_provider.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_uninstrument_race_with_first_cache_use_does_not_repatch(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
) -> None:
    class _RaceCache(BaseCache):
        def lookup(self, prompt: str, llm_string: str) -> Any:
            return None

        async def alookup(self, prompt: str, llm_string: str) -> Any:
            return None

        def update(
            self, prompt: str, llm_string: str, return_val: Any
        ) -> None:
            pass

        def clear(self, **kwargs: Any) -> None:
            pass

    original_lookup = _RaceCache.lookup
    original_alookup = _RaceCache.alookup
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    handler = _active_handler()
    real_defining_class = _execution_context._defining_class
    entered_patch_check = threading.Event()
    teardown_finished = threading.Event()

    def _raced_defining_class(cls: type[Any], method_name: str) -> type[Any]:
        owner = real_defining_class(cls, method_name)
        if cls is _RaceCache:
            if asynchronous:
                instrumentor.uninstrument()
            else:
                entered_patch_check.set()
                assert teardown_finished.wait(_TIMEOUT)
        return owner

    monkeypatch.setattr(
        _execution_context, "_defining_class", _raced_defining_class
    )

    try:
        before = context.get_current()
        model = _make_model(cache=_RaceCache())
        if asynchronous:
            result = await model.ainvoke("race")
        else:
            outcome: dict[str, Any] = {}

            def _run() -> None:
                try:
                    outcome["result"] = model.invoke("race")
                except (
                    BaseException
                ) as exc:  # pragma: no cover - surfaced below
                    outcome["error"] = exc

            worker = threading.Thread(target=_run)
            worker.start()
            try:
                assert entered_patch_check.wait(_TIMEOUT)
                instrumentor.uninstrument()
            finally:
                teardown_finished.set()
                worker.join(_TIMEOUT)
            assert not worker.is_alive()
            if "error" in outcome:
                raise outcome["error"]
            result = outcome["result"]
        assert context.get_current() is before
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    assert result.content == "answer-0"
    assert _RaceCache.lookup is original_lookup
    assert _RaceCache.alookup is original_alookup
    _assert_empty_invocations(handler)
    assert span_exporter.get_finished_spans() == ()
    assert counter.started == 0
    assert counter.ended == 0


def test_uninstrument_unwraps_cache_methods(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
) -> None:
    original_lookup = InMemoryCache.lookup
    original_alookup = BaseCache.alookup
    set_llm_cache(InMemoryCache())

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        model = _make_model()
        model.invoke("hello")
        assert InMemoryCache.lookup is not original_lookup
        _assert_empty_invocations()

    assert InMemoryCache.lookup is original_lookup
    assert BaseCache.alookup is original_alookup
