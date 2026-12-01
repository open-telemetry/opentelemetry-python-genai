# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for skipping spans and metrics on LangChain client-side cache hits."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.caches import BaseCache, InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.messages import AIMessage, HumanMessage
from tests._api import FakeChatModel, invoke

from opentelemetry import trace
from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import (
    ReadableSpan,
    Span,
    SpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test_util_genai.instrumentor import instrument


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


def _make_model(
    *,
    cache: bool | BaseCache | None = None,
    count: int = 3,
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
    return FakeChatModel(responses=responses, cache=cache)


def _metric_totals(
    metric_reader: InMemoryMetricReader,
) -> tuple[int, int, float]:
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    by_name = {
        metric.name: metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }
    duration_points = list(
        by_name["gen_ai.client.operation.duration"].data.data_points
    )
    token_points = list(by_name["gen_ai.client.token.usage"].data.data_points)
    return (
        sum(p.count for p in duration_points),
        sum(p.count for p in token_points),
        sum(p.sum for p in token_points),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_global_llm_cache_hit_skips_span_and_metrics(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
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
        content_capture="SPAN_ONLY",
    ):
        model = _make_model()
        first = await invoke(model, "hello", asynchronous)
        second = await invoke(model, "hello", asynchronous)
        third = await invoke(model, "world", asynchronous)

    assert first.content == "answer-0"
    assert second.content == "answer-0"
    assert third.content == "answer-1"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert counter.started == 2
    assert counter.ended == 2
    for span in spans:
        assert span.name == "chat test-model"
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5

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
        model = _make_model(cache=InMemoryCache())
        first = await invoke(model, "cached question", asynchronous)
        second = await invoke(model, "cached question", asynchronous)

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
        model = _make_model(cache=False)
        first = await invoke(model, "same prompt", asynchronous)
        second = await invoke(model, "same prompt", asynchronous)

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
        model = _ChildSpanChatModel(
            responses=[AIMessage(content="ok"), AIMessage(content="ok-2")]
        )
        await invoke(model, "first", asynchronous)
        await invoke(model, "first", asynchronous)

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
        model = _make_model(cache=_BrokenCache())
        with pytest.raises(RuntimeError, match="cache backend down"):
            await invoke(model, "hello", asynchronous)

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

    assert InMemoryCache.lookup is original_lookup
    assert BaseCache.alookup is original_alookup
