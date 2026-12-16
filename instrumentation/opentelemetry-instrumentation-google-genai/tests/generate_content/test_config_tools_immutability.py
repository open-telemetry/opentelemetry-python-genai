# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from functools import wraps
from typing import Any

import pytest
from google.genai import Client
from google.genai.models import AsyncModels, Models
from google.genai.types import GenerateContentConfig, GenerateContentResponse

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.test_util_genai.instrumentor import instrument


def _get_weather(city: str) -> str:
    """Return weather for a city."""
    return f"Sunny in {city}"


def test_sync_generate_content_does_not_mutate_config_tools(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    original = Models.generate_content

    @wraps(original)
    def fake_generate_content(
        self: object,
        *,
        model: str,
        contents: object,
        config: GenerateContentConfig | None = None,
        **kwargs: object,
    ) -> GenerateContentResponse:
        assert config is not None and config.tools
        tool = config.tools[0]
        assert callable(tool)
        tool("Paris")
        return GenerateContentResponse(candidates=[])

    monkeypatch.setattr(Models, "generate_content", fake_generate_content)

    config = GenerateContentConfig(tools=[_get_weather])
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        client = Client(api_key="test-key")
        client.models.generate_content(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )
        client.models.generate_content(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )

    assert config.tools == [_get_weather]
    assert config.tools[0] is _get_weather

    spans = span_exporter.get_finished_spans()
    tool_spans = [
        s
        for s in spans
        if s.attributes
        and s.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.EXECUTE_TOOL.value
    ]
    assert len(tool_spans) == 2
    for tool_span in tool_spans:
        assert tool_span.attributes is not None
        assert (
            tool_span.attributes[gen_ai_attributes.GEN_AI_TOOL_NAME]
            == "_get_weather"
        )

    # After uninstrument(), calling the tool on the reused config emits no spans.
    span_exporter.clear()
    assert config.tools[0]("Berlin") == "Sunny in Berlin"
    assert span_exporter.get_finished_spans() == ()


def test_sync_generate_content_stream_does_not_mutate_config_tools(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    original = Models.generate_content_stream

    @wraps(original)
    def fake_generate_content_stream(
        self: object,
        *,
        model: str,
        contents: object,
        config: GenerateContentConfig | None = None,
        **kwargs: object,
    ) -> Iterator[GenerateContentResponse]:
        assert config is not None and config.tools
        tool = config.tools[0]
        assert callable(tool)
        tool("Paris")
        return iter([GenerateContentResponse(candidates=[])])

    monkeypatch.setattr(
        Models, "generate_content_stream", fake_generate_content_stream
    )

    config = GenerateContentConfig(tools=[_get_weather])
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        client = Client(api_key="test-key")
        list(
            client.models.generate_content_stream(
                model="gemini-2.5-flash", contents="Weather?", config=config
            )
        )
        list(
            client.models.generate_content_stream(
                model="gemini-2.5-flash", contents="Weather?", config=config
            )
        )

    assert config.tools == [_get_weather]
    assert config.tools[0] is _get_weather

    tool_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes
        and s.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.EXECUTE_TOOL.value
    ]
    assert len(tool_spans) == 2


@pytest.mark.asyncio
async def test_async_generate_content_does_not_mutate_config_tools(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    original = AsyncModels.generate_content

    @wraps(original)
    async def fake_generate_content(
        self: object,
        *,
        model: str,
        contents: object,
        config: GenerateContentConfig | None = None,
        **kwargs: object,
    ) -> GenerateContentResponse:
        assert config is not None and config.tools
        tool = config.tools[0]
        assert callable(tool)
        tool("Paris")
        return GenerateContentResponse(candidates=[])

    monkeypatch.setattr(AsyncModels, "generate_content", fake_generate_content)

    config = GenerateContentConfig(tools=[_get_weather])
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        client = Client(api_key="test-key")
        await client.aio.models.generate_content(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )
        await client.aio.models.generate_content(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )

    assert config.tools == [_get_weather]
    assert config.tools[0] is _get_weather

    tool_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes
        and s.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.EXECUTE_TOOL.value
    ]
    assert len(tool_spans) == 2


@pytest.mark.asyncio
async def test_async_generate_content_stream_does_not_mutate_config_tools(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    original = AsyncModels.generate_content_stream

    async def _stream() -> AsyncIterator[GenerateContentResponse]:
        yield GenerateContentResponse(candidates=[])

    @wraps(original)
    async def fake_generate_content_stream(
        self: object,
        *,
        model: str,
        contents: object,
        config: GenerateContentConfig | None = None,
        **kwargs: object,
    ) -> Any:
        assert config is not None and config.tools
        tool = config.tools[0]
        assert callable(tool)
        tool("Paris")
        return _stream()

    monkeypatch.setattr(
        AsyncModels, "generate_content_stream", fake_generate_content_stream
    )

    config = GenerateContentConfig(tools=[_get_weather])
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        client = Client(api_key="test-key")
        stream1 = await client.aio.models.generate_content_stream(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )
        async for _ in stream1:
            pass
        stream2 = await client.aio.models.generate_content_stream(
            model="gemini-2.5-flash", contents="Weather?", config=config
        )
        async for _ in stream2:
            pass

    assert config.tools == [_get_weather]
    assert config.tools[0] is _get_weather

    tool_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes
        and s.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.EXECUTE_TOOL.value
    ]
    assert len(tool_spans) == 2
