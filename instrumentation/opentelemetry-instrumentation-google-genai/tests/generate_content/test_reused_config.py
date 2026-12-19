# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator, Iterator

import pytest
from google.genai import Client, types
from google.genai.models import AsyncModels, Models

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def _make_turn_responses() -> list[types.GenerateContentResponse]:
    return [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="get_weather",
                                    args={"city": "Pune"},
                                )
                            )
                        ],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="sunny")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]


def test_reused_config_tools_not_rewrapped_sync(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    turn = {"n": 0}

    def fake_generate_content(
        self: Models, *, model: str, contents: object, config: object = None
    ) -> types.GenerateContentResponse:
        responses = _make_turn_responses()
        resp = responses[turn["n"] % 2]
        turn["n"] += 1
        return resp

    monkeypatch.setattr(Models, "_generate_content", fake_generate_content)

    def get_weather(city: str) -> str:
        """Get weather."""
        return f"sunny in {city}"

    config = types.GenerateContentConfig(tools=[get_weather])
    client = Client(api_key="test-key")

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        for _ in range(3):
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents="weather?",
                config=config,
            )
            assert response.text == "sunny"
            assert config.tools is not None
            assert config.tools[0] is get_weather

    spans = span_exporter.get_finished_spans()
    tool_spans = [s for s in spans if s.name == "execute_tool get_weather"]
    assert len(tool_spans) == 3

    span_exporter.clear()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="weather?",
        config=config,
    )
    assert response.text == "sunny"
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_reused_config_tools_not_rewrapped_async(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    turn = {"n": 0}

    async def fake_generate_content(
        self: AsyncModels,
        *,
        model: str,
        contents: object,
        config: object = None,
    ) -> types.GenerateContentResponse:
        responses = _make_turn_responses()
        resp = responses[turn["n"] % 2]
        turn["n"] += 1
        return resp

    monkeypatch.setattr(
        AsyncModels, "_generate_content", fake_generate_content
    )

    async def get_weather(city: str) -> str:
        """Get weather."""
        return f"sunny in {city}"

    config = types.GenerateContentConfig(tools=[get_weather])
    client = Client(api_key="test-key")

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        for _ in range(3):
            response = await client.aio.models.generate_content(
                model="gemini-2.5-flash",
                contents="weather?",
                config=config,
            )
            assert response.text == "sunny"
            assert config.tools is not None
            assert config.tools[0] is get_weather

    spans = span_exporter.get_finished_spans()
    tool_spans = [s for s in spans if s.name == "execute_tool get_weather"]
    assert len(tool_spans) == 3

    span_exporter.clear()
    response = await client.aio.models.generate_content(
        model="gemini-2.5-flash",
        contents="weather?",
        config=config,
    )
    assert response.text == "sunny"
    assert span_exporter.get_finished_spans() == ()


def test_reused_config_tools_not_rewrapped_stream_sync(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    turn = {"n": 0}

    def fake_generate_content_stream(
        self: Models, *, model: str, contents: object, config: object = None
    ) -> Iterator[types.GenerateContentResponse]:
        responses = _make_turn_responses()
        resp = responses[turn["n"] % 2]
        turn["n"] += 1
        yield resp

    monkeypatch.setattr(
        Models, "_generate_content_stream", fake_generate_content_stream
    )

    def get_weather(city: str) -> str:
        """Get weather."""
        return f"sunny in {city}"

    config = types.GenerateContentConfig(tools=[get_weather])
    client = Client(api_key="test-key")

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        for i in range(3):
            stream = client.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents="weather?",
                config=config,
            )
            if i == 1:
                stream.close()
            else:
                chunks = list(stream)
                assert chunks[-1].text == "sunny"
            assert config.tools is not None
            assert config.tools[0] is get_weather

    spans = span_exporter.get_finished_spans()
    tool_spans = [s for s in spans if s.name == "execute_tool get_weather"]
    assert len(tool_spans) == 2

    span_exporter.clear()
    chunks = list(
        client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents="weather?",
            config=config,
        )
    )
    assert chunks[-1].text == "sunny"
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_reused_config_tools_not_rewrapped_stream_async(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    turn = {"n": 0}

    async def fake_generate_content_stream(
        self: AsyncModels,
        *,
        model: str,
        contents: object,
        config: object = None,
    ) -> AsyncIterator[types.GenerateContentResponse]:
        async def _iter() -> AsyncIterator[types.GenerateContentResponse]:
            responses = _make_turn_responses()
            resp = responses[turn["n"] % 2]
            turn["n"] += 1
            yield resp

        return _iter()

    monkeypatch.setattr(
        AsyncModels,
        "_generate_content_stream",
        fake_generate_content_stream,
    )

    async def get_weather(city: str) -> str:
        """Get weather."""
        return f"sunny in {city}"

    config = types.GenerateContentConfig(tools=[get_weather])
    client = Client(api_key="test-key")

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        for i in range(3):
            stream = await client.aio.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents="weather?",
                config=config,
            )
            if i == 1:
                await stream.aclose()
            else:
                chunks = [chunk async for chunk in stream]
                assert chunks[-1].text == "sunny"
            assert config.tools is not None
            assert config.tools[0] is get_weather

    spans = span_exporter.get_finished_spans()
    tool_spans = [s for s in spans if s.name == "execute_tool get_weather"]
    assert len(tool_spans) == 2

    span_exporter.clear()
    stream = await client.aio.models.generate_content_stream(
        model="gemini-2.5-flash",
        contents="weather?",
        config=config,
    )
    chunks = [chunk async for chunk in stream]
    assert chunks[-1].text == "sunny"
    assert span_exporter.get_finished_spans() == ()
