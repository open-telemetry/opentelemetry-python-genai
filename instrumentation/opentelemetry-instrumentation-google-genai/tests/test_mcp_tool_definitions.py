# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai import Client
from google.genai.models import AsyncModels
from google.genai.types import GenerateContentConfig, GenerateContentResponse

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
    generate_content,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import FunctionToolDefinition


class _FakeMcpTool:
    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {"type": "object"},
        }


class _FakeMcpClientSession:
    def __init__(
        self,
        *,
        side_effect: Exception | None = None,
        tools: list[_FakeMcpTool] | None = None,
    ) -> None:
        if side_effect is not None:
            self.list_tools = AsyncMock(side_effect=side_effect)
        else:
            self.list_tools = AsyncMock(
                return_value=SimpleNamespace(tools=tools or [])
            )


async def _run_async_generate_content(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    session: _FakeMcpClientSession,
    *,
    stream: bool,
    content_capture: str,
    completion_hook: CompletionHook | None = None,
) -> None:
    monkeypatch.setattr(generate_content, "_is_mcp_imported", True)
    monkeypatch.setattr(
        generate_content, "McpClientSession", _FakeMcpClientSession
    )
    response = GenerateContentResponse()
    method_name = "generate_content_stream" if stream else "generate_content"
    inner_method = (
        generate_content._ASYNC_STREAM_MODEL_CALL_METHOD
        if stream
        else generate_content._ASYNC_MODEL_CALL_METHOD
    )

    async def _stream():
        yield response

    if stream and not generate_content._ASYNC_STREAM_INNER_IS_COROUTINE:

        @wraps(getattr(AsyncModels, inner_method))
        def call_gen(*args: object, **kwargs: object) -> object:
            return _stream()

        monkeypatch.setattr(AsyncModels, inner_method, call_gen)
    else:

        @wraps(getattr(AsyncModels, inner_method))
        async def call(*args: object, **kwargs: object) -> object:
            return _stream() if stream else response

        monkeypatch.setattr(AsyncModels, inner_method, call)
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=content_capture,
        completion_hook=completion_hook,
    ):
        models = Client(api_key="test-key").aio.models
        result = await getattr(models, method_name)(
            model="gemini-2.5-flash",
            contents="Hello",
            config=GenerateContentConfig.model_construct(tools=[session]),
        )
        if stream:
            assert [chunk async for chunk in result] == [response]
        else:
            assert result is response


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_mcp_list_tools_failure_does_not_fail_the_call(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    stream: bool,
) -> None:
    session = _FakeMcpClientSession(side_effect=RuntimeError("boom"))
    await _run_async_generate_content(
        monkeypatch,
        tracer_provider,
        meter_provider,
        logger_provider,
        session,
        stream=stream,
        content_capture="SPAN_ONLY",
    )

    session.list_tools.assert_awaited_once()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.is_ok
    assert "gen_ai.tool.definitions" not in (span.attributes or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_mcp_list_tools_not_called_when_content_capture_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    stream: bool,
) -> None:
    session = _FakeMcpClientSession(
        tools=[_FakeMcpTool("get_weather", "Get the weather")]
    )
    await _run_async_generate_content(
        monkeypatch,
        tracer_provider,
        meter_provider,
        logger_provider,
        session,
        stream=stream,
        content_capture="NO_CONTENT",
    )

    session.list_tools.assert_not_awaited()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.is_ok
    assert "gen_ai.tool.definitions" not in (span.attributes or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_mcp_list_tools_called_for_completion_hook_in_no_content_mode(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    stream: bool,
) -> None:
    session = _FakeMcpClientSession(
        tools=[_FakeMcpTool("get_weather", "Get the weather")]
    )
    hook = Mock(spec=CompletionHook)
    await _run_async_generate_content(
        monkeypatch,
        tracer_provider,
        meter_provider,
        logger_provider,
        session,
        stream=stream,
        content_capture="NO_CONTENT",
        completion_hook=hook,
    )

    session.list_tools.assert_awaited_once()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.is_ok
    assert "gen_ai.tool.definitions" not in (span.attributes or {})
    hook.on_completion.assert_called_once()
    assert hook.on_completion.call_args.kwargs["tool_definitions"] == [
        FunctionToolDefinition(
            name="get_weather",
            description="Get the weather",
            parameters={"type": "object"},
        )
    ]
