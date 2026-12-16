# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from google.genai import Client, types

from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument

try:
    import httpx
except ImportError:
    import httpx2 as httpx

_CONFORMANCE_CASSETTES_DIR = (
    Path(__file__).resolve().parent.parent / "cassettes"
)


def _generate_content_payload(
    *,
    prompt_tokens: int = 100,
    tool_use_tokens: int = 420,
    candidates_tokens: int = 200,
    thoughts_tokens: int = 41,
) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "done"}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "toolUsePromptTokenCount": tool_use_tokens,
            "candidatesTokenCount": candidates_tokens,
            "thoughtsTokenCount": thoughts_tokens,
            "totalTokenCount": (
                prompt_tokens
                + tool_use_tokens
                + candidates_tokens
                + thoughts_tokens
            ),
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": prompt_tokens}
            ],
            "toolUsePromptTokensDetails": [
                {"modality": "TEXT", "tokenCount": tool_use_tokens}
            ],
        },
    }


def _sse_body(chunks: list[dict[str, Any]]) -> bytes:
    return "".join(
        f"data: {json.dumps(chunk)}\n\n" for chunk in chunks
    ).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_generate_content_includes_tool_use_prompt_tokens(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
    streaming: bool,
) -> None:
    def respond() -> tuple[int, str, bytes]:
        if streaming:
            chunks = [
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "running"}],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 100,
                        "promptTokensDetails": [
                            {"modality": "TEXT", "tokenCount": 100}
                        ],
                    },
                },
                _generate_content_payload(),
            ]
            return 200, "text/event-stream", _sse_body(chunks)
        return (
            200,
            "application/json",
            json.dumps(_generate_content_payload()).encode(),
        )

    def _transport(request: httpx.Request) -> httpx.Response:
        status, content_type, body = respond()
        return httpx.Response(
            status, headers={"content-type": content_type}, content=body
        )

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        if asynchronous:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_transport)
            ) as async_http:
                with Client(
                    api_key="test-key",
                    vertexai=False,
                    http_options=types.HttpOptions(
                        httpx_async_client=async_http,
                    ),
                ) as client:
                    if streaming:
                        stream = (
                            await client.aio.models.generate_content_stream(
                                model="gemini-2.5-flash",
                                contents="run code",
                            )
                        )
                        async for _ in stream:
                            pass
                    else:
                        await client.aio.models.generate_content(
                            model="gemini-2.5-flash",
                            contents="run code",
                        )
        else:
            with httpx.Client(
                transport=httpx.MockTransport(_transport)
            ) as sync_http:
                with Client(
                    api_key="test-key",
                    vertexai=False,
                    http_options=types.HttpOptions(
                        httpx_client=sync_http,
                    ),
                ) as client:
                    if streaming:
                        for _ in client.models.generate_content_stream(
                            model="gemini-2.5-flash",
                            contents="run code",
                        ):
                            pass
                    else:
                        client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents="run code",
                        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 520
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 241
    assert attrs["gen_ai.usage.text.input_tokens"] == 520


def test_generate_content_server_tool_calling_cassette_tokens(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    vcr: Any,
) -> None:
    cassette = str(
        _CONFORMANCE_CASSETTES_DIR
        / "generate_content_server_tool_calling_conformance.yaml"
    )
    with (
        instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            content_capture="NO_CONTENT",
        ),
        vcr.use_cassette(cassette),
    ):
        client = Client(
            api_key=os.getenv("GOOGLE_API_KEY", "test_google_genai_api_key"),
            vertexai=False,
        )
        client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Run Python to print one.",
            config={"tools": [{"code_execution": {}}]},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 169
    assert attrs["gen_ai.usage.text.input_tokens"] == 169
