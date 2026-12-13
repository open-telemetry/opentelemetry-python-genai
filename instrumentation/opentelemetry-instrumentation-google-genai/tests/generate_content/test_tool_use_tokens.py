# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import Any

import httpx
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
    def respond(_request: httpx.Request) -> httpx.Response:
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
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_body(chunks),
            )
        return httpx.Response(200, json=_generate_content_payload())

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        if asynchronous:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as transport:
                with Client(
                    api_key="test-key",
                    vertexai=False,
                    http_options=types.HttpOptions(
                        httpx_async_client=transport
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
                transport=httpx.MockTransport(respond)
            ) as transport:
                with Client(
                    api_key="test-key",
                    vertexai=False,
                    http_options=types.HttpOptions(httpx_client=transport),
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
