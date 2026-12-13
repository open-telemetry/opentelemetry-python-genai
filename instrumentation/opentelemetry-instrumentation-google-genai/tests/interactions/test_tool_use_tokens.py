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
from opentelemetry.instrumentation.google_genai.interactions import (
    _HAS_INTERACTIONS,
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

if not _HAS_INTERACTIONS:
    pytest.skip("This SDK has no Interactions API", allow_module_level=True)

try:
    from google.genai.errors import ContinuationInterruptedError  # noqa: F401

    _HAS_CONTINUATION = True
except ImportError:
    _HAS_CONTINUATION = False


def _interaction_payload(
    *,
    interaction_id: str = "int-1",
    status: str = "completed",
    input_tokens: int = 100,
    tool_use_tokens: int = 420,
    output_tokens: int = 200,
    thought_tokens: int = 41,
    continuation_token: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": interaction_id,
        "status": status,
        "model": "gemini-2.5-flash",
        "object": "interaction",
        "outputs": [{"type": "text", "text": "done"}],
        "usage": {
            "total_input_tokens": input_tokens,
            "total_tool_use_tokens": tool_use_tokens,
            "total_output_tokens": output_tokens,
            "total_cached_tokens": 0,
            "total_thought_tokens": thought_tokens,
            "total_tokens": (
                input_tokens + tool_use_tokens + output_tokens + thought_tokens
            ),
            "input_tokens_by_modality": [
                {"modality": "text", "tokens": input_tokens}
            ],
            "tool_use_tokens_by_modality": [
                {"modality": "text", "tokens": tool_use_tokens}
            ],
            "output_tokens_by_modality": [
                {"modality": "text", "tokens": output_tokens}
            ],
        },
    }
    if continuation_token is not None:
        payload["continuation_token"] = continuation_token
    return payload


def _sse_interaction(interaction: dict[str, Any]) -> bytes:
    event = {
        "event_type": "interaction.completed",
        "interaction": interaction,
    }
    return (
        f"event: interaction.completed\ndata: {json.dumps(event)}\n\n".encode()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_interactions_create_includes_tool_use_tokens(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    asynchronous: bool,
    streaming: bool,
) -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        payload = _interaction_payload()
        if streaming:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_interaction(payload),
            )
        return httpx.Response(200, json=payload)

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
                        stream = await client.aio.interactions.create(
                            model="gemini-2.5-flash",
                            input="run code",
                            stream=True,
                        )
                        async for _ in stream:
                            pass
                    else:
                        await client.aio.interactions.create(
                            model="gemini-2.5-flash",
                            input="run code",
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
                        for _ in client.interactions.create(
                            model="gemini-2.5-flash",
                            input="run code",
                            stream=True,
                        ):
                            pass
                    else:
                        client.interactions.create(
                            model="gemini-2.5-flash",
                            input="run code",
                        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 520
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 200
    assert attrs[GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 41
    assert attrs["gen_ai.usage.text.input_tokens"] == 520


@pytest.mark.skipif(
    not _HAS_CONTINUATION,
    reason="Automatic continuation requires google-genai >= 2.34.0",
)
def test_interactions_continuation_sums_tool_use_tokens_across_hops(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    calls = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_interaction(
                    _interaction_payload(
                        interaction_id="hop-1",
                        status="requires_continuation",
                        continuation_token="token-1",
                        input_tokens=40,
                        tool_use_tokens=100,
                        output_tokens=20,
                        thought_tokens=5,
                    )
                ),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_interaction(
                _interaction_payload(
                    interaction_id="hop-2",
                    status="completed",
                    input_tokens=60,
                    tool_use_tokens=320,
                    output_tokens=180,
                    thought_tokens=36,
                )
            ),
        )

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
            with Client(
                api_key="test-key",
                vertexai=False,
                http_options=types.HttpOptions(httpx_client=transport),
            ) as client:
                for _ in client.interactions.create(
                    model="gemini-2.5-flash",
                    input="continue",
                    stream=True,
                ):
                    pass

    assert calls == 2
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 520
    assert attrs["gen_ai.usage.text.input_tokens"] == 520
