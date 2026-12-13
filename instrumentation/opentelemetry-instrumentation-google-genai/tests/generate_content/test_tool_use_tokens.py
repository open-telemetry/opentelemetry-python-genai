# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from google.genai import Client, types
from google.genai.models import Models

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


def test_generate_content_includes_tool_use_prompt_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    def fake_generate_content(
        self: Models, *, model: str, contents: object, config: object = None
    ) -> types.GenerateContentResponse:
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="done")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100,
                tool_use_prompt_token_count=420,
                candidates_token_count=200,
                thoughts_token_count=41,
                total_token_count=761,
                prompt_tokens_details=[
                    types.ModalityTokenCount(
                        modality=types.MediaModality.TEXT,
                        token_count=100,
                    )
                ],
                tool_use_prompt_tokens_details=[
                    types.ModalityTokenCount(
                        modality=types.MediaModality.TEXT,
                        token_count=420,
                    )
                ],
            ),
        )

    monkeypatch.setattr(Models, "_generate_content", fake_generate_content)

    client = Client(api_key="test-key")
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        client.models.generate_content(
            model="gemini-2.5-flash",
            contents="run code",
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 520
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 241
