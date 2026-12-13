# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from opentelemetry.instrumentation.google_genai.interactions import _apply_usage
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.util.genai.handler import get_telemetry_handler


def test_interactions_apply_usage_includes_total_tool_use_tokens(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
) -> None:
    handler = get_telemetry_handler(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    usage = SimpleNamespace(
        total_input_tokens=100,
        total_tool_use_tokens=420,
        total_output_tokens=200,
        total_cached_tokens=0,
        total_thought_tokens=41,
        input_tokens_by_modality=[{"modality": "text", "tokens": 100}],
        tool_use_tokens_by_modality=[{"modality": "text", "tokens": 420}],
        output_tokens_by_modality=[{"modality": "text", "tokens": 200}],
        cached_tokens_by_modality=None,
    )

    with handler.inference(
        request_model="gemini-2.5-flash",
        provider="gcp.gemini",
    ) as invocation:
        _apply_usage(invocation, [usage])

    assert invocation.input_tokens == 520
    assert invocation.output_tokens == 200
    assert invocation.thinking_tokens == 41
    assert invocation.data.usage_text_input_tokens == 520
