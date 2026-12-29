# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from functools import wraps
from unittest.mock import Mock

import pytest
from google.genai import Client, errors, types
from google.genai.models import Models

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
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import FunctionToolDefinition

_JSON_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ("Paris", "London")}},
    "required": ("city",),
    "additionalProperties": False,
}
_PARAMETERS = {
    "type": "OBJECT",
    "properties": {"city": {"type": "STRING"}},
    "required": ("city",),
}


def _make_weather_tool_config(
    parameter_fields: dict[str, object],
) -> types.GenerateContentConfig:
    declaration = types.FunctionDeclaration(
        name="get_weather",
        description="Get the weather for a city.",
        **parameter_fields,
    )
    return types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=[declaration])]
    )


def _run_sync_generate_content(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    config: types.GenerateContentConfig,
    *,
    stream: bool,
    content_capture: str,
    completion_hook: CompletionHook | None = None,
) -> None:
    response = types.GenerateContentResponse()
    method_name = "generate_content_stream" if stream else "generate_content"
    inner_method = (
        generate_content._SYNC_STREAM_MODEL_CALL_METHOD
        if stream
        else generate_content._SYNC_MODEL_CALL_METHOD
    )

    @wraps(getattr(Models, inner_method))
    def call(*args: object, **kwargs: object) -> object:
        return iter([response]) if stream else response

    monkeypatch.setattr(Models, inner_method, call)
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=content_capture,
        completion_hook=completion_hook,
    ):
        models = Client(api_key="test-key").models
        result = getattr(models, method_name)(
            model="gemini-2.5-flash",
            contents="What is the weather in Paris?",
            config=config,
        )
        if stream:
            assert list(result) == [response]
        else:
            assert result is response


@pytest.mark.vcr
@pytest.mark.parametrize(
    "parameter_fields,expected_parameters,expects_api_error",
    [
        pytest.param(
            {"parameters_json_schema": _JSON_SCHEMA},
            _JSON_SCHEMA,
            False,
            id="json-schema",
        ),
        pytest.param(
            {"parameters_json_schema": {}},
            {},
            False,
            id="empty-json-schema",
        ),
        pytest.param(
            {
                "parameters": _PARAMETERS,
                "parameters_json_schema": _JSON_SCHEMA,
            },
            _PARAMETERS,
            True,
            id="parameters-wins",
        ),
    ],
)
def test_tool_definition_parameters(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    parameter_fields: dict[str, object],
    expected_parameters: dict[str, object],
    expects_api_error: bool,
) -> None:
    config = _make_weather_tool_config(parameter_fields)
    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        client = Client(
            api_key=os.getenv("GOOGLE_API_KEY", "test-key"),
            vertexai=False,
        )
        if expects_api_error:
            with pytest.raises(
                errors.ClientError,
                match="parameters_json_schema must not be set when parameters is set",
            ):
                client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="What is the weather in Paris?",
                    config=config,
                )
        else:
            result = client.models.generate_content(
                model="gemini-2.5-flash",
                contents="What is the weather in Paris?",
                config=config,
            )
            assert result.candidates

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if not expects_api_error:
        assert (
            span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL]
            == "gemini-2.5-flash"
        )
    definitions = span.attributes[gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS]
    assert definitions == (
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": expected_parameters,
        },
    )


@pytest.mark.parametrize("stream", [False, True])
def test_tool_definition_extraction_skipped_when_content_capture_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    stream: bool,
) -> None:
    spy = Mock(wraps=generate_content._maybe_get_tool_definitions)
    monkeypatch.setattr(generate_content, "_maybe_get_tool_definitions", spy)
    config = _make_weather_tool_config(
        {"parameters_json_schema": _JSON_SCHEMA}
    )

    _run_sync_generate_content(
        monkeypatch,
        tracer_provider,
        meter_provider,
        logger_provider,
        config,
        stream=stream,
        content_capture="NO_CONTENT",
    )

    spy.assert_not_called()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.is_ok
    assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS not in (
        span.attributes or {}
    )


@pytest.mark.parametrize("stream", [False, True])
def test_tool_definition_extraction_runs_for_completion_hook_in_no_content_mode(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    stream: bool,
) -> None:
    hook = Mock(spec=CompletionHook)
    config = _make_weather_tool_config(
        {"parameters_json_schema": _JSON_SCHEMA}
    )

    _run_sync_generate_content(
        monkeypatch,
        tracer_provider,
        meter_provider,
        logger_provider,
        config,
        stream=stream,
        content_capture="NO_CONTENT",
        completion_hook=hook,
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.is_ok
    assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS not in (
        span.attributes or {}
    )
    hook.on_completion.assert_called_once()
    assert hook.on_completion.call_args.kwargs["tool_definitions"] == [
        FunctionToolDefinition(
            name="get_weather",
            description="Get the weather for a city.",
            parameters=_JSON_SCHEMA,
        )
    ]
