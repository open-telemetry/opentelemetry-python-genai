# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from opentelemetry.util.genai import _semconv
from opentelemetry.util.genai._semconv import attributes, metrics
from opentelemetry.util.genai.handler import _SCHEMA_URL


def test_schema_url_wired_from_generated_semconv() -> None:
    assert _SCHEMA_URL == _semconv.SCHEMA_URL
    assert _semconv.SCHEMA_URL.startswith(
        "https://opentelemetry.io/schemas/semconv-genai-dev/"
    )


def test_generated_attribute_constants_and_enums() -> None:
    assert attributes.GEN_AI_OPERATION_NAME == "gen_ai.operation.name"
    assert (
        attributes.GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID
        == "gen_ai.request.previous_response.id"
    )
    assert (
        attributes.GEN_AI_REQUEST_STREAM_CURSOR
        == "gen_ai.request.stream_cursor"
    )
    assert attributes.GEN_AI_RESPONSE_STATUS == "gen_ai.response.status"
    assert attributes.GEN_AI_RETRIEVAL_TOP_K == "gen_ai.retrieval.top_k"
    assert (
        attributes.GEN_AI_REALTIME_SESSION_ID == "gen_ai.realtime_session.id"
    )
    assert (
        attributes.GEN_AI_TOOL_DEFINITIONS_REF == "gen_ai.tool.definitions_ref"
    )
    assert (
        attributes.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS
        == "gen_ai.usage.cache_write.input_tokens"
    )

    assert (
        attributes.GenAiOperationNameValues.FETCH_RESPONSE.value
        == "fetch_response"
    )
    assert (
        attributes.GenAiOperationNameValues.REALTIME_INFERENCE.value
        == "realtime_inference"
    )
    assert (
        attributes.GenAiOperationNameValues.USER_SPEECH.value == "user_speech"
    )
    assert attributes.GenAiTokenModalityValues.UNKNOWN.value == "unknown"


def test_generated_metric_constants() -> None:
    assert (
        metrics.GEN_AI_CLIENT_OPERATION_DURATION
        == "gen_ai.client.operation.duration"
    )
    assert (
        metrics.GEN_AI_CLIENT_INFERENCE_DURATION
        == "gen_ai.client.inference.duration"
    )
    assert (
        metrics.GEN_AI_EXECUTE_TOOL_DURATION == "gen_ai.execute_tool.duration"
    )
    assert (
        metrics.GEN_AI_INVOKE_AGENT_DURATION == "gen_ai.invoke_agent.duration"
    )
    assert (
        metrics.GEN_AI_INVOKE_AGENT_INFERENCE_CALLS
        == "gen_ai.invoke_agent.inference_calls"
    )
    assert (
        metrics.GEN_AI_INVOKE_AGENT_TOOL_CALLS
        == "gen_ai.invoke_agent.tool_calls"
    )
    assert metrics.GEN_AI_RETRIEVAL_DURATION == "gen_ai.retrieval.duration"


def test_generated_exports_are_defined() -> None:
    for mod in (_semconv, attributes, metrics):
        assert mod.__all__
        for name in mod.__all__:
            assert hasattr(mod, name), f"{mod.__name__}.{name} missing"
