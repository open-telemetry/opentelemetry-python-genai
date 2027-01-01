# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from opentelemetry.util.genai import _semconv
from opentelemetry.util.genai._semconv.error import (
    attributes as error_attributes,
)
from opentelemetry.util.genai._semconv.gen_ai import (
    attributes as gen_ai_attributes,
)
from opentelemetry.util.genai._semconv.server import (
    attributes as server_attributes,
)
from opentelemetry.util.genai.handler import _SCHEMA_URL


def test_schema_url_wired_from_generated_semconv() -> None:
    assert _SCHEMA_URL == _semconv.SCHEMA_URL
    assert _semconv.SCHEMA_URL.startswith(
        "https://opentelemetry.io/schemas/semconv-genai-dev/"
    )


def test_generated_genai_attribute_constants_and_enums() -> None:
    assert gen_ai_attributes.GEN_AI_OPERATION_NAME == "gen_ai.operation.name"
    assert (
        gen_ai_attributes.GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID
        == "gen_ai.request.previous_response.id"
    )
    assert (
        gen_ai_attributes.GEN_AI_REQUEST_STREAM_CURSOR
        == "gen_ai.request.stream_cursor"
    )
    assert gen_ai_attributes.GEN_AI_RESPONSE_STATUS == "gen_ai.response.status"
    assert gen_ai_attributes.GEN_AI_RETRIEVAL_TOP_K == "gen_ai.retrieval.top_k"
    assert (
        gen_ai_attributes.GEN_AI_REALTIME_SESSION_ID
        == "gen_ai.realtime_session.id"
    )
    assert (
        gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS_REF
        == "gen_ai.tool.definitions_ref"
    )
    assert (
        gen_ai_attributes.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS
        == "gen_ai.usage.cache_write.input_tokens"
    )

    assert (
        gen_ai_attributes.GenAiOperationNameValues.FETCH_RESPONSE.value
        == "fetch_response"
    )
    assert (
        gen_ai_attributes.GenAiOperationNameValues.REALTIME_INFERENCE.value
        == "realtime_inference"
    )
    assert (
        gen_ai_attributes.GenAiOperationNameValues.USER_SPEECH.value
        == "user_speech"
    )
    assert (
        gen_ai_attributes.GenAiTokenModalityValues.UNKNOWN.value == "unknown"
    )


def test_generated_referenced_dependency_attributes() -> None:
    assert server_attributes.SERVER_ADDRESS == "server.address"
    assert server_attributes.SERVER_PORT == "server.port"
    assert error_attributes.ERROR_TYPE == "error.type"
    assert error_attributes.ErrorTypeValues.OTHER.value == "_OTHER"


def test_generated_exports_are_defined() -> None:
    for mod in (
        _semconv,
        gen_ai_attributes,
        server_attributes,
        error_attributes,
    ):
        assert mod.__all__
        for name in mod.__all__:
            assert hasattr(mod, name), f"{mod.__name__}.{name} missing"
