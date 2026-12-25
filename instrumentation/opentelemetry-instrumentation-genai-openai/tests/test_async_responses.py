# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import inspect
import json
from importlib import import_module

import pytest

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    AsyncStream,
    BadRequestError,
    NotFoundError,
)
from pydantic import BaseModel, ValidationError

from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.instrumentation.genai.openai.response_wrappers import (
    AsyncResponseStreamManagerWrapper,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_responses import (
    RETRIEVE_CANCELLED_RESPONSE_ID,
    SERVER_COMPACTION_STREAM_CASSETTE,
    ComputerCallOutput,
    ResponseComputerToolCall,
    _assert_completed_stream_span,
    _assert_statusless_reasoning_content,
    _completed_responses_sse_body,
    _has_computer_call_output_input_type,
    _has_computer_tool_type,
    _httpx,
    _non_terminal_responses_sse_handler,
    _statusless_reasoning_transport,
    _supports_computer_call_response_output,
    assert_responses_streaming_timing_metrics,
    is_compaction_item_event,
)
from .test_utils import (
    COMPACTED_INPUT,
    COMPACTION_CONTEXT_MANAGEMENT,
    COMPACTION_MODEL,
    COMPACTION_TRIGGER_INPUT,
    COMPUTER_SCREENSHOT_DATA_URL,
    CUSTOM_TOOL_MODEL,
    DEFAULT_MODEL,
    EXPECTED_CUSTOM_TOOL_INPUT_MESSAGES,
    EXPECTED_TOOL_DEFINITIONS,
    EXPECTED_TOOL_LOOP_INPUT_MESSAGES,
    GEN_AI_CONVERSATION_COMPACTED,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    GEN_AI_RESPONSE_STATUS,
    USER_ONLY_EXPECTED_INPUT_MESSAGES,
    USER_ONLY_PROMPT,
    AsyncErrorInjectingStreamDelegate,
    assert_all_attributes,
    assert_cache_attributes,
    assert_fetch_response_attributes,
    assert_fetch_usage_details,
    assert_inference_event_without_content,
    assert_messages_attribute,
    assert_pending_fetch,
    assert_reasoning_attributes,
    format_simple_expected_output_message,
    get_responses_custom_tool_definition,
    get_responses_custom_tool_loop_input,
    get_responses_tool_loop_input,
    get_responses_weather_tool_definition,
)

try:
    # Responses is not available in the oldest supported OpenAI SDK, so keep
    # this import guarded. Pylint runs against the oldest dependency set and
    # cannot resolve this optional module there.
    _responses_module = import_module("openai.resources.responses.responses")
    HAS_RESPONSES_API = hasattr(_responses_module, "AsyncResponses")
    _create_params = set(
        inspect.signature(_responses_module.AsyncResponses.create).parameters
    )
    _has_tools_param = "tools" in _create_params
    _has_reasoning_param = "reasoning" in _create_params
    _has_conversation_param = "conversation" in _create_params
    _has_context_management_param = "context_management" in _create_params
    _stream_params = set(
        inspect.signature(_responses_module.AsyncResponses.stream).parameters
    )
    _stream_has_service_tier = "service_tier" in _stream_params
    _has_custom_tool_types = (
        importlib.util.find_spec(
            "openai.types.responses.response_custom_tool_call"
        )
        is not None
    )
except ImportError:
    HAS_RESPONSES_API = False
    _has_tools_param = False
    _has_reasoning_param = False
    _has_conversation_param = False
    _has_context_management_param = False
    _stream_has_service_tier = False
    _has_custom_tool_types = False

pytestmark = pytest.mark.skipif(
    not HAS_RESPONSES_API, reason="Responses API requires a newer openai SDK"
)

_HAS_RESPONSES_PARSE = HAS_RESPONSES_API and hasattr(
    _responses_module.AsyncResponses, "parse"
)

SYSTEM_INSTRUCTIONS = "You are a helpful assistant."
EXPECTED_SYSTEM_INSTRUCTIONS = [
    {
        "type": "text",
        "content": SYSTEM_INSTRUCTIONS,
    }
]
INVALID_MODEL = "this-model-does-not-exist"
CONVERSATION_ID = "conv_0a1b2c3d4e5f60718293a4b5c6d7e8f9"
REASONING_MODEL = "gpt-5.4"
REASONING_PROMPT = """
Write a bash script that takes a matrix represented as a string with
format '[1,2],[3,4],[5,6]' and prints the transpose in the same format.
"""


def _skip_if_not_latest():
    """Skip Responses API tests outside the latest experimental semconv path.

    Responses instrumentation is implemented with the GenAI latest
    experimental semantic conventions only. The regular test matrix can still
    exercise older or non-experimental semconv paths, so those runs should not
    assert telemetry this instrumentation does not emit.
    """
    if not is_experimental_mode():
        pytest.skip(
            "Responses create instrumentation only supports the latest experimental semconv path"
        )


@pytest.mark.asyncio()
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("capture_content", [False, True])
async def test_async_responses_create_with_statusless_reasoning(
    request, span_exporter, log_exporter, content_mode, stream, capture_content
) -> None:
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    async with AsyncOpenAI(
        api_key="test_openai_api_key",
        http_client=httpx.AsyncClient(
            transport=_statusless_reasoning_transport(stream)
        ),
    ) as client:
        if stream:
            await _collect_completed_response(
                await client.responses.create(
                    model=DEFAULT_MODEL, input="Think", stream=True
                )
            )
        else:
            await client.responses.create(model=DEFAULT_MODEL, input="Think")

    _assert_statusless_reasoning_content(
        span_exporter,
        log_exporter,
        content_mode[1] if capture_content else "disabled",
    )


async def _collect_completed_response(stream):
    response = None
    async for event in stream:
        if event.type == "response.completed":
            response = event.response
    assert response is not None
    return response


def _load_span_messages(span, attribute):
    return get_content_attribute(span.attributes, attribute)


def _assert_response_content(span, response, log_exporter):
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        USER_ONLY_EXPECTED_INPUT_MESSAGES,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS],
        EXPECTED_SYSTEM_INSTRUCTIONS,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )
    assert_inference_event_without_content(log_exporter.get_finished_logs())


def _assert_conversation_id(span):
    """Assert the conversation id landed, or is absent when the SDK lacks the param."""
    if _has_conversation_param:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID]
            == CONVERSATION_ID
        )
    else:
        assert GenAIAttributes.GEN_AI_CONVERSATION_ID not in span.attributes


def _assert_request_attrs(
    span,
    *,
    temperature=None,
    top_p=None,
    max_tokens=None,
    output_type=None,
):
    if temperature is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE]
            == temperature
        )
    if top_p is not None:
        assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == top_p
    if max_tokens is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS]
            == max_tokens
        )
    if output_type is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == output_type
        )


def test_async_responses_uninstrument_removes_patching(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.asyncio()
async def test_async_responses_create_basic(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_basic[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert (
        span.attributes[OpenAIAttributes.OPENAI_API_TYPE]
        == OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GEN_AI_CONVERSATION_COMPACTED not in span.attributes


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "variant, tier_kwargs",
    [
        ("kwarg", {"service_tier": "auto"}),
        ("extra_body", {"extra_body": {"service_tier": "auto"}}),
        (
            "extra_body_overrides_kwarg",
            {
                "service_tier": "default",
                "extra_body": {"service_tier": "auto"},
            },
        ),
    ],
)
async def test_async_responses_create_records_auto_service_tier(
    span_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
    variant,
    tier_kwargs,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        f"test_async_responses_create_auto_service_tier_{variant}.yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
            **tier_kwargs,
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


@pytest.mark.asyncio()
async def test_async_responses_create_records_compacted_input(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_basic[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=COMPACTED_INPUT,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


_requires_context_management = pytest.mark.skipif(
    not _has_context_management_param,
    reason="openai SDK too old to support 'context_management' on Responses.create",
)


@pytest.mark.asyncio()
@_requires_context_management
async def test_async_responses_create_records_server_compaction(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_records_server_compaction[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=COMPACTION_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=COMPACTION_TRIGGER_INPUT,
            context_management=COMPACTION_CONTEXT_MANAGEMENT,
            stream=False,
        )

    assert any(item.type == "compaction" for item in response.output)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


@pytest.mark.asyncio()
@_requires_context_management
async def test_async_responses_create_streaming_records_server_compaction(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming_records_server_compaction[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=COMPACTION_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=COMPACTION_TRIGGER_INPUT,
            context_management=COMPACTION_CONTEXT_MANAGEMENT,
            stream=True,
        )
        response = await _collect_completed_response(stream)

    assert any(item.type == "compaction" for item in response.output)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


async def _create_compaction_stream(async_openai_client):
    return await async_openai_client.responses.create(
        model=COMPACTION_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=COMPACTION_TRIGGER_INPUT,
        context_management=COMPACTION_CONTEXT_MANAGEMENT,
        stream=True,
    )


@pytest.mark.asyncio()
@_requires_context_management
async def test_async_responses_streaming_close_after_compaction_records_compaction(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(f"{SERVER_COMPACTION_STREAM_CASSETTE}.yaml"):
        stream = await _create_compaction_stream(async_openai_client)
        async for event in stream:
            if is_compaction_item_event(event):
                break
        await stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio()
@_requires_context_management
async def test_async_responses_streaming_caller_error_after_compaction_records_compaction(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(f"{SERVER_COMPACTION_STREAM_CASSETTE}.yaml"):
        with pytest.raises(ValueError, match="caller error after compaction"):
            async with await _create_compaction_stream(
                async_openai_client
            ) as stream:
                async for event in stream:
                    if is_compaction_item_event(event):
                        raise ValueError("caller error after compaction")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio()
@_requires_context_management
async def test_async_responses_streaming_stream_error_after_compaction_records_compaction(
    span_exporter, async_openai_client, instrument_no_content, monkeypatch, vcr
):
    _skip_if_not_latest()

    class FailAfterCompaction:
        def __init__(self, inner):
            self._inner = inner
            self._compacted = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._compacted:
                raise ConnectionError("connection reset after compaction")
            event = await self._inner.__anext__()
            self._compacted = is_compaction_item_event(event)
            return event

        async def close(self):
            return await self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with vcr.use_cassette(f"{SERVER_COMPACTION_STREAM_CASSETTE}.yaml"):
        stream = await _create_compaction_stream(async_openai_client)
        monkeypatch.setattr(
            stream, "stream", FailAfterCompaction(stream.stream)
        )

        with pytest.raises(
            ConnectionError, match="connection reset after compaction"
        ):
            async with stream:
                async for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


RETRIEVE_RESPONSE_ID = (
    "resp_0a7ce3756805d7b1006af3356ea88087d2a5d9d1c9f9a62de4"
)
RETRIEVE_INCOMPLETE_RESPONSE_ID = (
    "resp_0c436e01c08c0f13006af3356ffe5487d2ad3d5192056bfd9f"
)
RETRIEVE_FAILED_RESPONSE_ID = (
    "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237027"
)
RETRIEVE_STREAM_RESPONSE_ID = (
    "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890"
)
RETRIEVE_MISSING_RESPONSE_ID = (
    "resp_doesnotexist0000000000000000000000000000000000"
)
RETRIEVE_STREAM_CURSOR = 3


@pytest.mark.asyncio()
async def test_async_responses_retrieve_basic(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_basic[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_RESPONSE_ID
        )

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )
    assert_fetch_usage_details(span.attributes)
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_usage_details(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()
    with vcr.use_cassette(
        "responses_fetch_conformance.yaml", record_mode="none"
    ):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_RESPONSE_ID
        )

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=1_536,
        output_tokens=40,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )
    assert_fetch_usage_details(
        span.attributes, cache_read=1_024, cache_write=128, reasoning=32
    )


@pytest.mark.asyncio()
async def test_async_responses_retrieve_pending_without_usage(
    span_exporter,
    metric_reader,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    _skip_if_not_latest()
    with vcr.use_cassette(
        "responses_fetch_in_progress.yaml", record_mode="none"
    ):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_RESPONSE_ID
        )

    assert response.status == "in_progress"
    assert response.usage is None
    assert_pending_fetch(span_exporter, metric_reader)


@pytest.mark.asyncio()
async def test_async_responses_retrieve_captures_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_captures_content[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_RESPONSE_ID
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS],
        EXPECTED_SYSTEM_INSTRUCTIONS,
    )
    # A fetched response does not carry the original input messages.
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.asyncio()
async def test_async_responses_retrieve_incomplete(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """An incomplete stored response surfaces via status and finish reasons."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_incomplete[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_INCOMPLETE_RESPONSE_ID
        )

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="incomplete",
        finish_reasons=("length",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_failed_generation_is_not_a_fetch_error(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """A stored response whose generation failed is not a failure of the fetch."""
    _skip_if_not_latest()

    cassette = (
        "test_async_responses_retrieve_failed_generation_is_not_a_fetch_error"
        "[content_mode0].yaml"
    )
    with vcr.use_cassette(cassette):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_FAILED_RESPONSE_ID
        )

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="failed",
        finish_reasons=("error",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_cancelled(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """A cancelled stored response reports ``interrupted`` with unset status."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_retrieve_cancelled.yaml"):
        response = await async_openai_client.responses.retrieve(
            RETRIEVE_CANCELLED_RESPONSE_ID
        )

    assert response.status == "cancelled"
    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        response_status="cancelled",
        finish_reasons=("interrupted",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """A streamed replay finalizes only once the caller drains the stream."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_streaming[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        assert isinstance(stream, AsyncStream)
        assert span_exporter.get_finished_spans() == ()

        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
        response_service_tier=response.service_tier,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )


ASYNC_RETRIEVE_STREAM_CASSETTE = (
    "test_async_responses_retrieve_streaming[content_mode0].yaml"
)


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_no_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    """An async streamed replay omits content attributes when capture is disabled."""
    _skip_if_not_latest()

    with vcr.use_cassette(ASYNC_RETRIEVE_STREAM_CASSETTE):
        stream = await async_openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        assert isinstance(stream, AsyncStream)
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
        response_service_tier=response.service_tier,
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.asyncio()
@pytest.mark.parametrize("accessor", ["raw", "streaming"])
async def test_async_responses_retrieve_streaming_raw_accessor_closed_without_parsing(
    span_exporter, async_openai_client, instrument_with_content, vcr, accessor
):
    """Closing an async streaming raw retrieve without parsing keeps the body unread."""
    _skip_if_not_latest()

    with vcr.use_cassette(ASYNC_RETRIEVE_STREAM_CASSETTE):
        if accessor == "raw":
            raw_response = (
                await async_openai_client.responses.with_raw_response.retrieve(
                    RETRIEVE_STREAM_RESPONSE_ID,
                    stream=True,
                    starting_after=RETRIEVE_STREAM_CURSOR,
                )
            )
            assert not raw_response.http_response.is_stream_consumed
            assert not raw_response.http_response.is_closed
            assert span_exporter.get_finished_spans() == ()
            await raw_response.http_response.aclose()
        else:
            async with (
                async_openai_client.responses.with_streaming_response.retrieve(
                    RETRIEVE_STREAM_RESPONSE_ID,
                    stream=True,
                    starting_after=RETRIEVE_STREAM_CURSOR,
                )
            ) as raw_response:
                assert not raw_response.http_response.is_stream_consumed
                assert not raw_response.http_response.is_closed
                assert span_exporter.get_finished_spans() == ()

    assert not raw_response.http_response.is_stream_consumed
    assert raw_response.http_response.is_closed
    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        finish_reasons=("interrupted",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_early_close(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """Closing an async streamed retrieve before completion finalizes with request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(ASYNC_RETRIEVE_STREAM_CASSETTE):
        stream = await async_openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        first = await anext(aiter(stream))
        assert first.type != "response.completed"
        assert span_exporter.get_finished_spans() == ()
        await stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        finish_reasons=("interrupted",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_mid_stream_error(
    span_exporter, async_openai_client, instrument_no_content, monkeypatch, vcr
):
    """A mid-stream error on async retrieve re-raises and keeps request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(ASYNC_RETRIEVE_STREAM_CASSETTE):
        stream = await async_openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        monkeypatch.setattr(
            stream,
            "stream",
            AsyncErrorInjectingStreamDelegate(
                stream.stream,
                ConnectionError("connection reset during retrieve stream"),
            ),
        )

        with pytest.raises(
            ConnectionError, match="connection reset during retrieve stream"
        ):
            async with stream:
                async for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_caller_exception(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """A caller exception during async streamed retrieve re-raises and keeps request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(ASYNC_RETRIEVE_STREAM_CASSETTE):
        with pytest.raises(
            ValueError, match="caller error during retrieve stream"
        ):
            async with await async_openai_client.responses.retrieve(
                RETRIEVE_STREAM_RESPONSE_ID,
                stream=True,
                starting_after=RETRIEVE_STREAM_CURSOR,
            ) as stream:
                async for _ in stream:
                    raise ValueError("caller error during retrieve stream")

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio()
async def test_async_responses_retrieve_raw_response(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """``with_raw_response`` keeps returning the raw response, still traced."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_raw_response[content_mode0].yaml"
    ):
        raw_response = (
            await async_openai_client.responses.with_raw_response.retrieve(
                RETRIEVE_RESPONSE_ID
            )
        )
        response = raw_response.parse()
        if inspect.isawaitable(response):
            response = await response

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )


@pytest.mark.asyncio()
async def test_async_responses_retrieve_with_streaming_response_stays_lazy(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """``with_streaming_response`` must not have its body read by telemetry."""
    _skip_if_not_latest()

    cassette = (
        "test_async_responses_retrieve_with_streaming_response_stays_lazy"
        "[content_mode0].yaml"
    )
    with vcr.use_cassette(cassette):
        async with (
            async_openai_client.responses.with_streaming_response.retrieve(
                RETRIEVE_RESPONSE_ID
            )
        ) as raw_response:
            # Building telemetry must not consume or close the body before the
            # caller reads it.
            assert not raw_response.http_response.is_stream_consumed
            assert not raw_response.http_response.is_closed
            response = raw_response.parse()
            if inspect.isawaitable(response):
                response = await response

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "fetch_response"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == RETRIEVE_RESPONSE_ID
    )
    assert GenAIAttributes.GEN_AI_REQUEST_STREAM not in span.attributes
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    )
    assert response.id == RETRIEVE_RESPONSE_ID


@pytest.mark.asyncio()
async def test_async_responses_retrieve_api_error(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_retrieve_api_error[content_mode0].yaml"
    ):
        with pytest.raises(NotFoundError) as exc_info:
            await async_openai_client.responses.retrieve(
                RETRIEVE_MISSING_RESPONSE_ID
            )

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "fetch_response"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == RETRIEVE_MISSING_RESPONSE_ID
    )
    assert span.status.status_code is StatusCode.ERROR
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )
    # The fetch failed before any response existed to describe.
    assert GEN_AI_RESPONSE_STATUS not in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_api_error(
    span_exporter, instrument_no_content
):
    """An async streaming retrieve that fails before returning a stream keeps request.stream=True."""
    _skip_if_not_latest()

    def _not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": {
                    "message": "Response not found.",
                    "type": "invalid_request_error",
                }
            },
            request=request,
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_not_found)
        ),
    )
    with pytest.raises(NotFoundError) as exc_info:
        await client.responses.retrieve(
            RETRIEVE_MISSING_RESPONSE_ID, stream=True
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert span.status.status_code is StatusCode.ERROR
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
    )


@pytest.mark.asyncio()
async def test_async_responses_with_raw_response_streaming(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        raw_response = (
            await async_openai_client.responses.with_raw_response.create(
                model=DEFAULT_MODEL,
                instructions=SYSTEM_INSTRUCTIONS,
                input=USER_ONLY_PROMPT[0]["content"],
                service_tier="default",
                stream=True,
            )
        )

        # Raw-response metadata resolves natively off the wrapper (issue #46).
        assert "openai-version" in raw_response.headers
        assert raw_response.request_id is not None

        response = await _collect_completed_response(raw_response.parse())

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.asyncio()
async def test_async_responses_with_streaming_response_parse(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """``AsyncAPIResponse.parse()`` is a coroutine, and must still be traced.

    Unlike every other raw-response entry point, the async client's
    ``with_streaming_response`` returns a response whose ``parse()`` is
    ``async``, so it hands back a coroutine rather than a stream. This is the
    path the OpenAI Agents SDK takes for streamed runs.
    """
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        async with (
            async_openai_client.responses.with_streaming_response.create(
                model=DEFAULT_MODEL,
                instructions=SYSTEM_INSTRUCTIONS,
                input=USER_ONLY_PROMPT[0]["content"],
                service_tier="default",
                stream=True,
            )
        ) as raw_response:
            # Metadata resolves natively off the wrapper.
            assert "openai-version" in raw_response.headers

            response = await _collect_completed_response(
                await raw_response.parse()
            )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


class _UnrelatedEvent(BaseModel):
    """An event type unrelated to the Responses stream events."""

    foo: str = "bar"


@pytest.mark.asyncio()
async def test_async_responses_with_raw_response_streaming_unknown_event_type(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    # Parsing the raw stream into an event type we don't recognize must not
    # break iteration: the caller drains the same events it would with
    # instrumentation disabled, and the span still closes instead of leaking.
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        raw_response = (
            await async_openai_client.responses.with_raw_response.create(
                model=DEFAULT_MODEL,
                instructions=SYSTEM_INSTRUCTIONS,
                input=USER_ONLY_PROMPT[0]["content"],
                service_tier="default",
                stream=True,
            )
        )
        events = [
            event
            async for event in raw_response.parse(
                to=AsyncStream[_UnrelatedEvent]
            )
        ]

    assert len(events) > 0  # drained fine, same as disabled instrumentation

    (span,) = span_exporter.get_finished_spans()  # span closed, did not leak
    assert span.end_time is not None


@pytest.mark.asyncio()
async def test_async_responses_create_captures_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_captures_content[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
            text={"format": {"type": "text"}},
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.asyncio()
async def test_async_responses_create_with_all_params(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_with_all_params[content_mode0].yaml"
    ):
        conversation_kwargs = (
            {"conversation": CONVERSATION_ID}
            if _has_conversation_param
            else {}
        )
        response = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            max_output_tokens=50,
            temperature=0.7,
            top_p=0.9,
            service_tier="default",
            text={"format": {"type": "text"}},
            **conversation_kwargs,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_request_attrs(
        span,
        temperature=0.7,
        top_p=0.9,
        max_tokens=50,
        output_type="text",
    )
    _assert_conversation_id(span)


@pytest.mark.asyncio()
@pytest.mark.cassette("test_async_responses_stream_until_done[content_mode0]")
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_conversation_param,
    reason="openai SDK too old to support 'conversation' on Responses.create",
)
async def test_async_responses_stream_records_conversation_id(
    span_exporter, async_openai_client, instrument_no_content
):
    _skip_if_not_latest()

    async with async_openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        service_tier="default",
        conversation=CONVERSATION_ID,
    ) as stream:
        await stream.get_final_response()

    (span,) = span_exporter.get_finished_spans()
    _assert_conversation_id(span)


@pytest.mark.asyncio()
async def test_async_responses_create_token_usage(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_token_usage[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input="Count to 5.",
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == response.usage.input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )


@pytest.mark.asyncio()
async def test_async_responses_create_aggregates_cache_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_aggregates_cache_tokens[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
        )

    (span,) = span_exporter.get_finished_spans()
    assert_cache_attributes(span, response.usage)


@pytest.mark.asyncio()
async def test_async_responses_create_stop_reason(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_stop_reason[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input="Say hi.",
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


@pytest.mark.asyncio()
async def test_async_responses_create_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = AsyncOpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        await client.responses.create(
            model=DEFAULT_MODEL,
            input="Hello",
            timeout=0.1,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ServerAttributes.SERVER_ADDRESS] == "localhost"
    assert span.attributes[ServerAttributes.SERVER_PORT] == 4242
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.asyncio()
async def test_async_responses_create_api_error(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_api_error[content_mode0].yaml"
    ):
        with pytest.raises((BadRequestError, NotFoundError)) as exc_info:
            await async_openai_client.responses.create(
                model=INVALID_MODEL,
                input="Hello",
            )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == INVALID_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_timing_metrics(
    metric_reader, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        )
        await _collect_completed_response(stream)

    assert_responses_streaming_timing_metrics(metric_reader)


@pytest.mark.asyncio()
async def test_async_responses_create_streaming(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        )
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.asyncio()
async def test_async_responses_stream_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = AsyncOpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        async with client.responses.stream(
            model=DEFAULT_MODEL,
            input="Hello",
            timeout=0.1,
        ):
            pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.asyncio()
@pytest.mark.vcr()
async def test_async_responses_stream_captures_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
):
    _skip_if_not_latest()

    manager = async_openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
    )
    assert isinstance(manager, AsyncResponseStreamManagerWrapper)
    async with manager as stream:
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.asyncio()
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _stream_has_service_tier,
    reason="openai SDK too old to support 'service_tier' on Responses.stream",
)
async def test_async_responses_stream_until_done(
    span_exporter, async_openai_client, instrument_no_content
):
    _skip_if_not_latest()

    async with async_openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        service_tier="default",
    ) as stream:
        response = await stream.get_final_response()

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.asyncio()
@pytest.mark.vcr()
async def test_async_responses_stream_user_exception(
    span_exporter, async_openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises(ValueError, match="User raised exception"):
        async with async_openai_client.responses.stream(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
        ) as stream:
            async for _ in stream:
                raise ValueError("User raised exception")

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_aggregates_cache_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_aggregates_cache_tokens[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=True,
        )
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_cache_attributes(span, response.usage)


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_captures_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_captures_content[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=True,
        )
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_iteration(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_iteration[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input="Say hi.",
            stream=True,
        )
        events = [event async for event in stream]

    assert len(events) > 0

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_ID in span.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in span.attributes


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_delegates_response_attribute(
    async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_delegates_response_attribute[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input="Say hi.",
            stream=True,
        )

        assert stream.response is not None
        assert stream.response.status_code == 200
        assert stream.response.headers.get("x-request-id") is not None
        await stream.close()


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = AsyncOpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        await client.responses.create(
            model=DEFAULT_MODEL,
            input="Hello",
            stream=True,
            timeout=0.1,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.asyncio()
async def test_async_responses_stream_wrapper_finalize_idempotent(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_stream_wrapper_finalize_idempotent[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=True,
        )

        response = await _collect_completed_response(stream)
        await stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.asyncio()
async def test_async_responses_create_stream_propagation_error(
    span_exporter, async_openai_client, instrument_no_content, monkeypatch, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_stream_propagation_error[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=True,
        )

        monkeypatch.setattr(
            stream,
            "stream",
            AsyncErrorInjectingStreamDelegate(
                stream.stream,
                ConnectionError("connection reset during stream"),
            ),
        )

        with pytest.raises(
            ConnectionError, match="connection reset during stream"
        ):
            async with stream:
                async for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio()
async def test_async_responses_create_streaming_user_exception(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_user_exception[content_mode0].yaml"
    ):
        with pytest.raises(ValueError, match="User raised exception"):
            async with await async_openai_client.responses.create(
                model=DEFAULT_MODEL,
                instructions=SYSTEM_INSTRUCTIONS,
                input=USER_ONLY_PROMPT[0]["content"],
                stream=True,
            ) as stream:
                async for _ in stream:
                    raise ValueError("User raised exception")

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.skipif(
    not _has_custom_tool_types,
    reason="openai SDK too old to support custom tool call types",
)
@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
async def test_async_responses_create_captures_custom_tool_history(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_captures_custom_tool_history[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=CUSTOM_TOOL_MODEL,
            input=get_responses_custom_tool_loop_input(),
            tools=[get_responses_custom_tool_definition()],
            tool_choice="auto",
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        EXPECTED_CUSTOM_TOOL_INPUT_MESSAGES,
    )


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_computer_call_output_input_type
    or not _has_computer_tool_type
    or not _supports_computer_call_response_output(),
    reason="openai SDK cannot parse the GA computer tool loop",
)
@pytest.mark.asyncio()
async def test_async_responses_create_captures_computer_tool_loop(
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
    instrument_with_content: OpenAIInstrumentor,
) -> None:
    _skip_if_not_latest()

    history = [
        {"role": "user", "content": "Take a screenshot of the current page."}
    ]
    first_response = await async_openai_client.responses.create(
        model="gpt-6-luna",
        tools=[{"type": "computer"}],
        input=history,
        tool_choice="required",
    )
    (computer_call,) = [
        item
        for item in first_response.output
        if isinstance(item, ResponseComputerToolCall)
    ]
    await async_openai_client.responses.create(
        model="gpt-6-luna",
        tools=[{"type": "computer"}],
        input=[
            *history,
            *first_response.output,
            ComputerCallOutput(
                type="computer_call_output",
                call_id=computer_call.call_id,
                output={
                    "type": "computer_screenshot",
                    "image_url": COMPUTER_SCREENSHOT_DATA_URL,
                },
            ),
        ],
    )

    first_span, second_span = span_exporter.get_finished_spans()
    assert first_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)
    first_output = _load_span_messages(
        first_span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    (tool_call,) = [
        part
        for message in first_output
        for part in message["parts"]
        if part["type"] == "tool_call"
    ]
    assert tool_call["name"] == "computer"
    assert tool_call["id"] == computer_call.call_id
    assert isinstance(tool_call["arguments"]["actions"], list)

    second_input = _load_span_messages(
        second_span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert second_input[0]["role"] == "user"
    assert second_input[1]["role"] == "assistant"
    assert second_input[1]["parts"] == [
        {
            "type": "tool_call",
            "id": computer_call.call_id,
            "name": "computer",
            "arguments": tool_call["arguments"],
        }
    ]
    assert second_input[2]["role"] == "tool"
    assert second_input[2]["parts"] == [
        {
            "type": "tool_call_response",
            "id": computer_call.call_id,
            "response": {
                "type": "computer_screenshot",
                "image_url": COMPUTER_SCREENSHOT_DATA_URL,
            },
        }
    ]


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
async def test_async_responses_create_captures_tool_loop_history(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_captures_tool_loop_history[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            input=get_responses_tool_loop_input(),
            tools=[get_responses_weather_tool_definition()],
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        EXPECTED_TOOL_LOOP_INPUT_MESSAGES,
    )


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
async def test_async_responses_create_captures_tool_call_content(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_captures_tool_call_content[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            input="What's the weather in Seattle right now?",
            tools=[get_responses_weather_tool_definition()],
            tool_choice={"type": "function", "name": "get_current_weather"},
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"

    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )

    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    tool_call_parts = [
        part
        for message in output_messages
        for part in message.get("parts", [])
        if part.get("type") == "tool_call"
    ]
    assert len(tool_call_parts) > 0
    assert tool_call_parts[0]["name"] == "get_current_weather"
    assert "arguments" in tool_call_parts[0]


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
async def test_async_responses_create_streaming_captures_tool_definitions(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """The definitions come from the request, so a streamed call records them too."""
    _skip_if_not_latest()

    # Reuses the plain streaming cassette: VCR does not match on the request
    # body and this attribute is read off the request, not the response.
    with vcr.use_cassette(
        "test_async_responses_create_streaming_captures_content[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            input=USER_ONLY_PROMPT[0]["content"],
            tools=[get_responses_weather_tool_definition()],
            stream=True,
        )
        async with stream:
            await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.stream",
)
async def test_async_responses_stream_captures_tool_definitions(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """`responses.stream()` builds its invocation separately from `create`."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_stream_captures_content[content_mode0].yaml"
    ):
        async with async_openai_client.responses.stream(
            model=DEFAULT_MODEL,
            input=USER_ONLY_PROMPT[0]["content"],
            tools=[get_responses_weather_tool_definition()],
        ) as stream:
            await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_reasoning_param,
    reason=(
        "openai SDK too old to support 'reasoning' parameter on Responses.create"
    ),
)
async def test_async_responses_create_reports_reasoning_tokens(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_reports_reasoning_tokens[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.create(
            model=REASONING_MODEL,
            reasoning={"effort": "low"},
            input=[
                {
                    "role": "user",
                    "content": REASONING_PROMPT,
                }
            ],
            max_output_tokens=1000,
            timeout=30.0,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    (span,) = spans
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == (
        REASONING_MODEL
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == response.usage.input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )

    assert_reasoning_attributes(span, response.usage, require_reasoning=True)

    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert len(output_messages) > 0


@pytest.mark.asyncio()
@pytest.mark.skipif(
    not _has_reasoning_param,
    reason=(
        "openai SDK too old to support 'reasoning' parameter on Responses.create"
    ),
)
async def test_async_responses_create_streaming_reports_reasoning_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_streaming_reports_reasoning_tokens[content_mode0].yaml"
    ):
        stream = await async_openai_client.responses.create(
            model=REASONING_MODEL,
            reasoning={"effort": "low"},
            input=REASONING_PROMPT,
            max_output_tokens=1000,
            stream=True,
        )
        response = await _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_reasoning_attributes(span, response.usage, require_reasoning=True)


@pytest.mark.asyncio()
async def test_async_responses_create_with_content_span_unsampled(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content_unsampled,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_with_content_span_unsampled[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
        )

    assert len(span_exporter.get_finished_spans()) == 0
    assert_inference_event_without_content(log_exporter.get_finished_logs())


@pytest.mark.asyncio()
async def test_async_responses_create_with_content_shapes(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_with_content_shapes[content_mode0].yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )

    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["type"] == "text"
    assert_inference_event_without_content(log_exporter.get_finished_logs())


@pytest.mark.asyncio()
async def test_async_responses_create_event_only_no_content_in_span(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_event_only,
    vcr,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_event_only_no_content_in_span.yaml"
    ):
        await async_openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    assert (
        logs[0].log_record.event_name
        == "gen_ai.client.inference.operation.details"
    )


class _AsyncParseCalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="AsyncResponses.parse requires a newer openai SDK",
)
@pytest.mark.asyncio()
async def test_async_responses_parse_basic(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """AsyncResponses.parse() emits a GenAI span like create() (#659)."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_parse_basic[content_mode0].yaml"
    ):
        response = await async_openai_client.responses.parse(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_AsyncParseCalendarEvent,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert (
        span.attributes[OpenAIAttributes.OPENAI_API_TYPE]
        == OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    # parse(text_format=...) records the JSON output type, not the schema.
    _assert_request_attrs(span, output_type="json")
    assert "_AsyncParseCalendarEvent" not in str(span.attributes)


class _AsyncMissingFieldCalendarEvent(BaseModel):
    # Absent from the recorded body, so parsing it must fail.
    field_that_is_never_present: str


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="AsyncResponses.parse requires a newer openai SDK",
)
@pytest.mark.asyncio()
async def test_async_responses_with_raw_response_parse_defers_validation(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """``with_raw_response.parse()`` keeps validation deferred (async)."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_parse_basic[content_mode0].yaml"
    ):
        raw_response = (
            await async_openai_client.responses.with_raw_response.parse(
                model=DEFAULT_MODEL,
                instructions=SYSTEM_INSTRUCTIONS,
                input=USER_ONLY_PROMPT[0]["content"],
                text_format=_AsyncMissingFieldCalendarEvent,
                stream=False,
            )
        )

        (span,) = span_exporter.get_finished_spans()
        assert_all_attributes(
            span,
            DEFAULT_MODEL,
            True,
            "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237100",
            "gpt-4o-mini-2024-07-18",
            22,
            6,
            response_service_tier="default",
        )

        # Validation still happens only when the caller parses.
        with pytest.raises(ValidationError):
            raw_response.parse()


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="AsyncResponses.parse requires a newer openai SDK",
)
@pytest.mark.asyncio()
async def test_async_responses_with_raw_response_parse_captures_content(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """Content capture works for raw-response parse calls (async)."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_parse_basic[content_mode0].yaml"
    ):
        await async_openai_client.responses.with_raw_response.parse(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_AsyncMissingFieldCalendarEvent,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237100",
        "gpt-4o-mini-2024-07-18",
        22,
        6,
        response_service_tier="default",
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert "science fair" in json.dumps(output_messages)


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="AsyncResponses.parse requires a newer openai SDK",
)
@pytest.mark.asyncio()
async def test_async_responses_parse_api_error(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    """A parse call that fails at the API level still records telemetry."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_async_responses_create_api_error[content_mode0].yaml"
    ):
        with pytest.raises((BadRequestError, NotFoundError)) as exc_info:
            await async_openai_client.responses.parse(
                model=INVALID_MODEL,
                input="Hello",
                text_format=_AsyncParseCalendarEvent,
                stream=False,
            )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == INVALID_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )


@pytest.mark.asyncio()
@pytest.mark.parametrize("raw_response", [False, True], ids=["direct", "raw"])
@pytest.mark.parametrize(
    ("operation", "drain", "expected_reasons"),
    [
        pytest.param("create", False, ("interrupted",), id="create_close"),
        pytest.param("create", True, None, id="create_eof"),
        pytest.param("retrieve", False, ("interrupted",), id="retrieve_close"),
        pytest.param("retrieve", True, ("error",), id="retrieve_eof"),
    ],
)
async def test_async_responses_stream_missing_terminal_event_finish_reasons(
    span_exporter,
    instrument_no_content,
    raw_response,
    operation,
    drain,
    expected_reasons,
):
    client = AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=_httpx.AsyncClient(
            transport=_httpx.MockTransport(_non_terminal_responses_sse_handler)
        ),
    )
    resource = (
        client.responses.with_raw_response
        if raw_response
        else client.responses
    )
    if operation == "create":
        result = await resource.create(
            model=DEFAULT_MODEL, input="hi", stream=True
        )
    else:
        result = await resource.retrieve("resp_stream_1", stream=True)
    stream = result.parse() if raw_response else result

    if drain:
        assert len([event async for event in stream]) == 1
    else:
        await anext(stream)
        await stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if expected_reasons is None:
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    else:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
            == expected_reasons
        )


@pytest.mark.asyncio()
@pytest.mark.parametrize("operation", ["create", "retrieve"])
@pytest.mark.parametrize("read_mode", ["closed", "full_raw", "consumed"])
async def test_async_responses_raw_response_stream_unparsed_finish_reasons(
    span_exporter,
    instrument_no_content,
    operation,
    read_mode,
):
    client = AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=_httpx.AsyncClient(
            transport=_httpx.MockTransport(_non_terminal_responses_sse_handler)
        ),
    )
    resource = client.responses.with_raw_response
    if operation == "create":
        raw = await resource.create(
            model=DEFAULT_MODEL, input="hi", stream=True
        )
    else:
        raw = await resource.retrieve("resp_stream_1", stream=True)

    if read_mode == "consumed":
        assert await raw.http_response.aread()
    elif read_mode == "full_raw":
        assert b"".join(
            [chunk async for chunk in raw.http_response.aiter_raw()]
        )
    else:
        await raw.http_response.aclose()
        assert not raw.http_response.is_stream_consumed

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if read_mode in ("consumed", "full_raw"):
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    else:
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("interrupted",)


@pytest.mark.asyncio()
async def test_async_responses_stream_response_aclose_during_pending_read_preserves_terminal_event(
    span_exporter, instrument_no_content
):
    """Closing ``stream.response`` during a read defers to the read's event."""
    _skip_if_not_latest()

    class _PendingReadAsyncStream(_httpx.AsyncByteStream):
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.closed = False
            self.stream = None

        async def __aiter__(self):
            assert self.stream is not None
            await self.stream.response.aclose()
            assert self.closed
            assert not span_exporter.get_finished_spans()
            yield self._body

        async def aclose(self) -> None:
            self.closed = True

    byte_stream = _PendingReadAsyncStream(_completed_responses_sse_body())
    async with _httpx.AsyncClient(
        transport=_httpx.MockTransport(
            lambda _request: _httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=byte_stream,
            )
        )
    ) as http_client:
        client = AsyncOpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=http_client,
        )
        stream = await client.responses.create(
            model=DEFAULT_MODEL, input="hi", stream=True
        )
        byte_stream.stream = stream
        event = await anext(stream)

    _assert_completed_stream_span(span_exporter, event)
