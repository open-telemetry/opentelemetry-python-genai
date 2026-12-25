# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-locals,too-many-lines

import json

import openai._base_client as base_client
import pytest
from openai import (
    APIConnectionError,
    AsyncOpenAI,
    AsyncStream,
    NotFoundError,
)
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from opentelemetry.instrumentation.genai.openai import (
    OpenAIInstrumentor,
    patch,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_chat_completions import (
    _CHAT_EARLY_CLOSE_CASES,
    _assert_chat_early_close_span,
    _chat_sse_handler,
    _chat_stream_chunk,
)
from .test_utils import (
    CACHEABLE_MESSAGES,
    DEFAULT_MODEL,
    EXPECTED_TOOL_DEFINITIONS,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    MULTIMODAL_PROMPT,
    REASONING_MODEL,
    REASONING_PROMPT,
    USER_ONLY_EXPECTED_INPUT_MESSAGES,
    USER_ONLY_PROMPT,
    WEATHER_TOOL_EXPECTED_INPUT_MESSAGES,
    WEATHER_TOOL_PROMPT,
    assert_all_attributes,
    assert_cache_attributes,
    assert_inference_event_without_content,
    assert_message_in_logs,
    assert_messages_attribute,
    assert_reasoning_attributes,
    format_simple_expected_output_message,
    format_text_output_messages,
    get_current_weather_tool_definition,
)

# Newer openai releases vendor httpx as httpx2.
httpx = getattr(base_client, "httpx2", None) or base_client.httpx


@pytest.mark.asyncio()
async def test_async_chat_completion_with_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_async_chat_completion_with_content.yaml"):
        response = await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )
    assert_cache_attributes(spans[0], response.usage)
    assert_reasoning_attributes(spans[0], response.usage)

    if latest_experimental_enabled:
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_simple_expected_output_message(
                response.choices[0].message.content
            ),
        )
    else:
        logs = log_exporter.get_finished_logs()
        assert len(logs) == 2

        user_message = {"content": USER_ONLY_PROMPT[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response.choices[0].message.content,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_reports_cached_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_cached_tokens.yaml"):
        await async_openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=False,
        )
        response = await async_openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=False,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert_cache_attributes(
        spans[-1],
        response.usage,
        require_cache_read=True,
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_reports_cached_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_streaming_cached_tokens.yaml"):
        await async_openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=False,
        )
        stream = await async_openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=True,
            stream_options={"include_usage": True},
        )
        usage = None
        async for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert usage is not None
    assert_cache_attributes(
        spans[-1],
        usage,
        require_cache_read=True,
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_reports_reasoning_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_reasoning_tokens.yaml"):
        response = await async_openai_client.chat.completions.create(
            messages=REASONING_PROMPT,
            model=REASONING_MODEL,
            stream=False,
            extra_body={
                "max_completion_tokens": 1024,
                "reasoning_effort": "medium",
            },
        )

    spans = span_exporter.get_finished_spans()
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 1024
    )
    assert_reasoning_attributes(
        spans[0], response.usage, require_reasoning=True
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_captures_multimodal_input(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette("chat_completions_multimodal_conformance.yaml"):
        await async_openai_client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=MULTIMODAL_PROMPT,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_no_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_async_chat_completion_no_content.yaml"):
        response = await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_inference_event_without_content(logs)
        assert "gen_ai.input.messages" not in spans[0].attributes
        assert "gen_ai.output.messages" not in spans[0].attributes
    else:
        assert len(logs) == 2

        assert_message_in_logs(logs[0], "gen_ai.user.message", None, spans[0])

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant"},
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_bad_endpoint(
    span_exporter, instrument_no_content
):
    latest_experimental_enabled = is_experimental_mode()
    client = AsyncOpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        await client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            timeout=0.1,
        )

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        server_address="localhost",
    )
    assert 4242 == spans[0].attributes[ServerAttributes.SERVER_PORT]
    assert (
        "openai.APIConnectionError"
        == spans[0].attributes[ErrorAttributes.ERROR_TYPE]
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_404(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    llm_model_value = "this-model-does-not-exist"

    with vcr.use_cassette("test_async_chat_completion_404.yaml"):
        with pytest.raises(NotFoundError):
            await async_openai_client.chat.completions.create(
                messages=USER_ONLY_PROMPT,
                model=llm_model_value,
            )

    spans = span_exporter.get_finished_spans()

    assert_all_attributes(
        spans[0], llm_model_value, latest_experimental_enabled
    )
    assert (
        "openai.NotFoundError"
        == spans[0].attributes[ErrorAttributes.ERROR_TYPE]
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_api_exception_propagates(
    async_openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_async_chat_completion_404.yaml"):
        with pytest.raises(NotFoundError):
            await async_openai_client.chat.completions.create(
                messages=USER_ONLY_PROMPT,
                model="this-model-does-not-exist",
            )


@pytest.mark.asyncio()
async def test_async_chat_completion_extra_params(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette("test_async_chat_completion_extra_params.yaml"):
        response = await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            seed=42,
            temperature=0.5,
            max_tokens=50,
            stream=False,
            extra_body={"service_tier": "default"},
            response_format={"type": "text"},
        )

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_SEED] == 42
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.5
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert spans[0].attributes[GEN_AI_REQUEST_SERVICE_TIER] == "default"

    output_type_attr_key = (
        GenAIAttributes.GEN_AI_OUTPUT_TYPE
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_OPENAI_REQUEST_RESPONSE_FORMAT
    )
    assert spans[0].attributes[output_type_attr_key] == "text"


@pytest.mark.asyncio()
async def test_async_chat_completion_records_auto_service_tier(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_async_chat_completion_auto_service_tier.yaml"):
        await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=False,
            extra_body={"service_tier": "auto"},
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


@pytest.mark.asyncio()
async def test_async_chat_completion_multiple_choices(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette("test_async_chat_completion_multiple_choices.yaml"):
        response = await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, n=2, stream=False
        )

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()

    if latest_experimental_enabled:
        expected_output_messages = [
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": response.choices[0].message.content,
                    }
                ],
                "finish_reason": "stop",
            },
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": response.choices[1].message.content,
                    }
                ],
                "finish_reason": "stop",
            },
        ]

        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            expected_output_messages,
        )
    else:
        assert len(logs) == 3  # 1 user message + 2 choice messages

        user_message = {"content": USER_ONLY_PROMPT[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event_0 = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response.choices[0].message.content,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event_0, spans[0]
        )

        choice_event_1 = {
            "index": 1,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response.choices[1].message.content,
            },
        }
        assert_message_in_logs(
            logs[2], "gen_ai.choice", choice_event_1, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_with_raw_response(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette("test_async_chat_completion_with_raw_response.yaml"):
        response = await async_openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
        )
    response = response.parse()
    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_simple_expected_output_message(
                response.choices[0].message.content
            ),
        )
    else:
        assert len(logs) == 2

        user_message = {"content": USER_ONLY_PROMPT[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response.choices[0].message.content,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_chat_completion_with_raw_response_streaming(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = await async_openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

    assert "openai-version" in raw_response.headers
    assert raw_response.request_id is not None

    response = raw_response.parse()

    message_content = ""
    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    async for chunk in response:
        if chunk.choices:
            message_content += chunk.choices[0].delta.content or ""
        # get the last chunk
        if getattr(chunk, "usage", None):
            response_stream_usage = chunk.usage
            response_stream_model = chunk.model
            response_stream_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
        response_service_tier="default",
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_inference_event_without_content(logs)

        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_text_output_messages(message_content),
        )
    else:
        assert len(logs) == 2

        user_message = {"content": USER_ONLY_PROMPT[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": message_content,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_with_streaming_response_parse(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """``AsyncAPIResponse.parse()`` is a coroutine, and must still be traced.

    The async client's ``with_streaming_response`` is the only raw-response
    entry point whose ``parse()`` is ``async``, so it returns a coroutine
    rather than a stream.
    """
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        async with (
            async_openai_client.chat.completions.with_streaming_response.create(
                messages=USER_ONLY_PROMPT,
                model=DEFAULT_MODEL,
                stream=True,
                stream_options={"include_usage": True},
            ) as raw_response
        ):
            assert "openai-version" in raw_response.headers

            message_content = ""
            usage = model = response_id = None
            async for chunk in await raw_response.parse():
                if chunk.choices:
                    message_content += chunk.choices[0].delta.content or ""
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                    model = chunk.model
                    response_id = chunk.id

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        is_experimental_mode(),
        response_id,
        model,
        usage.prompt_tokens,
        usage.completion_tokens,
        response_service_tier="default",
    )
    if is_experimental_mode():
        assert_messages_attribute(
            span.attributes["gen_ai.output.messages"],
            format_text_output_messages(message_content),
        )


@pytest.mark.asyncio()
async def test_abandoned_async_streaming_response_still_emits_span(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    """Walking away from a parsed stream must still end its span.

    An early ``break`` leaves a wrapper nobody drained. Exiting the
    ``with_streaming_response`` block closes the http response, and the close
    fallback closes the wrapper so it finalizes with what it saw.
    """
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        async with (
            async_openai_client.chat.completions.with_streaming_response.create(
                messages=USER_ONLY_PROMPT,
                model=DEFAULT_MODEL,
                stream=True,
                stream_options={"include_usage": True},
            ) as raw_response
        ):
            async for _chunk in await raw_response.parse():
                break

    (span,) = span_exporter.get_finished_spans()
    assert span.end_time is not None
    # The one chunk that was read is on the span; the rest never arrived.
    assert span.attributes["gen_ai.response.id"]


class _CustomChatCompletion(ChatCompletion):
    """Caller-defined response type passed to non-streaming parse(to=...)."""


class _UnrelatedChunk(BaseModel):
    """A chunk type unrelated to ChatCompletionChunk."""

    foo: str = "bar"


@pytest.mark.asyncio()
async def test_async_chat_completion_with_raw_response_parse_to_custom_type(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    # On the non-streaming path we call parse() internally to read telemetry;
    # it must not stop the caller from parsing into their own type.
    with vcr.use_cassette("test_async_chat_completion_with_raw_response.yaml"):
        raw_response = await async_openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
        )

    response = raw_response.parse(to=_CustomChatCompletion)

    assert isinstance(response, _CustomChatCompletion)
    assert response.choices[0].message.content

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_with_raw_response_streaming_unknown_chunk_type(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    # Parsing the raw stream into a chunk type we don't recognize must not break
    # iteration: the caller drains the same chunks it would with instrumentation
    # disabled, and the span still closes (empty telemetry) instead of leaking.
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = await async_openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

    response = raw_response.parse(to=AsyncStream[_UnrelatedChunk])

    chunks = [chunk async for chunk in response]
    assert len(chunks) > 0  # drained fine, same as disabled instrumentation

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1  # span closed, did not leak
    assert spans[0].end_time is not None


@pytest.mark.asyncio()
async def test_async_chat_completion_with_raw_response_streaming_read_without_parse(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    # A caller can drain the raw streaming body straight off the underlying
    # httpx response without ever calling parse(). No stream wrapper is built,
    # so telemetry is empty, but the span must still close (via aclose) instead
    # of leaking.
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = await async_openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

        body = b"".join(
            [chunk async for chunk in raw_response.http_response.aiter_bytes()]
        )

    assert body  # drained the raw SSE bytes, same as disabled instrumentation

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1  # span closed, did not leak
    assert spans[0].end_time is not None
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        not in spans[0].attributes
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_tool_calls_with_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_chat_completion_tool_calls_with_content.yaml"
    ):
        await chat_completion_tool_call(
            span_exporter,
            log_exporter,
            async_openai_client,
            True,
            is_experimental_mode(),
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_tool_calls_no_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_chat_completion_tool_calls_no_content.yaml"
    ):
        await chat_completion_tool_call(
            span_exporter,
            log_exporter,
            async_openai_client,
            False,
            is_experimental_mode(),
        )


async def chat_completion_tool_call(
    span_exporter,
    log_exporter,
    async_openai_client,
    expect_content,
    latest_experimental_enabled,
):
    # pylint: disable=too-many-statements

    messages_value = WEATHER_TOOL_PROMPT.copy()
    response_0 = await async_openai_client.chat.completions.create(
        messages=messages_value,
        model=DEFAULT_MODEL,
        tool_choice="auto",
        tools=[get_current_weather_tool_definition()],
    )

    # sanity check
    assert "tool_calls" in response_0.choices[0].finish_reason

    # final request
    messages_value.append(
        {
            "role": "assistant",
            "tool_calls": response_0.choices[0].message.to_dict()[
                "tool_calls"
            ],
        }
    )

    tool_call_result_0 = {
        "role": "tool",
        "content": "50 degrees and raining",
        "tool_call_id": response_0.choices[0].message.tool_calls[0].id,
    }
    tool_call_result_1 = {
        "role": "tool",
        "content": "70 degrees and sunny",
        "tool_call_id": response_0.choices[0].message.tool_calls[1].id,
    }

    messages_value.append(tool_call_result_0)
    messages_value.append(tool_call_result_1)

    response_1 = await async_openai_client.chat.completions.create(
        messages=messages_value, model=DEFAULT_MODEL
    )

    # sanity check
    assert "stop" in response_1.choices[0].finish_reason

    # validate both calls
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_0.id,
        response_0.model,
        response_0.usage.prompt_tokens,
        response_0.usage.completion_tokens,
    )
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)
    assert_all_attributes(
        spans[1],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_1.id,
        response_1.model,
        response_1.usage.prompt_tokens,
        response_1.usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        if not expect_content:
            assert "gen_ai.tool.definitions" not in spans[0].attributes
            assert "gen_ai.tool.definitions" not in spans[1].attributes
        else:
            # first call
            assert_messages_attribute(
                spans[0].attributes["gen_ai.input.messages"],
                WEATHER_TOOL_EXPECTED_INPUT_MESSAGES,
            )

            first_output = [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "tool_call",
                            "id": response_0.choices[0]
                            .message.tool_calls[0]
                            .id,
                            "name": "get_current_weather",
                            "arguments": {"location": "Seattle, WA"},
                        },
                        {
                            "type": "tool_call",
                            "id": response_0.choices[0]
                            .message.tool_calls[1]
                            .id,
                            "name": "get_current_weather",
                            "arguments": {"location": "San Francisco, CA"},
                        },
                    ],
                    "finish_reason": "tool_call",
                }
            ]
            assert_messages_attribute(
                spans[0].attributes["gen_ai.output.messages"], first_output
            )

            assert_messages_attribute(
                spans[0].attributes["gen_ai.tool.definitions"],
                EXPECTED_TOOL_DEFINITIONS,
            )
            assert "gen_ai.tool.definitions" not in spans[1].attributes

            # second call
            del first_output[0]["finish_reason"]
            second_input = []
            second_input += WEATHER_TOOL_EXPECTED_INPUT_MESSAGES.copy()
            second_input += first_output
            second_input += [
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": response_0.choices[0]
                            .message.tool_calls[0]
                            .id,
                            "response": tool_call_result_0["content"],
                        }
                    ],
                },
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": response_0.choices[0]
                            .message.tool_calls[1]
                            .id,
                            "response": tool_call_result_1["content"],
                        }
                    ],
                },
            ]

            assert_messages_attribute(
                spans[1].attributes["gen_ai.input.messages"], second_input
            )

            assert_messages_attribute(
                spans[1].attributes["gen_ai.output.messages"],
                [
                    {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "text",
                                "content": response_1.choices[
                                    0
                                ].message.content,
                            },
                        ],
                        "finish_reason": "stop",
                    }
                ],
            )
    else:
        assert len(logs) == 9  # 3 logs for first completion, 6 for second

        # call one
        system_message = (
            {"content": messages_value[0]["content"]}
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[0], "gen_ai.system.message", system_message, spans[0]
        )

        user_message = (
            {"content": messages_value[1]["content"]}
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[1], "gen_ai.user.message", user_message, spans[0]
        )

        function_call_0 = {"name": "get_current_weather"}
        function_call_1 = {"name": "get_current_weather"}
        if expect_content:
            function_call_0["arguments"] = (
                response_0.choices[0]
                .message.tool_calls[0]
                .function.arguments.replace("\n", "")
            )
            function_call_1["arguments"] = (
                response_0.choices[0]
                .message.tool_calls[1]
                .function.arguments.replace("\n", "")
            )

        choice_event = {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": response_0.choices[0].message.tool_calls[0].id,
                        "type": "function",
                        "function": function_call_0,
                    },
                    {
                        "id": response_0.choices[0].message.tool_calls[1].id,
                        "type": "function",
                        "function": function_call_1,
                    },
                ],
            },
        }
        assert_message_in_logs(
            logs[2], "gen_ai.choice", choice_event, spans[0]
        )

        # call two
        system_message = (
            {"content": messages_value[0]["content"]}
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[3], "gen_ai.system.message", system_message, spans[1]
        )

        user_message = (
            {"content": messages_value[1]["content"]}
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[4], "gen_ai.user.message", user_message, spans[1]
        )

        assistant_tool_call = {"tool_calls": messages_value[2]["tool_calls"]}
        if not expect_content:
            assistant_tool_call["tool_calls"][0]["function"]["arguments"] = (
                None
            )
            assistant_tool_call["tool_calls"][1]["function"]["arguments"] = (
                None
            )

        assert_message_in_logs(
            logs[5], "gen_ai.assistant.message", assistant_tool_call, spans[1]
        )

        tool_message_0 = {
            "id": tool_call_result_0["tool_call_id"],
            "content": tool_call_result_0["content"]
            if expect_content
            else None,
        }

        assert_message_in_logs(
            logs[6], "gen_ai.tool.message", tool_message_0, spans[1]
        )

        tool_message_1 = {
            "id": tool_call_result_1["tool_call_id"],
            "content": tool_call_result_1["content"]
            if expect_content
            else None,
        }

        assert_message_in_logs(
            logs[7], "gen_ai.tool.message", tool_message_1, spans[1]
        )

        message = {
            "role": "assistant",
            "content": response_1.choices[0].message.content
            if expect_content
            else None,
        }
        choice = {
            "index": 0,
            "finish_reason": "stop",
            "message": message,
        }
        assert_message_in_logs(logs[8], "gen_ai.choice", choice, spans[1])


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    llm_model_value = "gpt-4"

    kwargs = {
        "model": llm_model_value,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    response_stream_result = ""
    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        response = await async_openai_client.chat.completions.create(**kwargs)
        async for chunk in response:
            if chunk.choices:
                response_stream_result += chunk.choices[0].delta.content or ""

            # get the last chunk
            if getattr(chunk, "usage", None):
                response_stream_usage = chunk.usage
                response_stream_model = chunk.model
                response_stream_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        llm_model_value,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
    )
    assert_cache_attributes(spans[0], response_stream_usage)
    assert_reasoning_attributes(spans[0], response_stream_usage)

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_text_output_messages(response_stream_result),
        )
    else:
        assert len(logs) == 2

        user_message = {"content": "Say this is a test"}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response_stream_result,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_reports_reasoning_tokens(
    span_exporter, async_openai_client, instrument_no_content, vcr
):
    usage = None
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = await async_openai_client.chat.completions.create(
            messages=REASONING_PROMPT,
            model=REASONING_MODEL,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={
                "max_completion_tokens": 1024,
                "reasoning_effort": "medium",
            },
        )
        async for chunk in response:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage

    assert usage is not None
    spans = span_exporter.get_finished_spans()
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 1024
    )
    assert_reasoning_attributes(spans[0], usage, require_reasoning=True)


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_captures_multimodal_input(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette(
        "test_chat_completion_streaming_multimodal_input.yaml"
    ):
        response = await async_openai_client.chat.completions.create(
            model="gpt-4.1",
            messages=MULTIMODAL_PROMPT,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for _ in response:
            pass

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_user_exception_propagates(
    span_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    llm_model_value = "gpt-4"
    kwargs = {
        "model": llm_model_value,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    response_stream_model = None
    response_stream_id = None

    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        response = await async_openai_client.chat.completions.create(**kwargs)
        with pytest.raises(RuntimeError, match="user failure"):
            async with response:
                async for chunk in response:
                    response_stream_model = chunk.model
                    response_stream_id = chunk.id
                    raise RuntimeError("user failure")

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        llm_model_value,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
    )
    assert "RuntimeError" == spans[0].attributes[ErrorAttributes.ERROR_TYPE]


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_not_complete(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()

    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
    }

    response_stream_model = None
    response_stream_id = None
    response_stream_result = ""

    with vcr.use_cassette(
        "test_async_chat_completion_streaming_not_complete.yaml"
    ):
        response = await async_openai_client.chat.completions.create(**kwargs)
        idx = 0
        async for chunk in response:
            if chunk.choices:
                response_stream_result += chunk.choices[0].delta.content or ""
            if idx == 1:
                # fake a stop
                break

            if chunk.model:
                response_stream_model = chunk.model
            if chunk.id:
                response_stream_id = chunk.id
            idx += 1

        if latest_experimental_enabled:
            await response.close()
        else:
            response.close()
    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert spans[0].attributes["gen_ai.response.finish_reasons"] == (
            "interrupted",
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_text_output_messages(response_stream_result),
        )
    else:
        assert len(logs) == 2

        user_message = {"content": "Say this is a test"}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "error",
            "message": {
                "role": "assistant",
                "content": response_stream_result,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_stream_helper(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    if not hasattr(async_openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    latest_experimental_enabled = is_experimental_mode()
    llm_model_value = "gpt-4"
    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        async with async_openai_client.chat.completions.stream(
            model=llm_model_value,
            messages=USER_ONLY_PROMPT,
            stream_options={"include_usage": True},
        ) as stream:
            completion = await stream.get_final_completion()

    response_stream_result = completion.choices[0].message.content
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        llm_model_value,
        latest_experimental_enabled,
        completion.id,
        completion.model,
        completion.usage.prompt_tokens,
        completion.usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            format_text_output_messages(response_stream_result),
        )
    else:
        assert len(logs) == 2
        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response_stream_result,
            },
        }
        assert_message_in_logs(
            logs[1], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_stream_helper_not_complete(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    if not hasattr(async_openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    with vcr.use_cassette(
        "test_async_chat_completion_streaming_not_complete.yaml"
    ):
        async with async_openai_client.chat.completions.stream(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
        ) as stream:
            async for _ in stream:
                break

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes


@pytest.mark.asyncio()
async def test_async_chat_completion_stream_helper_user_exception(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    if not hasattr(async_openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    with vcr.use_cassette(
        "test_async_chat_completion_streaming_not_complete.yaml"
    ):
        with pytest.raises(RuntimeError, match="user failure"):
            async with async_openai_client.chat.completions.stream(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
            ):
                raise RuntimeError("user failure")

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_stream_helper_user_exception_reentrant_hook(
    span_exporter, async_openai_client, instrument_with_content, vcr
):
    if not hasattr(async_openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    nested = []

    # See the sync test: the hook opens another streaming request before
    # the outer stream wrapper exists.
    async def open_nested_stream(response: httpx.Response) -> None:
        if nested:
            return
        nested.append(
            await async_openai_client.chat.completions.create(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
            )
        )
        await nested[0].close()

    client = AsyncOpenAI(
        http_client=httpx.AsyncClient(
            event_hooks={"response": [open_nested_stream]}
        )
    )
    with vcr.use_cassette(
        "test_async_chat_completion_streaming_not_complete.yaml",
        allow_playback_repeats=True,
    ):
        with pytest.raises(RuntimeError, match="user failure"):
            async with client.chat.completions.stream(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
            ):
                raise RuntimeError("user failure")

        # The caller's exception belongs to the outer stream's span.
        error_types = [
            span.attributes.get(ErrorAttributes.ERROR_TYPE)
            for span in span_exporter.get_finished_spans()
        ]
        assert error_types.count("RuntimeError") == 1


@pytest.mark.asyncio()
async def test_async_chat_completion_multiple_choices_streaming(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    messages_value = WEATHER_TOOL_PROMPT.copy()

    with vcr.use_cassette(
        "test_async_chat_completion_multiple_choices_streaming.yaml"
    ):
        response_0 = await async_openai_client.chat.completions.create(
            messages=messages_value,
            model=DEFAULT_MODEL,
            n=2,
            stream=True,
            stream_options={"include_usage": True},
        )

        response_stream_usage = None
        response_stream_model = None
        response_stream_id = None
        # two strings for each choice
        response_stream_result = ["", ""]
        finish_reasons = ["", ""]
        async for chunk in response_0:
            if chunk.choices:
                for choice in chunk.choices:
                    response_stream_result[choice.index] += (
                        choice.delta.content or ""
                    )
                    if choice.finish_reason:
                        finish_reasons[choice.index] = choice.finish_reason

            # get the last chunk
            if getattr(chunk, "usage", None):
                response_stream_usage = chunk.usage
                response_stream_model = chunk.model
                response_stream_id = chunk.id

        # sanity check
        assert "stop" == finish_reasons[0]

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
    )

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        expected_output_messages = [
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": "".join(response_stream_result[0]),
                    }
                ],
            },
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": "".join(response_stream_result[1]),
                    }
                ],
            },
        ]
        assert_messages_attribute(
            spans[0].attributes["gen_ai.input.messages"],
            WEATHER_TOOL_EXPECTED_INPUT_MESSAGES,
        )
        assert_messages_attribute(
            spans[0].attributes["gen_ai.output.messages"],
            expected_output_messages,
        )
    else:
        assert len(logs) == 4

        system_message = {"content": messages_value[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.system.message", system_message, spans[0]
        )

        user_message = {
            "content": "What's the weather in Seattle and San Francisco today?"
        }
        assert_message_in_logs(
            logs[1], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event_0 = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "".join(response_stream_result[0]),
            },
        }
        assert_message_in_logs(
            logs[2], "gen_ai.choice", choice_event_0, spans[0]
        )

        choice_event_1 = {
            "index": 1,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "".join(response_stream_result[1]),
            },
        }
        assert_message_in_logs(
            logs[3], "gen_ai.choice", choice_event_1, spans[0]
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_multiple_tools_streaming_with_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_chat_completion_multiple_tools_streaming_with_content.yaml"
    ):
        await async_chat_completion_multiple_tools_streaming(
            span_exporter,
            log_exporter,
            async_openai_client,
            True,
            is_experimental_mode(),
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_multiple_tools_streaming_no_content(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_no_content,
    vcr,
):
    with vcr.use_cassette(
        "test_async_chat_completion_multiple_tools_streaming_no_content.yaml"
    ):
        await async_chat_completion_multiple_tools_streaming(
            span_exporter,
            log_exporter,
            async_openai_client,
            False,
            is_experimental_mode(),
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_unsampled(
    span_exporter,
    log_exporter,
    async_openai_client,
    instrument_with_content_unsampled,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()

    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    response_stream_result = ""
    with vcr.use_cassette(
        "test_async_chat_completion_streaming_unsampled.yaml"
    ):
        response = await async_openai_client.chat.completions.create(**kwargs)
        async for chunk in response:
            if chunk.choices:
                response_stream_result += chunk.choices[0].delta.content or ""

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 0

    logs = log_exporter.get_finished_logs()
    if not latest_experimental_enabled:
        assert len(logs) == 2

        user_message = {"content": "Say this is a test"}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, None
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response_stream_result,
            },
        }
        assert_message_in_logs(logs[1], "gen_ai.choice", choice_event, None)

        assert logs[0].log_record.trace_id is not None
        assert logs[0].log_record.span_id is not None
        assert not logs[0].log_record.trace_flags.sampled

        assert logs[0].log_record.trace_id == logs[1].log_record.trace_id
        assert logs[0].log_record.span_id == logs[1].log_record.span_id
        assert logs[0].log_record.trace_flags == logs[1].log_record.trace_flags


async def async_chat_completion_multiple_tools_streaming(
    span_exporter,
    log_exporter,
    async_openai_client,
    expect_content,
    latest_experimental_enabled,
):
    messages_value = WEATHER_TOOL_PROMPT.copy()

    response = await async_openai_client.chat.completions.create(
        messages=messages_value,
        model=DEFAULT_MODEL,
        tool_choice="auto",
        tools=[get_current_weather_tool_definition()],
        stream=True,
        stream_options={"include_usage": True},
    )

    finish_reason = None
    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    # two tools
    tool_names = ["", ""]
    tool_call_ids = ["", ""]
    tool_args = ["", ""]
    async for chunk in response:
        if chunk.choices:
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
            for tool_call in chunk.choices[0].delta.tool_calls or []:
                t_idx = tool_call.index
                if tool_call.id:
                    tool_call_ids[t_idx] = tool_call.id
                if tool_call.function:
                    if tool_call.function.arguments:
                        tool_args[t_idx] += tool_call.function.arguments
                    if tool_call.function.name:
                        tool_names[t_idx] = tool_call.function.name

        # get the last chunk
        if getattr(chunk, "usage", None):
            response_stream_usage = chunk.usage
            response_stream_model = chunk.model
            response_stream_id = chunk.id

    # sanity check
    assert "tool_calls" == finish_reason

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
    )

    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)

    logs = log_exporter.get_finished_logs()
    if latest_experimental_enabled:
        if expect_content:
            # first call
            assert_messages_attribute(
                spans[0].attributes["gen_ai.input.messages"],
                WEATHER_TOOL_EXPECTED_INPUT_MESSAGES,
            )

            first_output = [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "tool_call",
                            "id": tool_call_ids[0],
                            "name": "get_current_weather",
                            "arguments": {"location": "Seattle, WA"},
                        },
                        {
                            "type": "tool_call",
                            "id": tool_call_ids[1],
                            "name": "get_current_weather",
                            "arguments": {"location": "San Francisco, CA"},
                        },
                    ],
                }
            ]
            assert_messages_attribute(
                spans[0].attributes["gen_ai.output.messages"], first_output
            )
            assert_messages_attribute(
                spans[0].attributes["gen_ai.tool.definitions"],
                EXPECTED_TOOL_DEFINITIONS,
            )
    else:
        assert len(logs) == 3

        system_message = (
            {"content": messages_value[0]["content"]}
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[0], "gen_ai.system.message", system_message, spans[0]
        )

        user_message = (
            {
                "content": "What's the weather in Seattle and San Francisco today?"
            }
            if expect_content
            else None
        )
        assert_message_in_logs(
            logs[1], "gen_ai.user.message", user_message, spans[0]
        )

        choice_event = {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": tool_call_ids[0],
                        "type": "function",
                        "function": {
                            "name": tool_names[0],
                            "arguments": (
                                tool_args[0].replace("\n", "")
                                if expect_content
                                else None
                            ),
                        },
                    },
                    {
                        "id": tool_call_ids[1],
                        "type": "function",
                        "function": {
                            "name": tool_names[1],
                            "arguments": (
                                tool_args[1].replace("\n", "")
                                if expect_content
                                else None
                            ),
                        },
                    },
                ],
            },
        }
        assert_message_in_logs(
            logs[2], "gen_ai.choice", choice_event, spans[0]
        )


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("chunks", "read_count", "expected_reasons", "expected_messages"),
    _CHAT_EARLY_CLOSE_CASES,
)
async def test_async_chat_completion_stream_early_close_finish_reasons(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    content_capture,
    chunks,
    read_count,
    expected_reasons,
    expected_messages,
):
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        client = AsyncOpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(_chat_sse_handler(chunks))
            ),
        )
        stream = await client.chat.completions.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        for _ in range(read_count):
            await anext(stream)
        await stream.close()

    (span,) = span_exporter.get_finished_spans()
    _assert_chat_early_close_span(
        span, content_capture, expected_reasons, expected_messages
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_raw_response_stream_eof_without_finish_reason(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    content_capture,
):
    chunks = [_chat_stream_chunk([(0, "hi", None)])]
    with instrument(
        OpenAIInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        client = AsyncOpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(_chat_sse_handler(chunks))
            ),
        )
        raw = await client.chat.completions.with_raw_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        received = [chunk async for chunk in raw.parse()]
        assert len(received) == 1

    (span,) = span_exporter.get_finished_spans()
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert_messages_attribute(
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
            format_text_output_messages("hi"),
        )
    else:
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "streaming_response", [False, True], ids=["raw", "streaming"]
)
@pytest.mark.parametrize("read_mode", ["unread", "full_raw", "read"])
async def test_async_chat_completion_raw_response_stream_closed_without_parse(
    span_exporter,
    instrument_no_content,
    streaming_response,
    read_mode,
):
    chunks = [_chat_stream_chunk([(0, "hi", None)])]
    client = AsyncOpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_chat_sse_handler(chunks))
        ),
    )

    async def _consume(raw):
        if read_mode == "unread":
            return
        if read_mode == "full_raw":
            assert b"".join(
                [chunk async for chunk in raw.http_response.aiter_raw()]
            )
            return
        assert await raw.http_response.aread()

    if streaming_response:
        async with client.chat.completions.with_streaming_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        ) as raw:
            await _consume(raw)
    else:
        raw = await client.chat.completions.with_raw_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        await _consume(raw)
        await raw.http_response.aclose()

    (span,) = span_exporter.get_finished_spans()
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if read_mode == "unread":
        assert not raw.http_response.is_stream_consumed
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("interrupted",)
    else:
        assert raw.http_response.is_stream_consumed
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )


@pytest.mark.asyncio()
async def test_async_chat_completion_messages_generator_reaches_sdk(
    span_exporter, instrument_with_content
):
    """Async: a one-shot ``messages`` iterator must still reach the SDK."""
    seen = {}
    test_messages = [
        {"role": "user", "content": "Hello from async generator"},
    ]

    async def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=(msg for msg in test_messages),
    )

    assert seen["body"]["messages"] == test_messages
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "gen_ai.input.messages" in spans[0].attributes


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_messages_generator(
    span_exporter, instrument_with_content
):
    """Async: a ``messages`` generator with ``stream=True`` reaches the SDK and is recorded."""
    seen = {}

    async def respond(request):
        seen["body"] = json.loads(request.content)
        body = (
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
            '"created":1,"model":"gpt-4o-mini","choices":[{"index":0,'
            '"delta":{"role":"assistant","content":"Hi!"},'
            '"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    test_messages = [{"role": "user", "content": "hello"}]
    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=(msg for msg in test_messages),
        stream=True,
    )
    async for _ in stream:
        pass

    assert seen["body"]["messages"] == test_messages
    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}],
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_tools_generator_reaches_sdk(
    span_exporter, instrument_with_content
):
    """Async: a one-shot ``tools`` iterator must still reach the SDK."""
    seen = {}
    test_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    async def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather?"}],
        tools=(tool for tool in [test_tool]),
    )

    assert seen["body"]["tools"] == [test_tool]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_messages_attribute(
        spans[0].attributes["gen_ai.tool.definitions"],
        [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_generator_no_content_transparency(
    span_exporter, instrument_no_content, monkeypatch
):
    """Async: when content capture is disabled, generator inputs must reach the SDK
    unmaterialized by instrumentation and recorded spans must not contain content attributes."""
    extracted = []
    monkeypatch.setattr(
        patch, "_prepare_input_messages", lambda m: extracted.append(m) or []
    )
    monkeypatch.setattr(
        patch, "_prepare_tool_definitions", lambda t: extracted.append(t)
    )
    seen = {}
    test_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    def messages():
        message = {"role": "user", "content": ""}
        for text in ("first", "second"):
            message["content"] = text
            yield message

    async def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages(),
        tools=(tool for tool in [test_tool]),
    )

    assert seen["body"]["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]
    assert seen["body"]["tools"] == [test_tool]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "gen_ai.input.messages" not in spans[0].attributes
    assert "gen_ai.tool.definitions" not in spans[0].attributes
    assert extracted == []


_ASYNC_GENERATOR_TEST_COMPLETION = {
    "id": "chatcmpl-async-generator-test",
    "object": "chat.completion",
    "created": 1234567890,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hi!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    },
}


@pytest.mark.asyncio
async def test_async_chat_completion_messages_generator_reusing_mutable_dict(
    span_exporter, instrument_with_content
):
    """Async: same mutated dict yielded twice records both values."""

    seen = {}

    async def respond(request):
        seen["messages"] = json.loads(request.content)["messages"]
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    def messages():
        message = {"role": "user", "content": ""}
        for text in ("first", "second"):
            message["content"] = text
            yield message

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await client.chat.completions.create(
        model="gpt-4o-mini", messages=messages()
    )

    assert seen["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]
    spans = span_exporter.get_finished_spans()
    (span,) = spans
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        [
            {"role": "user", "parts": [{"type": "text", "content": text}]}
            for text in ("first", "second")
        ],
    )


@pytest.mark.asyncio
async def test_async_chat_completion_nested_content_iterator_captured(
    span_exporter, instrument_with_content
):
    """Async: an iterator nested in message content is captured per value."""
    seen = {}

    async def respond(request):
        seen.setdefault("bodies", []).append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": ({"type": "text", "text": t} for t in ("a", "b")),
            },
        ],
    )

    (body,) = seen["bodies"]
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    spans = span_exporter.get_finished_spans()
    (span,) = spans
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        [
            {
                "role": "user",
                "parts": [
                    {"type": "text", "content": text} for text in ("a", "b")
                ],
            }
        ],
    )


@pytest.mark.asyncio
async def test_async_chat_completion_generator_sdk_error_records_captured(
    span_exporter, instrument_with_content
):
    """Async: values the SDK consumed before the failure are recorded."""

    async def respond(request):
        return httpx.Response(
            200,
            json=_ASYNC_GENERATOR_TEST_COMPLETION,
        )

    def messages():
        yield {"role": "user", "content": "before the failure"}
        raise RuntimeError("generator exploded")

    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    with pytest.raises(RuntimeError, match="generator exploded"):
        await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages(),
        )

    spans = span_exporter.get_finished_spans()
    (span,) = spans
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        [
            {
                "role": "user",
                "parts": [{"type": "text", "content": "before the failure"}],
            }
        ],
    )


@pytest.mark.asyncio()
async def test_async_chat_completion_response_processing_error_ends_span(
    span_exporter, instrument_with_content, monkeypatch
):
    async def respond(request):
        return httpx.Response(200, json=_ASYNC_GENERATOR_TEST_COMPLETION)

    def raise_on_response(*args, **kwargs):
        raise RuntimeError("response processing failed")

    monkeypatch.setattr(
        "opentelemetry.instrumentation.genai.openai.patch._set_response_properties",
        raise_on_response,
    )
    client = AsyncOpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    with pytest.raises(RuntimeError, match="response processing failed"):
        await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
