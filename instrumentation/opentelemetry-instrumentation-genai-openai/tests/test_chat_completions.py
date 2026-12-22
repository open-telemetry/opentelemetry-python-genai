# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-locals,too-many-lines

import json
import logging
import os

import openai._base_client as base_client
import pytest
from openai import (
    NOT_GIVEN,
    APIConnectionError,
    NotFoundError,
    OpenAI,
    Stream,
)
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import BaseModel

try:
    from openai import not_given  # pylint: disable=no-name-in-module
except ImportError:
    not_given = NOT_GIVEN

from opentelemetry import trace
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

from .test_utils import (
    AUDIO_AND_FILE_EXPECTED_INPUT_MESSAGES,
    AUDIO_AND_FILE_PROMPT,
    CACHEABLE_MESSAGES,
    DEFAULT_MODEL,
    EXPECTED_TOOL_DEFINITIONS,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    MULTIMODAL_PROMPT,
    REASONING_MODEL,
    REASONING_PROMPT,
    REFUSAL_PROMPT,
    REFUSAL_TEXT,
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


def test_chat_completion_with_content(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    print(
        f"latest_experimental_enabled={latest_experimental_enabled}, ENV_VAR={os.getenv('OTEL_SEMCONV_STABILITY_OPT_IN')}"
    )

    with vcr.use_cassette("test_chat_completion_with_content.yaml"):
        response = openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=False,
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


def test_chat_completion_reports_cached_tokens(
    span_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_cached_tokens.yaml"):
        openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=False,
        )
        response = openai_client.chat.completions.create(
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


def test_chat_completion_streaming_reports_cached_tokens(
    span_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_streaming_cached_tokens.yaml"):
        openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=False,
        )
        stream = openai_client.chat.completions.create(
            messages=CACHEABLE_MESSAGES,
            model=DEFAULT_MODEL,
            max_tokens=8,
            stream=True,
            stream_options={"include_usage": True},
        )
        usage = None
        for chunk in stream:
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


def test_chat_completion_reports_reasoning_tokens(
    span_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_reasoning_tokens.yaml"):
        response = openai_client.chat.completions.create(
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


def test_chat_completion_captures_multimodal_input(
    span_exporter, openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette("chat_completions_multimodal_conformance.yaml"):
        openai_client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=MULTIMODAL_PROMPT,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    )


def test_chat_completion_captures_audio_and_file_input(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # input_audio and file parts were dropped: audio becomes a blob with
    # the media type its format maps to, a file either a reference
    # (file_id) or a document blob (inline file_data).
    with vcr.use_cassette("test_chat_completion_audio_and_file_input.yaml"):
        openai_client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=AUDIO_AND_FILE_PROMPT,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        AUDIO_AND_FILE_EXPECTED_INPUT_MESSAGES,
    )


def test_chat_completion_captures_refusal_output(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # A refused completion carries content=None and the text in its own
    # `refusal` field, which used to leave the output message empty.
    with vcr.use_cassette("test_chat_completion_refusal.yaml"):
        response = openai_client.chat.completions.create(
            messages=REFUSAL_PROMPT,
            model=DEFAULT_MODEL,
            stream=False,
        )

    assert response.choices[0].message.content is None
    assert response.choices[0].message.refusal == REFUSAL_TEXT

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.output.messages"],
        format_simple_expected_output_message(REFUSAL_TEXT),
    )


def test_chat_completion_with_named_input_message(
    span_exporter, openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette(
        "test_chat_completion_with_named_input_message.yaml"
    ):
        openai_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": "Say this is a test",
                    "name": "Alice",
                }
            ],
            model=DEFAULT_MODEL,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    input_messages = span.attributes["gen_ai.input.messages"]
    assert len(input_messages) == 1
    assert input_messages[0]["name"] == "Alice"
    assert input_messages[0]["role"] == "user"


def test_chat_completion_handles_not_given(
    span_exporter,
    log_exporter,
    openai_client,
    instrument_no_content,
    vcr,
    caplog,
):
    caplog.set_level(logging.WARNING)
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette("test_chat_completion_handles_not_given.yaml"):
        response = openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=False,
            top_p=NOT_GIVEN,
            max_tokens=not_given,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        response_service_tier="default",
    )

    assert GenAIAttributes.GEN_AI_REQUEST_TOP_P not in span.attributes
    assert GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS not in span.attributes

    assert_no_invalid_type_warning(caplog)


def test_chat_completion_no_content(
    span_exporter, log_exporter, openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_no_content.yaml"):
        response = openai_client.chat.completions.create(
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


def test_chat_completion_bad_endpoint(
    span_exporter, metric_reader, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()

    client = OpenAI(base_url="http://localhost:4242")

    with vcr.use_cassette("test_chat_completion_bad_endpoint.yaml"):
        with pytest.raises(APIConnectionError):
            client.chat.completions.create(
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

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert (
        duration_metric.data.data_points[0].attributes[
            ErrorAttributes.ERROR_TYPE
        ]
        == "openai.APIConnectionError"
    )


def test_chat_completion_404(
    span_exporter, openai_client, metric_reader, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    llm_model_value = "this-model-does-not-exist"

    with vcr.use_cassette("test_chat_completion_404.yaml"):
        with pytest.raises(NotFoundError):
            openai_client.chat.completions.create(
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

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert (
        duration_metric.data.data_points[0].attributes[
            ErrorAttributes.ERROR_TYPE
        ]
        == "openai.NotFoundError"
    )


def test_chat_completion_api_exception_propagates(
    openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_404.yaml"):
        with pytest.raises(NotFoundError):
            openai_client.chat.completions.create(
                messages=USER_ONLY_PROMPT,
                model="this-model-does-not-exist",
            )


def test_chat_completion_extra_params(
    span_exporter, openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()

    with vcr.use_cassette("test_chat_completion_extra_params.yaml"):
        response = openai_client.chat.completions.create(
            n=2,
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            seed=42,
            temperature=0.5,
            max_tokens=50,
            stream=False,
            extra_body={"service_tier": "default"},
            response_format={"type": "text"},
            stop=["full", "stop"],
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
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES
    ] == ("full", "stop")
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_CHOICE_COUNT] == 2
    )


def test_chat_completion_records_auto_service_tier(
    span_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_auto_service_tier.yaml"):
        openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=False,
            extra_body={"service_tier": "auto"},
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


def test_chat_completion_n_1_is_not_reported(
    span_exporter, openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_n_1_is_not_reported.yaml"):
        response = openai_client.chat.completions.create(
            n=1,
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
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
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert (
        GenAIAttributes.GEN_AI_REQUEST_CHOICE_COUNT not in spans[0].attributes
    )


def test_chat_completion_handle_stop_sequences_as_string(
    span_exporter, openai_client, instrument_no_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette(
        "test_chat_completion_handle_stop_sequences_as_string.yaml"
    ):
        response = openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stop="stop",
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
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert spans[0].attributes[
        GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES
    ] == ("stop",)


def test_chat_completion_multiple_choices(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_multiple_choices.yaml"):
        response = openai_client.chat.completions.create(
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

    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_CHOICE_COUNT] == 2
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
            spans[0].attributes["gen_ai.input.messages"],
            USER_ONLY_EXPECTED_INPUT_MESSAGES,
        )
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


def test_chat_completion_with_raw_response(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_with_raw_response.yaml"):
        response = openai_client.chat.completions.with_raw_response.create(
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


class _CustomChatCompletion(ChatCompletion):
    """Caller-defined response type passed to non-streaming parse(to=...)."""


def test_chat_completion_with_raw_response_parse_to_custom_type(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # On the non-streaming path we call parse() internally to read telemetry.
    # That must not consume the response or prevent the caller from parsing it
    # into their own type: parse(to=CustomType) must still return CustomType.
    with vcr.use_cassette("test_chat_completion_with_raw_response.yaml"):
        raw_response = openai_client.chat.completions.with_raw_response.create(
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


def test_chat_completion_with_raw_response_streaming(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = openai_client.chat.completions.with_raw_response.create(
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
    for chunk in response:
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


class _CustomChatCompletionChunk(ChatCompletionChunk):
    """Caller-defined chunk subclass passed via parse(to=Stream[...])."""


class _UnrelatedChunk(BaseModel):
    """A chunk type unrelated to ChatCompletionChunk."""

    foo: str = "bar"


def test_chat_completion_with_raw_response_streaming_custom_chunk_type(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # A caller may parse the raw stream into a custom chunk type via
    # parse(to=Stream[CustomChunk]). When it is a ChatCompletionChunk subclass,
    # our proxy wraps the stream, accumulates telemetry as usual, and still
    # hands the caller their own chunk type back.
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

    response = raw_response.parse(to=Stream[_CustomChatCompletionChunk])

    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    for chunk in response:
        assert isinstance(chunk, _CustomChatCompletionChunk)
        if getattr(chunk, "usage", None):
            response_stream_usage = chunk.usage
            response_stream_model = chunk.model
            response_stream_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        True,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
        response_service_tier="default",
    )


def test_chat_completion_with_raw_response_streaming_unknown_chunk_type(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # A caller can parse the raw stream into a chunk type we don't recognize.
    # Telemetry extraction must not break iteration: the caller must drain the
    # same chunks it would with instrumentation disabled, and the span must
    # still close (empty telemetry) instead of leaking.
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

    response = raw_response.parse(to=Stream[_UnrelatedChunk])

    chunks = list(response)
    assert len(chunks) > 0  # drained fine, same as disabled instrumentation

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1  # span closed, did not leak
    assert spans[0].end_time is not None


def test_chat_completion_with_raw_response_streaming_read_without_parse(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # A caller can drain the raw streaming body straight off the underlying
    # httpx response without ever calling parse(). No stream wrapper is built,
    # so telemetry is empty, but the span must still close instead of leaking.
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        raw_response = openai_client.chat.completions.with_raw_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )

        body = b"".join(raw_response.http_response.iter_bytes())

    assert body  # drained the raw SSE bytes, same as disabled instrumentation

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1  # span closed, did not leak
    assert spans[0].end_time is not None
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        not in spans[0].attributes
    )


def test_abandoned_streaming_response_still_emits_span(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """Sync counterpart of the async abandoned-stream case."""
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        with openai_client.chat.completions.with_streaming_response.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        ) as raw_response:
            for _chunk in raw_response.parse():
                break

    (span,) = span_exporter.get_finished_spans()
    assert span.end_time is not None
    assert span.attributes["gen_ai.response.id"]


def test_streaming_response_exception_in_block_still_emits_span(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """A caller exception inside the block also abandons the stream."""
    with vcr.use_cassette(
        "test_chat_completion_with_raw_response_streaming.yaml"
    ):
        with pytest.raises(ValueError):
            with openai_client.chat.completions.with_streaming_response.create(
                messages=USER_ONLY_PROMPT,
                model=DEFAULT_MODEL,
                stream=True,
                stream_options={"include_usage": True},
            ) as raw_response:
                for _chunk in raw_response.parse():
                    raise ValueError("caller blew up")

    (span,) = span_exporter.get_finished_spans()
    assert span.end_time is not None


def test_chat_completion_tool_calls_with_content(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette("test_chat_completion_tool_calls_with_content.yaml"):
        chat_completion_tool_call(
            span_exporter,
            log_exporter,
            openai_client,
            True,
            is_experimental_mode(),
        )


def test_chat_completion_tool_calls_no_content(
    span_exporter, log_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette("test_chat_completion_tool_calls_no_content.yaml"):
        chat_completion_tool_call(
            span_exporter,
            log_exporter,
            openai_client,
            False,
            is_experimental_mode(),
        )


def chat_completion_tool_call(
    span_exporter,
    log_exporter,
    openai_client,
    expect_content,
    latest_experimental_enabled,
):
    # pylint: disable=too-many-statements

    messages_value = WEATHER_TOOL_PROMPT.copy()

    response_0 = openai_client.chat.completions.create(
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

    response_1 = openai_client.chat.completions.create(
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
                format_simple_expected_output_message(
                    response_1.choices[0].message.content
                ),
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


def test_chat_completion_streaming(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    response_stream_result = ""

    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        for chunk in response:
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
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
        response_stream_usage.prompt_tokens,
        response_stream_usage.completion_tokens,
    )
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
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


def test_chat_completion_streaming_reports_reasoning_tokens(
    span_exporter, openai_client, instrument_no_content, vcr
):
    usage = None
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = openai_client.chat.completions.create(
            messages=REASONING_PROMPT,
            model=REASONING_MODEL,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={
                "max_completion_tokens": 1024,
                "reasoning_effort": "medium",
            },
        )
        for chunk in response:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage

    assert usage is not None
    spans = span_exporter.get_finished_spans()
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 1024
    )
    assert_reasoning_attributes(spans[0], usage, require_reasoning=True)


def test_chat_completion_streaming_captures_multimodal_input(
    span_exporter, openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette(
        "test_chat_completion_streaming_multimodal_input.yaml"
    ):
        response = openai_client.chat.completions.create(
            model="gpt-4.1",
            messages=MULTIMODAL_PROMPT,
            stream=True,
            stream_options={"include_usage": True},
        )
        for _ in response:
            pass

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        MULTIMODAL_EXPECTED_INPUT_MESSAGES,
    )


def test_chat_completion_streaming_user_exception_propagates(
    span_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    response_stream_model = None
    response_stream_id = None

    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        with pytest.raises(RuntimeError, match="user failure"):
            with response:
                for chunk in response:
                    response_stream_model = chunk.model
                    response_stream_id = chunk.id
                    raise RuntimeError("user failure")

    spans = span_exporter.get_finished_spans()
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        latest_experimental_enabled,
        response_stream_id,
        response_stream_model,
    )
    assert "RuntimeError" == spans[0].attributes[ErrorAttributes.ERROR_TYPE]


def test_chat_completion_streaming_close_exception_chains_user_exception(
    span_exporter, openai_client, instrument_with_content, vcr, monkeypatch
):
    if not is_experimental_mode():
        pytest.skip("new stream wrapper only")

    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        original_close = response.__wrapped__.close

        def close_raises():
            original_close()
            raise OSError("close failure")

        monkeypatch.setattr(response.__wrapped__, "close", close_raises)
        with pytest.raises(OSError, match="close failure") as raised:
            with response:
                raise RuntimeError("user failure")

    assert str(raised.value.__context__) == "user failure"
    spans = span_exporter.get_finished_spans()
    assert "RuntimeError" == spans[0].attributes[ErrorAttributes.ERROR_TYPE]


def test_chat_completion_streaming_close_exception_propagates_when_first(
    span_exporter, openai_client, instrument_with_content, vcr, monkeypatch
):
    if not is_experimental_mode():
        pytest.skip("new stream wrapper only")

    kwargs = {
        "model": DEFAULT_MODEL,
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        original_close = response.__wrapped__.close

        def close_raises():
            original_close()
            raise RuntimeError("close failure")

        monkeypatch.setattr(response.__wrapped__, "close", close_raises)
        with pytest.raises(RuntimeError, match="close failure"):
            response.close()

    spans = span_exporter.get_finished_spans()
    assert "RuntimeError" == spans[0].attributes[ErrorAttributes.ERROR_TYPE]


def test_chat_completion_streaming_not_complete(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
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

    with vcr.use_cassette("test_chat_completion_streaming_not_complete.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        for idx, chunk in enumerate(response):
            if chunk.choices:
                response_stream_result += chunk.choices[0].delta.content or ""
            if idx == 1:
                # fake a stop
                break

            if chunk.model:
                response_stream_model = chunk.model
            if chunk.id:
                response_stream_id = chunk.id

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


def test_chat_completion_stream_helper(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    if not hasattr(openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        with openai_client.chat.completions.stream(
            model=DEFAULT_MODEL,
            messages=USER_ONLY_PROMPT,
            stream_options={"include_usage": True},
        ) as stream:
            completion = stream.get_final_completion()

    response_stream_result = completion.choices[0].message.content
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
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


def test_chat_completion_stream_helper_not_complete(
    span_exporter, openai_client, instrument_with_content, vcr
):
    if not hasattr(openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    with vcr.use_cassette("test_chat_completion_streaming_not_complete.yaml"):
        with openai_client.chat.completions.stream(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
        ) as stream:
            for _ in stream:
                break

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert ErrorAttributes.ERROR_TYPE not in spans[0].attributes


def test_chat_completion_stream_helper_user_exception(
    span_exporter, openai_client, instrument_with_content, vcr
):
    if not hasattr(openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    with vcr.use_cassette("test_chat_completion_streaming_not_complete.yaml"):
        with pytest.raises(RuntimeError, match="user failure"):
            with openai_client.chat.completions.stream(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
            ):
                raise RuntimeError("user failure")

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
        )


def test_chat_completion_stream_helper_user_exception_reentrant_hook(
    span_exporter, openai_client, instrument_with_content, vcr
):
    if not hasattr(openai_client.chat.completions, "stream"):
        pytest.skip("chat.completions.stream() not available")

    nested = []

    # Opens another streaming request while the outer stream() is being
    # entered, before the outer stream wrapper exists.
    def open_nested_stream(response: httpx.Response) -> None:
        if nested:
            return
        nested.append(
            openai_client.chat.completions.create(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
            )
        )
        nested[0].close()

    client = OpenAI(
        http_client=httpx.Client(
            event_hooks={"response": [open_nested_stream]}
        )
    )
    with vcr.use_cassette(
        "test_chat_completion_streaming_not_complete.yaml",
        allow_playback_repeats=True,
    ):
        with pytest.raises(RuntimeError, match="user failure"):
            with client.chat.completions.stream(
                model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT
            ):
                raise RuntimeError("user failure")

        # The caller's exception belongs to the outer stream's span.
        error_types = [
            span.attributes.get(ErrorAttributes.ERROR_TYPE)
            for span in span_exporter.get_finished_spans()
        ]
        assert error_types.count("RuntimeError") == 1


def test_chat_completion_multiple_choices_streaming(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette(
        "test_chat_completion_multiple_choices_streaming.yaml"
    ):
        response_0 = openai_client.chat.completions.create(
            messages=WEATHER_TOOL_PROMPT,
            model=DEFAULT_MODEL,
            n=2,
            stream=True,
            stream_options={"include_usage": True},
        )

    # two strings for each choice
    response_stream_result = ["", ""]
    finish_reasons = ["", ""]
    response_stream_usage = None
    response_stream_model = None
    response_stream_id = None
    for chunk in response_0:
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

        system_message = {"content": WEATHER_TOOL_PROMPT[0]["content"]}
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


def test_chat_completion_multiple_tools_streaming_with_content(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    with vcr.use_cassette(
        "test_chat_completion_multiple_tools_streaming_with_content.yaml"
    ):
        chat_completion_multiple_tools_streaming(
            span_exporter,
            log_exporter,
            openai_client,
            True,
            is_experimental_mode(),
        )


def test_chat_completion_multiple_tools_streaming_no_content(
    span_exporter, log_exporter, openai_client, instrument_no_content, vcr
):
    with vcr.use_cassette(
        "test_chat_completion_multiple_tools_streaming_no_content.yaml"
    ):
        chat_completion_multiple_tools_streaming(
            span_exporter,
            log_exporter,
            openai_client,
            False,
            is_experimental_mode(),
        )


def test_chat_completion_with_content_span_unsampled(
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content_unsampled,
    vcr,
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette(
        "test_chat_completion_with_content_span_unsampled.yaml"
    ):
        response = openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 0

    logs = log_exporter.get_finished_logs()
    if not latest_experimental_enabled:
        assert len(logs) == 2

        user_message = {"content": USER_ONLY_PROMPT[0]["content"]}
        assert_message_in_logs(
            logs[0], "gen_ai.user.message", user_message, None
        )

        choice_event = {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": response.choices[0].message.content,
            },
        }
        assert_message_in_logs(logs[1], "gen_ai.choice", choice_event, None)

        assert logs[0].log_record.trace_id is not None
        assert logs[0].log_record.span_id is not None
        assert not logs[0].log_record.trace_flags.sampled

        assert logs[0].log_record.trace_id == logs[1].log_record.trace_id
        assert logs[0].log_record.span_id == logs[1].log_record.span_id
        assert logs[0].log_record.trace_flags == logs[1].log_record.trace_flags


def test_chat_completion_with_context_manager_streaming(
    span_exporter, log_exporter, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette(
        "test_chat_completion_with_context_manager_streaming.yaml"
    ):
        with openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT,
            model=DEFAULT_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        ) as response:
            message_content = ""
            response_stream_usage = None
            response_stream_model = None
            response_stream_id = None
            for chunk in response:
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


def chat_completion_multiple_tools_streaming(
    span_exporter,
    log_exporter,
    openai_client,
    expect_content,
    latest_experimental_enabled,
):
    response = openai_client.chat.completions.create(
        messages=WEATHER_TOOL_PROMPT,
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
    for chunk in response:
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
            {"content": WEATHER_TOOL_PROMPT[0]["content"]}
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
                            "arguments": tool_args[0].replace("\n", "")
                            if expect_content
                            else None,
                        },
                    },
                    {
                        "id": tool_call_ids[1],
                        "type": "function",
                        "function": {
                            "name": tool_names[1],
                            "arguments": tool_args[1].replace("\n", "")
                            if expect_content
                            else None,
                        },
                    },
                ],
            },
        }
        assert_message_in_logs(
            logs[2], "gen_ai.choice", choice_event, spans[0]
        )


def assert_no_invalid_type_warning(caplog):
    assert "Invalid type" not in caplog.text


_REQUEST_TEST_COMPLETION = {
    "id": "chatcmpl-generator-test",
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


def test_chat_completion_messages_generator_reaches_sdk(
    span_exporter, instrument_with_content
):
    """A one-shot ``messages`` iterator must still reach the SDK.

    Served by a mock transport rather than a cassette, because the assertion is
    about the request body the SDK sends.
    """
    seen = {}
    test_messages = [
        {"role": "user", "content": "Hello from generator"},
    ]

    def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=(msg for msg in test_messages),
    )

    assert seen["body"]["messages"] == test_messages
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "gen_ai.input.messages" in spans[0].attributes
    assert_messages_attribute(
        spans[0].attributes["gen_ai.input.messages"],
        [
            {
                "role": "user",
                "parts": [{"type": "text", "content": "Hello from generator"}],
            }
        ],
    )


def test_chat_completion_streaming_messages_generator(
    span_exporter, instrument_with_content
):
    """A ``messages`` generator with ``stream=True`` reaches the SDK and is recorded."""
    seen = {}

    def respond(request):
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

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    test_messages = [{"role": "user", "content": "hello"}]
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=(msg for msg in test_messages),
        stream=True,
    )
    for _ in stream:
        pass

    assert seen["body"]["messages"] == test_messages
    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes["gen_ai.input.messages"],
        [{"role": "user", "parts": [{"type": "text", "content": "hello"}]}],
    )


def test_chat_completion_tools_generator_reaches_sdk(
    span_exporter, instrument_with_content
):
    """A one-shot ``tools`` iterator must still reach the SDK.

    Served by a mock transport rather than a cassette, because the assertion is
    about the request body the SDK sends.
    """
    seen = {}
    test_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(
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


def test_chat_completion_generator_no_content_transparency(
    span_exporter, instrument_no_content, monkeypatch
):
    """When content capture is disabled, generator inputs must reach the SDK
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

    def respond(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(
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


def test_chat_completion_malformed_messages_reach_the_client(
    span_exporter, instrument_with_content
):
    client = OpenAI(base_url="http://localhost:4242", max_retries=0)

    # Content capture iterates `messages` before the client sees them.
    with pytest.raises(APIConnectionError):
        client.chat.completions.create(
            model="gpt-4o-mini", messages=None, timeout=0.1
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )
    assert not trace.get_current_span().get_span_context().is_valid


def _chat_stream_chunk(choices):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": DEFAULT_MODEL,
        "choices": [
            {
                "index": index,
                "delta": {"content": content},
                "finish_reason": finish_reason,
            }
            for index, content, finish_reason in choices
        ],
    }


class _ChatByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, parts: list[bytes]) -> None:
        self._parts = parts

    def __iter__(self):
        yield from self._parts

    async def __aiter__(self):
        for part in self._parts:
            yield part


def _chat_sse_handler(chunks):
    parts = [f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks]
    parts.append(b"data: [DONE]\n\n")
    return lambda _request: httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ChatByteStream(parts),
    )


_CHAT_EARLY_CLOSE_CASES = [
    pytest.param(
        [_chat_stream_chunk([(0, "hi", None)])],
        0,
        ("interrupted",),
        None,
        id="zero_chunks",
    ),
    pytest.param(
        [
            _chat_stream_chunk([(0, "hi", None)]),
            _chat_stream_chunk([(0, " there", "stop")]),
        ],
        1,
        ("interrupted",),
        ["hi"],
        id="partial_chunk",
    ),
    pytest.param(
        [
            _chat_stream_chunk([(0, "done", "stop"), (1, "part", None)]),
            _chat_stream_chunk([(1, " rest", "stop")]),
        ],
        1,
        ("stop", "interrupted"),
        ["done", "part"],
        id="multi_choice",
    ),
    pytest.param(
        [_chat_stream_chunk([(0, "done", "stop")])],
        1,
        ("stop",),
        ["done"],
        id="provider_finish_preserved",
    ),
]


def _assert_chat_early_close_span(
    span, content_capture, expected_reasons, expected_messages
):
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        == expected_reasons
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        if expected_messages is None:
            assert (
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
            )
        else:
            assert_messages_attribute(
                span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
                format_text_output_messages(*expected_messages),
            )
    else:
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.parametrize(
    ("chunks", "read_count", "expected_reasons", "expected_messages"),
    _CHAT_EARLY_CLOSE_CASES,
)
def test_chat_completion_stream_early_close_finish_reasons(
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
        client = OpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(_chat_sse_handler(chunks))
            ),
        )
        stream = client.chat.completions.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        for _ in range(read_count):
            next(stream)
        stream.close()

    (span,) = span_exporter.get_finished_spans()
    _assert_chat_early_close_span(
        span, content_capture, expected_reasons, expected_messages
    )


def test_chat_completion_raw_response_stream_eof_without_finish_reason(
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
        client = OpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(_chat_sse_handler(chunks))
            ),
        )
        raw = client.chat.completions.with_raw_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        assert len(list(raw.parse())) == 1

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


@pytest.mark.parametrize(
    "streaming_response", [False, True], ids=["raw", "streaming"]
)
@pytest.mark.parametrize("read_mode", ["unread", "full_raw", "read"])
def test_chat_completion_raw_response_stream_closed_without_parse(
    span_exporter,
    instrument_no_content,
    streaming_response,
    read_mode,
):
    chunks = [_chat_stream_chunk([(0, "hi", None)])]
    client = OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=httpx.Client(
            transport=httpx.MockTransport(_chat_sse_handler(chunks))
        ),
    )

    def _consume(raw):
        if read_mode == "unread":
            return
        if read_mode == "full_raw":
            assert b"".join(raw.http_response.iter_raw())
            return
        assert raw.http_response.read()

    if streaming_response:
        with client.chat.completions.with_streaming_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        ) as raw:
            _consume(raw)
    else:
        raw = client.chat.completions.with_raw_response.create(
            model=DEFAULT_MODEL, messages=USER_ONLY_PROMPT, stream=True
        )
        _consume(raw)
        raw.http_response.close()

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


def test_chat_completion_messages_generator_reusing_mutable_dict(
    span_exporter, instrument_with_content
):
    """A generator that yields the same mutated dict must record each yielded value.

    Capturing as the SDK consumes preserves what was actually sent; eager
    list() materialization would record only the last mutation for every
    message.
    """

    seen = {}

    def respond(request):
        seen["messages"] = json.loads(request.content)["messages"]
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    def messages():
        message = {"role": "user", "content": ""}
        for text in ("first", "second"):
            message["content"] = text
            yield message

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(model="gpt-4o-mini", messages=messages())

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


def test_chat_completion_nested_content_iterator_captured(
    span_exporter, instrument_with_content
):
    """An iterator nested inside a message dict is captured per yielded value."""
    seen = {}

    def respond(request):
        seen.setdefault("bodies", []).append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(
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


def test_chat_completion_empty_messages_generator(
    span_exporter, instrument_with_content
):
    def respond(request):
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=iter([]),
    )

    spans = span_exporter.get_finished_spans()
    (span,) = spans
    assert "gen_ai.input.messages" not in span.attributes


def test_chat_completion_generator_sdk_error_records_captured_values(
    span_exporter, instrument_with_content
):
    """Values the SDK consumed before failing are still recorded."""

    def respond(request):
        return httpx.Response(
            200,
            json=_REQUEST_TEST_COMPLETION,
        )

    def messages():
        yield {"role": "user", "content": "before the failure"}
        raise RuntimeError("generator exploded")

    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    with pytest.raises(RuntimeError, match="generator exploded"):
        client.chat.completions.create(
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


def test_chat_completion_response_processing_error_ends_span(
    span_exporter, instrument_with_content, monkeypatch
):
    def respond(request):
        return httpx.Response(200, json=_REQUEST_TEST_COMPLETION)

    def raise_on_response(*args, **kwargs):
        raise RuntimeError("response processing failed")

    monkeypatch.setattr(
        "opentelemetry.instrumentation.genai.openai.patch._set_response_properties",
        raise_on_response,
    )
    client = OpenAI(
        api_key="test_openai_api_key",
        base_url="http://openai.test",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    with pytest.raises(RuntimeError, match="response processing failed"):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert not trace.get_current_span().get_span_context().is_valid
