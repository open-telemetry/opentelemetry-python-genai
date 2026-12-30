# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import os
from importlib.metadata import version as _pkg_version
from typing import Optional

import botocore.session
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    SystemMessageChunk,
)
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAI
from openai import AuthenticationError

from opentelemetry.instrumentation.genai.langchain import (
    LangChainInstrumentor,
)
from opentelemetry.instrumentation.genai.langchain.utils import (
    resolve_server_address_and_port,
    to_input_messages,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes import (
    event_attributes as EventAttributes,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util.genai.types import TextPart


def _openai_cassette_name(model, base: str) -> str:
    # Newer langchain-openai renders ``max_completion_tokens`` on the request
    # body while older versions send ``max_tokens`` (plus an explicit ``n``).
    # The request bodies differ, so pick the cassette recorded for the
    # installed version instead of fuzzy-matching one cassette across both.
    payload = model._get_request_payload([], stop=None)
    suffix = "" if "max_completion_tokens" in payload else "_old"
    return f"{base}{suffix}.yaml"


def _gemini_cassette_name(base: str) -> str:
    # Newer langchain-google-genai serializes an empty ``safetySettings`` list
    # onto the request body; older (2.x) versions omit it entirely.
    major = int(_pkg_version("langchain-google-genai").split(".")[0])
    suffix = "" if major >= 3 else "_old"
    return f"{base}{suffix}.yaml"


def _langchain_openai_version() -> tuple:
    return tuple(
        int(part) for part in _pkg_version("langchain-openai").split(".")[:3]
    )


# langchain-openai only started surfacing ``reasoning_tokens`` (via
# ``output_token_details``) in the parsed usage metadata from 0.2.1 onward;
# older releases drop the detail entirely, so the reasoning assertions below
# cannot hold on those versions.
_supports_reasoning_token_details = _langchain_openai_version() >= (0, 2, 1)
_supports_responses_api = _langchain_openai_version() >= (1, 3, 0)
# Older botocore drops serviceTier from the parsed Converse response.
_botocore_parses_service_tier = (
    "serviceTier"
    in botocore.session.get_session()
    .get_service_model("bedrock-runtime")
    .operation_model("Converse")
    .output_shape.members
)
# langchain-openai prefixes token detail keys with the service tier (e.g.
# ``flex_reasoning``) from 1.0.0 onward.
_supports_service_tier_token_details = _langchain_openai_version() >= (1, 0, 0)

_REAL_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAARklEQVR42u3X"
    "QQ0AIAwAsSnZG4lInJxJwMRICGlyAvq9yF1PFUBAQEBAQBdAXWskICAgICAg"
    "ICAgICAgIOcKBAQEBPQd6ACUHHNEU5qggAAAAABJRU5ErkJggg=="
)
_REAL_PNG_BYTES = base64.b64decode(_REAL_PNG_B64)

# An Anthropic Files API image reference. Pinned to the recorded cassette.
_ANTHROPIC_FILE_ID = "file_01Y2U724wHRo2D9zsfYpvQhK"


@pytest.mark.skipif(
    _langchain_openai_version() < (1, 0, 0),
    reason="cassettes were recorded with langchain-openai 1.x",
)
@pytest.mark.vcr()
def test_chat_openai_prompt_template(
    span_exporter, tracer_provider, meter_provider, logger_provider, vcr
):
    model = ChatOpenAI(model="gpt-4.1", max_tokens=100)
    prompt = PromptTemplate.from_template(
        "Answer this weather question briefly: {question}"
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette("test_chat_openai_prompt_template.yaml"):
            response = (prompt | model).invoke(
                {"question": "What's the weather like in Seattle?"},
                config={"metadata": {"prompt_name": "weather_prompt"}},
            )

    assert response.content
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert (
        chat_span.attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME]
        == "weather_prompt"
    )
    assert chat_span.attributes["gen_ai.prompt.variables"] == {
        "question": "What's the weather like in Seattle?",
    }
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in chat_span.attributes
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_content", ["SPAN_ONLY", "NO_CONTENT"])
async def test_async_prompt_template_propagates_prompt_context(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    capture_content,
):
    model = FakeMessagesListChatModel(
        responses=[AIMessage(content="It is raining.")]
    )
    prompt = PromptTemplate.from_template(
        "Answer this weather question briefly: {question}",
        name="weather_prompt",
    )
    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=capture_content,
    ):
        response = await (prompt | model).ainvoke(
            {"question": "What's the weather like in Seattle?"},
            config={"metadata": {"ls_model_name": "test-chat-model"}},
        )
    assert response.content == "It is raining."
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert (
        chat_span.attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME]
        == "weather_prompt"
    )
    if capture_content == "SPAN_ONLY":
        assert chat_span.attributes["gen_ai.prompt.variables"] == {
            "question": "What's the weather like in Seattle?",
        }
    else:
        assert "gen_ai.prompt.variables" not in chat_span.attributes
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in chat_span.attributes
    )


def test_prompt_template_accepts_scalar_input(
    span_exporter, tracer_provider, meter_provider, logger_provider
):
    model = FakeMessagesListChatModel(responses=[AIMessage(content="Hello!")])
    prompt = PromptTemplate.from_template("Hello {name}")

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        response = (prompt | model).invoke(
            "Ada",
            config={"metadata": {"ls_model_name": "test-chat-model"}},
        )

    assert response.content == "Hello!"
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert chat_span.attributes["gen_ai.prompt.variables"] == {"name": "Ada"}


def test_prompt_template_preserves_structured_variables(
    span_exporter,
    log_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
):
    model = FakeMessagesListChatModel(responses=[AIMessage(content="Done.")])
    prompt = PromptTemplate.from_template(
        "Count={count}, enabled={enabled}, tags={tags}, meta={meta}"
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_AND_EVENT",
    ):
        response = (prompt | model).invoke(
            {
                "count": 3,
                "enabled": True,
                "tags": ["a", "b"],
                "meta": {"lang": "en"},
            },
            config={"metadata": {"ls_model_name": "test-chat-model"}},
        )

    assert response.content == "Done."
    expected = {
        "count": 3,
        "enabled": True,
        "tags": ("a", "b"),
        "meta": {"lang": "en"},
    }
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert chat_span.attributes["gen_ai.prompt.variables"] == expected
    assert (
        type(chat_span.attributes["gen_ai.prompt.variables"]["count"]) is int
    )
    assert chat_span.attributes["gen_ai.prompt.variables"]["enabled"] is True

    event = next(
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name
        == "gen_ai.client.inference.operation.details"
    )
    assert event.attributes["gen_ai.prompt.variables"] == expected


def test_prompt_template_with_non_serializable_partial_finishes_telemetry(
    span_exporter,
    metric_reader,
    tracer_provider,
    meter_provider,
    logger_provider,
):
    model = FakeMessagesListChatModel(
        responses=[AIMessage(content="It is raining.")]
    )
    prompt = PromptTemplate.from_template("Input: {value}").partial(
        value=object()
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        response = (prompt | model).invoke(
            {},
            config={"metadata": {"ls_model_name": "test-chat-model"}},
        )

    assert response.content == "It is raining."
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES in chat_span.attributes
    assert "gen_ai.prompt.variables" not in chat_span.attributes
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in chat_span.attributes
    )
    assert (
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
        in chat_span.attributes
    )

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names = {
        metric.name
        for resource_metrics in metrics_data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }
    assert "gen_ai.client.inference.duration" in metric_names


@pytest.mark.skipif(
    _langchain_openai_version() < (1, 0, 0),
    reason="cassettes were recorded with langchain-openai 1.x",
)
@pytest.mark.vcr()
def test_chat_openai_chat_prompt_template(
    span_exporter, tracer_provider, meter_provider, logger_provider, vcr
):
    model = ChatOpenAI(model="gpt-4.1", max_tokens=100)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer weather questions in a {style} style."),
            ("human", "{question}"),
        ]
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette("test_chat_openai_chat_prompt_template.yaml"):
            response = (prompt | model).invoke(
                {
                    "question": "What's the weather like in Seattle?",
                    "style": "concise",
                },
                config={"metadata": {"prompt_name": "weather_chat_prompt"}},
            )

    assert response.content
    chat_span = next(
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == "chat"
    )
    assert (
        chat_span.attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME]
        == "weather_chat_prompt"
    )
    assert chat_span.attributes["gen_ai.prompt.variables"] == {
        "question": "What's the weather like in Seattle?",
        "style": "concise",
    }
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in chat_span.attributes
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("capture_content", ["SPAN_ONLY", "NO_CONTENT"])
@pytest.mark.parametrize(
    "token_usage",
    [
        pytest.param(None, id="provider-usage"),
        pytest.param(
            {"prompt_tokens": 0, "completion_tokens": 0},
            id="zero",
        ),
        pytest.param({"prompt_tokens": 11}, id="input-only"),
        pytest.param({"completion_tokens": 7}, id="output-only"),
        pytest.param({}, id="missing"),
    ],
)
async def test_chat_openai_token_usage_fallback(
    asynchronous,
    capture_content,
    token_usage,
    span_exporter,
    metric_reader,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_gpt_3_5_turbo_model,
    vcr,
    monkeypatch,
):
    create_chat_result = ChatOpenAI._create_chat_result

    def without_message_usage(self, response, generation_info=None):
        result = create_chat_result(self, response, generation_info)
        for generation in result.generations:
            generation.message.usage_metadata = None
        if token_usage is not None:
            result.llm_output["token_usage"] = token_usage
        return result

    monkeypatch.setattr(
        ChatOpenAI, "_create_chat_result", without_message_usage
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=capture_content,
    ):
        messages = [
            SystemMessage(content="You are a helpful assistant!"),
            HumanMessage(content="What is the capital of France?"),
        ]
        with vcr.use_cassette(
            _openai_cassette_name(
                chat_openai_gpt_3_5_turbo_model,
                "test_chat_openai_gpt_3_5_turbo_model_llm_call",
            )
        ):
            response = (
                await chat_openai_gpt_3_5_turbo_model.ainvoke(messages)
                if asynchronous
                else chat_openai_gpt_3_5_turbo_model.invoke(messages)
            )
    assert response.content == "The capital of France is Paris."
    assert response.usage_metadata is None

    usage = response.response_metadata["token_usage"]
    expected = {
        "input": usage.get("prompt_tokens"),
        "output": usage.get("completion_tokens"),
    }
    (span,) = span_exporter.get_finished_spans()
    for attribute, count in (
        (gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS, expected["input"]),
        (gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS, expected["output"]),
    ):
        if count is None:
            assert attribute not in span.attributes
        else:
            assert span.attributes[attribute] == count
            assert type(span.attributes[attribute]) is int

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    expected_metrics = {
        f"gen_ai.client.inference.operation.{direction}_tokens": (
            1,
            0 if count is None else count,
        )
        for direction, count in expected.items()
    }
    points = [
        (metric.name, (point.count, point.sum))
        for resource in metrics_data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name in expected_metrics
        for point in metric.data.data_points
    ]
    assert sorted(points) == sorted(expected_metrics.items())


# span_exporter, metric_reader, log_exporter, start_instrumentation, chat_openai_gpt_3_5_turbo_model are coming from fixtures defined in conftest.py
@pytest.mark.parametrize(
    "capture_content",
    ["SPAN_ONLY", "NO_CONTENT", "SPAN_AND_EVENT", "EVENT_ONLY"],
)
def test_chat_openai_gpt_3_5_turbo_model_llm_call(
    span_exporter,
    metric_reader,
    log_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_gpt_3_5_turbo_model,
    capture_content,
    vcr,
):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=capture_content,
    ):
        with vcr.use_cassette(
            _openai_cassette_name(
                chat_openai_gpt_3_5_turbo_model,
                "test_chat_openai_gpt_3_5_turbo_model_llm_call",
            )
        ):
            response = chat_openai_gpt_3_5_turbo_model.invoke(messages)
    assert response.content == "The capital of France is Paris."

    # verify spans
    spans = span_exporter.get_finished_spans()

    verify_content: bool = (
        True if capture_content in ("SPAN_ONLY", "SPAN_AND_EVENT") else False
    )
    assert_openai_completion_attributes(
        spans[0] if len(spans) > 0 else None,
        response,
        verify_content=verify_content,
    )

    # verify metrics
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    resource_metrics = metrics_data.resource_metrics
    assert resource_metrics is not None
    assert len(resource_metrics) == 1

    metrics = resource_metrics[0].scope_metrics[0].metrics
    assert {metric.name for metric in metrics} == {
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    }
    for metric in metrics:
        if metric.name == "gen_ai.client.inference.duration":
            assert_duration_metric(metric, spans[0])
        if metric.name in (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
        ):
            assert_token_usage_metric(metric, spans[0])

    # verify logs
    logs = log_exporter.get_finished_logs()
    if capture_content in ("SPAN_AND_EVENT", "EVENT_ONLY"):
        assert len(logs) == 1
        log_record = logs[0].log_record
        assert_log_record(log_record, spans[0], response)
    elif capture_content in ("SPAN_ONLY", "NO_CONTENT"):
        (log,) = logs
        assert (
            log.log_record.event_name
            == "gen_ai.client.inference.operation.details"
        )
        attributes = log.log_record.attributes or {}
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes


# span_exporter, metric_reader, log_exporter, start_instrumentation, chat_openai_gpt_3_5_turbo_model are coming from fixtures defined in conftest.py
@pytest.mark.parametrize(
    "capture_content",
    ["SPAN_ONLY", "NO_CONTENT", "SPAN_AND_EVENT", "EVENT_ONLY"],
)
def test_chat_openai_gpt_3_5_turbo_model_llm_call_with_error(
    span_exporter,
    metric_reader,
    log_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_gpt_3_5_turbo_model,
    capture_content,
    vcr,
):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    response = None
    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=capture_content,
    ):
        try:
            with vcr.use_cassette(
                _openai_cassette_name(
                    chat_openai_gpt_3_5_turbo_model,
                    "test_chat_openai_gpt_3_5_turbo_model_llm_call_with_error",
                )
            ):
                response = chat_openai_gpt_3_5_turbo_model.invoke(messages)
        except Exception as e:
            # For this test, to get error, cassettes were recorded with no OPENAI_API_KEY, so an error is expected here.
            assert isinstance(e, AuthenticationError)
            # langchain-openai >= 1.6 raises its own AuthenticationError subclass.
            error_type = f"{type(e).__module__}.{type(e).__qualname__}"

    assert response is None

    # verify spans
    spans = span_exporter.get_finished_spans()

    verify_content: bool = (
        True if capture_content in ("SPAN_ONLY", "SPAN_AND_EVENT") else False
    )
    assert_openai_completion_attributes_with_error(
        spans[0] if len(spans) > 0 else None,
        error_type,
        verify_content=verify_content,
    )

    # verify metrics
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    resource_metrics = metrics_data.resource_metrics
    assert len(resource_metrics) == 1
    metrics = {
        metric.name: metric
        for metric in resource_metrics[0].scope_metrics[0].metrics
    }
    token_histograms = (
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
    )
    assert set(metrics) == {
        "gen_ai.client.inference.duration",
        *token_histograms,
    }
    assert_duration_metric_when_error(
        metrics["gen_ai.client.inference.duration"], spans[0]
    )
    for name in token_histograms:
        (point,) = metrics[name].data.data_points
        assert point.count == 1
        assert point.sum == 0
        assert point.attributes[error_attributes.ERROR_TYPE] == error_type

    # verify logs: the operation details event and the exception event
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    (log,) = [
        log
        for log in logs
        if log.log_record.event_name
        == "gen_ai.client.inference.operation.details"
    ]
    (exception_event,) = [
        log.log_record
        for log in logs
        if log.log_record.event_name == "gen_ai.client.inference.exception"
    ]
    assert exception_event.attributes["exception.type"] == error_type
    assert exception_event.span_id == spans[0].context.span_id
    if capture_content in ("SPAN_AND_EVENT", "EVENT_ONLY"):
        assert_log_record_when_error(log.log_record, spans[0])
    elif capture_content in ("SPAN_ONLY", "NO_CONTENT"):
        attributes = log.log_record.attributes or {}
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes


def test_chat_openai_multimodal_image_llm_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_vision,
    vcr,
):
    """End-to-end: an OpenAI ``image_url`` content block is captured as an
    image ``Blob`` part in ``gen_ai.input.messages``."""
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{_REAL_PNG_B64}"
                    },
                },
            ]
        ),
    ]

    payload = chat_openai_vision._get_request_payload(messages, stop=None)
    if "n" in payload:
        pytest.skip(
            "langchain-openai < 1.0 sends a different request body "
            "(explicit n/temperature); only the modern cassette is recorded"
        )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette(
            "test_chat_openai_multimodal_image_llm_call.yaml"
        ):
            chat_openai_vision.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL) == (
        "gpt-4o"
    )

    input_message = span.attributes.get(
        gen_ai_attributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_message is not None
    assert input_message[0]["role"] == "user"
    assert input_message[0]["parts"][0] == {
        "type": "text",
        "content": "What is in this image?",
    }
    assert input_message[0]["parts"][1] == {
        "type": "blob",
        "modality": "image",
        "mime_type": "image/png",
        "content": _REAL_PNG_BYTES,
    }


def test_chat_openai_standard_image_block_llm_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_vision,
    vcr,
):
    """End-to-end: a LangChain standard ``image`` block is captured as an
    image ``Blob`` part in ``gen_ai.input.messages``."""
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image",
                    "base64": _REAL_PNG_B64,
                    "mime_type": "image/png",
                },
            ]
        ),
    ]

    # langchain-openai renders a standard block to the same ``image_url`` body
    # as the native shape, so this shares that cassette.
    payload = chat_openai_vision._get_request_payload(messages, stop=None)
    if "n" in payload or not any(
        isinstance(block, dict) and block.get("type") == "image_url"
        for block in payload["messages"][0].get("content", [])
    ):
        pytest.skip(
            "langchain-openai < 1.0 does not render standard image blocks "
            "to the recorded request body"
        )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette(
            "test_chat_openai_multimodal_image_llm_call.yaml"
        ):
            chat_openai_vision.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == "gpt-4o-2024-11-20"
    )

    input_message = spans[0].attributes.get(
        gen_ai_attributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_message is not None
    assert input_message[0]["parts"][1] == {
        "type": "blob",
        "modality": "image",
        "mime_type": "image/png",
        "content": _REAL_PNG_BYTES,
    }


# span_exporter, start_instrumentation, us_amazon_nova_lite_v1_0 are coming from fixtures defined in conftest.py
def test_us_amazon_nova_lite_v1_0_bedrock_llm_call(
    span_exporter, start_instrumentation, us_amazon_nova_lite_v1_0, vcr
):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    with vcr.use_cassette(
        "test_us_amazon_nova_lite_v1_0_bedrock_llm_call.yaml"
    ):
        result = us_amazon_nova_lite_v1_0.invoke(messages)

    assert result.content.find("The capital of France is Paris") != -1

    # verify spans
    spans = span_exporter.get_finished_spans()
    print(f"spans: {spans}")
    for span in spans:
        print(f"span: {span}")
        print(f"span attributes: {span.attributes}")
    assert_bedrock_completion_attributes(spans[0], result)
    assert spans[0].attributes.get("gen_ai.response.service_tier") == (
        "default" if _botocore_parses_service_tier else None
    )


@pytest.mark.vcr()
def test_meta_llama3_8b_instruct_bedrock_llm_call(
    span_exporter, start_instrumentation, meta_llama3_8b_instruct
):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    result = meta_llama3_8b_instruct.invoke(messages)

    assert "Paris" in result.content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_bedrock_completion_attributes(
        spans[0], result, model="meta.llama3-8b-instruct-v1:0"
    )


@pytest.mark.vcr()
def test_chat_anthropic_claude_sonnet_llm_call(
    span_exporter, start_instrumentation, chat_anthropic_claude_sonnet
):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    result = chat_anthropic_claude_sonnet.invoke(messages)

    assert "Paris" in result.content

    # verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == "claude-sonnet-5-5"
    )

    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS)
        == 1024
    )
    assert span.attributes["gen_ai.response.service_tier"] == "standard"


@pytest.mark.vcr()
def test_chat_anthropic_model_kwargs_service_tier(
    span_exporter, start_instrumentation, chat_anthropic_claude_sonnet
):
    llm = chat_anthropic_claude_sonnet.model_copy(
        update={"model_kwargs": {"service_tier": "standard_only"}}
    )
    llm.invoke(
        [
            SystemMessage(content="You are a helpful assistant!"),
            HumanMessage(content="What is the capital of France?"),
        ]
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.service_tier"] == "standard_only"
    assert span.attributes["gen_ai.response.service_tier"] == "standard"


@pytest.mark.vcr()
def test_chat_anthropic_claude_sonnet_tool_call(
    span_exporter, start_instrumentation, chat_anthropic_claude_sonnet
):
    @tool
    def get_current_weather(location: str) -> str:
        """Get the current weather in a given location."""
        return f"The weather in {location} is sunny."

    llm_with_tools = chat_anthropic_claude_sonnet.bind_tools(
        [get_current_weather]
    )

    messages = [
        HumanMessage(content="What's the weather in Seattle?"),
    ]

    llm_with_tools.invoke(messages)

    # verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == "claude-sonnet-5-5"
    )
    assert span.attributes.get(
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("tool_use",)


def test_chat_openai_legacy_function_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_legacy_functions,
    vcr,
):
    functions = [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name",
                    },
                },
                "required": ["location"],
            },
        }
    ]
    llm_with_functions = chat_openai_legacy_functions.bind(
        functions=functions,
        function_call={"name": "get_current_weather"},
    )

    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the weather in Paris?"),
    ]

    # This fixture sets no ``max_tokens``, so the shared cassette selector's
    # ``max_completion_tokens`` discriminator does not apply. Older
    # langchain-openai still serializes an explicit ``n`` (and ``temperature``)
    # onto the request body while newer versions omit them, so select the
    # cassette for the installed version off ``n`` directly.
    payload = chat_openai_legacy_functions._get_request_payload([], stop=None)
    cassette_suffix = "_old" if "n" in payload else ""

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette(
            f"test_chat_openai_legacy_function_call{cassette_suffix}"
        ):
            llm_with_functions.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == "gpt-3.5-turbo"
    )
    # Pre-tools OpenAI models report the deprecated ``function_call`` finish
    # reason rather than the modern ``tool_calls`` value.
    assert span.attributes.get(
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("function_call",)

    output_messages = span.attributes.get(
        gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert output_messages is not None
    tool_call_part = output_messages[0]["parts"][0]
    assert tool_call_part["type"] == "tool_call"
    assert tool_call_part["name"] == "get_current_weather"
    assert tool_call_part["arguments"] == {"location": "Paris"}

    tool_definitions = span.attributes.get(
        gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS
    )
    assert tool_definitions is not None
    assert tool_definitions[0]["name"] == "get_current_weather"
    assert (
        tool_definitions[0]["description"]
        == "Get the current weather in a given location."
    )
    assert "location" in tool_definitions[0]["parameters"]["properties"]


@pytest.mark.vcr()
def test_chat_anthropic_multimodal_image_llm_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_anthropic_claude_sonnet,
):
    """End-to-end: an Anthropic ``image`` content block is captured as an
    image ``Blob`` part in ``gen_ai.input.messages``."""
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": _REAL_PNG_B64,
                    },
                },
            ]
        ),
    ]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        chat_anthropic_claude_sonnet.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL) == (
        "claude-sonnet-5-5"
    )

    input_message = span.attributes.get(
        gen_ai_attributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_message is not None
    assert input_message[0]["role"] == "user"
    assert input_message[0]["parts"][0] == {
        "type": "text",
        "content": "What is in this image?",
    }
    assert input_message[0]["parts"][1] == {
        "type": "blob",
        "modality": "image",
        "mime_type": "image/png",
        "content": _REAL_PNG_BYTES,
    }


@pytest.mark.vcr()
def test_chat_anthropic_file_ref_image_llm_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_anthropic_claude_sonnet,
):
    """End-to-end: a provider-hosted Anthropic image is captured as a ``file``
    part carrying the file id, rather than dropped."""
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image",
                    "source": {
                        "type": "file",
                        "file_id": _ANTHROPIC_FILE_ID,
                    },
                },
            ]
        ),
    ]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        chat_anthropic_claude_sonnet.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    input_message = spans[0].attributes.get(
        gen_ai_attributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_message is not None
    assert input_message[0]["parts"][0] == {
        "type": "text",
        "content": "What is in this image?",
    }
    assert input_message[0]["parts"][1] == {
        "type": "file",
        "modality": "image",
        "file_id": _ANTHROPIC_FILE_ID,
    }


@pytest.mark.skipif(
    not _supports_responses_api,
    reason="langchain-openai < 1.3 does not support the Responses API",
)
def test_chat_openai_responses_api_input_image_llm_call(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_openai_responses_vision,
    vcr,
):
    """End-to-end: Responses API ``input_text``/``input_image`` blocks, which
    langchain-openai forwards verbatim, are captured as text and blob parts."""
    messages = [
        HumanMessage(
            content=[
                {"type": "input_text", "text": "What is in this image?"},
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{_REAL_PNG_B64}",
                },
            ]
        ),
    ]

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette(
            "test_chat_openai_responses_input_image_llm_call.yaml"
        ):
            chat_openai_responses_vision.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-2024-11-20"
    )

    input_message = spans[0].attributes.get(
        gen_ai_attributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_message is not None
    assert input_message[0]["parts"][0] == {
        "type": "text",
        "content": "What is in this image?",
    }
    assert input_message[0]["parts"][1] == {
        "type": "blob",
        "modality": "image",
        "mime_type": "image/png",
        "content": _REAL_PNG_BYTES,
    }


def test_chat_openai_legacy_function_call_no_content_omits_tool_definitions(
    span_exporter,
    start_instrumentation,
    chat_openai_legacy_functions,
    vcr,
):
    functions = [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name",
                    },
                },
                "required": ["location"],
            },
        }
    ]
    llm_with_functions = chat_openai_legacy_functions.bind(
        functions=functions,
        function_call={"name": "get_current_weather"},
    )

    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the weather in Paris?"),
    ]

    payload = chat_openai_legacy_functions._get_request_payload([], stop=None)
    cassette_suffix = "_old" if "n" in payload else ""

    with vcr.use_cassette(
        f"test_chat_openai_legacy_function_call{cassette_suffix}"
    ):
        llm_with_functions.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS not in span.attributes


# span_exporter, start_instrumentation, gemini are coming from fixtures defined in conftest.py
def test_gemini(span_exporter, start_instrumentation, gemini, vcr):
    messages = [
        SystemMessage(content="You are a helpful assistant!"),
        HumanMessage(content="What is the capital of France?"),
    ]

    with vcr.use_cassette(_gemini_cassette_name("test_gemini")):
        result = gemini.invoke(messages)

    assert "Paris" in result.content

    # verify spans
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_gemini_completion_attributes(spans[0], result)


def test_function_message_role_maps_to_tool():
    # Legacy LangChain ``FunctionMessage`` predates ``tool_calls`` and reports
    # ``message.type == 'function'``. The GenAI semantic conventions enum has
    # no ``function`` role, so the converter must remap it to ``tool`` before
    # the message lands in ``gen_ai.input.messages``.
    result = to_input_messages(
        [FunctionMessage(name="get_weather", content="sunny")]
    )
    assert len(result) == 1
    assert result[0].role == "tool"


def test_system_message_role_maps_to_system():
    result = to_input_messages(
        [
            SystemMessage(content="You are helpful."),
            HumanMessage(content="Hi"),
        ]
    )
    assert len(result) == 2
    assert result[0].role == "system"
    assert result[0].parts == [TextPart(content="You are helpful.")]
    assert result[1].role == "user"


def test_system_message_handles_system_message_chunk():
    result = to_input_messages(
        [
            SystemMessageChunk(content="Streamed system prompt."),
            HumanMessage(content="Hi"),
        ]
    )
    assert len(result) == 2
    assert result[0].role == "system"
    assert result[0].parts == [TextPart(content="Streamed system prompt.")]
    assert result[1].role == "user"


def test_to_input_messages_preserves_name():
    inputs = to_input_messages(
        [
            HumanMessage(content="Hi", name="Alice"),
            AIMessage(content="Hello", name="Bob"),
        ]
    )
    assert inputs[0].name == "Alice"
    assert inputs[1].name == "Bob"


def test_chat_model_preserves_input_and_output_message_names(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
):
    class _TestModel(FakeMessagesListChatModel):
        model_name: str = "test-model"

        @property
        def _identifying_params(self):
            return {"model_name": self.model_name}

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        model = _TestModel(
            responses=[AIMessage(content="Hello there!", name="assistant_bob")]
        )
        model.invoke([HumanMessage(content="Hi!", name="user_alice")])

    (span,) = span_exporter.get_finished_spans()
    input_messages = span.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]
    output_messages = span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES]

    assert len(input_messages) == 1
    assert input_messages[0]["name"] == "user_alice"
    assert input_messages[0]["role"] == "user"

    assert len(output_messages) == 1
    assert output_messages[0]["name"] == "assistant_bob"
    assert output_messages[0]["role"] == "assistant"

    assert gen_ai_attributes.GEN_AI_REQUEST_TOP_K not in span.attributes
    assert gen_ai_attributes.GEN_AI_REQUEST_CHOICE_COUNT not in span.attributes


@pytest.mark.skipif(
    _langchain_openai_version() < (1, 0, 0),
    reason="cassette was recorded with langchain-openai 1.x",
)
def test_chat_openai_captures_choice_count(
    span_exporter,
    log_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    vcr,
):
    model = ChatOpenAI(
        model="gpt-5.1",
        api_key="test_openai_api_key",
        n=3,
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_AND_EVENT",
    ):
        with vcr.use_cassette("test_chat_openai_captures_choice_count.yaml"):
            model.invoke([HumanMessage(content="Reply with one short word.")])

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_CHOICE_COUNT] == 3

    (log,) = log_exporter.get_finished_logs()
    assert (
        log.log_record.attributes[
            gen_ai_attributes.GEN_AI_REQUEST_CHOICE_COUNT
        ]
        == 3
    )


@pytest.mark.vcr()
def test_chat_anthropic_captures_top_k(
    span_exporter,
    log_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
):
    model = ChatAnthropic(
        model="claude-haiku-4-5",
        api_key=os.getenv("ANTHROPIC_API_KEY", "test_key"),
        max_tokens=32,
        top_k=40,
    )

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_AND_EVENT",
    ):
        model.invoke([HumanMessage(content="Reply with one short word.")])

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_TOP_K] == 40

    (log,) = log_exporter.get_finished_logs()
    assert (
        log.log_record.attributes[gen_ai_attributes.GEN_AI_REQUEST_TOP_K] == 40
    )


def test_chat_model_uses_ls_model_name_from_metadata(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
):
    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    ):
        model = FakeMessagesListChatModel(
            responses=[AIMessage(content="Hello")]
        )
        model.invoke(
            [HumanMessage(content="Hi")],
            config={"metadata": {"ls_model_name": "custom-chat-model"}},
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
        == "custom-chat-model"
    )


def assert_openai_completion_attributes(
    span: ReadableSpan, response: Optional, verify_content: bool = True
):
    assert span is not None
    attributes = span.attributes
    assert span.name == "chat gpt-3.5-turbo"
    assert attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    assert (
        attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == "gpt-3.5-turbo"
    )
    assert (
        attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-3.5-turbo-0125"
    )
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS] == 100
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE] == 0.1
    assert attributes["gen_ai.provider.name"] == "openai"
    # Response ID may not be present in older langchain integration versions
    has_response_id = False
    if (
        getattr(response, "response_metadata", None)
        and "id" in response.response_metadata
    ):
        has_response_id = True

    if has_response_id:
        assert gen_ai_attributes.GEN_AI_RESPONSE_ID in attributes
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert (
        attributes[gen_ai_attributes.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.5
    )
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.5
    stop_sequences = attributes.get(
        gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES
    )
    assert all(seq in ["\n", "Human:", "AI:"] for seq in stop_sequences)
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_SEED] == 100

    input_tokens = response.response_metadata.get("token_usage").get(
        "prompt_tokens"
    )
    if input_tokens:
        assert (
            input_tokens
            == attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        )
    else:
        assert gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes

    output_tokens = response.response_metadata.get("token_usage").get(
        "completion_tokens"
    )
    if output_tokens:
        assert (
            output_tokens
            == attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        )
    else:
        assert gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attributes

    if verify_content:
        input_message = attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]
        assert input_message is not None
        assert input_message[0]["role"] == "system"
        assert input_message[0]["parts"][0] == {
            "type": "text",
            "content": "You are a helpful assistant!",
        }
        assert input_message[1]["role"] == "user"
        assert input_message[1]["parts"][0] == {
            "type": "text",
            "content": "What is the capital of France?",
        }

        # Assert output message
        output_message = attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES]
        assert output_message is not None
        assert output_message[0]["role"] == "assistant"
        assert output_message[0]["parts"][0] == {
            "type": "text",
            "content": "The capital of France is Paris.",
        }
        assert output_message[0]["finish_reason"] == "stop"
    else:
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes
    assert gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attributes


def assert_openai_completion_attributes_with_error(
    span: ReadableSpan, error_type: str, verify_content: bool = True
):
    assert span is not None
    assert span.name == "chat gpt-3.5-turbo"
    attributes = span.attributes
    assert attributes[error_attributes.ERROR_TYPE] == error_type
    assert attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    assert (
        attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == "gpt-3.5-turbo"
    )
    assert gen_ai_attributes.GEN_AI_RESPONSE_MODEL not in attributes
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS] == 100
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE] == 0.1
    assert attributes["gen_ai.provider.name"] == "openai"
    assert gen_ai_attributes.GEN_AI_RESPONSE_ID not in attributes
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert (
        attributes[gen_ai_attributes.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.5
    )
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.5
    stop_sequences = attributes.get(
        gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES
    )
    assert all(seq in ["\n", "Human:", "AI:"] for seq in stop_sequences)
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_SEED] == 100

    assert gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes

    assert gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attributes

    if verify_content:
        input_message = attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]
        assert input_message is not None
        assert input_message[0]["role"] == "system"
        assert input_message[0]["parts"][0] == {
            "type": "text",
            "content": "You are a helpful assistant!",
        }
        assert input_message[1]["role"] == "user"
        assert input_message[1]["parts"][0] == {
            "type": "text",
            "content": "What is the capital of France?",
        }

        # Assert output message
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes
    else:
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes
    assert gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attributes


def assert_bedrock_completion_attributes(
    span: ReadableSpan,
    response: Optional,
    model: str = "us.amazon.nova-lite-v1:0",
):
    assert span.name == f"chat {model}"
    assert span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == model

    assert span.attributes["gen_ai.provider.name"] == "aws.bedrock"
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS] == 100
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE] == 0.1

    input_tokens = response.usage_metadata.get("input_tokens")
    if input_tokens:
        assert (
            input_tokens
            == span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        )
    else:
        assert (
            gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
        )

    output_tokens = response.usage_metadata.get("output_tokens")
    if output_tokens:
        assert (
            output_tokens
            == span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        )
    else:
        assert (
            gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes
        )


def assert_gemini_completion_attributes(
    span: ReadableSpan, response: Optional
):
    assert span is not None
    assert span.name == "chat gemini-2.5-flash"
    assert span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    assert (
        span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
        == "gemini-2.5-flash"
    )
    assert span.attributes["gen_ai.provider.name"] == "gcp.gen_ai"

    input_tokens = response.usage_metadata.get("input_tokens")
    if input_tokens is not None:
        assert (
            input_tokens
            == span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS]
        )
    else:
        assert (
            gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
        )

    output_tokens = response.usage_metadata.get("output_tokens")
    if output_tokens is not None:
        assert (
            output_tokens
            == span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        )
    else:
        assert (
            gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes
        )


def assert_duration_metric(metric, parent_span):
    assert metric is not None
    assert len(metric.data.data_points) == 1
    assert metric.data.data_points[0].sum > 0

    assert_duration_metric_attributes(
        metric.data.data_points[0].attributes, parent_span
    )
    assert_exemplars(
        metric.data.data_points[0].exemplars,
        metric.data.data_points[0].sum,
        parent_span,
    )


def assert_duration_metric_attributes(attributes, parent_span):
    # Older langchain-openai doesn't surface the response service tier.
    service_tier = parent_span.attributes.get("gen_ai.response.service_tier")
    assert attributes.get("gen_ai.response.service_tier") == service_tier
    assert len(attributes) == (6 if service_tier is None else 7)
    assert attributes[server_attributes.SERVER_ADDRESS] == "api.openai.com"
    assert attributes[server_attributes.SERVER_PORT] == 443
    assert attributes.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME) == "openai"
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == parent_span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
    )
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == parent_span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL]
    )


def assert_duration_metric_when_error(metric, parent_span):
    assert metric is not None
    assert len(metric.data.data_points) == 1
    assert metric.data.data_points[0].sum > 0

    assert_duration_metric_attributes_when_error(
        metric.data.data_points[0].attributes, parent_span
    )
    assert_exemplars(
        metric.data.data_points[0].exemplars,
        metric.data.data_points[0].sum,
        parent_span,
    )


def assert_duration_metric_attributes_when_error(attributes, parent_span):
    assert len(attributes) == 6
    assert attributes[server_attributes.SERVER_ADDRESS] == "api.openai.com"
    assert attributes[server_attributes.SERVER_PORT] == 443
    assert (
        attributes[error_attributes.ERROR_TYPE]
        == parent_span.attributes[error_attributes.ERROR_TYPE]
    )
    assert attributes.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME) == "openai"
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == parent_span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
    )


def assert_token_usage_metric(metric, parent_span):
    assert metric is not None
    assert len(metric.data.data_points) == 1

    assert metric.data.data_points[0].sum > 0
    assert_token_usage_metric_attributes(
        metric.data.data_points[0].attributes, parent_span
    )
    assert_exemplars(
        metric.data.data_points[0].exemplars,
        metric.data.data_points[0].sum,
        parent_span,
    )


def assert_token_usage_metric_attributes(attributes, parent_span):
    service_tier = parent_span.attributes.get("gen_ai.response.service_tier")
    assert attributes.get("gen_ai.response.service_tier") == service_tier
    assert len(attributes) == (6 if service_tier is None else 7)
    assert attributes[server_attributes.SERVER_ADDRESS] == "api.openai.com"
    assert attributes[server_attributes.SERVER_PORT] == 443
    assert attributes.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME) == "openai"
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        == gen_ai_attributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL)
        == parent_span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
    )
    assert (
        attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == parent_span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL]
    )
    assert "gen_ai.token.type" not in attributes
    assert "gen_ai.token.modality" not in attributes


def assert_exemplars(exemplars, datapoint_sum, parent_span):
    assert len(exemplars) == 1
    assert exemplars[0].value == datapoint_sum
    assert exemplars[0].span_id == parent_span.get_span_context().span_id
    assert exemplars[0].trace_id == parent_span.get_span_context().trace_id


def assert_log_record(log_record, parent_span, response=None):
    # Event name (support both .event_name and attributes for SDK differences)
    event_name = getattr(
        log_record, "event_name", None
    ) or log_record.attributes.get(EventAttributes.EVENT_NAME)
    assert event_name == "gen_ai.client.inference.operation.details"

    attrs = log_record.attributes
    assert attrs.get(gen_ai_attributes.GEN_AI_OPERATION_NAME) == "chat"
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL) == "gpt-3.5-turbo"
    assert attrs.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME) == "openai"
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE) == 0.1
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_TOP_P) == 0.9
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_FREQUENCY_PENALTY) == 0.5
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_PRESENCE_PENALTY) == 0.5
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS) == 100
    stop_seqs = _normalize_to_list(
        attrs.get(gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES, [])
    )
    assert stop_seqs == ["\n", "Human:", "AI:"]
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_SEED) == 100
    assert attrs.get(gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS) == (
        "stop",
    )
    assert (
        attrs.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == "gpt-3.5-turbo-0125"
    )

    # Response ID may not be present in older langchain integration versions
    has_response_id = False
    if response:
        if (
            getattr(response, "response_metadata", None)
            and "id" in response.response_metadata
        ):
            has_response_id = True
    else:
        # Fallback if response is not provided
        has_response_id = gen_ai_attributes.GEN_AI_RESPONSE_ID in attrs

    if has_response_id:
        assert gen_ai_attributes.GEN_AI_RESPONSE_ID in attrs
    assert attrs.get(gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS) == 24
    assert attrs.get(gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 7

    # Input/output messages: normalize list/tuple and compare structure
    input_msgs = _normalize_to_list(
        attrs.get(gen_ai_attributes.GEN_AI_INPUT_MESSAGES, [])
    )
    expected_input = [
        {
            "parts": [
                {"content": "You are a helpful assistant!", "type": "text"}
            ],
            "role": "system",
        },
        {
            "parts": [
                {"content": "What is the capital of France?", "type": "text"}
            ],
            "role": "user",
        },
    ]
    assert len(input_msgs) == 2
    for i, exp in enumerate(expected_input):
        got = _normalize_to_dict(input_msgs[i])
        assert got["role"] == exp["role"]
        assert _normalize_to_list(got["parts"]) == exp["parts"]

    assert gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs

    output_msgs = _normalize_to_list(
        attrs.get(gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES, [])
    )
    assert len(output_msgs) == 1
    out = _normalize_to_dict(output_msgs[0])
    assert out["role"] == "assistant"
    assert out["finish_reason"] == "stop"
    assert _normalize_to_list(out["parts"]) == [
        {"content": "The capital of France is Paris.", "type": "text"}
    ]
    assert_log_parent(log_record, parent_span)


def assert_log_record_when_error(log_record, parent_span):
    # Event name (support both .event_name and attributes for SDK differences)
    event_name = getattr(
        log_record, "event_name", None
    ) or log_record.attributes.get(EventAttributes.EVENT_NAME)
    assert event_name == "gen_ai.client.inference.operation.details"

    attrs = log_record.attributes
    assert attrs.get(gen_ai_attributes.GEN_AI_OPERATION_NAME) == "chat"
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_MODEL) == "gpt-3.5-turbo"
    assert attrs.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME) == "openai"
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE) == 0.1
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_TOP_P) == 0.9
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_FREQUENCY_PENALTY) == 0.5
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_PRESENCE_PENALTY) == 0.5
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS) == 100
    stop_seqs = _normalize_to_list(
        attrs.get(gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES, [])
    )
    assert stop_seqs == ["\n", "Human:", "AI:"]
    assert attrs.get(gen_ai_attributes.GEN_AI_REQUEST_SEED) == 100
    assert gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS not in attrs
    assert gen_ai_attributes.GEN_AI_RESPONSE_MODEL not in attrs
    assert gen_ai_attributes.GEN_AI_RESPONSE_ID not in attrs
    assert gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in attrs
    assert gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attrs

    # Input/output messages: normalize list/tuple and compare structure
    input_msgs = _normalize_to_list(
        attrs.get(gen_ai_attributes.GEN_AI_INPUT_MESSAGES, [])
    )
    expected_input = [
        {
            "parts": [
                {"content": "You are a helpful assistant!", "type": "text"}
            ],
            "role": "system",
        },
        {
            "parts": [
                {"content": "What is the capital of France?", "type": "text"}
            ],
            "role": "user",
        },
    ]
    assert len(input_msgs) == 2
    for i, exp in enumerate(expected_input):
        got = _normalize_to_dict(input_msgs[i])
        assert got["role"] == exp["role"]
        assert _normalize_to_list(got["parts"]) == exp["parts"]

    assert gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attrs
    assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attrs
    assert_log_parent(log_record, parent_span)


def _normalize_to_list(value):
    """Normalize tuple or list to list for OpenTelemetry compatibility."""
    return list(value) if isinstance(value, tuple) else value


def _normalize_to_dict(value):
    """Normalize tuple or dict to dict for OpenTelemetry compatibility."""
    return dict(value) if isinstance(value, tuple) else value


def assert_log_parent(log_record, span):
    if span:
        assert log_record.trace_id == span.get_span_context().trace_id
        assert log_record.span_id == span.get_span_context().span_id
        assert log_record.trace_flags == span.get_span_context().trace_flags


@pytest.mark.vcr()
def test_chat_anthropic_claude_sonnet_stop_sequences_fallback(
    span_exporter, start_instrumentation, chat_anthropic_claude_sonnet
):
    llm = chat_anthropic_claude_sonnet.bind(stop_sequences=["STOP"])
    llm.invoke([HumanMessage(content="Say hi")])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    stop_sequences = span.attributes.get(
        gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES
    )
    assert stop_sequences == ("STOP",)


@pytest.mark.vcr()
def test_chat_anthropic_claude_sonnet_stop_sequences_constructor_fallback(
    span_exporter, start_instrumentation
):
    model = ChatAnthropic(
        model="claude-sonnet-5-5",
        api_key=os.getenv("ANTHROPIC_API_KEY", "test_key"),
        max_tokens=1024,
        stop_sequences=["STOP"],
    )
    model.invoke([HumanMessage(content="Say hi")])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    stop_sequences = span.attributes.get(
        gen_ai_attributes.GEN_AI_REQUEST_STOP_SEQUENCES
    )
    assert stop_sequences == ("STOP",)


@pytest.mark.skipif(
    not _supports_reasoning_token_details,
    reason="langchain-openai < 0.2.1 does not surface reasoning token details",
)
def test_chat_openai_reasoning_token_details(
    span_exporter, start_instrumentation, chat_openai_reasoning, vcr
):
    messages = [
        SystemMessage(content="You are a careful mathematical reasoner."),
        HumanMessage(
            content=(
                "A snail climbs a 12 meter well. Each day it climbs up 3 "
                "meters, and each night it slides back 2 meters. On which day "
                "does it first reach the top? Think through it step by step."
            )
        ),
    ]

    # Older langchain-openai sends an explicit ``n``/``temperature`` on the
    # request body while newer versions omit them, so the recorded bodies
    # differ. Pick the cassette recorded for the installed version instead of
    # fuzzy-matching a single cassette across both.
    payload = chat_openai_reasoning._get_request_payload(messages, stop=None)
    suffix = "_old" if "n" in payload else ""
    with vcr.use_cassette(
        f"test_chat_openai_reasoning_token_details{suffix}.yaml"
    ):
        chat_openai_reasoning.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS) == 63
    )

    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS)
        == 1284
    )

    assert (
        span.attributes.get(
            gen_ai_attributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
        )
        == 1088
    )


def _flex_tier_messages():
    # OpenAI only caches prompts of at least 1024 tokens.
    return [
        SystemMessage(
            content="You are a careful mathematical reasoner. " * 200
        ),
        HumanMessage(
            content=(
                "A snail climbs a 12 meter well. Each day it climbs up 3 "
                "meters, and each night it slides back 2 meters. On which day "
                "does it first reach the top?"
            )
        ),
    ]


@pytest.mark.skipif(
    not _supports_service_tier_token_details,
    reason="langchain-openai does not prefix token details with the service tier",
)
@pytest.mark.vcr()
def test_chat_openai_flex_tier_token_details(
    span_exporter, metric_reader, start_instrumentation, chat_openai_reasoning
):
    llm = chat_openai_reasoning.model_copy(update={"service_tier": "flex"})

    llm.invoke(_flex_tier_messages())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(
            gen_ai_attributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
        )
        == 1536
    )
    assert (
        span.attributes.get(
            gen_ai_attributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
        )
        == 512
    )
    assert span.attributes["gen_ai.request.service_tier"] == "flex"
    assert span.attributes["gen_ai.response.service_tier"] == "flex"

    metrics = {
        metric.name: metric
        for metric in metric_reader.get_metrics_data()
        .resource_metrics[0]
        .scope_metrics[0]
        .metrics
    }
    assert "gen_ai.client.inference.duration" in metrics
    assert "gen_ai.client.inference.operation.input_tokens" in metrics
    for name, metric in metrics.items():
        for point in metric.data.data_points:
            assert (
                point.attributes["gen_ai.response.service_tier"] == "flex"
            ), name
            assert "gen_ai.request.service_tier" not in point.attributes


# The OpenAI SDK merges extra_body over the body, so the request sends "flex".
@pytest.mark.skipif(
    not _supports_service_tier_token_details,
    reason="older langchain-openai sends a different request body",
)
@pytest.mark.cassette("test_chat_openai_flex_tier_token_details")
@pytest.mark.vcr()
def test_chat_openai_extra_body_service_tier_wins(
    span_exporter, start_instrumentation, chat_openai_reasoning
):
    llm = chat_openai_reasoning.model_copy(
        update={
            "service_tier": "default",
            "extra_body": {"service_tier": "flex"},
        }
    )

    llm.invoke(_flex_tier_messages())

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.service_tier"] == "flex"
    assert span.attributes["gen_ai.response.service_tier"] == "flex"


@pytest.mark.vcr()
def test_chat_anthropic_claude_sonnet_cache_token_details(
    span_exporter, start_instrumentation, chat_anthropic_claude_sonnet
):
    # Anthropic only caches prompts above a minimum length.
    llm = chat_anthropic_claude_sonnet.model_copy(
        update={"model": "claude-sonnet-5-5", "temperature": None}
    )
    messages = [
        SystemMessage(
            content=[
                {
                    "type": "text",
                    "text": "You are a helpful assistant! " * 500,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        ),
        HumanMessage(content="What is the capital of France?"),
    ]

    llm.invoke(messages)
    llm.invoke(messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    write_span, read_span = spans

    assert (
        write_span.attributes.get("gen_ai.usage.cache_write.input_tokens")
        == 5003
    )
    assert (
        gen_ai_attributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
        not in write_span.attributes
    )

    assert (
        read_span.attributes.get(
            gen_ai_attributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
        )
        == 5003
    )
    assert "gen_ai.usage.cache_write.input_tokens" not in read_span.attributes

    for span in spans:
        assert (
            span.attributes.get(gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS)
            == 5017
        )


@pytest.mark.vcr()
@pytest.mark.cassette("test_chat_anthropic_claude_sonnet_cache_token_details")
@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("capture_content", ["SPAN_ONLY", "NO_CONTENT"])
async def test_chat_anthropic_token_usage_fallback(
    asynchronous,
    capture_content,
    span_exporter,
    metric_reader,
    tracer_provider,
    meter_provider,
    logger_provider,
    chat_anthropic_claude_sonnet,
    monkeypatch,
):
    format_output = ChatAnthropic._format_output

    def without_message_usage(self, data, **kwargs):
        result = format_output(self, data, **kwargs)
        for generation in result.generations:
            generation.message.usage_metadata = None
        return result

    monkeypatch.setattr(ChatAnthropic, "_format_output", without_message_usage)

    llm = chat_anthropic_claude_sonnet.model_copy(
        update={"model": "claude-sonnet-5-5", "temperature": None}
    )
    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture=capture_content,
    ):
        messages = [
            SystemMessage(
                content=[
                    {
                        "type": "text",
                        "text": "You are a helpful assistant! " * 500,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            ),
            HumanMessage(content="What is the capital of France?"),
        ]
        for _ in range(2):
            response = (
                await llm.ainvoke(messages)
                if asynchronous
                else llm.invoke(messages)
            )
            assert response.usage_metadata is None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        for attribute, count in (
            (gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS, 5017),
            (gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS, 14),
        ):
            assert span.attributes[attribute] == count
            assert type(span.attributes[attribute]) is int

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metrics = metrics_data.resource_metrics[0].scope_metrics[0].metrics
    expected_metrics = {
        "gen_ai.client.inference.operation.input_tokens": (2, 10034),
        "gen_ai.client.inference.operation.output_tokens": (2, 28),
    }
    token_points = [
        (metric.name, (point.count, point.sum))
        for metric in metrics
        if metric.name in expected_metrics
        for point in metric.data.data_points
    ]
    assert sorted(token_points) == sorted(expected_metrics.items())


def test_chat_openai_streamed_response_model(
    span_exporter,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    """A streamed call reports the response model.

    Driving a real ``.stream()`` matters here: the model is reported only in
    ``generation_info``, and it is LangChain that copies that into the
    message's ``response_metadata`` where the instrumentation reads it. A
    hand-built ``LLMResult`` would skip that copy and prove nothing.

    The provider stream is patched rather than replayed from a cassette: what
    is under test is the shape LangChain hands to ``on_llm_end`` for a streamed
    call — merged chunks with no ``llm_output`` — which is the same either way.
    """

    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="Paris"))
        # langchain-openai reports the model only on the chunk that also
        # carries the finish reason.
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=""),
            generation_info={
                "finish_reason": "stop",
                "model_name": "gpt-3.5-turbo-0125",
            },
        )

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)

    chunks = list(
        chat_openai_gpt_3_5_turbo_model.stream(
            [HumanMessage(content="What is the capital of France?")]
        )
    )
    assert "".join(chunk.content for chunk in chunks) == "Paris"

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == "gpt-3.5-turbo-0125"
    )
    assert span.attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_ID) is None


def test_chat_openai_astreamed_response_model(
    span_exporter,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    """``.astream()`` reports the response model, as ``.stream()`` does."""

    async def fake_astream(
        self, messages, stop=None, run_manager=None, **kwargs
    ):
        yield ChatGenerationChunk(message=AIMessageChunk(content="Paris"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=""),
            generation_info={
                "finish_reason": "stop",
                "model_name": "gpt-3.5-turbo-0125",
            },
        )

    monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)

    async def drain():
        return [
            chunk
            async for chunk in chat_openai_gpt_3_5_turbo_model.astream(
                [HumanMessage(content="What is the capital of France?")]
            )
        ]

    chunks = asyncio.run(drain())
    assert "".join(chunk.content for chunk in chunks) == "Paris"

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_RESPONSE_MODEL)
        == "gpt-3.5-turbo-0125"
    )


@pytest.mark.parametrize("ls_provider", ["mistral", "mistralai", "mistral_ai"])
def test_mistral_provider_name(
    span_exporter,
    start_instrumentation,
    ls_provider,
):
    class _FakeMistralChatModel(FakeMessagesListChatModel):
        def _get_ls_params(self, stop=None, **kwargs):
            return {
                "ls_provider": ls_provider,
                "ls_model_name": "mistral-large-latest",
                "ls_model_type": "chat",
            }

    model = _FakeMistralChatModel(responses=[AIMessage(content="Paris")])
    response = model.invoke([HumanMessage(content="Capital of France?")])
    assert response.content == "Paris"

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "chat mistral-large-latest"
    assert (
        span.attributes.get(gen_ai_attributes.GEN_AI_PROVIDER_NAME)
        == "mistral"
    )


def _raise_connection_error(*args, **kwargs):
    raise ConnectionError("no network in tests")


@pytest.mark.parametrize(
    ("model_class", "options", "env", "address", "port"),
    [
        pytest.param(
            ChatOpenAI,
            {"base_url": "https://proxy.example.com:8443/v1"},
            {"OPENAI_BASE_URL": "https://unused.example.com/v1"},
            "proxy.example.com",
            8443,
            id="openai-base_url",
        ),
        pytest.param(
            ChatOpenAI,
            {},
            {"OPENAI_API_BASE": "http://api-base.example.com:80/v1"},
            "api-base.example.com",
            80,
            id="openai-OPENAI_API_BASE",
        ),
        pytest.param(
            ChatOpenAI,
            {},
            {"OPENAI_BASE_URL": "http://localhost:8000/v1"},
            "localhost",
            8000,
            id="openai-OPENAI_BASE_URL",
        ),
        pytest.param(
            ChatOpenAI, {}, {}, "api.openai.com", 443, id="openai-default"
        ),
        pytest.param(
            OpenAI, {}, {}, "api.openai.com", 443, id="openai-text-default"
        ),
        pytest.param(
            ChatAnthropic,
            {"base_url": "https://proxy.example.com:8443"},
            {},
            "proxy.example.com",
            8443,
            id="anthropic-base_url",
        ),
        pytest.param(
            ChatAnthropic,
            {},
            {},
            "api.anthropic.com",
            443,
            id="anthropic-default",
        ),
    ],
)
def test_server_address(
    span_exporter,
    start_instrumentation,
    monkeypatch,
    model_class,
    options,
    env,
    address,
    port,
):
    for name in (
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_URL",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(model_class, "_generate", _raise_connection_error)
    model = model_class(model="test-model", api_key="test", **options)

    with pytest.raises(ConnectionError):
        model.invoke("hi")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes.get(server_attributes.SERVER_ADDRESS) == address
    assert span.attributes.get(server_attributes.SERVER_PORT) == port


class CustomChatOpenAI(ChatOpenAI):
    pass


@pytest.mark.parametrize("model_class", [ChatOpenAI, OpenAI, CustomChatOpenAI])
def test_server_address_uses_initialized_client(
    span_exporter,
    tracer_provider,
    meter_provider,
    logger_provider,
    monkeypatch,
    model_class,
):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com:8443/v1")
    model = model_class(model="test-model", api_key="test")
    monkeypatch.setattr(model_class, "_generate", _raise_connection_error)

    # Invoke once before instrumentation so LangChain caches its serialization.
    with pytest.raises(ConnectionError):
        model.invoke("hi")

    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.example.com/v1")
    with (
        instrument(
            LangChainInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
        ),
        pytest.raises(ConnectionError),
    ):
        model.invoke("hi")

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[server_attributes.SERVER_ADDRESS]
        == "proxy.example.com"
    )
    assert span.attributes[server_attributes.SERVER_PORT] == 8443


def test_server_address_omitted_for_other_models(
    span_exporter, start_instrumentation, monkeypatch
):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.example.com/v1")

    FakeMessagesListChatModel(responses=[AIMessage(content="hi")]).invoke("hi")

    (span,) = span_exporter.get_finished_spans()
    assert server_attributes.SERVER_ADDRESS not in span.attributes
    assert server_attributes.SERVER_PORT not in span.attributes


def test_server_address_omitted_for_invalid_url():
    serialized = {"kwargs": {"openai_api_base": "http://localhost:not-a-port"}}

    assert resolve_server_address_and_port(serialized) == (None, None)


@pytest.mark.skipif(
    "use_responses_api" not in ChatOpenAI.model_fields,
    reason="Responses API unavailable",
)
@pytest.mark.parametrize("explicit", [True, None])
def test_responses_endpoint_uses_root_client(
    span_exporter, start_instrumentation, monkeypatch, explicit
):
    model = ChatOpenAI(
        model="test-model",
        api_key="test",
        base_url="https://responses.example.com:8443/v1",
        use_responses_api=explicit,
    )
    other = ChatOpenAI(
        model="test-model",
        api_key="test",
        base_url="https://chat.example.com:9443/v1",
    )
    model.client = other.client
    monkeypatch.setattr(ChatOpenAI, "_generate", _raise_connection_error)
    with pytest.raises(ConnectionError):
        model.invoke("hi", previous_response_id="resp_123")
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[server_attributes.SERVER_ADDRESS]
        == "responses.example.com"
    )
    assert span.attributes[server_attributes.SERVER_PORT] == 8443


def test_inner_model_stream_does_not_inherit_outer_endpoint(
    span_exporter, start_instrumentation, monkeypatch
):
    def fake_stream(*args, **kwargs):
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="hi", response_metadata={"stop_reason": "end_turn"}
            )
        )

    monkeypatch.setattr(ChatAnthropic, "_stream", fake_stream)
    inner = ChatAnthropic(
        model="test-model", api_key="test", require_finish_signal=False
    )

    class NestedCall(BaseCallbackHandler):
        raise_error = True

        def on_chat_model_start(self, *args, **kwargs):
            list(inner.stream("hi"))

    outer = ChatOpenAI(
        model="test-model",
        api_key="test",
        base_url="https://outer.example.com/v1",
    )
    monkeypatch.setattr(ChatOpenAI, "_generate", _raise_connection_error)
    with pytest.raises(ConnectionError):
        outer.invoke("hi", config={"callbacks": [NestedCall()]})
    inner_span, outer_span = span_exporter.get_finished_spans()
    assert (
        inner_span.attributes[server_attributes.SERVER_ADDRESS]
        == "api.anthropic.com"
    )
    assert (
        outer_span.attributes[server_attributes.SERVER_ADDRESS]
        == "outer.example.com"
    )
