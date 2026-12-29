# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Amazon Bedrock converse_stream API instrumentation."""

import contextlib
import gc
from unittest import mock

import pytest
from botocore.eventstream import EventStream
from botocore.exceptions import ClientError, EventStreamError
from botocore.stub import Stubber

from opentelemetry import trace
from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.instrumentation.genai.bedrock.stream import (
    BedrockConverseStreamWrapper,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler


@pytest.mark.vcr
def test_converse_stream_with_content(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    events = list(response["stream"])
    assert len(events) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "amazon.nova-micro-v1:0"
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL not in span.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 10
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.8
    # The request sends "topP": 1; the semconv type is double.
    top_p = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P]
    assert top_p == 1.0
    assert isinstance(top_p, float)
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == (
        "|",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        is not None
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS]
        == "bedrock-runtime.us-east-1.amazonaws.com"
    )
    assert span.attributes[ServerAttributes.SERVER_PORT] == 443
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.vcr
def test_converse_stream_no_content(
    bedrock_client,
    instrument_no_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    events = list(response["stream"])
    assert len(events) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        is not None
    )


@pytest.mark.vcr
def test_converse_stream_with_content_tool_call(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "text": (
                        "What is the weather in Seattle and San Francisco"
                        " today?"
                    )
                }
            ],
        }
    ]
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "get_current_weather",
                    "description": (
                        "Get the current weather in a given location."
                    ),
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The name of the city",
                                }
                            },
                            "required": ["location"],
                        }
                    },
                }
            }
        ]
    }

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        toolConfig=tool_config,
    )

    events = list(response["stream"])
    assert len(events) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )


@pytest.mark.vcr
def test_converse_stream_no_content_tool_call(
    bedrock_client,
    instrument_no_content,
    span_exporter,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "text": (
                        "What is the weather in Seattle and San Francisco"
                        " today?"
                    )
                }
            ],
        }
    ]
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "get_current_weather",
                    "description": (
                        "Get the current weather in a given location."
                    ),
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The name of the city",
                                }
                            },
                            "required": ["location"],
                        }
                    },
                }
            }
        ]
    }

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        toolConfig=tool_config,
    )

    events = list(response["stream"])
    assert len(events) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in (
        span.attributes or {}
    )
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in (span.attributes or {})
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in (
        span.attributes or {}
    )


@pytest.mark.vcr
def test_converse_stream_close_before_consumption(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    response["stream"].close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat amazon.nova-micro-v1:0"
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.vcr
def test_converse_stream_with_invalid_model(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    with pytest.raises(ClientError) as exc_info:
        bedrock_client.converse_stream(
            messages=messages,
            modelId="does-not-exist",
        )

    assert exc_info.value.response["Error"]["Code"] == "ValidationException"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat does-not-exist"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )


@pytest.mark.vcr
def test_converse_stream_handles_event_stream_error(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    with mock.patch.object(
        EventStream,
        "_parse_event",
        side_effect=EventStreamError(
            {"modelStreamErrorException": {}}, "ConverseStream"
        ),
    ):
        with pytest.raises(EventStreamError):
            for _event in response["stream"]:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] in (
        "EventStreamError",
        "botocore.exceptions.EventStreamError",
    )


@pytest.mark.vcr
def test_converse_stream_caller_side_error(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse_stream(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    with pytest.raises(RuntimeError, match="caller aborted stream"):
        with contextlib.closing(response["stream"]) as stream:
            for _event in stream:
                raise RuntimeError("caller aborted stream")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
def test_converse_stream_dropped_without_close(
    caller_raises: bool,
    bedrock_client,
    instrument_with_content,
    span_exporter,
    vcr,
) -> None:
    with vcr.use_cassette("test_converse_stream_with_content.yaml"):
        stream = bedrock_client.converse_stream(
            messages=[
                {"role": "user", "content": [{"text": "Say this is a test"}]}
            ],
            modelId="amazon.nova-micro-v1:0",
            inferenceConfig={
                "maxTokens": 10,
                "temperature": 0.8,
                "topP": 1,
                "stopSequences": ["|"],
            },
        )["stream"]
        with (
            pytest.raises(RuntimeError, match="caller error")
            if caller_raises
            else contextlib.nullcontext()
        ):
            for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    assert not trace.get_current_span().get_span_context().is_valid
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "_OTHER"


def test_stream_wrapper_no_content(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(provider="aws.bedrock")
    wrapper = BedrockConverseStreamWrapper(
        stream=mock.MagicMock(),
        invocation=invocation,
        capture_content=False,
    )
    wrapper._process_chunk(
        {
            "contentBlockStart": {"contentBlockIndex": 0, "start": {}},
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": "hello"},
            },
            "messageStop": {"stopReason": "end_turn"},
            "metadata": {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 5,
                    "cacheReadInputTokens": 4,
                    "cacheWriteInputTokens": 8,
                }
            },
        }
    )
    wrapper._on_stream_end()
    assert not invocation.output_messages
    assert invocation.finish_reasons == ["stop"]
    assert invocation.response_model_name is None
    # inputTokens (10) excludes the cached tokens: 10 + 4 read + 8 written
    assert invocation.input_tokens == 22
    assert invocation.output_tokens == 5
    assert invocation.cache_read_input_tokens == 4
    assert invocation.cache_write_input_tokens == 8


def test_stream_wrapper_with_reasoning(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(provider="aws.bedrock")
    wrapper = BedrockConverseStreamWrapper(
        stream=mock.MagicMock(),
        invocation=invocation,
        capture_content=True,
    )
    wrapper._process_chunk(
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {},
            },
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"text": "Step 1: thinking..."}},
            },
        }
    )
    wrapper._process_chunk(
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"text": " Step 2: concluded."}},
            }
        }
    )
    wrapper._process_chunk(
        {
            "contentBlockStart": {"contentBlockIndex": 1, "start": {}},
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"text": "Here is the result."},
            },
            "messageStop": {"stopReason": "end_turn"},
        }
    )
    wrapper._on_stream_end()
    assert len(invocation.output_messages) == 1
    out_msg = invocation.output_messages[0]
    assert len(out_msg.parts) == 2
    assert out_msg.parts[0].type == "reasoning"
    assert (
        getattr(out_msg.parts[0], "content")
        == "Step 1: thinking... Step 2: concluded."
    )
    assert out_msg.parts[1].type == "text"
    assert getattr(out_msg.parts[1], "content") == "Here is the result."
    assert invocation.finish_reasons == ["stop"]


def test_stream_wrapper_skips_redacted_reasoning(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(provider="aws.bedrock")
    wrapper = BedrockConverseStreamWrapper(
        stream=mock.MagicMock(),
        invocation=invocation,
        capture_content=True,
    )
    wrapper._process_chunk(
        {
            "contentBlockStart": {"contentBlockIndex": 0, "start": {}},
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {
                    "reasoningContent": {"redactedContent": b"redacted"}
                },
            },
        }
    )
    wrapper._process_chunk(
        {
            "contentBlockStart": {"contentBlockIndex": 1, "start": {}},
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"text": "Here is the result."},
            },
            "messageStop": {"stopReason": "end_turn"},
        }
    )
    wrapper._on_stream_end()
    parts = invocation.output_messages[0].parts
    assert [part.type for part in parts] == ["text"]
    assert getattr(parts[0], "content") == "Here is the result."


_MESSAGES = [{"role": "user", "content": [{"text": "Say this is a test"}]}]
_INFERENCE_CONFIG = {
    "maxTokens": 10,
    "temperature": 0.8,
    "topP": 1,
    "stopSequences": ["|"],
}


def _record_current_span_on_send(client, operation: str) -> list[int]:
    seen: list[int] = []

    def hook(**_kwargs) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    client.meta.events.register(
        f"before-send.bedrock-runtime.{operation}", hook
    )
    return seen


def test_converse_stream_span_is_not_current_between_reads(
    bedrock_client, instrument_no_content, span_exporter, vcr
) -> None:
    seen = _record_current_span_on_send(bedrock_client, "ConverseStream")
    with vcr.use_cassette("test_converse_stream_with_content.yaml"):
        response = bedrock_client.converse_stream(
            messages=_MESSAGES,
            modelId="amazon.nova-micro-v1:0",
            inferenceConfig=_INFERENCE_CONFIG,
        )
        assert not trace.get_current_span().get_span_context().is_valid
        for _ in response["stream"]:
            assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]


@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", "NO_CONTENT"])
def test_converse_stream_prompt_variables(
    content_capture: str,
    bedrock_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "promptVariables": {
            "user_name": {"text": "Alice"},
            "language": {"text": "French"},
        },
    }
    events = [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": "Hi"},
            }
        },
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}},
    ]
    with Stubber(bedrock_client) as stubber:
        stubber._validate_response = lambda *args, **kwargs: None
        stubber.add_response(
            "converse_stream", {"stream": iter(events)}, params
        )
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture,
        ):
            response = bedrock_client.converse_stream(**params)
            assert list(response["stream"]) == events

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert not any(k.startswith("gen_ai.prompt.variable.") for k in attrs)
    if content_capture == "SPAN_ONLY":
        assert attrs["gen_ai.prompt.variables"] == {
            "user_name": "Alice",
            "language": "French",
        }
    else:
        assert "gen_ai.prompt.variables" not in attrs


def _metric_points(metric_reader):
    data = metric_reader.get_metrics_data()
    if data is None:
        return {}
    return {
        metric.name: list(metric.data.data_points)
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


@pytest.mark.parametrize("content_capture", ["NO_CONTENT", "SPAN_ONLY"])
def test_converse_stream_excludes_metadata_events_from_ttfc_and_tpoc(
    bedrock_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    metric_reader,
    content_capture,
) -> None:
    params = {
        "modelId": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
    }
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"signature": "sig-only"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"redactedContent": b"opaque"}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": ""},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 1,
                "start": {
                    "toolUse": {"toolUseId": "t1", "name": "get_weather"}
                },
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"toolUse": {"input": '{"city": "NYC"}'}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 3}}},
    ]
    # start=100.0; 11 events at +0.1 each -> qualifying outputs at idx 3 (100.4),
    # idx 6 (100.7), idx 7 (100.8); stop=102.0.
    clock = iter([100.0 + 0.1 * i for i in range(12)] + [102.0])
    with Stubber(bedrock_client) as stubber:
        stubber._validate_response = lambda *args, **kwargs: None
        stubber.add_response(
            "converse_stream", {"stream": iter(events)}, params
        )
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture,
        ):
            with mock.patch("timeit.default_timer", side_effect=clock):
                response = bedrock_client.converse_stream(**params)
                assert list(response["stream"]) == events

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)

    points = _metric_points(metric_reader)
    (ttfc,) = points["gen_ai.client.inference.time_to_first_chunk"]
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)

    (tpoc,) = points["gen_ai.client.inference.time_per_output_chunk"]
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.4)
    assert tpoc.min == pytest.approx(0.1)
    assert tpoc.max == pytest.approx(0.3)


def test_converse_stream_metadata_only_omits_ttfc_and_tpoc(
    bedrock_client,
    instrument_no_content,
    span_exporter,
    metric_reader,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
    }
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": ""},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 2, "outputTokens": 0}}},
    ]
    with Stubber(bedrock_client) as stubber:
        stubber._validate_response = lambda *args, **kwargs: None
        stubber.add_response(
            "converse_stream", {"stream": iter(events)}, params
        )
        response = bedrock_client.converse_stream(**params)
        assert list(response["stream"]) == events

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    points = _metric_points(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in points
    assert "gen_ai.client.inference.time_per_output_chunk" not in points
