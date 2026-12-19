# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Amazon Bedrock Converse API instrumentation."""

import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from opentelemetry import trace
from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.instrumentation.genai.bedrock.extractors import (
    extract_content_block,
    extract_converse_request,
    extract_converse_response,
)
from opentelemetry.semconv._incubating.attributes import (
    aws_attributes as AwsAttributes,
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
from opentelemetry.util.genai.types import TextPart

from .sdk_support import requires_output_config


@pytest.mark.vcr
def test_converse_with_content(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    assert response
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
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 1.0
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == (
        "|",
    )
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

    # Check captured message content
    input_msgs = span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert input_msgs[0]["parts"][0]["content"] == "Say this is a test"

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert len(output_msgs[0]["parts"]) > 0


@pytest.mark.vcr
def test_converse_no_content(
    bedrock_client,
    instrument_no_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    response = bedrock_client.converse(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        inferenceConfig={
            "maxTokens": 10,
            "temperature": 0.8,
            "topP": 1,
            "stopSequences": ["|"],
        },
    )

    assert response
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "amazon.nova-micro-v1:0"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        is not None
    )


@pytest.mark.vcr
def test_converse_tool_call_with_content(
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

    response = bedrock_client.converse(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        toolConfig=tool_config,
    )

    assert response
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.nova-micro-v1:0"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    parts = output_msgs[0]["parts"]
    tool_calls = [p for p in parts if p.get("type") == "tool_call"]
    assert len(tool_calls) >= 1
    assert tool_calls[0]["name"] == "get_current_weather"


@pytest.mark.vcr
def test_converse_tool_call_no_content(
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

    response = bedrock_client.converse(
        messages=messages,
        modelId="amazon.nova-micro-v1:0",
        toolConfig=tool_config,
    )

    assert response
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
def test_converse_with_invalid_model(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    messages = [{"role": "user", "content": [{"text": "Say this is a test"}]}]

    with pytest.raises(ClientError) as exc_info:
        bedrock_client.converse(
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


def test_extract_converse_request_no_content(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "messages": [{"role": "user", "content": [{"text": "hello"}]}],
                "system": [{"text": "system instruction"}],
                "inferenceConfig": {"temperature": 0.5},
                "toolConfig": {
                    "tools": [{"toolSpec": {"name": "get_weather"}}],
                },
            },
            invocation,
            capture_content=False,
        )
        assert not invocation.input_messages
        assert not invocation.system_instruction
        assert invocation.tool_definitions
        assert invocation.temperature == 0.5


def test_extract_converse_request_tuple_arrays(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    messages = ({"role": "user", "content": ({"text": "hello"},)},)
    system = ({"text": "Be concise"},)
    tool_config = {
        "tools": (
            {
                "toolSpec": {
                    "name": "get_weather",
                    "inputSchema": {"json": {"type": "object"}},
                }
            },
        )
    }

    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "messages": messages,
                "system": system,
                "toolConfig": tool_config,
            },
            invocation,
        )

        assert invocation.input_messages is not None
        assert len(invocation.input_messages) == 1
        input_message = invocation.input_messages[0]
        assert input_message.role == "user"
        assert len(input_message.parts) == 1
        assert isinstance(input_message.parts[0], TextPart)
        assert input_message.parts[0].content == "hello"
        assert invocation.system_instruction is not None
        assert len(invocation.system_instruction) == 1
        assert isinstance(invocation.system_instruction[0], TextPart)
        assert invocation.system_instruction[0].content == "Be concise"
        assert len(invocation.tool_definitions) == 1
        assert invocation.tool_definitions[0].name == "get_weather"


def test_extract_converse_response_no_content(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_response(
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "hi"}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 5,
                    "outputTokens": 2,
                    "cacheReadInputTokens": 3,
                    "cacheWriteInputTokens": 7,
                },
            },
            invocation,
            capture_content=False,
        )
        assert not invocation.output_messages
        assert invocation.finish_reasons == ["stop"]
        # inputTokens (5) excludes the cached tokens: 5 + 3 read + 7 written
        assert invocation.input_tokens == 15
        assert invocation.output_tokens == 2
        assert invocation.cache_read_input_tokens == 3
        assert invocation.cache_write_input_tokens == 7


def test_extract_converse_request_top_k_and_seed(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "inferenceConfig": {"topK": 40, "seed": 123},
            },
            invocation,
        )
        assert invocation.top_k == 40
        assert isinstance(invocation.top_k, int)
        assert invocation.seed == 123

    with handler.inference(provider="aws.bedrock") as invocation2:
        extract_converse_request(
            {
                "additionalModelRequestFields": {"top_k": 250, "seed": 456},
            },
            invocation2,
        )
        assert invocation2.top_k == 250
        assert isinstance(invocation2.top_k, int)
        assert invocation2.seed == 456

    with handler.inference(provider="aws.bedrock") as invocation3:
        extract_converse_request(
            {
                "additionalModelRequestFields": {
                    "inferenceConfig": {"topK": 20}
                },
            },
            invocation3,
        )
        assert invocation3.top_k == 20
        assert isinstance(invocation3.top_k, int)

    with handler.inference(provider="aws.bedrock") as invocation4:
        extract_converse_request(
            {
                "inferenceConfig": {"topK": 0, "seed": 0},
            },
            invocation4,
        )
        assert invocation4.top_k == 0
        assert isinstance(invocation4.top_k, int)
        assert invocation4.seed == 0


def test_extract_content_block_reasoning() -> None:
    part = extract_content_block(
        {
            "reasoningContent": {
                "reasoningText": {"text": "Thinking step by step..."}
            }
        }
    )
    assert part is not None
    assert part.type == "reasoning"
    assert getattr(part, "content") == "Thinking step by step..."

    # Redacted reasoningContent
    part2 = extract_content_block(
        {"reasoningContent": {"redactedContent": b"redacted_bytes"}}
    )
    assert part2 is None


def test_extract_content_block_document() -> None:
    doc_part = extract_content_block(
        {
            "document": {
                "format": "pdf",
                "name": "sample.pdf",
                "source": {"bytes": b"pdf_data"},
            }
        }
    )
    assert doc_part is not None
    assert doc_part.type == "blob"
    assert getattr(doc_part, "modality") == "document"
    assert getattr(doc_part, "mime_type") == "application/pdf"
    assert getattr(doc_part, "content") == b"pdf_data"


def test_extract_converse_response_reasoning(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(provider="aws.bedrock")
    extract_converse_response(
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {"text": "Let me think"}
                            }
                        },
                        {"text": "The answer is 42."},
                    ],
                }
            },
            "stopReason": "end_turn",
        },
        invocation,
        capture_content=True,
    )
    assert len(invocation.output_messages) == 1
    out_msg = invocation.output_messages[0]
    assert len(out_msg.parts) == 2
    assert out_msg.parts[0].type == "reasoning"
    assert getattr(out_msg.parts[0], "content") == "Let me think"
    assert out_msg.parts[1].type == "text"
    assert getattr(out_msg.parts[1], "content") == "The answer is 42."


def test_extract_content_block_unmapped_blocks_dropped() -> None:
    for key in (
        "video",
        "audio",
        "guardContent",
        "cachePoint",
        "citationsContent",
        "searchResult",
        "toolAddition",
        "toolRemoval",
    ):
        assert extract_content_block({key: {"foo": "bar"}}) is None


def test_extract_content_block_anthropic_blocks() -> None:
    # Anthropic tool_use block
    tool_use_part = extract_content_block(
        {
            "type": "tool_use",
            "id": "toolu_123",
            "name": "get_weather",
            "input": {"city": "Paris"},
        }
    )
    assert tool_use_part is not None
    assert tool_use_part.type == "tool_call"
    assert getattr(tool_use_part, "id") == "toolu_123"
    assert getattr(tool_use_part, "name") == "get_weather"
    assert getattr(tool_use_part, "arguments") == {"city": "Paris"}

    # Anthropic tool_result block
    tool_result_part = extract_content_block(
        {
            "type": "tool_result",
            "tool_use_id": "toolu_123",
            "content": "20 degrees",
        }
    )
    assert tool_result_part is not None
    assert tool_result_part.type == "tool_call_response"
    assert getattr(tool_result_part, "id") == "toolu_123"
    assert getattr(tool_result_part, "response") == "20 degrees"

    # Anthropic thinking block
    thinking_part = extract_content_block(
        {"type": "thinking", "thinking": "Thinking about the weather"}
    )
    assert thinking_part is not None
    assert thinking_part.type == "reasoning"
    assert getattr(thinking_part, "content") == "Thinking about the weather"

    # Anthropic base64 image block
    image_part = extract_content_block(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "QUJD",
            },
        }
    )
    assert image_part is not None
    assert image_part.type == "blob"
    assert getattr(image_part, "mime_type") == "image/png"
    assert getattr(image_part, "content") == b"ABC"


def test_extract_converse_request_guardrail_and_prompt_variables(
    tracer_provider,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "guardrailConfig": {
                    "guardrailIdentifier": "sgi5gkybzqak",
                    "guardrailVersion": "1",
                },
                "outputConfig": {
                    "textFormat": {
                        "type": "json_schema",
                        "structure": {
                            "jsonSchema": {
                                "schema": '{"type": "object"}',
                                "name": "answer",
                            }
                        },
                    }
                },
                "promptVariables": {
                    "user_name": {"text": "Alice"},
                    "language": {"text": "French"},
                    "structured": {"items": [1, 2]},
                    "count": 3,
                },
            },
            invocation,
            capture_content=True,
        )

        assert (
            invocation.attributes.get(AwsAttributes.AWS_BEDROCK_GUARDRAIL_ID)
            == "sgi5gkybzqak"
        )
        assert invocation.output_type == "json"
        assert invocation.prompt_variables == {
            "user_name": "Alice",
            "language": "French",
            "structured": {"items": [1, 2]},
            "count": 3,
        }


def test_converse_prompt_variables_no_content(
    bedrock_client,
    instrument_no_content,
    span_exporter,
    log_exporter,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "guardrailConfig": {
            "guardrailIdentifier": "sgi5gkybzqak",
            "guardrailVersion": "1",
        },
        "promptVariables": {"user_name": {"text": "Alice"}},
    }
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "Hi"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
    with Stubber(bedrock_client) as stubber:
        stubber.add_response("converse", response, params)
        bedrock_client.converse(**params)

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert attrs[AwsAttributes.AWS_BEDROCK_GUARDRAIL_ID] == "sgi5gkybzqak"
    assert "gen_ai.prompt.variables" not in attrs
    assert not any(k.startswith("gen_ai.prompt.variable.") for k in attrs)
    (log,) = log_exporter.get_finished_logs()
    event_attrs = log.log_record.attributes or {}
    assert "gen_ai.prompt.variables" not in event_attrs
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in event_attrs
    )


@pytest.mark.parametrize(
    ("content_capture", "capture_on_span", "capture_on_event"),
    [
        ("NO_CONTENT", False, False),
        ("SPAN_ONLY", True, False),
        ("EVENT_ONLY", False, True),
        ("SPAN_AND_EVENT", True, True),
    ],
)
def test_converse_prompt_variables_capture_modes(
    content_capture,
    capture_on_span,
    capture_on_event,
    bedrock_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    log_exporter,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "promptVariables": {
            "user_name": {"text": "Alice"},
            "language": {"text": "French"},
        },
    }
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "Hi"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
    with Stubber(bedrock_client) as stubber:
        stubber.add_response("converse", response, params)
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture,
        ):
            bedrock_client.converse(**params)

    expected = {"user_name": "Alice", "language": "French"}
    (span,) = span_exporter.get_finished_spans()
    span_attrs = span.attributes or {}
    assert not any(k.startswith("gen_ai.prompt.variable.") for k in span_attrs)
    if capture_on_span:
        assert span_attrs["gen_ai.prompt.variables"] == expected
        assert isinstance(span_attrs["gen_ai.prompt.variables"], dict)
    else:
        assert "gen_ai.prompt.variables" not in span_attrs

    (log,) = log_exporter.get_finished_logs()
    event_attrs = log.log_record.attributes or {}
    assert not any(
        k.startswith("gen_ai.prompt.variable.") for k in event_attrs
    )
    if capture_on_event:
        assert event_attrs["gen_ai.prompt.variables"] == expected
        assert isinstance(event_attrs["gen_ai.prompt.variables"], dict)
    else:
        assert "gen_ai.prompt.variables" not in event_attrs


def test_converse_records_whole_number_sampling_params_as_doubles(
    bedrock_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
) -> None:
    # Integer temperature/topP must still export as doubles (semconv type).
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "inferenceConfig": {"temperature": 0, "topP": 1},
    }
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "Hi"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
    with Stubber(bedrock_client) as stubber:
        stubber.add_response("converse", response, params)
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ):
            bedrock_client.converse(**params)

    (span,) = span_exporter.get_finished_spans()
    temperature = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE]
    top_p = span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P]
    assert temperature == 0.0
    assert isinstance(temperature, float)
    assert top_p == 1.0
    assert isinstance(top_p, float)


@requires_output_config
@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", "NO_CONTENT"])
def test_converse_records_output_type_for_json_schema_text_format(
    content_capture,
    bedrock_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "outputConfig": {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "schema": '{"type": "object"}',
                        "name": "answer",
                    }
                },
            }
        },
    }
    response = {
        "output": {
            "message": {"role": "assistant", "content": [{"text": "{}"}]}
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
    with Stubber(bedrock_client) as stubber:
        stubber.add_response("converse", response, params)
        with instrument(
            BedrockInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture,
        ):
            bedrock_client.converse(**params)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == "json"


@requires_output_config
def test_converse_records_output_type_when_request_fails(
    bedrock_client,
    instrument_no_content,
    span_exporter,
) -> None:
    params = {
        "modelId": "amazon.nova-micro-v1:0",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "outputConfig": {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "schema": '{"type": "object"}',
                        "name": "answer",
                    }
                },
            }
        },
    }
    with Stubber(bedrock_client) as stubber:
        stubber.add_client_error(
            "converse",
            service_error_code="ValidationException",
            service_message="Invalid input",
            expected_params=params,
        )
        with pytest.raises(ClientError) as exc_info:
            bedrock_client.converse(**params)

    assert exc_info.value.response["Error"]["Code"] == "ValidationException"
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == "json"


def test_extract_converse_request_system_instruction(tracer_provider) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "system": [
                    {"text": "Be concise"},
                    {"text": "Answer politely"},
                ],
            },
            invocation,
        )

        assert invocation.system_instruction == [
            TextPart(content="Be concise"),
            TextPart(content="Answer politely"),
        ]


def test_extract_converse_request_system_instruction_drops_non_text(
    tracer_provider,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with handler.inference(provider="aws.bedrock") as invocation:
        extract_converse_request(
            {
                "system": [
                    {"text": "Be concise"},
                    {"guardContent": {"guardrailIdentifier": "gr-123"}},
                    {"cachePoint": {"type": "default"}},
                ],
            },
            invocation,
        )

        assert invocation.system_instruction == [
            TextPart(content="Be concise"),
        ]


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


def test_converse_span_is_current_only_during_the_request(
    bedrock_client, instrument_no_content, span_exporter, vcr
) -> None:
    seen = _record_current_span_on_send(bedrock_client, "Converse")
    with vcr.use_cassette("test_converse_with_content.yaml"):
        bedrock_client.converse(
            messages=_MESSAGES,
            modelId="amazon.nova-micro-v1:0",
            inferenceConfig=_INFERENCE_CONFIG,
        )
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert seen == [span.context.span_id]
