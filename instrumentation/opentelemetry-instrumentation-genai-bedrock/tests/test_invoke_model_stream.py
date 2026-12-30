# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Amazon Bedrock InvokeModelWithResponseStream API instrumentation."""

from __future__ import annotations

import contextlib
import gc
import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from botocore.stub import Stubber

from opentelemetry import trace
from opentelemetry.instrumentation.genai.bedrock.patch import (
    _handle_invoke_model,
)
from opentelemetry.instrumentation.genai.bedrock.stream import (
    AsyncBedrockInvokeModelStreamWrapper,
    BedrockInvokeModelStreamWrapper,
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
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler


@pytest.mark.vcr
def test_invoke_model_stream_nova_with_content(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    model_id = "amazon.nova-micro-v1:0"
    response = bedrock_client.invoke_model_with_response_stream(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(
            {
                "schemaVersion": "messages-v1",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"text": "Reply with exactly: Hello world!"}
                        ],
                    }
                ],
                "inferenceConfig": {"maxTokens": 24, "temperature": 0},
            }
        ),
    )

    assert list(response["body"])

    (span,) = span_exporter.get_finished_spans()
    assert span.name == f"chat {model_id}"
    assert span.kind == SpanKind.CLIENT
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "aws.bedrock"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model_id
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["role"] == "assistant"
    # Nova sends each text chunk as its own content block (indices 0 and 1).
    assert output_message["parts"] == (
        {"type": "text", "content": "Hello world!"},
    )
    input_tokens = span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
    output_tokens = span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
    assert type(input_tokens) is int and input_tokens == 7
    assert type(output_tokens) is int and output_tokens == 4


def test_stream_wrapper_anthropic_messages(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-sonnet-20240229-v1:0",
        operation_name="chat",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "role": "assistant",
                            "usage": {"input_tokens": 14},
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": "Let me think...",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {
                            "type": "text_delta",
                            "text": "Hello world!",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 20},
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    stream_events = list(wrapper)
    assert len(stream_events) == 4

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat anthropic.claude-3-sonnet-20240229-v1:0"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 14
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 20
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    parts = output_msgs[0]["parts"]
    assert len(parts) == 2
    assert parts[0]["type"] == "reasoning"
    assert parts[0]["content"] == "Let me think..."
    assert parts[1]["type"] == "text"
    assert parts[1]["content"] == "Hello world!"


def test_stream_wrapper_titan_with_metrics(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.titan-text-lite-v1",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "outputText": "Here is ",
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "outputText": "the response.",
                        "completionReason": "FINISH",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 6,
                            "outputTokenCount": 12,
                        },
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    stream_events = list(wrapper)
    assert len(stream_events) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat amazon.titan-text-lite-v1"
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 6
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "Here is the response."


def test_stream_wrapper_nova_text_and_tool_call(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.nova-lite-v1:0",
    )
    chunks = [
        {"messageStart": {"role": "assistant"}},
        {
            "contentBlockDelta": {
                "delta": {"text": "Checking "},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockDelta": {
                "delta": {"text": "the weather."},
                "contentBlockIndex": 1,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {
            "contentBlockStart": {
                "start": {
                    "toolUse": {"toolUseId": "tool-1", "name": "get_weather"}
                },
                "contentBlockIndex": 2,
            }
        },
        {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": '{"city": "Seoul"}'}},
                "contentBlockIndex": 2,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 2}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {"usage": {"inputTokens": 7, "outputTokens": 9}},
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 7,
                "outputTokenCount": 9,
            },
        },
    ]
    events = [
        {"chunk": {"bytes": json.dumps(chunk).encode("utf-8")}}
        for chunk in chunks
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 9
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_msgs == (
        {
            "role": "assistant",
            "parts": (
                {"type": "text", "content": "Checking the weather."},
                {
                    "type": "tool_call",
                    "id": "tool-1",
                    "name": "get_weather",
                    "arguments": {"city": "Seoul"},
                },
            ),
            "finish_reason": "tool_call",
        },
    )


def test_stream_wrapper_nova_cache_token_counts(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.nova-lite-v1:0",
    )
    chunks = [
        {"messageStop": {"stopReason": "end_turn"}},
        {
            "metadata": {
                "usage": {
                    "inputTokens": 7,
                    "outputTokens": 4,
                    "cacheReadInputTokenCount": 5,
                    "cacheWriteInputTokenCount": 3,
                }
            },
        },
    ]
    events = [
        {"chunk": {"bytes": json.dumps(chunk).encode("utf-8")}}
        for chunk in chunks
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=False,
    )
    list(wrapper)

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]
        == 5
    )
    assert span.attributes["gen_ai.usage.cache_write.input_tokens"] == 3
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 15


def _run_nova_invoke_stream(
    tracer_provider, chunks: list[dict[str, object]]
) -> list[object]:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.nova-micro-v1:0",
    )
    events = [
        {"chunk": {"bytes": json.dumps(chunk).encode("utf-8")}}
        for chunk in chunks
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    return list(wrapper)


def test_stream_wrapper_nova_coalesces_text_blocks_around_tool_call(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    words = [f"w{i} " for i in range(200)]
    chunks: list[dict[str, object]] = [{"messageStart": {"role": "assistant"}}]
    for idx, word in enumerate(words):
        chunks.append(
            {
                "contentBlockDelta": {
                    "delta": {"text": word},
                    "contentBlockIndex": idx,
                }
            }
        )
        chunks.append({"contentBlockStop": {"contentBlockIndex": idx}})
    tool_idx = len(words)
    chunks += [
        {
            "contentBlockStart": {
                "start": {
                    "toolUse": {"toolUseId": "tool-1", "name": "get_weather"}
                },
                "contentBlockIndex": tool_idx,
            }
        },
        {
            "contentBlockDelta": {
                "delta": {"toolUse": {"input": '{"city": "Seoul"}'}},
                "contentBlockIndex": tool_idx,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": tool_idx}},
        {
            "contentBlockDelta": {
                "delta": {"text": "Done"},
                "contentBlockIndex": tool_idx + 1,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": tool_idx + 1}},
        {
            "contentBlockDelta": {
                "delta": {"text": "."},
                "contentBlockIndex": tool_idx + 2,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": tool_idx + 2}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    _run_nova_invoke_stream(tracer_provider, chunks)

    (span,) = span_exporter.get_finished_spans()
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["parts"] == (
        {"type": "text", "content": "".join(words)},
        {
            "type": "tool_call",
            "id": "tool-1",
            "name": "get_weather",
            "arguments": {"city": "Seoul"},
        },
        {"type": "text", "content": "Done."},
    )


def test_stream_wrapper_nova_coalesces_reasoning_blocks(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    # Shape of a Nova 2 Lite stream with reasoning enabled: reasoning and text
    # chunks each come in their own content block.
    deltas: list[dict[str, object]] = [
        {"reasoningContent": {"text": "[REDACTED]"}},
        {"reasoningContent": {"text": "."}},
        {"text": "The ball costs $"},
        {"text": "0.05."},
        {"reasoningContent": {"text": "Check"}},
        {"reasoningContent": {"text": " it."}},
        {"text": "Done."},
    ]
    chunks: list[dict[str, object]] = [{"messageStart": {"role": "assistant"}}]
    for idx, delta in enumerate(deltas):
        chunks.append(
            {"contentBlockDelta": {"delta": delta, "contentBlockIndex": idx}}
        )
        chunks.append({"contentBlockStop": {"contentBlockIndex": idx}})
    chunks.append({"messageStop": {"stopReason": "end_turn"}})
    _run_nova_invoke_stream(tracer_provider, chunks)

    (span,) = span_exporter.get_finished_spans()
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["parts"] == (
        {"type": "reasoning", "content": "[REDACTED]."},
        {"type": "text", "content": "The ball costs $0.05."},
        {"type": "reasoning", "content": "Check it."},
        {"type": "text", "content": "Done."},
    )


@pytest.mark.parametrize(
    "malformed",
    [
        {"messageStart": None},
        {"messageStart": {"role": None}},
        {"contentBlockStart": None},
        {"contentBlockStart": {"contentBlockIndex": 0, "start": None}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {"toolUse": None},
            }
        },
        {"contentBlockStart": {"contentBlockIndex": [0], "start": {}}},
        {"contentBlockDelta": None},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": None}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": 1}}},
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"toolUse": None},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"toolUse": {"input": None}},
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": None,
                "delta": {"text": "x"},
            }
        },
        {"messageStop": None},
        {"metadata": None},
        {"metadata": {"usage": None}},
    ],
)
def test_stream_wrapper_nova_malformed_event_is_ignored(
    tracer_provider,
    span_exporter,
    monkeypatch,
    malformed,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    chunks = [
        malformed,
        {
            "contentBlockDelta": {
                "delta": {"text": "Hello"},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 7, "outputTokens": 4}}},
    ]
    assert len(_run_nova_invoke_stream(tracer_provider, chunks)) == len(chunks)

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["role"] == "assistant"
    assert output_message["parts"] == ({"type": "text", "content": "Hello"},)


def test_stream_wrapper_nova_non_string_stop_reason_is_ignored(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    chunks = [
        {
            "contentBlockDelta": {
                "delta": {"text": "Hello"},
                "contentBlockIndex": 0,
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": 1}},
        {"metadata": {"usage": {"inputTokens": 7, "outputTokens": 4}}},
    ]
    assert len(_run_nova_invoke_stream(tracer_provider, chunks)) == len(chunks)

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "error",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["parts"] == ({"type": "text", "content": "Hello"},)


def test_stream_wrapper_legacy_claude_completion_chunks(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-v2:1",
    )
    chunks = [
        {
            "type": "completion",
            "completion": " Hello",
            "stop_reason": None,
            "stop": None,
        },
        {
            "type": "completion",
            "completion": " world!",
            "stop_reason": "stop_sequence",
            "stop": "\n\nHuman:",
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 12,
                "outputTokenCount": 3,
            },
        },
    ]
    events = [
        {"chunk": {"bytes": json.dumps(chunk).encode("utf-8")}}
        for chunk in chunks
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    list(wrapper)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 3
    (output_message,) = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_message["parts"] == (
        {"type": "text", "content": " Hello world!"},
    )


def test_stream_wrapper_llama_and_mistral(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="meta.llama3-8b-instruct-v1:0",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {"generation": "Llama says hi", "stop_reason": "stop"}
                ).encode("utf-8")
            }
        }
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert output_msgs[0]["parts"][0]["content"] == "Llama says hi"


def test_stream_wrapper_no_content(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.titan-text-lite-v1",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "outputText": "secret text",
                        "completionReason": "FINISH",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 5,
                            "outputTokenCount": 10,
                        },
                    }
                ).encode("utf-8")
            }
        }
    ]
    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=False,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


def test_stream_wrapper_caller_side_error(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.titan-text-lite-v1",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps({"outputText": "chunk 1"}).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=(event for event in events),  # type: ignore[arg-type]
        invocation=invocation,
    )

    with pytest.raises(RuntimeError, match="caller exploded"):
        with contextlib.closing(wrapper) as stream:
            for _ in stream:
                raise RuntimeError("caller exploded")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
def test_invoke_model_with_response_stream_dropped_without_close(
    caller_raises: bool,
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(bedrock_client)
    stubber._validate_response = lambda *a, **kw: None
    chunks = [
        {"chunk": {"bytes": json.dumps({"outputText": text}).encode()}}
        for text in ("chunk 1", "chunk 2")
    ]
    stubber.add_response(
        "invoke_model_with_response_stream",
        service_response={"contentType": "application/json", "body": chunks},
        expected_params={"modelId": "amazon.titan-text-lite-v1", "body": "{}"},
    )

    with stubber:
        stream = bedrock_client.invoke_model_with_response_stream(
            modelId="amazon.titan-text-lite-v1", body="{}"
        )["body"]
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


def test_stream_wrapper_stream_side_error(
    tracer_provider,
    logger_provider,
    span_exporter,
    log_exporter,
) -> None:
    handler = TelemetryHandler(
        tracer_provider=tracer_provider, logger_provider=logger_provider
    )
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="amazon.titan-text-lite-v1",
    )

    class FailingEventStream:
        def __iter__(self):
            yield {"chunk": {"bytes": b'{"outputText": "chunk"}'}}
            raise ConnectionError("connection reset")

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=FailingEventStream(),  # type: ignore[arg-type]
        invocation=invocation,
    )

    with pytest.raises(ConnectionError, match="connection reset"):
        list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"

    (event,) = [
        log.log_record
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.client.inference.exception"
    ]
    assert event.attributes["exception.type"] == "ConnectionError"
    assert event.span_id == span.context.span_id


def test_handle_invoke_model_streaming_integration(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "outputText": "Streamed text.",
                        "completionReason": "FINISH",
                    }
                ).encode("utf-8")
            }
        }
    ]
    mock_instance = MagicMock()
    mock_instance.meta.endpoint_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com"
    )
    mock_wrapped = MagicMock(return_value={"body": events})

    api_params = {
        "modelId": "amazon.titan-text-lite-v1",
        "body": json.dumps({"inputText": "hello"}),
    }

    response = _handle_invoke_model(
        mock_wrapped,
        mock_instance,
        ("InvokeModelWithResponseStream", api_params),
        {},
        api_params,
        handler,
        is_stream=True,
    )

    assert isinstance(response["body"], BedrockInvokeModelStreamWrapper)
    list(response["body"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat amazon.titan-text-lite-v1"


def test_stream_wrapper_anthropic_with_cache_tokens(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-5-sonnet-20241022-v2:0",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "role": "assistant",
                            "usage": {
                                "input_tokens": 50,
                                "cache_read_input_tokens": 30,
                                "cache_creation_input_tokens": 10,
                            },
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "text_delta",
                            "text": "Hello world!",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 5},
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 90
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]
        == 30
    )
    assert span.attributes["gen_ai.usage.cache_write.input_tokens"] == 10
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


def test_stream_wrapper_anthropic_tool_calls(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-sonnet-20240229-v1:0",
        operation_name="chat",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "role": "assistant",
                            "usage": {"input_tokens": 30},
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "tool_use",
                            "id": "toolu_01T1xnvuzHG2DhStub123",
                            "name": "get_stock_price",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": '{"ticker":',
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": ' "AAPL"}',
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                        "usage": {"output_tokens": 25},
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=True,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 30
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 25

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    parts = output_msgs[0]["parts"]
    assert len(parts) == 1
    assert parts[0]["type"] == "tool_call"
    assert parts[0]["id"] == "toolu_01T1xnvuzHG2DhStub123"
    assert parts[0]["name"] == "get_stock_price"
    assert parts[0]["arguments"] == {"ticker": "AAPL"}


def test_stream_wrapper_anthropic_tool_calls_no_content(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-sonnet-20240229-v1:0",
        operation_name="chat",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "tool_use",
                            "id": "toolu_01T1xnvuzHG2DhStub123",
                            "name": "get_stock_price",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": '{"ticker": "AAPL"}',
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=False,
    )
    list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert not wrapper._self_tool_blocks
    assert not wrapper._self_text_blocks


def test_invoke_model_with_response_stream_end_to_end_stubber(
    bedrock_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(bedrock_client)
    stubber._validate_response = lambda *a, **kw: None

    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Hello!"}],
    }
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "role": "assistant",
                            "usage": {
                                "input_tokens": 12,
                                "cache_read_input_tokens": 8,
                            },
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Hello "},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "world!"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 6},
                    }
                ).encode("utf-8")
            }
        },
    ]

    stubber.add_response(
        "invoke_model_with_response_stream",
        service_response={
            "contentType": "application/json",
            "body": events,
        },
        expected_params={
            "modelId": "anthropic.claude-3-sonnet-20240229-v1:0",
            "body": json.dumps(request_body),
        },
    )

    with stubber:
        response = bedrock_client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-sonnet-20240229-v1:0",
            body=json.dumps(request_body),
        )

        assert isinstance(response["body"], BedrockInvokeModelStreamWrapper)
        stream_events = list(response["body"])
        assert len(stream_events) == 4

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat anthropic.claude-3-sonnet-20240229-v1:0"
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
        == "anthropic.claude-3-sonnet-20240229-v1:0"
    )
    assert (
        span.attributes[ServerAttributes.SERVER_ADDRESS]
        == "bedrock-runtime.us-east-1.amazonaws.com"
    )
    assert span.attributes[ServerAttributes.SERVER_PORT] == 443
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 20
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]
        == 8
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )

    output_msgs = span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "Hello world!"


def _anthropic_response_id_events(response_id: str) -> list[dict[str, Any]]:
    return [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {"id": response_id, "role": "assistant"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Hi"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps({"type": "message_stop"}).encode("utf-8")
            }
        },
    ]


@pytest.mark.parametrize(
    "instrument_fixture",
    ["instrument_with_content", "instrument_no_content"],
)
def test_invoke_model_with_response_stream_response_id_capture_modes(
    request,
    bedrock_client,
    span_exporter,
    instrument_fixture: str,
) -> None:
    request.getfixturevalue(instrument_fixture)
    stubber = Stubber(bedrock_client)
    stubber._validate_response = lambda *a, **kw: None

    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello!"}],
    }
    events = _anthropic_response_id_events("msg_public_sync")
    stubber.add_response(
        "invoke_model_with_response_stream",
        service_response={
            "contentType": "application/json",
            "body": events,
        },
        expected_params={
            "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
            "body": json.dumps(request_body),
        },
    )

    with stubber:
        response = bedrock_client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            body=json.dumps(request_body),
        )
        assert isinstance(response["body"], BedrockInvokeModelStreamWrapper)
        assert list(response["body"]) == events

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_public_sync"
    )
    if instrument_fixture == "instrument_with_content":
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES in spans[0].attributes
    else:
        assert (
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in spans[0].attributes
        )


class _ClosableSyncEventStream:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self):
        return iter(self._events)

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "instrument_fixture",
    ["instrument_with_content", "instrument_no_content"],
)
def test_invoke_model_with_response_stream_response_id_early_close(
    request,
    bedrock_client,
    span_exporter,
    instrument_fixture: str,
) -> None:
    request.getfixturevalue(instrument_fixture)
    stubber = Stubber(bedrock_client)
    stubber._validate_response = lambda *a, **kw: None

    events = _anthropic_response_id_events("msg_sync_close")
    closable_stream = _ClosableSyncEventStream(events)
    request_body = {"messages": [{"role": "user", "content": "Hi"}]}
    stubber.add_response(
        "invoke_model_with_response_stream",
        service_response={
            "contentType": "application/json",
            "body": closable_stream,
        },
        expected_params={
            "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
            "body": json.dumps(request_body),
        },
    )

    with stubber:
        response = bedrock_client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            body=json.dumps(request_body),
        )
        with response["body"] as stream:
            first = next(iter(stream))
            assert first == events[0]

    assert closable_stream.closed
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_sync_close"
    )


@pytest.mark.parametrize(
    "instrument_fixture",
    ["instrument_with_content", "instrument_no_content"],
)
def test_invoke_model_with_response_stream_response_id_midstream_error(
    request,
    bedrock_client,
    span_exporter,
    instrument_fixture: str,
) -> None:
    request.getfixturevalue(instrument_fixture)
    stubber = Stubber(bedrock_client)
    stubber._validate_response = lambda *a, **kw: None

    first_event = _anthropic_response_id_events("msg_sync_err")[0]

    def _failing_iter():
        yield first_event
        raise RuntimeError("mid-stream failure")

    request_body = {"messages": [{"role": "user", "content": "Hi"}]}
    stubber.add_response(
        "invoke_model_with_response_stream",
        service_response={
            "contentType": "application/json",
            "body": _failing_iter(),
        },
        expected_params={
            "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
            "body": json.dumps(request_body),
        },
    )

    with stubber:
        response = bedrock_client.invoke_model_with_response_stream(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            body=json.dumps(request_body),
        )
        with pytest.raises(RuntimeError, match="mid-stream failure"):
            list(response["body"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_sync_err"
    )


@pytest.mark.parametrize("capture_content", [True, False])
def test_stream_wrapper_anthropic_response_id(
    tracer_provider,
    span_exporter,
    capture_content: bool,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-haiku-20240307-v1:0",
        operation_name="chat",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {"id": "msg_demo", "role": "assistant"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps({"type": "message_stop"}).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=capture_content,
    )
    assert list(wrapper) == events

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_demo"
    )


@pytest.mark.parametrize(
    "extra_fields",
    [{}, {"id": None}, {"id": ""}, {"id": 123}],
)
def test_stream_wrapper_anthropic_ignores_missing_or_invalid_response_id(
    tracer_provider,
    span_exporter,
    extra_fields: dict[str, object],
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-haiku-20240307-v1:0",
        operation_name="chat",
    )
    message: dict[str, object] = {"role": "assistant", **extra_fields}
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {"type": "message_start", "message": message}
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                    }
                ).encode("utf-8")
            }
        },
    ]

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=events,  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=False,
    )
    assert list(wrapper) == events

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in spans[0].attributes


def test_stream_wrapper_anthropic_response_id_preserved_on_error(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-haiku-20240307-v1:0",
        operation_name="chat",
    )

    def _failing_stream():
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {"id": "msg_err_1", "role": "assistant"},
                    }
                ).encode("utf-8")
            }
        }
        raise RuntimeError("mid-stream failure")

    wrapper = BedrockInvokeModelStreamWrapper(
        stream=_failing_stream(),  # type: ignore[arg-type]
        invocation=invocation,
        capture_content=False,
    )
    with pytest.raises(RuntimeError, match="mid-stream failure"):
        list(wrapper)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_err_1"
    )


@pytest.mark.asyncio
async def test_async_stream_wrapper_anthropic_response_id(
    tracer_provider,
    span_exporter,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.inference(
        provider="aws.bedrock",
        request_model="anthropic.claude-3-haiku-20240307-v1:0",
        operation_name="chat",
    )
    events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_async_demo",
                            "role": "assistant",
                        },
                    }
                ).encode("utf-8")
            }
        },
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                    }
                ).encode("utf-8")
            }
        },
    ]

    async def _async_events():
        for event in events:
            yield event

    wrapper = AsyncBedrockInvokeModelStreamWrapper(
        stream=_async_events(),
        invocation=invocation,
        capture_content=False,
    )
    received = [event async for event in wrapper]
    assert received == events

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "msg_async_demo"
    )
