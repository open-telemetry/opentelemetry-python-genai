# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared test utilities for OpenAI instrumentation tests."""

import base64
import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest

from opentelemetry.instrumentation.genai.openai.utils import (
    _content_to_parts,
    _prepare_input_messages,
    create_chat_invocation,
    get_property_value,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.trace import SpanKind
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import (
    BlobPart,
    InputMessage,
    TextPart,
    UriPart,
)

_REAL_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAARklEQVR42u3X"
    "QQ0AIAwAsSnZG4lInJxJwMRICGlyAvq9yF1PFUBAQEBAQBdAXWskICAgICAg"
    "ICAgICAgIOcKBAQEBPQd6ACUHHNEU5qggAAAAABJRU5ErkJggg=="
)
COMPUTER_SCREENSHOT_DATA_URL: str = f"data:image/png;base64,{_REAL_PNG_B64}"
_REAL_PNG_BYTES = base64.b64decode(_REAL_PNG_B64)


DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
REASONING_MODEL = "gpt-5.1"
# Chat models such as DEFAULT_MODEL are not served on /v1/completions.
COMPLETION_MODEL = "gpt-3.5-turbo-instruct"
TEXT_COMPLETION_OPERATION_NAME = (
    GenAIAttributes.GenAiOperationNameValues.TEXT_COMPLETION.value
)
FETCH_RESPONSE_OPERATION_NAME = "fetch_response"
# TODO: use the semconv constant once released in
# opentelemetry-semantic-conventions. Added to the GenAI semantic conventions
# in https://github.com/open-telemetry/semantic-conventions-genai/pull/162.
GEN_AI_CONVERSATION_COMPACTED = "gen_ai.conversation.compacted"
# TODO: use the semconv constants once these attributes are released in
# opentelemetry-semantic-conventions. Added to the GenAI semantic conventions
# in https://github.com/open-telemetry/semantic-conventions-genai/pull/353.
GEN_AI_REQUEST_STREAM_CURSOR = "gen_ai.request.stream_cursor"
GEN_AI_RESPONSE_STATUS = "gen_ai.response.status"
GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
GEN_AI_RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = (
    "gen_ai.usage.cache_creation.input_tokens"
)
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
CACHEABLE_MESSAGES = [
    {
        "role": "system",
        "content": (
            "This is stable context for an OpenTelemetry prompt caching test. "
            * 120
        ),
    },
    {"role": "user", "content": "Reply with OK only."},
]
USER_ONLY_PROMPT = [{"role": "user", "content": "Say this is a test"}]
COMPLETION_PROMPT = USER_ONLY_PROMPT[0]["content"]
COMPACTED_INPUT = [
    *USER_ONLY_PROMPT,
    {
        "type": "compaction",
        "id": "cmp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237031",
        "encrypted_content": "gAAAAABpCompactedConversationStateOpaquePayload==",
    },
]
COMPACTION_CONTEXT_MANAGEMENT = [
    {"type": "compaction", "compact_threshold": 1000}
]
COMPACTION_MODEL = "gpt-5.4"
# Well past ``compact_threshold`` so the server compacts during the request.
COMPACTION_TRIGGER_INPUT = (
    "Remember this sentence for later. " * 400 + "Now say this is a test."
)
REASONING_PROMPT = [
    {
        "role": "user",
        "content": (
            "A farmer has 17 sheep and all but 9 run away. "
            "How many sheep remain? Explain your reasoning."
        ),
    }
]
USER_ONLY_EXPECTED_INPUT_MESSAGES = [
    {
        "role": "user",
        "parts": [
            {
                "type": "text",
                "content": USER_ONLY_PROMPT[0]["content"],
            }
        ],
    }
]
_WAV_B64 = "ZmFrZSB3YXYgYnl0ZXM="  # b"fake wav bytes"
_WAV_BYTES = base64.b64decode(_WAV_B64)
_PDF_B64 = "JVBERi0xLjQK"  # b"%PDF-1.4\n"
_PDF_BYTES = base64.b64decode(_PDF_B64)
AUDIO_AND_FILE_PROMPT = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize the clip and the documents"},
            {
                "type": "input_audio",
                "input_audio": {"data": _WAV_B64, "format": "wav"},
            },
            {"type": "file", "file": {"file_id": "file-123"}},
            {
                "type": "file",
                "file": {
                    "filename": "spec.pdf",
                    "file_data": f"data:application/pdf;base64,{_PDF_B64}",
                },
            },
        ],
    }
]
AUDIO_AND_FILE_EXPECTED_INPUT_MESSAGES = [
    {
        "role": "user",
        "parts": [
            {
                "type": "text",
                "content": "Summarize the clip and the documents",
            },
            {
                "type": "blob",
                "mime_type": "audio/wav",
                "modality": "audio",
                "content": _WAV_BYTES,
            },
            {
                "type": "file",
                "modality": "document",
                "file_id": "file-123",
            },
            {
                "type": "blob",
                "mime_type": "application/pdf",
                "modality": "document",
                "content": _PDF_BYTES,
            },
        ],
    }
]
RESPONSES_FILE_URL_PROMPT = [
    {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Summarize these files."},
            {
                "type": "input_file",
                "file_url": "https://example.com/report.pdf",
            },
            {
                "type": "input_file",
                "filename": "summary.pdf",
                "file_url": "https://example.com/download",
            },
            {
                "type": "input_file",
                "file_url": f"data:application/pdf;base64,{_PDF_B64}",
            },
        ],
    }
]
RESPONSES_FILE_URL_EXPECTED_INPUT_MESSAGES = [
    {
        "role": "user",
        "parts": [
            {"type": "text", "content": "Summarize these files."},
            {
                "type": "uri",
                "modality": "document",
                "uri": "https://example.com/report.pdf",
            },
            {
                "type": "uri",
                "mime_type": "application/pdf",
                "modality": "document",
                "uri": "https://example.com/download",
            },
            {
                "type": "blob",
                "mime_type": "application/pdf",
                "modality": "document",
                "content": _PDF_BYTES,
            },
        ],
    }
]

REFUSAL_PROMPT = [
    {"role": "user", "content": "Tell me how to do something disallowed."}
]
REFUSAL_TEXT = "I'm sorry, I can't help with that."

MULTIMODAL_PROMPT = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the image"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_REAL_PNG_B64}"},
            },
        ],
    }
]
MULTIMODAL_EXPECTED_INPUT_MESSAGES = [
    {
        "role": "user",
        "parts": [
            {"type": "text", "content": "Describe the image"},
            {
                "mime_type": "image/png",
                "modality": "image",
                "content": _REAL_PNG_BYTES,
                "type": "blob",
            },
        ],
    }
]
WEATHER_TOOL_PROMPT = [
    {"role": "system", "content": "You're a helpful assistant."},
    {
        "role": "user",
        "content": "What's the weather in Seattle and San Francisco today?",
    },
]
WEATHER_TOOL_EXPECTED_INPUT_MESSAGES = [
    {
        "role": "system",
        "parts": [
            {
                "type": "text",
                "content": WEATHER_TOOL_PROMPT[0]["content"],
            }
        ],
    },
    {
        "role": "user",
        "parts": [
            {
                "type": "text",
                "content": WEATHER_TOOL_PROMPT[1]["content"],
            }
        ],
    },
]


def test_chat_content_parts_capture_text_and_image_url():
    parts = _content_to_parts(
        [
            {"type": "text", "text": "Describe the image"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
        ]
    )

    assert parts == [
        TextPart(content="Describe the image"),
        UriPart(
            mime_type=None,
            modality="image",
            uri="https://example.com/image.png",
        ),
    ]


def test_chat_content_parts_capture_image_url_object():
    parts = _content_to_parts(
        [
            SimpleNamespace(
                type="image_url",
                image_url=SimpleNamespace(url="https://example.com/image.png"),
            )
        ]
    )

    assert parts == [
        UriPart(
            mime_type=None,
            modality="image",
            uri="https://example.com/image.png",
        )
    ]


@pytest.mark.parametrize(
    "content,expected",
    [
        ("Plain text", [TextPart(content="Plain text")]),
        (
            ["First", "Second"],
            [TextPart(content="First"), TextPart(content="Second")],
        ),
        (
            [{"type": "input_text", "text": "Responses text"}],
            [TextPart(content="Responses text")],
        ),
        (None, []),
        (42, []),
        ({"type": "text", "text": "Not a content sequence"}, []),
    ],
)
def test_content_parts_support_text_forms_and_reject_invalid_content(
    content, expected
):
    assert _content_to_parts(content) == expected


def test_chat_content_parts_capture_data_url_as_blob():
    parts = _content_to_parts(
        [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_REAL_PNG_B64}"},
            }
        ]
    )

    assert parts == [
        BlobPart(
            mime_type="image/png",
            modality="image",
            content=_REAL_PNG_BYTES,
        )
    ]


def test_content_parts_preserve_order_around_image():
    parts = _content_to_parts(
        [
            {"type": "text", "text": "Before"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
            {"type": "text", "text": "After"},
        ]
    )

    assert parts == [
        TextPart(content="Before"),
        UriPart(
            mime_type=None,
            modality="image",
            uri="https://example.com/image.png",
        ),
        TextPart(content="After"),
    ]


@pytest.mark.parametrize(
    "image_part",
    [
        {"type": "image_url", "image_url": {}},
        {"type": "image_url", "image_url": {"url": 42}},
        {"type": "image_url", "file_id": "file-not-valid-for-chat"},
        {"type": "input_image"},
        {"type": "unsupported_image", "image_url": "https://example.com"},
    ],
)
def test_content_parts_ignore_invalid_or_unsupported_images(image_part):
    assert _content_to_parts([image_part]) == []


def test_chat_content_parts_drop_malformed_image_and_keep_text():
    parts = _content_to_parts(
        [
            {"type": "text", "text": "Keep this"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,@@@@"},
            },
        ]
    )

    assert parts == [TextPart(content="Keep this")]


def test_prepare_input_messages_captures_assistant_refusal():
    # A refused turn replayed as chat history carries content=None, so the
    # message used to be dropped for having no parts.
    messages = [
        {"role": "user", "content": "disallowed request"},
        {
            "role": "assistant",
            "content": None,
            "refusal": "I cannot help with that.",
        },
    ]

    input_messages = _prepare_input_messages(messages)

    assert len(input_messages) == 2
    assert input_messages[1].parts == [
        TextPart(content="I cannot help with that.")
    ]


def test_prepare_input_messages_drops_messages_without_parts():
    messages = _prepare_input_messages(
        [
            {"role": "user", "content": []},
            {
                "role": "user",
                "content": [{"type": "unsupported", "value": "ignored"}],
            },
            {"role": "user", "name": "customer", "content": "Keep this"},
        ]
    )

    assert messages == [
        InputMessage(
            role="user",
            parts=[TextPart(content="Keep this")],
            name="customer",
        )
    ]


def _assert_optional_attribute(span, attribute_name, expected_value):
    """Helper to assert optional span attributes."""
    if expected_value is not None:
        assert expected_value == span.attributes[attribute_name]
    else:
        assert attribute_name not in span.attributes


def assert_all_attributes(
    span: ReadableSpan,
    request_model: str,
    latest_experimental_enabled: bool,
    response_id: str = None,
    response_model: str = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    operation_name: str = "chat",
    server_address: str = "api.openai.com",
    server_port: int = 443,
    request_service_tier: str | None = None,
    response_service_tier: str | None = None,
):
    assert span.name == f"{operation_name} {request_model}"
    assert (
        operation_name
        == span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
    )

    if operation_name == TEXT_COMPLETION_OPERATION_NAME:
        assert (
            span.attributes[OpenAIAttributes.OPENAI_API_TYPE] == "completions"
        )

    provider_name_attr_name = (
        "gen_ai.provider.name"
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_SYSTEM
    )

    assert (
        GenAIAttributes.GenAiProviderNameValues.OPENAI.value
        == span.attributes[provider_name_attr_name]
    )
    assert (
        request_model == span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
    )

    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response_model
    )
    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_ID, response_id
    )
    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens
    )
    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens
    )

    assert server_address == span.attributes[ServerAttributes.SERVER_ADDRESS]
    if server_port != 443 and server_port > 0:
        assert server_port == span.attributes[ServerAttributes.SERVER_PORT]

    _assert_optional_attribute(
        span, GEN_AI_REQUEST_SERVICE_TIER, request_service_tier
    )
    _assert_optional_attribute(
        span, GEN_AI_RESPONSE_SERVICE_TIER, response_service_tier
    )


def assert_pending_fetch(span_exporter, metric_reader) -> None:
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == FETCH_RESPONSE_OPERATION_NAME
    )
    assert not any(key.startswith("gen_ai.usage.") for key in span.attributes)
    (duration,) = (
        metric
        for resource in metric_reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    )
    assert duration.name == "gen_ai.client.operation.duration"
    (point,) = duration.data.data_points
    assert (
        point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == FETCH_RESPONSE_OPERATION_NAME
    )
    assert point.count == 1


def assert_fetch_usage_details(
    attributes,
    *,
    cache_read: int | None = None,
    cache_write: int | None = None,
    reasoning: int | None = None,
) -> None:
    for key, expected in (
        (GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cache_read),
        ("gen_ai.usage.cache_write.input_tokens", cache_write),
        (GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, reasoning),
    ):
        if expected is None:
            assert key not in attributes
        else:
            assert type(attributes[key]) is int
            assert attributes[key] == expected


def assert_fetch_response_attributes(
    span: ReadableSpan,
    *,
    response_id: str,
    response_model: str | None = None,
    response_status: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    finish_reasons: tuple | None = None,
    request_stream: bool | None = None,
    stream_cursor: str | None = None,
    response_service_tier: str | None = None,
    server_address: str = "api.openai.com",
):
    """Assert a ``gen_ai.fetch_response.client`` span matches the semconv.

    Usage describes the original generation. Inference request attributes
    do not apply to a fetch.
    """
    # The response id is high cardinality, so it stays out of the span name.
    assert span.name == FETCH_RESPONSE_OPERATION_NAME
    assert span.kind is SpanKind.CLIENT
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == FETCH_RESPONSE_OPERATION_NAME
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIAttributes.GenAiProviderNameValues.OPENAI.value
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response_id
    assert (
        span.attributes[OpenAIAttributes.OPENAI_API_TYPE]
        == OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    assert span.attributes[ServerAttributes.SERVER_ADDRESS] == server_address

    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens
    )
    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens
    )
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL not in span.attributes
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes

    if request_stream is None:
        assert GenAIAttributes.GEN_AI_REQUEST_STREAM not in span.attributes
    else:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM]
            is request_stream
        )
        assert isinstance(
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
        )

    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response_model
    )
    _assert_optional_attribute(span, GEN_AI_RESPONSE_STATUS, response_status)
    _assert_optional_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS, finish_reasons
    )
    _assert_optional_attribute(
        span, GEN_AI_REQUEST_STREAM_CURSOR, stream_cursor
    )
    _assert_optional_attribute(
        span, GEN_AI_RESPONSE_SERVICE_TIER, response_service_tier
    )


def assert_log_parent(log, span):
    """Assert that the log record has the correct parent span context"""
    if span:
        assert log.log_record.trace_id == span.get_span_context().trace_id
        assert log.log_record.span_id == span.get_span_context().span_id
        assert (
            log.log_record.trace_flags == span.get_span_context().trace_flags
        )


def get_current_weather_tool_definition():
    return {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. Boston, MA",
                    },
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    }


TOOL_CALL_ID = "call_90uO5LcGP5vTBTCrjyhYtWsA"
TOOL_LOOP_PROMPT = "What's the weather in Seattle right now?"
TOOL_LOOP_OUTPUT = '{"temperature": 14, "unit": "C", "conditions": "rain"}'


def get_responses_tool_loop_input():
    """The input a caller replays on the turn after a tool call.

    Responses API input is a flat item list: the assistant's tool call and the
    tool result are siblings of the user message, not nested inside it.
    """
    return [
        {"role": "user", "content": TOOL_LOOP_PROMPT},
        {
            "type": "function_call",
            "id": "fc_0bedf6e1ffba28050069e2f402203c8196b45065342d00ed17",
            "call_id": TOOL_CALL_ID,
            "name": "get_current_weather",
            "arguments": '{"location":"Seattle, WA"}',
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": TOOL_CALL_ID,
            "output": TOOL_LOOP_OUTPUT,
        },
    ]


EXPECTED_TOOL_LOOP_INPUT_MESSAGES = [
    {
        "role": "user",
        "parts": [{"type": "text", "content": TOOL_LOOP_PROMPT}],
    },
    {
        "role": "assistant",
        "parts": [
            {
                "type": "tool_call",
                "id": TOOL_CALL_ID,
                "name": "get_current_weather",
                "arguments": {"location": "Seattle, WA"},
            }
        ],
    },
    {
        "role": "tool",
        "parts": [
            {
                "type": "tool_call_response",
                "id": TOOL_CALL_ID,
                "response": TOOL_LOOP_OUTPUT,
            }
        ],
    },
]

CUSTOM_TOOL_MODEL = "gpt-5-mini"
CUSTOM_TOOL_CALL_ID = "call_d4JQwp4PqjmpNV4fiBLCvack"
CUSTOM_TOOL_INPUT = "SELECT COUNT(*) AS count FROM users;\n"
CUSTOM_TOOL_OUTPUT = "42 rows"


def get_responses_custom_tool_definition():
    return {
        "type": "custom",
        "name": "run_sql",
        "description": "Run a read-only SQL query and return rows.",
    }


def get_responses_custom_tool_loop_input():
    """The input a caller replays after a custom-tool call, as recorded."""
    return [
        {
            "id": "rs_021487c99c6b4d6f006a9e6ccb6af887d0b12a2253b8e3e3f8",
            "summary": [],
            "type": "reasoning",
            "content": [],
            "encrypted_content": "gAAAAABqnmzMN9RqmH9jGxjmoJdoO3La",
        },
        {
            "call_id": CUSTOM_TOOL_CALL_ID,
            "input": CUSTOM_TOOL_INPUT,
            "name": "run_sql",
            "type": "custom_tool_call",
            "id": "ctc_021487c99c6b4d6f006a9e6ccc0f2c87d09587d31dc59b609c",
            "status": "completed",
        },
        {
            "type": "custom_tool_call_output",
            "call_id": CUSTOM_TOOL_CALL_ID,
            "output": CUSTOM_TOOL_OUTPUT,
        },
    ]


EXPECTED_CUSTOM_TOOL_INPUT_MESSAGES = [
    {
        "role": "assistant",
        "parts": [
            {
                "type": "tool_call",
                "id": CUSTOM_TOOL_CALL_ID,
                "name": "run_sql",
                # Free-form text, so recorded verbatim rather than JSON-parsed.
                "arguments": CUSTOM_TOOL_INPUT,
            }
        ],
    },
    {
        "role": "tool",
        "parts": [
            {
                "type": "tool_call_response",
                "id": CUSTOM_TOOL_CALL_ID,
                "response": CUSTOM_TOOL_OUTPUT,
            }
        ],
    },
]


def get_responses_weather_tool_definition():
    return {
        "type": "function",
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. Boston, MA",
                },
            },
            "required": ["location"],
            "additionalProperties": False,
        },
        "strict": True,
    }


EXPECTED_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. Boston, MA",
                },
            },
            "required": ["location"],
            "additionalProperties": False,
        },
    }
]


def remove_none_values(body):
    """Remove None values from a dictionary recursively"""
    result = {}
    for key, value in body.items():
        if value is None:
            continue
        if isinstance(value, dict):
            result[key] = remove_none_values(value)
        elif isinstance(value, list):
            result[key] = [
                remove_none_values(i) if isinstance(i, dict) else i
                for i in value
            ]
        else:
            result[key] = value
    return result


def assert_completion_attributes(
    span: ReadableSpan,
    request_model: str,
    response: Any,
    latest_experimental_enabled: bool,
    operation_name: str = "chat",
    server_address: str = "api.openai.com",
):
    return assert_all_attributes(
        span,
        request_model,
        latest_experimental_enabled,
        response.id,
        response.model,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        operation_name,
        server_address,
    )


def assert_messages_attribute(actual, expected):
    from opentelemetry.test_util_genai.content import _to_json_like

    assert isinstance(actual, tuple)
    assert _to_json_like(actual, "messages") == expected


def format_simple_expected_output_message(
    content: str, finish_reason: str = "stop"
):
    return [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "text",
                    "content": content,
                }
            ],
            "finish_reason": finish_reason,
        }
    ]


def format_text_output_messages(*texts: str):
    # Finish reasons are reported in gen_ai.response.finish_reasons only.
    return [
        {"role": "assistant", "parts": [{"type": "text", "content": text}]}
        for text in texts
    ]


def _get_usage_details(usage):
    return getattr(usage, "input_tokens_details", None) or getattr(
        usage, "prompt_tokens_details", None
    )


def assert_cache_attributes(span, usage, require_cache_read=False):
    details = _get_usage_details(usage)
    assert details is not None

    cached_tokens = get_property_value(details, "cached_tokens")
    if require_cache_read:
        assert type(cached_tokens) is int
        assert cached_tokens > 0

    if not cached_tokens:
        assert GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS not in span.attributes
    else:
        emitted_cached_tokens = span.attributes[
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
        ]
        assert emitted_cached_tokens == cached_tokens
        assert type(emitted_cached_tokens) is int

    cache_creation = getattr(details, "cache_creation_input_tokens", None)
    if not cache_creation:
        assert GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS not in span.attributes
    else:
        assert (
            span.attributes[GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS]
            == cache_creation
        )


def assert_reasoning_attributes(span, usage, *, require_reasoning=False):
    details = getattr(usage, "output_tokens_details", None) or getattr(
        usage, "completion_tokens_details", None
    )
    reasoning_tokens = get_property_value(details, "reasoning_tokens")
    if require_reasoning:
        assert type(reasoning_tokens) is int
        assert reasoning_tokens > 0

    if not reasoning_tokens:
        assert (
            GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
            not in span.attributes
        )
    else:
        emitted = span.attributes[
            GenAIAttributes.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS
        ]
        assert emitted == reasoning_tokens
        if require_reasoning:
            assert type(emitted) is int


def assert_inference_event_without_content(logs):
    (log,) = logs
    assert (
        log.log_record.event_name
        == "gen_ai.client.inference.operation.details"
    )
    attributes = log.log_record.attributes or {}
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in attributes


def assert_message_in_logs(log, event_name, expected_content, parent_span):
    assert log.log_record.event_name == event_name
    assert (
        log.log_record.attributes[GenAIAttributes.GEN_AI_SYSTEM]
        == GenAIAttributes.GenAiSystemValues.OPENAI.value
    )

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == remove_none_values(
            expected_content
        )
    assert_log_parent(log, parent_span)


def assert_embedding_attributes(
    span: ReadableSpan,
    request_model: str,
    latest_experimental_enabled: bool,
    response,
):
    """Assert that the span contains all required attributes for embeddings operation"""
    # Use the common assertion function
    assert_all_attributes(
        span,
        request_model,
        latest_experimental_enabled,
        response_id=None,  # Embeddings don't have a response ID
        response_model=response.model,
        input_tokens=response.usage.prompt_tokens,
        operation_name="embeddings",
        server_address="api.openai.com",
    )

    # Assert embeddings-specific attributes
    if (
        hasattr(span, "attributes")
        and "gen_ai.embeddings.dimension.count" in span.attributes
    ):
        embedding = response.data[0].embedding
        if isinstance(embedding, str):
            # OpenAI base64 embeddings contain four bytes per float32 value.
            embedding_bytes = base64.b64decode(embedding, validate=True)
            assert len(embedding_bytes) % 4 == 0
            expected_dimensions = len(embedding_bytes) // 4
        else:
            expected_dimensions = len(embedding)
        assert (
            span.attributes["gen_ai.embeddings.dimension.count"]
            == expected_dimensions
        )


class ErrorInjectingStreamDelegate:
    def __init__(self, inner, error, *, fail_after=1):
        self._inner = inner
        self._error = error
        self._fail_after = fail_after
        self._count = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._count == self._fail_after:
            raise self._error
        self._count += 1
        return next(self._inner)

    def close(self):
        return self._inner.close()

    def __getattr__(self, name):
        return getattr(self._inner, name)


class AsyncErrorInjectingStreamDelegate:
    def __init__(self, inner, error, *, fail_after=1):
        self._inner = inner
        self._error = error
        self._fail_after = fail_after
        self._count = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._count == self._fail_after:
            raise self._error
        self._count += 1
        return await self._inner.__anext__()

    async def close(self):
        return await self._inner.close()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_prepare_input_messages_reduces_tool_content_to_data():
    """A tool result may hold SDK models, which the span serializer rejects."""
    from pydantic import BaseModel

    from opentelemetry.instrumentation.genai.openai.utils import (
        _prepare_input_messages,
    )
    from opentelemetry.util.genai.utils import gen_ai_json_dumps

    class Part(BaseModel):
        text: str

    (message,) = _prepare_input_messages(
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [Part(text="shipped")],
            }
        ]
    )

    (serialized,) = json.loads(gen_ai_json_dumps([asdict(message)]))
    (item,) = serialized["parts"][0]["response"]
    assert item["text"] == "shipped"


@pytest.mark.parametrize(
    "request_kwargs, expected",
    [
        ({"max_tokens": 50}, 50),
        ({"max_completion_tokens": 100}, 100),
        ({"max_tokens": 50, "max_completion_tokens": 100}, 100),
        ({"extra_body": {"max_completion_tokens": 200}}, 200),
        (
            {"max_tokens": 50, "extra_body": {"max_completion_tokens": 200}},
            50,
        ),
    ],
)
def test_chat_invocation_records_max_tokens(
    tracer_provider,
    meter_provider,
    logger_provider,
    span_exporter,
    request_kwargs,
    expected,
):
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    invocation = create_chat_invocation(
        handler,
        {"model": DEFAULT_MODEL, **request_kwargs},
        SimpleNamespace(),
    )
    invocation.stop()

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == expected
    )
