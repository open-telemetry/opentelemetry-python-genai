# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Anthropic message parameter extraction."""

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from anthropic.types import (
    ServerToolUseBlock,
    WebSearchToolResultBlock,
    WebSearchToolResultError,
)

from opentelemetry.instrumentation.genai.anthropic.messages_extractors import (
    extract_params,
    get_input_messages,
    get_output_messages_from_message,
    get_tool_definitions,
    set_invocation_response_attributes,
)
from opentelemetry.instrumentation.genai.anthropic.utils import (
    _convert_content_block_to_part,
    _convert_dict_block_to_part,
    convert_content_to_parts,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    CompactionPart,
    FilePart,
    FunctionToolDefinition,
    GenericToolDefinition,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    TextPart,
    UriPart,
)


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"role": "user"},
        {"content": "Hello"},
    ],
)
def test_input_messages_skip_missing_fields(invalid: dict) -> None:
    assert get_input_messages([invalid]) == []
    messages = get_input_messages(
        [
            {"role": "user", "content": "First"},
            invalid,
            {"role": "user", "content": "Last"},
        ]
    )
    assert [message.parts for message in messages] == [
        [TextPart(content="First")],
        [TextPart(content="Last")],
    ]


def test_extract_params_reads_sampling_params_from_extra_body():
    params = extract_params(
        extra_body={"temperature": 0.7, "top_p": 0.9, "top_k": 40}
    )

    assert params.temperature == 0.7
    assert params.top_p == 0.9
    assert params.top_k == 40


def test_extract_params_prefers_named_sampling_params():
    params = extract_params(
        temperature=0.2,
        top_p=0.3,
        top_k=10,
        extra_body={"temperature": 0.7, "top_p": 0.9, "top_k": 40},
    )

    assert params.temperature == 0.2
    assert params.top_p == 0.3
    assert params.top_k == 10


def test_extract_params_ignores_non_numeric_extra_body_sampling_params():
    params = extract_params(
        extra_body={"temperature": "high", "top_p": True, "top_k": 2.5}
    )

    assert params.temperature is None
    assert params.top_p is None
    assert params.top_k is None


def test_extract_params_ignores_non_mapping_extra_body():
    params = extract_params(extra_body="temperature=0.7")

    assert params.temperature is None
    assert params.top_p is None
    assert params.top_k is None


def test_base64_image_source_converts_to_blob_part():
    part = _convert_dict_block_to_part(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "QUJD",
            },
        }
    )

    assert isinstance(part, BlobPart)
    assert part.content == b"ABC"
    assert part.mime_type == "image/png"
    assert part.modality == "image"


def test_url_image_source_converts_to_uri_part():
    part = _convert_dict_block_to_part(
        {
            "type": "image",
            "source": {
                "type": "url",
                "url": "https://example.com/image.png",
            },
        }
    )

    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/image.png"
    assert part.mime_type is None
    assert part.modality == "image"


def test_file_image_source_converts_to_file_part():
    part = _convert_dict_block_to_part(
        {
            "type": "image",
            "source": {"type": "file", "file_id": "file-image"},
        }
    )

    assert isinstance(part, FilePart)
    assert part.file_id == "file-image"
    assert part.mime_type is None
    assert part.modality == "image"


@pytest.mark.parametrize(
    "source",
    [
        {"type": "base64", "media_type": "image/png", "data": "%%%"},
        {"type": "base64", "media_type": "image/png"},
        {"type": "url"},
        {"type": "url", "url": ""},
        {"type": "file"},
        {"type": "file", "file_id": ""},
        {"type": "unknown", "data": "QUJD"},
        None,
    ],
)
def test_invalid_image_source_is_ignored(source):
    assert (
        _convert_dict_block_to_part({"type": "image", "source": source})
        is None
    )


def test_mixed_text_and_image_parts_preserve_order():
    parts = convert_content_to_parts(
        [
            {"type": "text", "text": "Describe this image."},
            {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": "https://example.com/image.png",
                },
            },
        ]
    )

    assert len(parts) == 2
    assert isinstance(parts[0], TextPart)
    assert parts[0].content == "Describe this image."
    assert isinstance(parts[1], UriPart)
    assert parts[1].uri == "https://example.com/image.png"


def test_image_only_input_message_is_preserved():
    messages = get_input_messages(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "QUJD",
                        },
                    }
                ],
            }
        ]
    )

    assert len(messages) == 1
    assert messages[0].role == "user"
    assert len(messages[0].parts) == 1
    assert isinstance(messages[0].parts[0], BlobPart)


def test_base64_document_source_converts_to_blob_part():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": "QUJD",
                },
            }
        ]
    )

    assert len(parts) == 1
    part = parts[0]
    assert isinstance(part, BlobPart)
    assert part.content == b"ABC"
    assert part.mime_type == "application/pdf"
    assert part.modality == "document"


def test_document_metadata_preserves_base64_source():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "title": "Report",
                "context": "Quarterly results",
                "citations": {"enabled": True},
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": "QUJD",
                },
            }
        ]
    )

    assert parts == [
        BlobPart(
            mime_type="application/pdf",
            modality="document",
            content=b"ABC",
        )
    ]


def test_url_document_source_converts_to_uri_part():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {
                    "type": "url",
                    "url": "https://example.com/document.pdf",
                },
            }
        ]
    )

    assert len(parts) == 1
    part = parts[0]
    assert isinstance(part, UriPart)
    assert part.uri == "https://example.com/document.pdf"
    assert part.mime_type is None
    assert part.modality == "document"


def test_url_document_source_preserves_media_type():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {
                    "type": "url",
                    "url": "https://example.com/document.pdf",
                    "media_type": "application/pdf",
                },
            }
        ]
    )

    assert parts == [
        UriPart(
            mime_type="application/pdf",
            modality="document",
            uri="https://example.com/document.pdf",
        )
    ]


def test_file_document_source_converts_to_file_part():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {"type": "file", "file_id": "file-document"},
            }
        ]
    )

    assert len(parts) == 1
    part = parts[0]
    assert isinstance(part, FilePart)
    assert part.file_id == "file-document"
    assert part.mime_type is None
    assert part.modality == "document"


def test_text_document_source_preserves_media_type():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/markdown",
                    "data": "Document text",
                },
            }
        ]
    )

    assert len(parts) == 1
    part = parts[0]
    assert isinstance(part, BlobPart)
    assert part.content == b"Document text"
    assert part.mime_type == "text/markdown"
    assert part.modality == "document"


def test_text_document_source_defaults_non_string_media_type():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": 123,
                    "data": "Document text",
                },
            }
        ]
    )

    assert len(parts) == 1
    part = parts[0]
    assert isinstance(part, BlobPart)
    assert part.content == b"Document text"
    assert part.mime_type == "text/plain"
    assert part.modality == "document"


def test_nested_content_document_source_preserves_part_order():
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "title": "Reference",
                "context": "Use the nested content.",
                "citations": {"enabled": True},
                "source": {
                    "type": "content",
                    "content": [
                        {"type": "text", "text": "Nested text"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/image.png",
                            },
                        },
                    ],
                },
            }
        ]
    )

    assert parts == [
        TextPart(content="Nested text"),
        UriPart(
            mime_type=None,
            modality="image",
            uri="https://example.com/image.png",
        ),
    ]


def test_iterator_document_source_is_dropped_without_consuming():
    def document_content():
        yield {"type": "text", "text": "First"}
        yield {"type": "text", "text": "Second"}

    content = document_content()
    parts = convert_content_to_parts(
        [
            {
                "type": "document",
                "source": {"type": "content", "content": content},
            }
        ]
    )

    assert not parts
    assert list(content) == [
        {"type": "text", "text": "First"},
        {"type": "text", "text": "Second"},
    ]


@pytest.mark.parametrize(
    ("block_type", "media_type", "data"),
    [
        ("image", "image/png", Path("private/image.png")),
        ("image", "image/png", BytesIO(b"image")),
        (
            "document",
            "application/pdf",
            Path("private/document.pdf"),
        ),
        ("document", "application/pdf", BytesIO(b"document")),
    ],
)
def test_file_backed_base64_source_records_blob_without_reading(
    block_type, media_type, data
):
    initial_position = data.tell() if isinstance(data, BytesIO) else None
    part = _convert_dict_block_to_part(
        {
            "type": block_type,
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            },
        }
    )

    assert part == BlobPart(
        mime_type=media_type,
        modality=block_type,
        content=None,
    )
    if initial_position is not None:
        assert data.tell() == initial_position


@pytest.mark.parametrize(
    "source",
    [
        {"type": "base64", "media_type": "application/pdf", "data": "%%%"},
        {"type": "url"},
        {"type": "text"},
        {"type": "content", "content": None},
        {"type": "file"},
        {"type": "file", "file_id": ""},
        {"type": "unknown"},
        None,
    ],
)
def test_invalid_document_source_is_ignored(source):
    assert (
        convert_content_to_parts([{"type": "document", "source": source}])
        == []
    )


def test_set_invocation_response_attributes_records_usage_tokens():
    invocation = MagicMock()
    message = SimpleNamespace(
        id="msg_123",
        model="claude-3-7-sonnet-20250219",
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            output_tokens_details=SimpleNamespace(thinking_tokens=12),
            cache_creation_input_tokens=15,
            cache_read_input_tokens=5,
        ),
    )
    set_invocation_response_attributes(
        invocation, message, capture_content=False
    )
    assert invocation.input_tokens == 30
    assert invocation.output_tokens == 20
    assert invocation.thinking_tokens == 12
    assert invocation.cache_write_input_tokens == 15
    assert invocation.cache_read_input_tokens == 5


def test_set_invocation_response_attributes_handles_missing_token_details():
    invocation = MagicMock()
    message = SimpleNamespace(
        id="msg_123",
        model="claude-3-7-sonnet-20250219",
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=20,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )

    set_invocation_response_attributes(
        invocation, message, capture_content=False
    )

    assert invocation.thinking_tokens is None


def test_convert_server_tool_use_block():
    part = _convert_content_block_to_part(
        ServerToolUseBlock(
            id="srvtoolu_123",
            input={"query": "OpenTelemetry"},
            name="web_search",
            type="server_tool_use",
        )
    )

    assert isinstance(part, ServerToolCallPart)
    assert part.id == "srvtoolu_123"
    assert part.name == "web_search"
    assert part.server_tool_call == {
        "input": {"query": "OpenTelemetry"},
        "type": "web_search",
    }


def test_convert_server_tool_result_block():
    part = _convert_content_block_to_part(
        WebSearchToolResultBlock(
            content=WebSearchToolResultError(
                error_code="unavailable",
                type="web_search_tool_result_error",
            ),
            tool_use_id="srvtoolu_123",
            type="web_search_tool_result",
        )
    )

    assert isinstance(part, ServerToolCallResponsePart)
    assert part.id == "srvtoolu_123"
    assert part.server_tool_call_response == {
        "content": {
            "error_code": "unavailable",
            "type": "web_search_tool_result_error",
        },
        "type": "web_search",
    }


def test_convert_server_tool_dicts():
    call = _convert_content_block_to_part(
        {
            "type": "server_tool_use",
            "id": "srvtoolu_123",
            "name": "web_fetch",
            "input": {"url": "https://opentelemetry.io"},
        }
    )
    response = _convert_content_block_to_part(
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_123",
            "content": {
                "type": "web_fetch_result",
                "url": "https://opentelemetry.io",
            },
        }
    )

    assert isinstance(call, ServerToolCallPart)
    assert call.server_tool_call == {
        "input": {"url": "https://opentelemetry.io"},
        "type": "web_fetch",
    }
    assert isinstance(response, ServerToolCallResponsePart)
    assert response.server_tool_call_response == {
        "content": {
            "type": "web_fetch_result",
            "url": "https://opentelemetry.io",
        },
        "type": "web_fetch",
    }


def test_extract_params_keeps_tools():
    tools = [{"name": "get_weather", "input_schema": {"type": "object"}}]

    params = extract_params(tools=tools)

    assert params.tools is tools


def test_get_tool_definitions_maps_custom_tool_to_function():
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }

    definitions = get_tool_definitions(
        [
            {
                "name": "get_weather",
                "description": "Get weather by city",
                "input_schema": schema,
            }
        ]
    )

    assert definitions == [
        FunctionToolDefinition(
            name="get_weather",
            description="Get weather by city",
            parameters=schema,
        )
    ]
    assert definitions[0].type == "function"


def test_get_tool_definitions_maps_explicit_custom_type_to_function():
    definitions = get_tool_definitions([{"type": "custom", "name": "noop"}])

    assert definitions == [
        FunctionToolDefinition(name="noop", description=None, parameters=None)
    ]


def test_get_tool_definitions_maps_server_tool_to_generic():
    definitions = get_tool_definitions(
        [
            {
                "name": "web_search",
                "type": "web_search_20250305",
                "max_uses": 3,
            }
        ]
    )

    assert definitions == [
        GenericToolDefinition(name="web_search", type="web_search_20250305")
    ]


def test_get_tool_definitions_falls_back_to_type_for_unnamed_toolset():
    definitions = get_tool_definitions(
        [{"type": "computer_toolset_20260801", "configs": []}]
    )

    assert definitions == [
        GenericToolDefinition(
            name="computer_toolset_20260801",
            type="computer_toolset_20260801",
        )
    ]


def test_get_tool_definitions_reads_tool_objects():
    class _Tool:
        name = "get_weather"
        description = "Get weather by city"
        input_schema = {"type": "object"}

    definitions = get_tool_definitions([_Tool()])

    assert definitions == [
        FunctionToolDefinition(
            name="get_weather",
            description="Get weather by city",
            parameters={"type": "object"},
        )
    ]


def test_get_tool_definitions_mixes_custom_and_server_tools():
    definitions = get_tool_definitions(
        [
            {"name": "get_weather", "input_schema": {"type": "object"}},
            {"name": "bash", "type": "bash_20250124"},
        ]
    )

    assert definitions == [
        FunctionToolDefinition(
            name="get_weather",
            description=None,
            parameters={"type": "object"},
        ),
        GenericToolDefinition(name="bash", type="bash_20250124"),
    ]


@pytest.mark.parametrize("tools", [None, []])
def test_get_tool_definitions_without_tools(tools):
    assert get_tool_definitions(tools) is None


def test_convert_beta_mcp_tool_result_block_serializable():
    try:
        from anthropic.types.beta import BetaMCPToolResultBlock, BetaTextBlock

        has_beta_mcp = hasattr(
            BetaMCPToolResultBlock, "model_fields"
        ) or hasattr(BetaMCPToolResultBlock, "__fields__")
    except (ImportError, AttributeError):
        has_beta_mcp = False

    if not has_beta_mcp:
        pytest.skip("BetaMCPToolResultBlock not supported")

    block = BetaMCPToolResultBlock(
        content=[BetaTextBlock(text="tool output", type="text")],
        is_error=False,
        tool_use_id="tool_123",
        type="mcp_tool_result",
    )
    part = _convert_content_block_to_part(block)
    assert isinstance(part, ServerToolCallResponsePart)
    assert part.id == "tool_123"
    assert part.server_tool_call_response == {
        "content": [{"text": "tool output", "type": "text"}],
        "is_error": False,
        "type": "mcp_tool_result",
    }


def test_convert_dict_mcp_tool_use_and_result():
    part_use = _convert_content_block_to_part(
        {
            "type": "mcp_tool_use",
            "id": "call_1",
            "name": "read",
            "input": {"path": "a.txt"},
        }
    )
    assert isinstance(part_use, ServerToolCallPart)
    assert part_use.id == "call_1"
    assert part_use.name == "read"
    assert part_use.server_tool_call == {
        "type": "mcp_tool_use",
        "arguments": {"path": "a.txt"},
    }

    server_use = _convert_content_block_to_part(
        {
            "type": "server_tool_use",
            "id": "call_srv",
            "name": "web_search",
            "input": {"query": "otel"},
        }
    )
    assert isinstance(server_use, ServerToolCallPart)
    assert server_use.id == "call_srv"
    assert server_use.name == "web_search"
    assert server_use.server_tool_call == {
        "input": {"query": "otel"},
        "type": "web_search",
    }

    part_res = _convert_content_block_to_part(
        {
            "type": "mcp_tool_result",
            "tool_use_id": "call_1",
            "content": "file contents",
        }
    )
    assert isinstance(part_res, ServerToolCallResponsePart)
    assert part_res.id == "call_1"
    assert part_res.server_tool_call_response == {
        "type": "mcp_tool_result",
        "content": "file contents",
    }

    search_res = _convert_content_block_to_part(
        {
            "type": "web_search_tool_result",
            "tool_use_id": "call_srv",
            "content": "search results",
        }
    )
    assert isinstance(search_res, ServerToolCallResponsePart)
    assert search_res.id == "call_srv"
    assert search_res.server_tool_call_response == {
        "type": "web_search",
        "content": "search results",
    }


def test_convert_beta_blocks_when_available():
    try:
        from anthropic.types.beta import (
            BetaRedactedThinkingBlock,
            BetaServerToolUseBlock,
            BetaTextBlock,
            BetaThinkingBlock,
            BetaToolUseBlock,
        )
    except (ImportError, AttributeError):
        pytest.skip("Beta block types not available")

    # Text block
    text_part = _convert_content_block_to_part(
        BetaTextBlock(text="hello beta", type="text")
    )
    assert text_part is not None
    assert text_part.content == "hello beta"

    # Tool use block
    tool_part = _convert_content_block_to_part(
        BetaToolUseBlock(
            id="t_1", name="search", input={"q": "otel"}, type="tool_use"
        )
    )
    assert tool_part is not None
    assert tool_part.id == "t_1"
    assert tool_part.name == "search"
    assert tool_part.arguments == {"q": "otel"}

    # Server tool use block
    server_tool_part = _convert_content_block_to_part(
        BetaServerToolUseBlock(
            id="st_1",
            name="web_search",
            input={"q": "otel"},
            type="server_tool_use",
        )
    )
    assert isinstance(server_tool_part, ServerToolCallPart)
    assert server_tool_part.id == "st_1"
    assert server_tool_part.name == "web_search"
    assert server_tool_part.server_tool_call == {
        "input": {"q": "otel"},
        "type": "web_search",
    }

    # Thinking block
    thinking_part = _convert_content_block_to_part(
        BetaThinkingBlock(
            thinking="deep thought", signature="sig", type="thinking"
        )
    )
    assert thinking_part is not None
    assert thinking_part.content == "deep thought"

    # Redacted thinking block
    redacted_part = _convert_content_block_to_part(
        BetaRedactedThinkingBlock(
            data="redacted_data", type="redacted_thinking"
        )
    )
    assert redacted_part is not None
    assert redacted_part.content == "redacted_data"

    try:
        from anthropic.types.beta import (
            BetaMCPToolUseBlock,
            BetaWebSearchResultBlock,
            BetaWebSearchToolResultBlock,
        )

        mcp_use = _convert_content_block_to_part(
            BetaMCPToolUseBlock(
                id="mcp_1",
                name="read_file",
                input={"path": "x.py"},
                server_name="fs",
                type="mcp_tool_use",
            )
        )
        assert isinstance(mcp_use, ServerToolCallPart)
        assert mcp_use.id == "mcp_1"
        assert mcp_use.name == "read_file"
        assert mcp_use.server_tool_call == {
            "type": "mcp_tool_use",
            "arguments": {"path": "x.py"},
            "server_name": "fs",
        }

        search_block = _convert_content_block_to_part(
            BetaWebSearchToolResultBlock(
                content=[
                    BetaWebSearchResultBlock(
                        type="web_search_result",
                        url="https://example.com",
                        title="Title",
                        encrypted_content="enc",
                    )
                ],
                tool_use_id="ws_1",
                type="web_search_tool_result",
            )
        )
        assert isinstance(search_block, ServerToolCallResponsePart)
        assert search_block.id == "ws_1"
        assert isinstance(
            search_block.server_tool_call_response["content"], list
        )
    except (ImportError, AttributeError):
        pass


@pytest.mark.parametrize(
    ("block", "part_type"),
    [
        (
            {"type": "container_upload", "file_id": "file_123"},
            FilePart,
        ),
        (
            {
                "type": "compaction",
                "content": "Summary of earlier turns.",
                "encrypted_content": "opaque",
            },
            CompactionPart,
        ),
        (
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "server_123",
                "content": {"stdout": "1"},
            },
            ServerToolCallResponsePart,
        ),
        (
            {
                "type": "fallback",
                "from": {"model": "model-a"},
                "to": {"model": "model-b"},
            },
            type(None),
        ),
    ],
)
def test_convert_additional_beta_blocks(block, part_type):
    class _BetaBlock:
        def model_dump(self):
            return block

    assert isinstance(_convert_content_block_to_part(_BetaBlock()), part_type)


def test_beta_server_tool_parts_have_semconv_serialized_shape():
    message = SimpleNamespace(
        role="assistant",
        stop_reason="tool_use",
        content=[
            {
                "type": "mcp_tool_use",
                "id": "call_1",
                "name": "read",
                "server_name": "files",
                "input": {"path": "a.txt"},
            },
            {
                "type": "mcp_tool_result",
                "tool_use_id": "call_1",
                "content": "file contents",
            },
        ],
    )

    output = get_output_messages_from_message(message)

    assert [asdict(part) for part in output[0].parts] == [
        {
            "name": "read",
            "server_tool_call": {
                "type": "mcp_tool_use",
                "arguments": {"path": "a.txt"},
                "server_name": "files",
            },
            "id": "call_1",
            "type": "server_tool_call",
        },
        {
            "server_tool_call_response": {
                "type": "mcp_tool_result",
                "content": "file contents",
            },
            "id": "call_1",
            "type": "server_tool_call_response",
        },
    ]


def test_extract_params_output_format_forms():
    import typing
    from typing import NewType, TypeVar

    from pydantic import BaseModel

    from opentelemetry.semconv._incubating.attributes import (
        gen_ai_attributes as GenAIAttributes,
    )

    try:
        type_alias_cls = typing.TypeAliasType
    except AttributeError:
        from typing_extensions import TypeAliasType as type_alias_cls

    class _Model(BaseModel):
        greeting: str

    GreetingNewType = NewType("GreetingNewType", _Model)
    GreetingTypeAlias = type_alias_cls("GreetingTypeAlias", _Model)
    GreetingTypeVar = TypeVar("GreetingTypeVar", bound=_Model)
    json_schema_mapping = {
        "type": "json_schema",
        "schema": {"type": "object"},
    }

    for valid in (
        _Model,
        list[_Model],
        GreetingNewType,
        GreetingTypeAlias,
        GreetingTypeVar,
        json_schema_mapping,
    ):
        params = extract_params(output_format=valid)
        assert (
            params.output_type
            == GenAIAttributes.GenAiOutputTypeValues.JSON.value
        )

    for invalid in (
        None,
        "json_schema",
        123,
        _Model(greeting="hi"),
        {"type": "text"},
        {},
        object(),
    ):
        params = extract_params(output_format=invalid)
        assert params.output_type is None


@pytest.mark.parametrize(
    ("merges_into_config", "output_format", "extra_body", "expected"),
    [
        # Anthropic 0.74-0.76: named output_format is sent under "output_format".
        pytest.param(
            False,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_format": None},
            None,
            id="legacy_mapping_cleared_by_extra_output_format_none",
        ),
        pytest.param(
            False,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_format": {"type": "text"}},
            None,
            id="legacy_mapping_cleared_by_extra_output_format_other",
        ),
        pytest.param(
            False,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_config": None},
            "json",
            id="legacy_mapping_preserved_when_extra_clears_output_config",
        ),
        pytest.param(
            False,
            dict,
            {"output_format": None},
            None,
            id="legacy_type_cleared_by_extra_output_format_none",
        ),
        pytest.param(
            False,
            dict,
            {"output_config": None},
            "json",
            id="legacy_type_preserved_when_extra_clears_output_config",
        ),
        pytest.param(
            False,
            {"type": "json_schema", "schema": {"type": "object"}},
            {
                "output_format": None,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {"type": "object"},
                    }
                },
            },
            "json",
            id="legacy_extra_output_config_sets_json_when_format_cleared",
        ),
        # Anthropic 0.77+: named output_format is merged into "output_config".
        pytest.param(
            True,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_config": None},
            None,
            id="modern_mapping_cleared_by_extra_output_config_none",
        ),
        pytest.param(
            True,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_config": {"effort": "low"}},
            None,
            id="modern_mapping_cleared_by_extra_output_config_effort",
        ),
        pytest.param(
            True,
            {"type": "json_schema", "schema": {"type": "object"}},
            {"output_format": None},
            "json",
            id="modern_mapping_preserved_when_extra_clears_output_format",
        ),
        pytest.param(
            True,
            dict,
            {"output_config": None},
            None,
            id="modern_type_cleared_by_extra_output_config_none",
        ),
        pytest.param(
            True,
            dict,
            {"output_format": None},
            "json",
            id="modern_type_preserved_when_extra_clears_output_format",
        ),
        pytest.param(
            True,
            dict,
            {
                "output_config": None,
                "output_format": {
                    "type": "json_schema",
                    "schema": {"type": "object"},
                },
            },
            "json",
            id="modern_extra_output_format_sets_json_when_config_cleared",
        ),
    ],
)
def test_extract_params_extra_body_precedence_matches_sdk_body_key(
    monkeypatch, merges_into_config, output_format, extra_body, expected
):
    from opentelemetry.instrumentation.genai.anthropic import (
        messages_extractors,
    )

    monkeypatch.setattr(
        messages_extractors,
        "_SDK_MERGES_OUTPUT_FORMAT_INTO_OUTPUT_CONFIG",
        merges_into_config,
    )
    params = extract_params(
        output_format=output_format,
        extra_body=extra_body,
    )
    assert params.output_type == expected


def test_extract_params_extra_body_unset_sentinels(monkeypatch):
    from anthropic import NOT_GIVEN, Omit

    from opentelemetry.instrumentation.genai.anthropic import (
        messages_extractors,
    )

    schema = {"type": "json_schema", "schema": {"type": "object"}}

    monkeypatch.setattr(
        messages_extractors,
        "_SDK_MERGES_OUTPUT_FORMAT_INTO_OUTPUT_CONFIG",
        True,
    )
    assert (
        extract_params(
            output_format=dict, extra_body={"output_config": Omit()}
        ).output_type
        is None
    )
    assert (
        extract_params(
            output_format=dict, extra_body={"output_config": NOT_GIVEN}
        ).output_type
        == "json"
    )

    monkeypatch.setattr(
        messages_extractors,
        "_SDK_MERGES_OUTPUT_FORMAT_INTO_OUTPUT_CONFIG",
        False,
    )
    assert (
        extract_params(
            output_format=schema, extra_body={"output_format": Omit()}
        ).output_type
        is None
    )
    assert (
        extract_params(
            output_format=schema, extra_body={"output_format": NOT_GIVEN}
        ).output_type
        == "json"
    )
