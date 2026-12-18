# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Portkey AI chat completion instrumentation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from importlib.metadata import version
from types import GeneratorType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from portkey_ai import Portkey

try:
    from portkey_ai import AsyncPortkey
except ImportError:
    AsyncPortkey = None  # type: ignore[assignment,misc]

from opentelemetry import context as context_api
from opentelemetry.instrumentation.genai.portkey import PortkeyInstrumentor
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode

from .conformance.tool_calling import ToolCallingScenario
from .finish_reason_utils import FINISH_REASONS, assert_finish_reason

_has_async_portkey = AsyncPortkey is not None


_sent: list[Any] = []
_sent_tools: list[Any] = []


@pytest.fixture(autouse=True)
def _reset_sent():
    _sent.clear()
    _sent_tools.clear()


def _consume_chat_request(*args: Any, **kwargs: Any) -> None:
    body = kwargs.get("body") or kwargs.get("json")
    if not isinstance(body, dict):
        if len(args) > 1 and isinstance(args[1], dict):
            body = args[1]
        else:
            body = kwargs
    messages = body.get("messages")
    if (
        messages is not None
        and isinstance(messages, Iterable)
        and not isinstance(messages, (str, bytes))
    ):
        consumed_messages: list[Any] = []
        for msg in list(messages):
            if isinstance(msg, dict):
                m = dict(msg)
                content = m.get("content")
                if (
                    content is not None
                    and isinstance(content, Iterable)
                    and not isinstance(content, (str, bytes))
                ):
                    m["content"] = list(content)
                tool_calls = m.get("tool_calls")
                if (
                    tool_calls is not None
                    and isinstance(tool_calls, Iterable)
                    and not isinstance(tool_calls, (str, bytes))
                ):
                    m["tool_calls"] = list(tool_calls)
                consumed_messages.append(m)
            else:
                consumed_messages.append(msg)
        _sent.append(consumed_messages)
    tools = body.get("tools")
    if tools is None:
        extra_body = body.get("extra_body")
        if isinstance(extra_body, dict):
            tools = extra_body.get("tools")
    if (
        tools is not None
        and isinstance(tools, Iterable)
        and not isinstance(tools, (str, bytes))
    ):
        _sent_tools.append(list(tools))


def _create_mock_chat_completion(
    id_val: str = "chatcmpl-123",
    model: str = "gpt-4o",
    content: str = "Hello from Portkey!",
    role: str = "assistant",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    tool_calls: list[dict[str, object]] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=id_val,
        model=model,
        choices=[
            SimpleNamespace(
                index=0,
                message=SimpleNamespace(
                    role=role,
                    content=content,
                    tool_calls=[
                        SimpleNamespace(
                            id=tc.get("id"),
                            type=tc.get("type"),
                            function=SimpleNamespace(
                                name=tc.get("function", {}).get("name"),  # type: ignore[union-attr]
                                arguments=tc.get("function", {}).get(  # type: ignore[union-attr]
                                    "arguments"
                                ),
                            ),
                        )
                        for tc in tool_calls
                    ]
                    if tool_calls
                    else None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _raw_chat_response(mock_resp: SimpleNamespace) -> dict[str, Any]:
    return {
        "id": mock_resp.id,
        "model": mock_resp.model,
        "choices": [
            {
                "index": c.index,
                "message": {
                    "role": c.message.role,
                    "content": c.message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in c.message.tool_calls
                    ]
                    if getattr(c.message, "tool_calls", None)
                    else None,
                },
                "finish_reason": c.finish_reason,
            }
            for c in mock_resp.choices
        ],
        "usage": {
            "prompt_tokens": mock_resp.usage.prompt_tokens,
            "completion_tokens": mock_resp.usage.completion_tokens,
            "total_tokens": mock_resp.usage.total_tokens,
        },
    }


def _setup_mock_chat(client: Portkey, mock_resp: SimpleNamespace) -> None:
    raw_dict = _raw_chat_response(mock_resp)

    def mock_create(*args: Any, **kwargs: Any) -> MagicMock:
        _consume_chat_request(*args, **kwargs)
        return mock_raw

    if hasattr(client.chat.completions, "openai_client"):
        client.chat.completions.openai_client = MagicMock()
        mock_raw = MagicMock()
        mock_raw.text = json.dumps(raw_dict)
        mock_raw.headers = {}
        client.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = mock_create

    def mock_post(*args: Any, **kwargs: Any) -> SimpleNamespace:
        _consume_chat_request(*args, **kwargs)
        return mock_resp

    client.chat.completions._post = MagicMock(side_effect=mock_post)


def _setup_async_mock_chat(
    client: AsyncPortkey, mock_resp: SimpleNamespace
) -> None:
    raw_dict = _raw_chat_response(mock_resp)

    async def async_mock_create(*args: Any, **kwargs: Any) -> MagicMock:
        _consume_chat_request(*args, **kwargs)
        return mock_raw

    if hasattr(client.chat.completions, "openai_client"):
        client.chat.completions.openai_client = MagicMock()
        mock_raw = MagicMock()
        mock_raw.text = json.dumps(raw_dict)
        mock_raw.headers = {}
        client.chat.completions.openai_client.with_raw_response.chat.completions.create = AsyncMock(
            side_effect=async_mock_create
        )

    async def async_mock_post(*args: Any, **kwargs: Any) -> SimpleNamespace:
        _consume_chat_request(*args, **kwargs)
        return mock_resp

    client.chat.completions._post = AsyncMock(side_effect=async_mock_post)


def _sent_messages(client: Any) -> Any:
    completions = client.chat.completions
    if hasattr(completions, "openai_client"):
        create = (
            completions.openai_client.with_raw_response.chat.completions.create
        )
        return create.call_args.kwargs["messages"]
    call_args = completions._post.call_args
    body = call_args.kwargs.get("body")
    return (body if isinstance(body, dict) else call_args.kwargs)["messages"]


def test_sync_chat_completions_basic(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(
            api_key="test_pk",
            provider="openai",
            base_url="https://api.portkey.ai/v1",
        )
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        res = p.chat.completions.create(
            messages=[{"role": "user", "content": "Hello!"}],
            model="gpt-4o",
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            max_tokens=150,
            seed=42,
        )

        assert res.id == "chatcmpl-123"

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "chat gpt-4o"
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
            == GenAIAttributes.GenAiOperationNameValues.CHAT.value
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
            == "gpt-4o"
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
            == "openai"
        )
        assert (
            span.attributes.get(server_attributes.SERVER_ADDRESS)
            == "api.portkey.ai"
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE)
            == 0.7
        )
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_P) == 0.9
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K) == 40
        assert isinstance(
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K), int
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS)
            == 150
        )
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_SEED) == 42
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_ID)
            == "chatcmpl-123"
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_MODEL)
            == "gpt-4o"
        )
        assert span.attributes.get(
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ) == ("stop",)
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
            == 10
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS)
            == 5
        )


@pytest.mark.skipif(
    not _has_async_portkey,
    reason="AsyncPortkey not available in this version of portkey-ai",
)
@pytest.mark.asyncio
async def test_async_chat_completions_basic(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        ap = AsyncPortkey(
            api_key="test_pk",
            provider="anthropic",
            base_url="https://custom.portkey.ai:8443/v1",
        )
        mock_resp = _create_mock_chat_completion(
            id_val="chatcmpl-async-1",
            model="claude-3-5-sonnet-20241022",
            content="Async response",
            prompt_tokens=20,
            completion_tokens=8,
        )
        _setup_async_mock_chat(ap, mock_resp)

        res = await ap.chat.completions.create(
            messages=[{"role": "user", "content": "Async prompt"}],
            model="claude-3-5-sonnet-20241022",
        )

        assert res.id == "chatcmpl-async-1"

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "chat claude-3-5-sonnet-20241022"
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
            == "anthropic"
        )
        assert (
            span.attributes.get(server_attributes.SERVER_ADDRESS)
            == "custom.portkey.ai"
        )
        assert span.attributes.get(server_attributes.SERVER_PORT) == 8443
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
            == 20
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS)
            == 8
        )


def test_sync_chat_completions_content_capture(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk")
        mock_resp = _create_mock_chat_completion(
            content="Captured content reply"
        )
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello there!"},
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
            == "portkey"
        )
        input_messages = span.attributes.get(
            GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 2
        assert input_messages[0]["role"] == "system"
        assert (
            input_messages[0]["parts"][0]["content"]
            == "You are a helpful assistant."
        )
        assert input_messages[1]["role"] == "user"
        assert input_messages[1]["parts"][0]["content"] == "Hello there!"

        output_messages = span.attributes.get(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        )
        assert len(output_messages) == 1
        assert output_messages[0]["role"] == "assistant"
        assert (
            output_messages[0]["parts"][0]["content"]
            == "Captured content reply"
        )
        assert output_messages[0]["finish_reason"] == "stop"


def test_sync_chat_completions_tools(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        tool_call = {
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"location": "San Francisco"}),
            },
        }
        mock_resp = _create_mock_chat_completion(
            content="",
            finish_reason="tool_calls",
            tool_calls=[tool_call],
        )
        _setup_mock_chat(p, mock_resp)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                },
            }
        ]

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Weather in SF?"}],
            model="gpt-4o",
            tools=tools,
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("tool_call",)

        tool_defs = span.attributes.get(
            GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
        )
        assert len(tool_defs) == 1
        assert tool_defs[0]["name"] == "get_weather"
        assert tool_defs[0]["description"] == "Get current weather"

        output_messages = span.attributes.get(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        )
        assert len(output_messages) == 1
        assert output_messages[0]["finish_reason"] == "tool_call"
        parts = output_messages[0]["parts"]
        assert len(parts) == 1
        assert parts[0]["type"] == "tool_call"
        assert parts[0]["name"] == "get_weather"
        assert parts[0]["id"] == "call_abc123"
        assert parts[0]["arguments"] == {"location": "San Francisco"}


def test_sync_chat_completions_tools_default_no_content_capture(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                },
            }
        ]

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Weather in SF?"}],
            model="gpt-4o",
            tools=tools,
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]

        assert GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in span.attributes
        # Input messages should not be captured when content capture is off
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes


def test_sync_chat_completions_error_handling(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        if hasattr(p.chat.completions, "openai_client"):
            p.chat.completions.openai_client = MagicMock()
            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = RuntimeError(
                "Portkey connection error"
            )
        p.chat.completions._post = MagicMock(
            side_effect=RuntimeError("Portkey connection error")
        )

        with pytest.raises(RuntimeError, match="Portkey connection error"):
            p.chat.completions.create(
                messages=[{"role": "user", "content": "Hello"}],
                model="gpt-4o",
            )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.ERROR
        assert (
            span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"
        )


@pytest.mark.parametrize(
    ("parameter", "value", "attribute"),
    [
        ("temperature", "high", GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE),
        ("max_tokens", "many", GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS),
        ("temperature", 10**400, GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE),
        (
            "max_tokens",
            float("inf"),
            GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS,
        ),
    ],
)
def test_sync_chat_completions_bad_parameter_reaches_the_client(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    parameter,
    value,
    attribute,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        if hasattr(p.chat.completions, "openai_client"):
            p.chat.completions.openai_client = MagicMock()
            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = RuntimeError(
                "Portkey rejected the request"
            )
        p.chat.completions._post = MagicMock(
            side_effect=RuntimeError("Portkey rejected the request")
        )

        # Request extraction converted numeric parameters with float() and
        # int(), which raised on these values before the client saw them.
        before = context_api.get_current()
        with pytest.raises(RuntimeError, match="Portkey rejected the request"):
            p.chat.completions.create(
                messages=[{"role": "user", "content": "Hello"}],
                model="gpt-4o",
                **{parameter: value},
            )
        assert context_api.get_current() is before

        (span,) = span_exporter.get_finished_spans()
        assert (
            span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"
        )
        assert attribute not in span.attributes


@pytest.mark.skipif(
    not _has_async_portkey,
    reason="AsyncPortkey not available in this version of portkey-ai",
)
@pytest.mark.asyncio
async def test_async_chat_completions_error_handling(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        ap = AsyncPortkey(api_key="test_pk", provider="openai")
        if hasattr(ap.chat.completions, "openai_client"):
            ap.chat.completions.openai_client = MagicMock()
            ap.chat.completions.openai_client.with_raw_response.chat.completions.create = AsyncMock(
                side_effect=ValueError("Async validation error")
            )
        ap.chat.completions._post = AsyncMock(
            side_effect=ValueError("Async validation error")
        )

        with pytest.raises(ValueError, match="Async validation error"):
            await ap.chat.completions.create(
                messages=[{"role": "user", "content": "Hello"}],
                model="gpt-4o",
            )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ValueError"


def test_chat_completions_dict_and_multipart_content(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion(
            content="Processed",
        )
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": {"type": "text", "text": "single dict content"},
                },
                {
                    "role": "user",
                    "content": [
                        "text part",
                        {"type": "text", "text": "nested dict part"},
                    ],
                },
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = span.attributes.get(
            GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 2
        assert input_messages[0]["parts"] == (
            {"content": "single dict content", "type": "text"},
        )
        assert input_messages[1]["parts"] == (
            {"content": "text part", "type": "text"},
            {"content": "nested dict part", "type": "text"},
        )


def test_chat_completions_generator_content_captured(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        generator_content = (
            {"type": "text", "text": f"item {i}"} for i in range(2)
        )

        p.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": generator_content,
                }
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 1
        assert input_messages[0]["parts"] == [
            {"content": "item 0", "type": "text"},
            {"content": "item 1", "type": "text"},
        ]

        received_messages = _sent_messages(p)
        received_content = received_messages[0]["content"]
        assert not isinstance(received_content, list)
        assert isinstance(received_content, Iterator)
        assert _sent[-1][0]["content"] == [
            {"type": "text", "text": "item 0"},
            {"type": "text", "text": "item 1"},
        ]


def test_chat_completions_generator_messages_and_tools_captured(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        raw_msgs = [{"role": "user", "content": "Hello"}]
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        p.chat.completions.create(
            messages=(m for m in raw_msgs),
            tools=(t for t in raw_tools),
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 1
        assert input_messages[0]["parts"] == [
            {"content": "Hello", "type": "text"}
        ]

        tool_defs = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
        )
        assert len(tool_defs) == 1
        assert tool_defs[0]["name"] == "get_weather"

        # Check what the mocked SDK received: messages and tools should NOT be lists,
        # but iterators wrapped by IteratorCapture.
        received_messages = _sent_messages(p)
        assert not isinstance(received_messages, list)
        assert isinstance(received_messages, Iterator)
        assert _sent[-1] == raw_msgs

        if hasattr(p.chat.completions, "openai_client"):
            call_args = p.chat.completions.openai_client.with_raw_response.chat.completions.create.call_args
            extra_body = call_args.kwargs.get("extra_body", {})
            received_tools = extra_body.get("tools")
        else:
            call_args = p.chat.completions._post.call_args
            body = (
                call_args.kwargs.get("body")
                if isinstance(call_args.kwargs.get("body"), dict)
                else call_args.kwargs
            )
            received_tools = body.get("tools")
        assert not isinstance(received_tools, list)
        assert isinstance(received_tools, Iterator)
        assert _sent_tools[-1] == raw_tools


def test_chat_completions_generator_tools_not_consumed_without_content_capture(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        tools_consumed_before_sdk = False

        def tracking_tools_gen():
            nonlocal tools_consumed_before_sdk
            for t in raw_tools:
                tools_consumed_before_sdk = True
                yield t

        sdk_received_tools_generator = False

        def check_sdk_tools(*args: Any, **kwargs: Any) -> None:
            nonlocal sdk_received_tools_generator
            body = (
                kwargs.get("body")
                if isinstance(kwargs.get("body"), dict)
                else kwargs
            )
            tools = body.get("tools")
            if tools is None and isinstance(body.get("extra_body"), dict):
                tools = body["extra_body"].get("tools")
            if (
                isinstance(tools, GeneratorType)
                and not tools_consumed_before_sdk
            ):
                sdk_received_tools_generator = True

        if hasattr(p.chat.completions, "openai_client"):
            original_side_effect = p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect

            def check_sdk_entry(*args: Any, **kwargs: Any) -> Any:
                check_sdk_tools(*args, **kwargs)
                return original_side_effect(*args, **kwargs)

            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = check_sdk_entry
        else:
            original_post_side_effect = p.chat.completions._post.side_effect

            def check_post_entry(*args: Any, **kwargs: Any) -> Any:
                check_sdk_tools(*args, **kwargs)
                return original_post_side_effect(*args, **kwargs)

            p.chat.completions._post.side_effect = check_post_entry

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Hello"}],
            tools=tracking_tools_gen(),
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert (
            GenAIAttributes.GEN_AI_TOOL_DEFINITIONS not in spans[0].attributes
        )
        assert sdk_received_tools_generator


def test_chat_completions_nested_generators_captured(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        raw_parts = [
            {"type": "text", "text": "Hello, "},
            {"type": "text", "text": "world!"},
        ]
        raw_tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": '{"query": "test"}',
                },
            }
        ]

        p.chat.completions.create(
            messages=[
                {"role": "user", "content": (part for part in raw_parts)},
                {
                    "role": "assistant",
                    "content": "Running tool",
                    "tool_calls": (tc for tc in raw_tool_calls),
                },
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 2
        assert input_messages[0]["parts"] == [
            {"content": "Hello, ", "type": "text"},
            {"content": "world!", "type": "text"},
        ]
        assert input_messages[1]["parts"] == [
            {
                "arguments": {"query": "test"},
                "id": "call_1",
                "name": "lookup",
                "type": "tool_call",
            },
            {"content": "Running tool", "type": "text"},
        ]

        received_messages = _sent_messages(p)
        received_content = received_messages[0]["content"]
        assert not isinstance(received_content, list)
        assert isinstance(received_content, Iterator)
        assert _sent[-1][0]["content"] == raw_parts
        received_tool_calls = received_messages[1]["tool_calls"]
        assert not isinstance(received_tool_calls, list)
        assert isinstance(received_tool_calls, Iterator)
        assert _sent[-1][1]["tool_calls"] == raw_tool_calls


def test_chat_completions_generator_tool_calls_not_consumed_without_content_capture(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        raw_calls = [
            {
                "id": "call_weather_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "San Francisco"}',
                },
            }
        ]

        tool_calls_drained_before_sdk = False

        def tracking_tool_calls():
            nonlocal tool_calls_drained_before_sdk
            for c in raw_calls:
                tool_calls_drained_before_sdk = True
                yield c

        sdk_received_raw_generator = False

        def check_sdk_tool_calls(*args: Any, **kwargs: Any) -> None:
            nonlocal sdk_received_raw_generator
            body = (
                kwargs.get("body")
                if isinstance(kwargs.get("body"), dict)
                else kwargs
            )
            msgs = body.get("messages", [])
            for m in msgs:
                tc = m.get("tool_calls") if isinstance(m, dict) else None
                if tc is not None:
                    if (
                        isinstance(tc, GeneratorType)
                        and not tool_calls_drained_before_sdk
                    ):
                        sdk_received_raw_generator = True

        if hasattr(p.chat.completions, "openai_client"):
            original_side_effect = p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect

            def check_sdk_entry(*args: Any, **kwargs: Any) -> Any:
                check_sdk_tool_calls(*args, **kwargs)
                return original_side_effect(*args, **kwargs)

            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = check_sdk_entry
        else:
            original_post_side_effect = p.chat.completions._post.side_effect

            def check_post_entry(*args: Any, **kwargs: Any) -> Any:
                check_sdk_tool_calls(*args, **kwargs)
                return original_post_side_effect(*args, **kwargs)

            p.chat.completions._post.side_effect = check_post_entry

        p.chat.completions.create(
            messages=[
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tracking_tool_calls(),
                },
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in spans[0].attributes
        assert sdk_received_raw_generator


@pytest.mark.skipif(
    not _has_async_portkey, reason="AsyncPortkey not available"
)
@pytest.mark.asyncio
async def test_async_chat_completions_generator_messages_and_tools_captured(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        ap = AsyncPortkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_async_mock_chat(ap, mock_resp)

        raw_msgs = [{"role": "user", "content": "Async Hello"}]
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "async_weather",
                    "description": "Get async weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        await ap.chat.completions.create(
            messages=(m for m in raw_msgs),
            tools=(t for t in raw_tools),
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 1
        assert input_messages[0]["parts"] == [
            {"content": "Async Hello", "type": "text"}
        ]

        tool_defs = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_TOOL_DEFINITIONS
        )
        assert len(tool_defs) == 1
        assert tool_defs[0]["name"] == "async_weather"

        received_messages = _sent_messages(ap)
        assert not isinstance(received_messages, list)
        assert isinstance(received_messages, Iterator)
        assert _sent[-1] == raw_msgs

        if hasattr(ap.chat.completions, "openai_client"):
            call_args = ap.chat.completions.openai_client.with_raw_response.chat.completions.create.call_args
            extra_body = call_args.kwargs.get("extra_body", {})
            assert not isinstance(extra_body.get("tools"), list)
            assert isinstance(extra_body.get("tools"), Iterator)
        assert _sent_tools[-1] == raw_tools


def test_chat_completions_generator_messages_captured_on_error(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    def consume_then_fail(*args: Any, **kwargs: Any) -> Any:
        _consume_chat_request(*args, **kwargs)
        raise RuntimeError("boom")

    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        if hasattr(p.chat.completions, "openai_client"):
            p.chat.completions.openai_client = MagicMock()
            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = consume_then_fail
        p.chat.completions._post = MagicMock(side_effect=consume_then_fail)

        with pytest.raises(RuntimeError, match="boom"):
            p.chat.completions.create(
                messages=(m for m in [{"role": "user", "content": "Hello"}]),
                model="gpt-4o",
            )

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    input_messages = get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["parts"] == [{"type": "text", "content": "Hello"}]


def test_chat_completions_generator_messages_captured_on_streaming_error(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    def consume_then_fail(*args: Any, **kwargs: Any) -> Any:
        _consume_chat_request(*args, **kwargs)
        raise RuntimeError("boom")

    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        if hasattr(p.chat.completions, "openai_client"):
            p.chat.completions.openai_client = MagicMock()
            p.chat.completions.openai_client.chat.completions.create.side_effect = consume_then_fail
            p.chat.completions.openai_client.with_raw_response.chat.completions.create.side_effect = consume_then_fail
        p.chat.completions._post = MagicMock(side_effect=consume_then_fail)

        with pytest.raises(RuntimeError, match="boom"):
            p.chat.completions.create(
                messages=(m for m in [{"role": "user", "content": "Hello"}]),
                model="gpt-4o",
                stream=True,
            )

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    input_messages = get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["parts"] == [{"type": "text", "content": "Hello"}]


@pytest.mark.skipif(
    not _has_async_portkey, reason="AsyncPortkey not available"
)
@pytest.mark.asyncio
async def test_async_chat_completions_generator_messages_captured_on_streaming_error(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    def consume_then_fail(*args: Any, **kwargs: Any) -> Any:
        _consume_chat_request(*args, **kwargs)
        raise RuntimeError("async boom")

    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        ap = AsyncPortkey(api_key="test_pk", provider="openai")
        if hasattr(ap.chat.completions, "openai_client"):
            ap.chat.completions.openai_client = MagicMock()
            ap.chat.completions.openai_client.chat.completions.create = (
                AsyncMock(side_effect=consume_then_fail)
            )
            ap.chat.completions.openai_client.with_raw_response.chat.completions.create = AsyncMock(
                side_effect=consume_then_fail
            )
        ap.chat.completions._post = AsyncMock(side_effect=consume_then_fail)

        with pytest.raises(RuntimeError, match="async boom"):
            await ap.chat.completions.create(
                messages=(m for m in [{"role": "user", "content": "Hello"}]),
                model="gpt-4o",
                stream=True,
            )

    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "RuntimeError"
    input_messages = get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["parts"] == [{"type": "text", "content": "Hello"}]


def test_chat_completions_image_parts(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        "Describe these images:",
                        {
                            "type": "image_url",
                            "image_url": "https://example.com/remote.png",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.com/nested.png"
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,QUJD"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": {
                        "type": "image_url",
                        "image_url": "https://example.com/single.png",
                    },
                },
            ],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        input_messages = get_content_attribute(
            span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
        )
        assert len(input_messages) == 2
        assert input_messages[0]["parts"] == [
            {"content": "Describe these images:", "type": "text"},
            {
                "modality": "image",
                "type": "uri",
                "uri": "https://example.com/remote.png",
            },
            {
                "modality": "image",
                "type": "uri",
                "uri": "https://example.com/nested.png",
            },
            {
                "content": b"ABC",
                "mime_type": "image/png",
                "modality": "image",
                "type": "blob",
            },
        ]
        assert input_messages[1]["parts"] == [
            {
                "modality": "image",
                "type": "uri",
                "uri": "https://example.com/single.png",
            }
        ]


@pytest.mark.parametrize(
    ("content_part", "expected"),
    [
        (
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRg==", "format": "wav"},
            },
            [
                {
                    "type": "blob",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                    "content": b"RIFF",
                }
            ],
        ),
        (
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "!!!notbase64!!!",
                    "format": "wav",
                },
            },
            [],
        ),
        (
            {
                "type": "file",
                "file": {"file_id": "file-abc123", "filename": "doc.pdf"},
            },
            [
                {
                    "type": "file",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "file_id": "file-abc123",
                }
            ],
        ),
        (
            {"type": "refusal", "refusal": "I cannot help with that."},
            [{"type": "text", "content": "I cannot help with that."}],
        ),
        (
            {
                "type": "file",
                "file": {"file_data": "JVBERg==", "filename": "doc.pdf"},
            },
            [
                {
                    "type": "blob",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "content": b"%PDF",
                }
            ],
        ),
        (
            {
                "type": "file",
                "file": {"file_data": "data:application/pdf;base64,JVBERg=="},
            },
            [
                {
                    "type": "blob",
                    "modality": "document",
                    "mime_type": "application/pdf",
                    "content": b"%PDF",
                }
            ],
        ),
        (
            {
                "type": "image_url",
                "image_url": SimpleNamespace(
                    url="https://example.com/obj.png"
                ),
            },
            [
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/obj.png",
                }
            ],
        ),
    ],
)
def test_chat_completions_content_parts(
    content_part,
    expected,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        _setup_mock_chat(p, _create_mock_chat_completion())
        p.chat.completions.create(
            messages=[{"role": "assistant", "content": [content_part]}],
            model="gpt-4o",
        )

    span = span_exporter.get_finished_spans()[0]
    messages = get_content_attribute(
        span.attributes, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages[0]["parts"] == expected


def test_chat_completions_top_p_zero_and_max_tokens_zero(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Hi"}],
            model="gpt-4o",
            top_p=0.0,
            top_k=0,
            max_tokens=0,
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_P) == 0.0
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K) == 0
        assert isinstance(
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K), int
        )
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS) == 0
        )


def test_chat_completions_alternative_keys_p_and_max_completion_tokens(
    tracer_provider, logger_provider, meter_provider, span_exporter
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Hi"}],
            model="gpt-4o",
            p=0.0,
            max_completion_tokens=0,
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_P) == 0.0
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS) == 0
        )


@pytest.mark.parametrize(
    ("provider_input", "expected_provider"),
    [
        ("azure-openai", "azure.ai.openai"),
        ("azure_openai", "azure.ai.openai"),
        ("bedrock", "aws.bedrock"),
        ("aws-bedrock", "aws.bedrock"),
        ("vertex-ai", "gcp.vertex_ai"),
        ("gemini", "gcp.gemini"),
        ("mistral", "mistral"),
        ("mistral-ai", "mistral"),
        ("mistral_ai", "mistral"),
        ("mistralai", "mistral"),
        ("openai", "openai"),
        ("anthropic", "anthropic"),
        ("cohere", "cohere"),
        ("perplexity-ai", "perplexity"),
        ("deepseek", "deepseek"),
        ("custom_provider", "custom_provider"),
    ],
)
def test_chat_completions_provider_mapping(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    provider_input,
    expected_provider,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        p = Portkey(api_key="test_pk", provider=provider_input)
        mock_resp = _create_mock_chat_completion()
        _setup_mock_chat(p, mock_resp)

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Hi"}],
            model="gpt-4o",
        )

        spans = span_exporter.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        assert (
            span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
            == expected_provider
        )


@pytest.mark.skipif(
    int(version("portkey-ai").split(".")[0]) < 2,
    reason="The cassette was recorded with portkey-ai 2.x responses.",
)
def test_tool_calling_cassette_records_semconv_finish_reasons(
    tracer_provider, logger_provider, meter_provider, span_exporter, vcr
):
    # The recording keeps Portkey's provider-cased TOOL_CALLS and STOP values.
    ToolCallingScenario().run(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        vcr=vcr,
    )

    tool_call_span, final_span = span_exporter.get_finished_spans()
    assert tool_call_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)
    assert final_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)


@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", None])
@pytest.mark.parametrize("raw, expected", FINISH_REASONS)
def test_sync_chat_completions_normalizes_finish_reason(
    raw,
    expected,
    content_capture,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        p = Portkey(api_key="test_pk", provider="openai")
        _setup_mock_chat(p, _create_mock_chat_completion(finish_reason=raw))

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Hi"}], model="gpt-4o"
        )

        (span,) = span_exporter.get_finished_spans()
        assert_finish_reason(span, expected, content_capture)


@pytest.mark.skipif(
    not _has_async_portkey, reason="AsyncPortkey not available"
)
@pytest.mark.asyncio
@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", None])
@pytest.mark.parametrize("raw, expected", FINISH_REASONS)
async def test_async_chat_completions_normalizes_finish_reason(
    raw,
    expected,
    content_capture,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        ap = AsyncPortkey(api_key="test_pk", provider="openai")
        _setup_async_mock_chat(
            ap, _create_mock_chat_completion(finish_reason=raw)
        )

        await ap.chat.completions.create(
            messages=[{"role": "user", "content": "Hi"}], model="gpt-4o"
        )

        (span,) = span_exporter.get_finished_spans()
        assert_finish_reason(span, expected, content_capture)


_GET_WEATHER_CALL = {
    "id": "call_abc123",
    "type": "function",
    "function": {
        "name": "get_weather",
        "arguments": json.dumps({"location": "Paris"}),
    },
}


_STOP_CASES = [
    ("STOP", [_GET_WEATHER_CALL], "tool_call"),
    ("stop", [_GET_WEATHER_CALL], "tool_call"),
    ("STOP", None, "stop"),
]


@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", None])
@pytest.mark.parametrize("raw, tool_calls, expected", _STOP_CASES)
def test_sync_chat_completions_stop_with_tool_calls_is_tool_call(
    raw,
    tool_calls,
    expected,
    content_capture,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    # Gemini can answer STOP on a tool-call turn; Portkey forwards it as is.
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        p = Portkey(api_key="test_pk", provider="google")
        _setup_mock_chat(
            p,
            _create_mock_chat_completion(
                content="", finish_reason=raw, tool_calls=tool_calls
            ),
        )

        p.chat.completions.create(
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            model="gemini-2.5-flash",
        )

        (span,) = span_exporter.get_finished_spans()
        assert_finish_reason(span, expected, content_capture)


@pytest.mark.skipif(
    not _has_async_portkey, reason="AsyncPortkey not available"
)
@pytest.mark.asyncio
@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", None])
@pytest.mark.parametrize("raw, tool_calls, expected", _STOP_CASES)
async def test_async_chat_completions_stop_with_tool_calls_is_tool_call(
    raw,
    tool_calls,
    expected,
    content_capture,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
):
    with instrument(
        PortkeyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        ap = AsyncPortkey(api_key="test_pk", provider="google")
        _setup_async_mock_chat(
            ap,
            _create_mock_chat_completion(
                content="", finish_reason=raw, tool_calls=tool_calls
            ),
        )

        await ap.chat.completions.create(
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            model="gemini-2.5-flash",
        )

        (span,) = span_exporter.get_finished_spans()
        assert_finish_reason(span, expected, content_capture)
