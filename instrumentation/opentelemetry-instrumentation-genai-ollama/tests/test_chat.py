# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``Client.chat`` and the module-level ``ollama.chat``."""

from __future__ import annotations

import gc
import inspect
from collections.abc import Iterator
from typing import Any, TypedDict, cast
from unittest.mock import MagicMock

import ollama
import pytest

from opentelemetry import trace
from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    ReasoningPart,
    Role,
    TextPart,
    ToolCallRequestPart,
)

from .conftest import (
    CHAT_MODEL,
    HOST,
    REASONING_MODEL,
    AsyncCloseableChatStream,
    ChatOptions,
    ChatThink,
    ChatTool,
    CloseableChatStream,
    HasChatMethod,
    RequestSpanCapture,
    VcrFixture,
    async_client_chat,
    client_chat,
    client_chat_positional,
    module_chat,
)


class _BaseChatRequestKwargs(TypedDict):
    model: str
    messages: list[dict[str, str]]


class ChatRequestKwargs(_BaseChatRequestKwargs, total=False):
    tools: list[dict[str, Any]]
    think: ChatThink
    options: ChatOptions


MESSAGES = [{"role": "user", "content": "Say hello in three words."}]

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
      city: The city name
    """
    return "sunny"


def _messages(span: ReadableSpan, key: str) -> list[dict[str, Any]]:
    assert span.attributes is not None
    return get_content_attribute(span.attributes, key)


def test_chat_records_a_chat_span(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        response = client_chat(
            ollama.Client(host=HOST), model=CHAT_MODEL, messages=MESSAGES
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.name == f"chat {CHAT_MODEL}"
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes
    assert attrs is not None
    assert attrs[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert attrs[GenAI.GEN_AI_PROVIDER_NAME] == "ollama"
    assert attrs[GenAI.GEN_AI_REQUEST_MODEL] == CHAT_MODEL
    assert attrs[GenAI.GEN_AI_RESPONSE_MODEL] == response.model
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == response.prompt_eval_count
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == response.eval_count
    assert attrs[server_attributes.SERVER_ADDRESS] == "localhost"
    assert attrs[server_attributes.SERVER_PORT] == 11434

    assert _messages(span, GenAI.GEN_AI_INPUT_MESSAGES) == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": MESSAGES[0]["content"]}],
        }
    ]
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["role"] == "assistant"
    assert output["parts"] == [
        {"type": "text", "content": response.message.content}
    ]


def test_chat_without_content_capture_records_no_messages(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat(
            ollama.Client(host=HOST), model=CHAT_MODEL, messages=MESSAGES
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert cast(int, span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS]) > 0


def test_chat_records_request_options(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_request_options.yaml"):
        client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            format="json",
            options=ollama.Options(
                temperature=0.2,
                top_p=0.9,
                top_k=20,
                seed=42,
                num_predict=30,
                stop=["\n\n"],
            ),
        )

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs is not None
    assert attrs[GenAI.GEN_AI_REQUEST_TEMPERATURE] == pytest.approx(0.2)
    assert attrs[GenAI.GEN_AI_REQUEST_TOP_P] == pytest.approx(0.9)
    assert attrs[GenAI.GEN_AI_REQUEST_TOP_K] == 20
    assert attrs[GenAI.GEN_AI_REQUEST_SEED] == 42
    assert attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 30
    assert attrs[GenAI.GEN_AI_REQUEST_STOP_SEQUENCES] == ("\n\n",)
    assert attrs[GenAI.GEN_AI_OUTPUT_TYPE] == "json"


def test_chat_stream_records_the_drained_response(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        chunks = list(
            client_chat(
                ollama.Client(host=HOST),
                model=CHAT_MODEL,
                messages=MESSAGES,
                stream=True,
            )
        )

    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert attrs is not None
    assert attrs[GenAI.GEN_AI_REQUEST_STREAM] is True
    assert attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert (
        attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == chunks[-1].prompt_eval_count
    )
    assert attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == chunks[-1].eval_count
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {
            "type": "text",
            "content": "".join(
                chunk.message.content or "" for chunk in chunks
            ),
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "with_completion_hook", [False, True], ids=["no-hook", "hook"]
)
@pytest.mark.parametrize(
    "cassette, request_kwargs, expected_finish_reason, expected_parts",
    [
        pytest.param(
            "test_chat_stream_records_the_drained_response.yaml",
            {"model": CHAT_MODEL, "messages": MESSAGES},
            "stop",
            [TextPart(content="Hello, how are you today?")],
            id="text",
        ),
        pytest.param(
            "test_chat_stream_records_tool_calls.yaml",
            {
                "model": CHAT_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is the weather in Paris? Use the tool.",
                    }
                ],
                "tools": [WEATHER_TOOL],
                "options": {"temperature": 0},
            },
            "tool_call",
            [
                ToolCallRequestPart(
                    id=None, name="get_weather", arguments={"city": "Paris"}
                )
            ],
            id="tools",
        ),
        pytest.param(
            "test_chat_stream_records_reasoning_and_a_length_finish.yaml",
            {
                "model": REASONING_MODEL,
                "messages": [{"role": "user", "content": "What is 17 * 23?"}],
                "think": True,
                "options": {"num_predict": 40},
            },
            "length",
            [
                ReasoningPart(
                    content=(
                        "\nFirst, I need to calculate the product of 17 and 23. \n\n"
                        "I'll start by breaking down the multiplication into simpler "
                        "parts. I'll multiply 17 by "
                    )
                )
            ],
            id="reasoning",
            marks=pytest.mark.skipif(
                "think"
                not in inspect.signature(
                    cast(Any, cast(HasChatMethod, ollama.Client).chat)
                ).parameters,
                reason="the think parameter is unavailable on this ollama version",
            ),
        ),
    ],
)
async def test_chat_stream_collects_content_only_when_requested(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
    asynchronous: bool,
    cassette: str,
    request_kwargs: ChatRequestKwargs,
    expected_finish_reason: str,
    expected_parts: list[MessagePart],
    with_completion_hook: bool,
) -> None:
    hook = MagicMock(spec=CompletionHook) if with_completion_hook else None
    with (
        instrument(
            instrumentor=OllamaInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="NO_CONTENT",
            completion_hook=hook,
        ),
        vcr.use_cassette(cassette) as recording,
    ):
        chunks: list[ollama.ChatResponse] = []
        if asynchronous:
            async_stream: AsyncCloseableChatStream = await async_client_chat(
                ollama.AsyncClient(host=HOST), stream=True, **request_kwargs
            )
            try:
                while True:
                    try:
                        chunk = await anext(async_stream)
                    except StopAsyncIteration:
                        break
                    chunks.append(chunk)
                    if hook is None:
                        assert getattr(async_stream, "_self_content") == []
                        assert getattr(async_stream, "_self_thinking") == []
                        assert getattr(async_stream, "_self_tool_calls") == []
            finally:
                await async_stream.aclose()
        else:
            sync_stream: CloseableChatStream = client_chat(
                ollama.Client(host=HOST), stream=True, **request_kwargs
            )
            try:
                while True:
                    try:
                        chunk = next(sync_stream)
                    except StopIteration:
                        break
                    chunks.append(chunk)
                    if hook is None:
                        assert getattr(sync_stream, "_self_content") == []
                        assert getattr(sync_stream, "_self_thinking") == []
                        assert getattr(sync_stream, "_self_tool_calls") == []
            finally:
                sync_stream.close()

    assert chunks == [
        ollama.ChatResponse.model_validate_json(line)
        for line in recording.responses[0]["body"]["string"].splitlines()
    ]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        expected_finish_reason,
    )
    assert (
        span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS]
        == chunks[-1].prompt_eval_count
    )
    assert (
        span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS]
        == chunks[-1].eval_count
    )
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_TOOL_DEFINITIONS not in span.attributes
    if hook is not None:
        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        assert kwargs["inputs"] == [
            InputMessage(
                role=message["role"],
                parts=[TextPart(content=message["content"])],
            )
            for message in request_kwargs["messages"]
        ]
        assert kwargs["outputs"] == [
            OutputMessage(role=Role.ASSISTANT.value, parts=expected_parts)
        ]


def test_chat_stream_span_ends_only_after_the_stream_is_drained(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        stream = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        next(iter(stream))
        assert span_exporter.get_finished_spans() == ()
        for _ in stream:
            pass

    assert len(span_exporter.get_finished_spans()) == 1


def test_chat_stream_span_is_not_current_between_reads(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        stream = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        next(iter(stream))
        assert not trace.get_current_span().get_span_context().is_valid
        for _ in stream:
            pass

    assert len(span_exporter.get_finished_spans()) == 1


def test_chat_span_is_current_only_during_the_request(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
    request_span_capture: RequestSpanCapture,
) -> None:
    seen, hook, _ = request_span_capture
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat(
            ollama.Client(host=HOST, event_hooks={"request": [hook]}),
            model=CHAT_MODEL,
            messages=MESSAGES,
        )
        assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert span.context is not None
    assert seen == [span.context.span_id]


def test_chat_stream_request_runs_under_the_chat_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
    request_span_capture: RequestSpanCapture,
) -> None:
    seen, hook, _ = request_span_capture
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        stream = client_chat(
            ollama.Client(host=HOST, event_hooks={"request": [hook]}),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        for _ in stream:
            assert not trace.get_current_span().get_span_context().is_valid

    (span,) = span_exporter.get_finished_spans()
    assert span.context is not None
    assert seen == [span.context.span_id]


def test_chat_stream_closed_after_caller_error_ends_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        stream = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        with pytest.raises(ValueError):
            for _ in stream:
                raise ValueError("boom")
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    # An error raised in the loop body never reaches the stream, so closing
    # it ends the span like any other early close.
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET


def test_chat_stream_records_tool_calls(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    # The tool call arrives in a chunk before the final one, and the final
    # chunk reports "stop".
    with vcr.use_cassette("test_chat_stream_records_tool_calls.yaml"):
        chunks = list(
            client_chat(
                ollama.Client(host=HOST),
                model=CHAT_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": "What is the weather in Paris? Use the tool.",
                    }
                ],
                tools=[WEATHER_TOOL],
                options={"temperature": 0},
                stream=True,
            )
        )

    assert not chunks[-1].message.tool_calls
    assert chunks[-1].done_reason == "stop"
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {
            "type": "tool_call",
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }
    ]


@pytest.mark.skipif(
    "think"
    not in inspect.signature(
        cast(Any, cast(HasChatMethod, ollama.Client).chat)
    ).parameters,
    reason="the think parameter is not available on this ollama version",
)
def test_chat_stream_records_reasoning_and_a_length_finish(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_reasoning_and_a_length_finish.yaml"
    ):
        chunks = list(
            client_chat(
                ollama.Client(host=HOST),
                model=REASONING_MODEL,
                messages=[{"role": "user", "content": "What is 17 * 23?"}],
                think=True,
                options={"num_predict": 40},
                stream=True,
            )
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"][0] == {
        "type": "reasoning",
        "content": "".join(chunk.message.thinking or "" for chunk in chunks),
    }


@pytest.mark.parametrize(
    "tool, cassette",
    [
        (WEATHER_TOOL, "test_chat_records_tool_calls.yaml"),
        (get_weather, "test_chat_records_tool_calls_from_a_function.yaml"),
    ],
    ids=["dict", "function"],
)
def test_chat_records_tool_calls(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
    tool: ChatTool,
    cassette: str,
) -> None:
    with vcr.use_cassette(cassette):
        client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Paris? Use the tool.",
                }
            ],
            tools=[tool],
            options={"temperature": 0},
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    (definition,) = get_content_attribute(
        span.attributes, GenAI.GEN_AI_TOOL_DEFINITIONS
    )
    assert definition["name"] == "get_weather"
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"] == [
        {
            "type": "tool_call",
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }
    ]


def test_chat_records_tool_results_in_input_messages(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    }
                }
            ],
        },
        {"role": "tool", "content": "sunny", "tool_name": "get_weather"},
    ]
    with vcr.use_cassette(
        "test_chat_records_tool_results_in_input_messages.yaml"
    ):
        client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=messages,
            tools=[WEATHER_TOOL],
        )

    (span,) = span_exporter.get_finished_spans()
    inputs = _messages(span, GenAI.GEN_AI_INPUT_MESSAGES)
    assert inputs[1]["parts"] == [
        {
            "type": "tool_call",
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }
    ]
    assert inputs[2] == {
        "role": "tool",
        "parts": [{"type": "tool_call_response", "response": "sunny"}],
    }


@pytest.mark.skipif(
    "think"
    not in inspect.signature(
        cast(Any, cast(HasChatMethod, ollama.Client).chat)
    ).parameters,
    reason="the think parameter is not available on this ollama version",
)
def test_chat_records_reasoning_and_a_length_finish(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_records_reasoning_and_a_length_finish.yaml"
    ):
        client_chat(
            ollama.Client(host=HOST),
            model=REASONING_MODEL,
            messages=[{"role": "user", "content": "What is 17 * 23?"}],
            think=True,
            options={"num_predict": 40},
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)
    (output,) = _messages(span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert output["parts"][0]["type"] == "reasoning"
    assert output["parts"][0]["content"]


def test_chat_error_is_recorded_and_reraised(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_error_is_recorded_and_reraised.yaml"):
        with pytest.raises(ollama.ResponseError):
            client_chat(
                ollama.Client(host=HOST),
                model="no-such-model:1b",
                messages=MESSAGES,
            )

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


def test_chat_with_positional_arguments(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat_positional(ollama.Client(host=HOST), CHAT_MODEL, MESSAGES)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_REQUEST_MODEL] == CHAT_MODEL
    assert len(_messages(span, GenAI.GEN_AI_INPUT_MESSAGES)) == 1


def test_chat_with_a_message_generator_sends_every_message(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    def messages() -> Iterator[dict[str, str]]:
        yield from MESSAGES

    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        response = client_chat(
            ollama.Client(host=HOST), model=CHAT_MODEL, messages=messages()
        )

    assert response.message.content
    (span,) = span_exporter.get_finished_spans()
    assert len(_messages(span, GenAI.GEN_AI_INPUT_MESSAGES)) == 1


def test_module_level_chat_is_instrumented(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_module_level_chat_is_instrumented.yaml"):
        module_chat(model=CHAT_MODEL, messages=MESSAGES)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"


def test_negative_num_predict_is_not_recorded_as_max_tokens(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    # -1 means no limit and -2 means fill the context.
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            options={"num_predict": -1},
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert GenAI.GEN_AI_REQUEST_MAX_TOKENS not in span.attributes


@pytest.mark.parametrize(
    "messages, keep_alive, cassette",
    [
        ([], None, "test_chat_model_load_records_no_span.yaml"),
        ([], 0, "test_chat_model_unload_records_no_span.yaml"),
    ],
    ids=["load", "unload"],
)
def test_chat_without_messages_records_no_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
    messages: list[dict[str, str]],
    keep_alive: int | None,
    cassette: str,
) -> None:
    # Ollama only loads or unloads the model for a chat without messages.
    with vcr.use_cassette(cassette):
        response = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=messages,
            keep_alive=keep_alive,
        )

    assert response.done_reason in ("load", "unload")
    assert span_exporter.get_finished_spans() == ()


def test_messages_without_content_are_not_recorded(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "assistant", "content": ""},
        *MESSAGES,
    ]
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat(
            ollama.Client(host=HOST), model=CHAT_MODEL, messages=messages
        )

    (span,) = span_exporter.get_finished_spans()
    roles = [m["role"] for m in _messages(span, GenAI.GEN_AI_INPUT_MESSAGES)]
    assert roles == ["system", "user"]


def test_client_created_before_instrument_is_traced(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    client = ollama.Client(host=HOST)
    instrumentor = OllamaInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
            client_chat(client, model=CHAT_MODEL, messages=MESSAGES)
    finally:
        instrumentor.uninstrument()

    assert len(span_exporter.get_finished_spans()) == 1


def test_chat_with_message_objects(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_a_chat_span.yaml"):
        client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=(ollama.Message(role="user", content="Hi"),),
        )

    (span,) = span_exporter.get_finished_spans()
    assert _messages(span, GenAI.GEN_AI_INPUT_MESSAGES)[0]["parts"] == [
        {"type": "text", "content": "Hi"}
    ]


def test_chat_with_a_tool_generator_sends_every_tool(
    instrument_with_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette("test_chat_records_tool_calls.yaml"):
        response = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Paris? Use the tool.",
                }
            ],
            tools=(tool for tool in [WEATHER_TOOL]),
            options={"temperature": 0},
        )

    assert response.message.tool_calls
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert (
        len(
            get_content_attribute(
                span.attributes, GenAI.GEN_AI_TOOL_DEFINITIONS
            )
        )
        == 1
    )


def test_chat_stream_error_is_recorded(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    # With stream=True, Ollama raises on the first read, not on the call.
    with vcr.use_cassette("test_chat_stream_error_is_recorded.yaml"):
        stream = client_chat(
            ollama.Client(host=HOST),
            model="no-such-model:1b",
            messages=MESSAGES,
            stream=True,
        )
        with pytest.raises(ollama.ResponseError):
            list(stream)

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "ollama._types.ResponseError"
    )


def test_abandoned_stream_still_ends_its_span(
    instrument_no_content: OllamaInstrumentor,
    span_exporter: InMemorySpanExporter,
    vcr: VcrFixture,
) -> None:
    with vcr.use_cassette(
        "test_chat_stream_records_the_drained_response.yaml"
    ):
        stream = client_chat(
            ollama.Client(host=HOST),
            model=CHAT_MODEL,
            messages=MESSAGES,
            stream=True,
        )
        next(iter(stream))
        del stream
        gc.collect()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"
