# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Test configuration and fixtures for the Ollama instrumentation.

The cassettes were recorded against a local Ollama server. To re-record one,
delete it, start ``ollama serve`` with the model the test uses pulled, and run
the test with ``--vcr-record=once``.
"""
# pylint: disable=redefined-outer-name

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, Literal, Protocol, cast, overload

import ollama
import pytest

from opentelemetry import trace
from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.instrumentor import instrument

pytest_plugins = [
    "opentelemetry.test_util_genai.fixtures",
    "opentelemetry.test_util_genai.vcr",
]

HOST = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:0.5b"
REASONING_MODEL = "deepseek-r1:1.5b"
EMBEDDING_MODEL = "nomic-embed-text"

RequestSpanCapture = tuple[
    list[int],
    Callable[[Any], None],
    Callable[[Any], Awaitable[None]],
]


class CloseableChatStream(Iterator[ollama.ChatResponse], Protocol):
    """Instrumented sync chat stream exposing ``close()``."""

    def close(self) -> None: ...


class AsyncCloseableChatStream(AsyncIterator[ollama.ChatResponse], Protocol):
    """Instrumented async chat stream exposing ``aclose()``."""

    async def aclose(self) -> None: ...


@overload
def client_chat(
    client: ollama.Client,
    *args: Any,
    stream: Literal[True],
    **kwargs: Any,
) -> CloseableChatStream: ...


@overload
def client_chat(
    client: ollama.Client,
    *args: Any,
    stream: Literal[False] = False,
    **kwargs: Any,
) -> ollama.ChatResponse: ...


def client_chat(
    client: ollama.Client,
    *args: Any,
    **kwargs: Any,
) -> ollama.ChatResponse | CloseableChatStream:
    """Invoke ``client.chat`` without inheriting ollama's untyped ``Callable`` tool stub."""
    chat_fn = cast(Callable[..., Any], getattr(client, "chat"))
    return cast(
        "ollama.ChatResponse | CloseableChatStream",
        chat_fn(*args, **kwargs),
    )


@overload
async def async_client_chat(
    client: ollama.AsyncClient,
    *args: Any,
    stream: Literal[True],
    **kwargs: Any,
) -> AsyncCloseableChatStream: ...


@overload
async def async_client_chat(
    client: ollama.AsyncClient,
    *args: Any,
    stream: Literal[False] = False,
    **kwargs: Any,
) -> ollama.ChatResponse: ...


async def async_client_chat(
    client: ollama.AsyncClient,
    *args: Any,
    **kwargs: Any,
) -> ollama.ChatResponse | AsyncCloseableChatStream:
    """Invoke ``client.chat`` on an async client with strict return types."""
    chat_fn = cast(Callable[..., Awaitable[Any]], getattr(client, "chat"))
    return cast(
        "ollama.ChatResponse | AsyncCloseableChatStream",
        await chat_fn(*args, **kwargs),
    )


def module_chat(*args: Any, **kwargs: Any) -> ollama.ChatResponse:
    """Invoke module-level ``ollama.chat`` without untyped tool stub errors."""
    chat_fn = cast(Callable[..., ollama.ChatResponse], getattr(ollama, "chat"))
    return chat_fn(*args, **kwargs)


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, Any]:
    return {
        "filter_headers": [("user-agent", "ollama-python")],
        "decode_compressed_response": True,
    }


@pytest.fixture
def instrument_no_content(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> Iterator[OllamaInstrumentor]:
    with instrument(
        OllamaInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
    ) as instrumentor:
        yield cast(OllamaInstrumentor, instrumentor)


@pytest.fixture
def instrument_with_content(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> Iterator[OllamaInstrumentor]:
    with instrument(
        OllamaInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ) as instrumentor:
        yield cast(OllamaInstrumentor, instrumentor)


@pytest.fixture
def request_span_capture() -> RequestSpanCapture:
    """Span ids current when each HTTP request is sent, plus sync and async
    ``event_hooks`` that record them."""
    seen: list[int] = []

    def hook(_request: Any) -> None:
        seen.append(trace.get_current_span().get_span_context().span_id)

    async def async_hook(_request: Any) -> None:
        hook(_request)

    return seen, hook, async_hook
