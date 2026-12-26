# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Test configuration and fixtures for the Ollama instrumentation.

The cassettes were recorded against a local Ollama server. To re-record one,
delete it, start ``ollama serve`` with the model the test uses pulled, and run
the test with ``--vcr-record=once``.
"""
# pylint: disable=redefined-outer-name

from __future__ import annotations

from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager
from typing import Any, Literal, Protocol, TypedDict, cast, overload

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

ChatMessage = Mapping[str, Any] | ollama.Message
ChatTool = Mapping[str, Any] | ollama.Tool | Callable[..., Any]
ChatFormat = Literal["", "json"] | Mapping[str, Any]
ChatOptions = Mapping[str, Any] | ollama.Options
ChatThink = bool | Literal["low", "medium", "high"]


class _UnsetType:
    pass


_UNSET = _UnsetType()


class VcrResponseBody(TypedDict):
    string: str | bytes


class VcrResponse(TypedDict):
    body: VcrResponseBody


class VcrCassette(Protocol):
    """Minimal typed surface of a VCR cassette context value."""

    @property
    def responses(self) -> Sequence[VcrResponse]: ...


class VcrFixture(Protocol):
    """Minimal typed surface of the ``pytest-vcr`` fixture."""

    def use_cassette(
        self, path: str | None = None, **kwargs: object
    ) -> AbstractContextManager[VcrCassette]: ...


class CloseableChatStream(Protocol):
    """Instrumented sync chat stream exposing ``close()``."""

    def __iter__(self) -> Iterator[ollama.ChatResponse]: ...
    def __next__(self) -> ollama.ChatResponse: ...
    def close(self) -> None: ...


class AsyncCloseableChatStream(Protocol):
    """Instrumented async chat stream exposing ``aclose()``."""

    def __aiter__(self) -> AsyncIterator[ollama.ChatResponse]: ...
    def __anext__(self) -> Awaitable[ollama.ChatResponse]: ...
    async def aclose(self) -> None: ...


class _SyncChatCallable(Protocol):
    def __call__(
        self,
        model: str = ...,
        messages: Iterable[ChatMessage] | None = ...,
        *,
        tools: Iterable[ChatTool] | None = ...,
        stream: bool = ...,
        think: ChatThink | None = ...,
        format: ChatFormat | None = ...,
        options: ChatOptions | None = ...,
        keep_alive: float | str | None = ...,
    ) -> ollama.ChatResponse | CloseableChatStream: ...


class _AsyncChatCallable(Protocol):
    def __call__(
        self,
        model: str = ...,
        messages: Iterable[ChatMessage] | None = ...,
        *,
        tools: Iterable[ChatTool] | None = ...,
        stream: bool = ...,
        think: ChatThink | None = ...,
        format: ChatFormat | None = ...,
        options: ChatOptions | None = ...,
        keep_alive: float | str | None = ...,
    ) -> Awaitable[ollama.ChatResponse | AsyncCloseableChatStream]: ...


class HasChatMethod(Protocol):
    """Typed boundary for ``ollama`` objects whose ``chat`` stub uses bare ``Callable``."""

    chat: object


class _HasSyncChat(Protocol):
    chat: _SyncChatCallable


class _HasAsyncChat(Protocol):
    chat: _AsyncChatCallable


def _build_chat_kwargs(
    *,
    tools: Iterable[ChatTool] | None,
    stream: bool,
    think: ChatThink | None | _UnsetType,
    format: ChatFormat | None,
    options: ChatOptions | None,
    keep_alive: float | str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"stream": stream}
    if tools is not None:
        kwargs["tools"] = tools
    if not isinstance(think, _UnsetType):
        kwargs["think"] = think
    if format is not None:
        kwargs["format"] = format
    if options is not None:
        kwargs["options"] = options
    if keep_alive is not None:
        kwargs["keep_alive"] = keep_alive
    return kwargs


@overload
def client_chat(
    client: ollama.Client,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: Literal[True],
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> CloseableChatStream: ...


@overload
def client_chat(
    client: ollama.Client,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: Literal[False] = False,
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> ollama.ChatResponse: ...


def client_chat(
    client: ollama.Client,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: bool = False,
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> ollama.ChatResponse | CloseableChatStream:
    """Invoke ``client.chat`` with SDK-shaped types at the call boundary."""
    chat_fn = cast(_HasSyncChat, client).chat
    kwargs = _build_chat_kwargs(
        tools=tools,
        stream=stream,
        think=think,
        format=format,
        options=options,
        keep_alive=keep_alive,
    )
    return chat_fn(model=model, messages=messages, **kwargs)


def client_chat_positional(
    client: ollama.Client,
    model: str,
    messages: Iterable[ChatMessage],
) -> ollama.ChatResponse:
    """Invoke ``client.chat`` with positional ``model`` and ``messages``."""
    chat_fn = cast(_HasSyncChat, client).chat
    return cast(ollama.ChatResponse, chat_fn(model, messages))


@overload
async def async_client_chat(
    client: ollama.AsyncClient,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: Literal[True],
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> AsyncCloseableChatStream: ...


@overload
async def async_client_chat(
    client: ollama.AsyncClient,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: Literal[False] = False,
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> ollama.ChatResponse: ...


async def async_client_chat(
    client: ollama.AsyncClient,
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    stream: bool = False,
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> ollama.ChatResponse | AsyncCloseableChatStream:
    """Invoke ``AsyncClient.chat`` with SDK-shaped types at the call boundary."""
    chat_fn = cast(_HasAsyncChat, client).chat
    kwargs = _build_chat_kwargs(
        tools=tools,
        stream=stream,
        think=think,
        format=format,
        options=options,
        keep_alive=keep_alive,
    )
    return await chat_fn(model=model, messages=messages, **kwargs)


def module_chat(
    model: str = "",
    messages: Iterable[ChatMessage] | None = None,
    *,
    tools: Iterable[ChatTool] | None = None,
    think: ChatThink | None | _UnsetType = _UNSET,
    format: ChatFormat | None = None,
    options: ChatOptions | None = None,
    keep_alive: float | str | None = None,
) -> ollama.ChatResponse:
    """Invoke module-level ``ollama.chat`` with SDK-shaped types at the boundary."""
    chat_fn = cast(_HasSyncChat, ollama).chat
    kwargs = _build_chat_kwargs(
        tools=tools,
        stream=False,
        think=think,
        format=format,
        options=options,
        keep_alive=keep_alive,
    )
    return cast(
        ollama.ChatResponse, chat_fn(model=model, messages=messages, **kwargs)
    )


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
