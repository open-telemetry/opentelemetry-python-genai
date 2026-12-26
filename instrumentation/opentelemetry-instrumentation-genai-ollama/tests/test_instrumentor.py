# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the OllamaInstrumentor lifecycle."""

from __future__ import annotations

from typing import cast

import ollama

from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider

from .conftest import HasChatMethod


def test_instrumentation_dependencies() -> None:
    assert OllamaInstrumentor().instrumentation_dependencies() == (
        "ollama >= 0.4.0, < 1",
    )


def test_uninstrument_restores_clients_and_module_functions(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> None:
    client_holder = cast(HasChatMethod, ollama.Client)
    async_client_holder = cast(HasChatMethod, ollama.AsyncClient)
    module_holder = cast(HasChatMethod, ollama)

    originals: dict[str, object] = {
        "Client.chat": client_holder.chat,
        "Client.embed": ollama.Client.embed,
        "AsyncClient.chat": async_client_holder.chat,
        "AsyncClient.embed": ollama.AsyncClient.embed,
    }
    module_chat: object = module_holder.chat
    module_embed: object = ollama.embed
    instrumentor = OllamaInstrumentor()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        assert client_holder.chat is not originals["Client.chat"]
        assert ollama.AsyncClient.embed is not originals["AsyncClient.embed"]
        assert module_holder.chat is not module_chat
        assert ollama.embed is not module_embed
    finally:
        instrumentor.uninstrument()

    assert client_holder.chat is originals["Client.chat"]
    assert ollama.Client.embed is originals["Client.embed"]
    assert async_client_holder.chat is originals["AsyncClient.chat"]
    assert ollama.AsyncClient.embed is originals["AsyncClient.embed"]
    assert module_holder.chat is module_chat
    assert ollama.embed is module_embed
