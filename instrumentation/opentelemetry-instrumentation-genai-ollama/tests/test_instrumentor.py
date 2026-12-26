# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the OllamaInstrumentor lifecycle."""

from __future__ import annotations

import ollama

from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider


def test_instrumentation_dependencies() -> None:
    assert OllamaInstrumentor().instrumentation_dependencies() == (
        "ollama >= 0.4.0, < 1",
    )


def test_uninstrument_restores_clients_and_module_functions(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> None:
    originals: dict[str, object] = {
        "Client.chat": getattr(ollama.Client, "chat"),
        "Client.embed": getattr(ollama.Client, "embed"),
        "AsyncClient.chat": getattr(ollama.AsyncClient, "chat"),
        "AsyncClient.embed": getattr(ollama.AsyncClient, "embed"),
    }
    module_chat: object = getattr(ollama, "chat")
    module_embed: object = getattr(ollama, "embed")
    instrumentor = OllamaInstrumentor()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        assert getattr(ollama.Client, "chat") is not originals["Client.chat"]
        assert (
            getattr(ollama.AsyncClient, "embed")
            is not originals["AsyncClient.embed"]
        )
        assert getattr(ollama, "chat") is not module_chat
        assert getattr(ollama, "embed") is not module_embed
    finally:
        instrumentor.uninstrument()

    assert getattr(ollama.Client, "chat") is originals["Client.chat"]
    assert getattr(ollama.Client, "embed") is originals["Client.embed"]
    assert getattr(ollama.AsyncClient, "chat") is originals["AsyncClient.chat"]
    assert (
        getattr(ollama.AsyncClient, "embed") is originals["AsyncClient.embed"]
    )
    assert getattr(ollama, "chat") is module_chat
    assert getattr(ollama, "embed") is module_embed
