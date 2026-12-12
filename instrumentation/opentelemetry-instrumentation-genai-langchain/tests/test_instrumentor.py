# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage

from opentelemetry.instrumentation import dependencies
from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.util._importlib_metadata import PackageNotFoundError


def test_instrumentation_dependencies() -> None:
    assert LangChainInstrumentor().instrumentation_dependencies() == (
        "langchain-core >= 0.3.49, < 2",
    )


def test_instruments_without_langchain_package(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    installed_version = dependencies.version

    def version_without_langchain(name: str) -> str:
        if name == "langchain":
            raise PackageNotFoundError(name)
        return installed_version(name)

    # Apps built on langchain-core alone (e.g. LangGraph apps) don't install `langchain`.
    monkeypatch.setattr(dependencies, "version", version_without_langchain)
    model = FakeMessagesListChatModel(responses=[AIMessage(content="Hello!")])

    with instrument(
        LangChainInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        model.invoke(
            "Hi", config={"metadata": {"ls_model_name": "test-chat-model"}}
        )

    operations = [
        span.attributes.get(gen_ai_attributes.GEN_AI_OPERATION_NAME)
        for span in span_exporter.get_finished_spans()
    ]
    assert operations == ["chat"]
