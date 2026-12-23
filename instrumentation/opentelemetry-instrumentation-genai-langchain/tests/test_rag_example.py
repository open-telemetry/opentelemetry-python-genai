# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Spanish-language RAG example."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.util.genai.types import ContentCapturingMode

_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "rag" / "main.py"
)


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rag_example", _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXAMPLE = _load_example()


def _span_by_name(spans: tuple[ReadableSpan, ...], name: str) -> ReadableSpan:
    matches = [span for span in spans if span.name == name]
    assert len(matches) == 1
    return matches[0]


def test_retriever_ranks_matching_passages() -> None:
    retriever = EXAMPLE.InMemoryRegulationRetriever(
        documents=EXAMPLE.CORPUS, top_k=2
    )

    results = retriever.invoke(EXAMPLE.QUESTION)

    assert [document.id for document in results] == ["D1", "D4"]
    scores = [document.metadata["score"] for document in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    assert retriever.invoke("zzzz") == []


def test_rag_chain_emits_retrieval_and_chat_spans(
    instrument_langchain: None,
    span_exporter: InMemorySpanExporter,
    content_capture: ContentCapturingMode,
) -> None:
    retriever = EXAMPLE.InMemoryRegulationRetriever(
        documents=EXAMPLE.CORPUS, top_k=2
    )
    chain = EXAMPLE.build_chain(retriever, EXAMPLE.build_scripted_model())

    answer = chain.invoke(EXAMPLE.QUESTION)

    assert "formulario F-01" in answer
    assert "[D1]" in answer

    spans = span_exporter.get_finished_spans()
    retrieval = _span_by_name(spans, "retrieval")
    attrs = retrieval.attributes
    assert attrs is not None
    assert attrs[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "retrieval"
    capturing = content_capture in (
        ContentCapturingMode.SPAN_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    )
    if capturing:
        assert (
            attrs[gen_ai_attributes.GEN_AI_RETRIEVAL_QUERY_TEXT]
            == EXAMPLE.QUESTION
        )
        documents = list(attrs[gen_ai_attributes.GEN_AI_RETRIEVAL_DOCUMENTS])
        assert [document["id"] for document in documents] == [
            "D1",
            "D4",
        ]
        assert all(document["score"] > 0 for document in documents)
    else:
        assert gen_ai_attributes.GEN_AI_RETRIEVAL_QUERY_TEXT not in attrs
        assert gen_ai_attributes.GEN_AI_RETRIEVAL_DOCUMENTS not in attrs

    chat = _span_by_name(spans, "chat scripted-spanish-rag-model")
    chat_attrs = chat.attributes
    assert chat_attrs is not None
    assert chat_attrs[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "chat"
    assert chat_attrs[gen_ai_attributes.GEN_AI_PROVIDER_NAME] == "unknown"
    assert (
        chat_attrs[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
        == "scripted-spanish-rag-model"
    )
    assert chat_attrs[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert chat_attrs[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 128
    assert chat_attrs[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 24
    if capturing:
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES in chat_attrs
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES in chat_attrs
        inputs = chat_attrs[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]
        assert [message["role"] for message in inputs] == [
            "system",
            "user",
        ]
        prompt_text = inputs[1]["parts"][0]["content"]
        documents_by_id = {
            document.id: document for document in EXAMPLE.CORPUS
        }
        expected_context = EXAMPLE.format_context(
            [documents_by_id["D1"], documents_by_id["D4"]]
        )
        assert expected_context in prompt_text
        assert EXAMPLE.QUESTION in prompt_text
        assert "[D2]" not in prompt_text
        assert "[D3]" not in prompt_text
    else:
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in chat_attrs
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in chat_attrs
