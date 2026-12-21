# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Spanish-language RAG example."""

from __future__ import annotations

from main import (
    CORPUS,
    QUESTION,
    InMemoryRegulationRetriever,
    build_chain,
    build_scripted_model,
)

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.util.genai.types import ContentCapturingMode


def _run_chain(content_capturing_mode: ContentCapturingMode | None) -> tuple:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = LangChainInstrumentor()
    kwargs = {}
    if content_capturing_mode is not None:
        kwargs["content_capturing_mode"] = content_capturing_mode
    instrumentor.instrument(tracer_provider=tracer_provider, **kwargs)
    try:
        retriever = InMemoryRegulationRetriever(documents=CORPUS, top_k=2)
        chain = build_chain(retriever, build_scripted_model())
        answer = chain.invoke(QUESTION)
    finally:
        instrumentor.uninstrument()
    return answer, exporter.get_finished_spans()


def _span_by_name(spans, name: str):
    matches = [span for span in spans if span.name == name]
    assert len(matches) == 1
    return matches[0]


def test_retriever_ranks_matching_passages():
    retriever = InMemoryRegulationRetriever(documents=CORPUS, top_k=2)

    results = retriever.invoke(QUESTION)

    assert [document.id for document in results] == ["D1", "D4"]
    scores = [document.metadata["score"] for document in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    assert retriever.invoke("zzzz") == []


def test_rag_chain_emits_retrieval_and_chat_spans():
    answer, spans = _run_chain(ContentCapturingMode.SPAN_ONLY)

    assert "formulario F-01" in answer
    assert "[D1]" in answer

    retrieval = _span_by_name(spans, "retrieval")
    assert retrieval.attributes["gen_ai.operation.name"] == "retrieval"
    assert (
        retrieval.attributes["gen_ai.provider.name"]
        == "InMemoryRegulationRetriever"
    )
    assert retrieval.attributes["gen_ai.retrieval.query.text"] == QUESTION
    documents = list(retrieval.attributes["gen_ai.retrieval.documents"])
    assert [document["id"] for document in documents] == ["D1", "D4"]
    assert all(document["score"] > 0 for document in documents)

    chat = _span_by_name(spans, "chat scripted-spanish-rag-model")
    assert chat.attributes["gen_ai.operation.name"] == "chat"
    assert (
        chat.attributes["gen_ai.request.model"] == "scripted-spanish-rag-model"
    )
    assert chat.parent.span_id == retrieval.parent.span_id


def test_rag_chain_without_content_capture_omits_content():
    _answer, spans = _run_chain(None)

    retrieval = _span_by_name(spans, "retrieval")
    assert retrieval.attributes["gen_ai.operation.name"] == "retrieval"
    assert "gen_ai.retrieval.query.text" not in retrieval.attributes
    assert "gen_ai.retrieval.documents" not in retrieval.attributes

    chat = _span_by_name(spans, "chat scripted-spanish-rag-model")
    assert "gen_ai.input.messages" not in chat.attributes
    assert "gen_ai.output.messages" not in chat.attributes
