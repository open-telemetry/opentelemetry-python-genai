# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Spanish-language RAG example with offline LangChain components.

A small synthetic regulatory corpus is ranked by a deterministic in-memory
retriever and the retrieved passages are passed to a scripted chat model.
No API keys or network access are required. The OpenTelemetry LangChain
instrumentation records a retrieval span and a chat span for the run.
"""

from __future__ import annotations

import re
import unicodedata

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.base import LangSmithParams
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough

from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.util.genai.types import ContentCapturingMode

QUESTION = (
    "¿Cuál es el plazo máximo para resolver una solicitud de habilitación "
    "de comercios y qué formulario se presenta?"
)

# Synthetic corpus: these documents are not real regulations.
CORPUS: list[Document] = [
    Document(
        id="D1",
        page_content=(
            "Ordenanza sintética 100/2026, artículo 4: la solicitud de "
            "habilitación de comercios se presenta con el formulario F-01 y "
            "una declaración jurada de superficie. La autoridad debe "
            "resolverla en un plazo máximo de diez (10) días hábiles."
        ),
        metadata={"title": "Habilitación de comercios: presentación y plazo"},
    ),
    Document(
        id="D2",
        page_content=(
            "Decreto sintético 45/2026, artículo 2: están exentas del pago de "
            "la tasa las cooperativas de trabajo registradas. La exención se "
            "solicita por escrito antes del vencimiento."
        ),
        metadata={"title": "Exenciones de la tasa"},
    ),
    Document(
        id="D3",
        page_content=(
            "Resolución sintética 12/2026, artículo 7: los plazos pueden "
            "prorrogarse por única vez por cinco (5) días hábiles cuando el "
            "expediente necesita un informe técnico."
        ),
        metadata={"title": "Prórrogas de plazos"},
    ),
    Document(
        id="D4",
        page_content=(
            "Comunicación sintética 3/2026: contra la resolución que deniega "
            "la habilitación de comercios puede interponerse un recurso de "
            "reconsideración dentro de los cinco (5) días hábiles."
        ),
        metadata={"title": "Recurso de reconsideración"},
    ),
]

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sos un asistente que contesta en español usando solo el contexto "
            "recuperado. Citá los identificadores de documento entre "
            "corchetes, por ejemplo [D1]. Si el contexto no alcanza, respondé "
            "que no hay evidencia suficiente.",
        ),
        ("human", "Contexto:\n{context}\n\nPregunta: {question}"),
    ]
)

_STOPWORDS = frozenset(
    {
        "con",
        "cual",
        "cuando",
        "del",
        "donde",
        "el",
        "ella",
        "en",
        "es",
        "esta",
        "este",
        "la",
        "las",
        "lo",
        "los",
        "mas",
        "para",
        "por",
        "que",
        "se",
        "sin",
        "sus",
        "un",
        "una",
        "uno",
        "y",
    }
)


def _terms(text: str) -> set[str]:
    ascii_text = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(
        character
        for character in ascii_text
        if not unicodedata.combining(character)
    )
    return {
        term
        for term in re.findall(r"[a-z0-9]+", ascii_text)
        if len(term) > 2 and term not in _STOPWORDS
    }


class InMemoryRegulationRetriever(BaseRetriever):
    """Rank documents by query-term overlap without embeddings or network."""

    documents: list[Document]
    top_k: int = 2

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        query_terms = _terms(query)
        if not query_terms:
            return []
        scored: list[tuple[float, Document]] = []
        for document in self.documents:
            title = str(document.metadata.get("title", ""))
            matched = query_terms & _terms(f"{title} {document.page_content}")
            if not matched:
                continue
            score = round(len(matched) / len(query_terms), 4)
            scored.append(
                (
                    score,
                    Document(
                        id=document.id,
                        page_content=document.page_content,
                        metadata={**document.metadata, "score": score},
                    ),
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1].id or ""))
        return [document for _, document in scored[: self.top_k]]


class ScriptedChatModel(FakeMessagesListChatModel):
    """Deterministic chat model that returns a scripted answer offline."""

    model_name: str = "scripted-spanish-rag-model"

    def _get_ls_params(self, **_: object) -> LangSmithParams:
        return LangSmithParams(
            ls_provider="unknown",
            ls_model_name=self.model_name,
            ls_model_type="chat",
        )


def format_context(documents: list[Document]) -> str:
    if not documents:
        return "Sin contexto recuperado."
    return "\n\n".join(
        f"[{document.id}] {document.page_content}" for document in documents
    )


def build_chain(
    retriever: BaseRetriever, model: BaseChatModel
) -> Runnable[str, str]:
    return (
        {
            "context": retriever | format_context,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | model
        | StrOutputParser()
    )


def build_scripted_model() -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            AIMessage(
                content=(
                    "La solicitud se presenta con el formulario F-01 y se "
                    "resuelve en un plazo máximo de diez (10) días hábiles "
                    "[D1]."
                ),
                response_metadata={"finish_reason": "stop"},
                # Scripted placeholder usage; no provider call is made.
                usage_metadata={
                    "input_tokens": 128,
                    "output_tokens": 24,
                    "total_tokens": 152,
                },
            )
        ]
    )


def main() -> None:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(ConsoleSpanExporter())
    )
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
    )
    try:
        retriever = InMemoryRegulationRetriever(documents=CORPUS, top_k=2)
        chain = build_chain(retriever, build_scripted_model())
        answer = chain.invoke(QUESTION)
    finally:
        instrumentor.uninstrument()

    print(f"\nPregunta: {QUESTION}")
    print(f"Respuesta: {answer}")


if __name__ == "__main__":
    main()
