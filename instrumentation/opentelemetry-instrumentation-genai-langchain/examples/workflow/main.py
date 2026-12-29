# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""
LangGraph StateGraph example with two LLM nodes.

Graph topology:

  START → researcher → summariser → END

Steps:
  1. *researcher*  – retrieves context and gathers factual background.
  2. *summariser*  – condenses the researcher's output into a concise answer.

OpenTelemetry LangChain instrumentation traces the retrieval call and both LLM
calls.
"""

from typing import Annotated, TypedDict

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from opentelemetry import logs, metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
    OTLPLogExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
    OTLPMetricExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

# Configure tracing
trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter())
)

# Configure logging
logs.set_logger_provider(LoggerProvider())
logs.get_logger_provider().add_log_record_processor(
    BatchLogRecordProcessor(OTLPLogExporter())
)

# Configure metrics
metrics.set_meter_provider(
    MeterProvider(
        metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())]
    )
)


class GraphState(TypedDict):
    """State shared across all graph nodes."""

    messages: Annotated[list, add_messages]
    research: str


class InMemoryRetriever(BaseRetriever):
    """Minimal retriever returning fixed documents with relevance scores."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [
            Document(
                id="doc-1",
                page_content="Paris is the capital of France.",
                metadata={"score": 0.95},
            ),
        ]


def build_graph(llm: ChatOpenAI, retriever: BaseRetriever):
    """Build a StateGraph with a researcher node and a summariser node."""

    def researcher(state: GraphState) -> dict:
        """Retrieve context and gather factual background on the question."""
        question = state["messages"][-1].content
        # The retrieval call emits its own span. Enable content capture
        # (OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY) to record the
        # query and document IDs/scores on it.
        context = "\n\n".join(
            document.page_content for document in retriever.invoke(question)
        )
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are a research assistant. Use the context to provide 2-3 factual sentences."
                ),
                HumanMessage(
                    content=f"Context:\n{context}\n\nQuestion: {question}"
                ),
            ]
        )
        return {
            "research": response.content,
            "messages": [response],
        }

    def summariser(state: GraphState) -> dict:
        """Condense the researcher's output into one concise sentence."""
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are an expert summariser. Condense the text below into one clear sentence."
                ),
                HumanMessage(content=state["research"]),
            ]
        )
        return {"messages": [response]}

    builder = StateGraph(GraphState)
    builder.add_node("researcher", researcher)
    builder.add_node("summariser", summariser)

    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "summariser")
    builder.add_edge("summariser", END)

    return builder.compile()


def main():
    LangChainInstrumentor().instrument()

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.1,
        max_tokens=200,
        seed=42,
    )

    graph = build_graph(llm, InMemoryRetriever())

    question = "What is the capital of France?"
    print(f"Question: {question}\n")

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=question)],
            "research": "",
        }
    )

    print("Research output:")
    print(f"  {result['research']}\n")

    print("Final summary:")
    print(f"  {result['messages'][-1].content}")

    LangChainInstrumentor().uninstrument()


if __name__ == "__main__":
    main()
