OpenTelemetry LangChain RAG Example (Spanish)
==============================================

This example runs a small Spanish-language retrieval-augmented generation
(RAG) pipeline over a synthetic regulatory corpus. A deterministic in-memory
retriever ranks passages by term overlap (no embeddings or network) and a
scripted chat model produces a cited answer, so the example runs offline
without API keys. The OpenTelemetry LangChain instrumentation records a
retrieval span with the document IDs and scores and a chat span for the
answer.

Setup
-----

::

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Run
---

::

    python main.py

The script prints the exported spans and then the question and scripted
answer. Content capture is enabled in the example (``SPAN_ONLY``), so the
retrieval span includes the query and each document's ID and score, and the
chat span includes the prompt and answer. The scripted model reports
placeholder token usage and a ``stop`` finish reason; no provider call is
made.

Expected output
---------------

The span JSON is printed in full; the relevant fields look like this:

::

    {
      "name": "retrieval",
      ...
      "attributes": {
        "gen_ai.operation.name": "retrieval",
        "gen_ai.retrieval.query.text": "¿Cuál es el plazo máximo ...?",
        "gen_ai.retrieval.documents": [
          {"id": "D1", "score": 0.875},
          {"id": "D4", "score": 0.25}
        ]
      }
    }

    {
      "name": "chat scripted-spanish-rag-model",
      ...
      "attributes": {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "unknown",
        "gen_ai.request.model": "scripted-spanish-rag-model",
        "gen_ai.response.finish_reasons": ["stop"],
        "gen_ai.usage.input_tokens": 128,
        "gen_ai.usage.output_tokens": 24
      }
    }

    Pregunta: ¿Cuál es el plazo máximo para resolver una solicitud de habilitación de comercios y qué formulario se presenta?
    Respuesta: La solicitud se presenta con el formulario F-01 y se resuelve en un plazo máximo de diez (10) días hábiles [D1].

Tests
-----

The example is exercised by the package test suite, including content capture
on and off:

::

    pytest instrumentation/opentelemetry-instrumentation-genai-langchain/tests/test_rag_example.py

To use a real model, replace ``ScriptedChatModel`` with any LangChain chat
model and install its provider package (for example ``langchain-openai`` with
``ChatOpenAI`` and an API key). The scripted answer is fixed for the demo
question, so a free-form question needs a real model.
