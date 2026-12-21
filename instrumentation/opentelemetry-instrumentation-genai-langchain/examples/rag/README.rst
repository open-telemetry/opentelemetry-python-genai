OpenTelemetry LangChain RAG Example (Spanish)
==============================================

This example runs a small Spanish-language retrieval-augmented generation
(RAG) pipeline over a synthetic regulatory corpus. It uses a deterministic
in-memory retriever and a scripted chat model, so it runs offline without API
keys. The OpenTelemetry LangChain instrumentation records a retrieval span
with the document IDs and scores and a chat span for the answer.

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
retrieval span includes the query and documents, and the chat span includes
the prompt and answer.

Tests
-----

::

    pip install pytest
    pytest test_example.py

To use a real model, replace ``ScriptedChatModel`` with any LangChain chat
model, for example ``ChatOpenAI``, and ask a question about the corpus.
