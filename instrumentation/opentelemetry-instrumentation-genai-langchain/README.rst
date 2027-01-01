OpenTelemetry LangChain Instrumentation
=======================================

|pypi|

.. |pypi| image:: https://badge.fury.io/py/opentelemetry-instrumentation-genai-langchain.svg
   :target: https://pypi.org/project/opentelemetry-instrumentation-genai-langchain/

This library traces `LangChain <https://pypi.org/project/langchain/>`_ and
`LangGraph`_ applications. It hooks into
LangChain's callback manager to emit spans that mirror the structure of your
application:

* **Workflow spans** for a graph or chain run — for example an invocation of a
  LangGraph ``StateGraph`` — capturing the overall input and output of the run.
* **Agent spans** for agent invocations nested inside a workflow, including the
  agent name, id, description, and conversation/session id when available.
* **Inference spans** for model calls: ``chat`` for chat models and
  ``text_completion`` for text-completion LLMs such as
  ``langchain_openai.OpenAI``.
* **Tool spans** for tool calls made during a run, recording
  ``gen_ai.conversation.id`` from runnable metadata (``thread_id``,
  ``session_id``, or ``conversation_id``) when provided and otherwise
  inheriting it from the enclosing workflow or agent context.
* **Retrieval spans** for retriever invocations, capturing the query and retrieved
  document IDs and relevance scores when available.
* **Lifecycle events** for LangGraph durable executions that pause, checkpoint,
  and resume, correlated with the workflow span.

The spans nest to reflect the graph, so a single graph invocation produces a
workflow span with the agent, tool, and model calls it triggered as children.

Installation
------------

::

    pip install opentelemetry-instrumentation-genai-langchain

LangGraph is optional. Graph node boundaries are instrumented from LangGraph
0.3.18 on; an older LangGraph still runs, with a warning that context is not
propagated across its nodes.

See the `examples <examples>`_ directory for runnable ``workflow``, ``agent``,
``tools``, and ``zero-code`` scenarios.

Usage
-----

Call ``LangChainInstrumentor().instrument()`` once during startup, then build
and invoke your graph as usual. The example below traces a simple two-node
LangGraph ``StateGraph`` (``START → researcher → summariser → END``); the
``graph.invoke(...)`` call is recorded as a workflow span with the node model
calls nested underneath.

.. code-block:: python

    from typing import Annotated, TypedDict

    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages

    from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor

    LangChainInstrumentor().instrument()

    llm = ChatOpenAI(model="<your-model>", temperature=0)


    class State(TypedDict):
        messages: Annotated[list, add_messages]
        research: str


    def researcher(state: State) -> dict:
        response = llm.invoke(
            [
                SystemMessage(content="Provide 2-3 factual sentences."),
                HumanMessage(content=state["messages"][-1].content),
            ]
        )
        return {"research": response.content, "messages": [response]}


    def summariser(state: State) -> dict:
        response = llm.invoke(
            [
                SystemMessage(content="Condense the text into one sentence."),
                HumanMessage(content=state["research"]),
            ]
        )
        return {"messages": [response]}


    builder = StateGraph(State)
    builder.add_node("researcher", researcher)
    builder.add_node("summariser", summariser)
    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "summariser")
    builder.add_edge("summariser", END)
    graph = builder.compile()

    # Recorded as a workflow span with the two node LLM calls nested underneath.
    graph.invoke(
        {
            "messages": [HumanMessage(content="What is the capital of France?")],
            "research": "",
        }
    )

Retrieval Spans and Document Scores
-----------------------------------

When invoking LangChain retrievers (e.g., vectorstores, knowledge bases, or contextual compression retrievers),
retrieval spans are recorded with the query and retrieved document IDs and scores.

When message content capture is enabled (``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY``
or ``SPAN_AND_EVENT``), the retrieved documents are serialized into the
``gen_ai.retrieval.documents`` span attribute using the shared ``RetrievalDocument``
model, as a JSON array of objects with only ``id`` and ``score``.
Document text (previously recorded as ``content``) and metadata are not captured.
Query text capture is unchanged.

When available, relevance and similarity scores are captured in each document object under ``score``:

* **Direct retrieval scores**: extracted from ``metadata["score"]`` (populated by retrievers such as
  ``AmazonKnowledgeBasesRetriever``, ``TavilySearchAPIRetriever``, and vectorstore score-threshold searches).
* **Reranking scores**: extracted from ``metadata["relevance_score"]`` (populated when retrievers are wrapped
  with rerankers via ``ContextualCompressionRetriever``, such as ``CohereRerank``).
* **Duck-typed / custom documents**: extracted from a top-level ``score`` attribute or mapping key.

If a document has no score, or if the score is non-numeric or non-finite (``NaN``, ``Infinity``),
``score`` is recorded as JSON ``null`` to ensure RFC 8259 JSON compliance.
Missing document IDs are also recorded as ``null``.

LangGraph durable executions
----------------------------

When a LangGraph graph pauses on ``interrupt()``, the instrumentation emits a
``gen_ai.agent.paused`` event carrying the interrupt id LangGraph minted and the
checkpoint it paused at. Resuming the graph with ``Command(resume=...)`` emits
``gen_ai.agent.resumed`` naming that same checkpoint. If the graph was compiled
with a checkpointer, every checkpoint the saver persists emits a
``gen_ai.agent.checkpointed`` event; LangGraph writes one checkpoint per
superstep, so these are per-step records. Each one also carries the checkpoint
it extends as ``gen_ai.agent.checkpoint.parent_id``, so a run that replays or
resumes from an earlier checkpoint shows where it branched.

No interrupt payload or graph state is recorded: the events carry only ids
LangGraph itself produced. These event and attribute names are candidate
semantic conventions and may change.

Configuration
-------------

By default, prompts and completions are not captured. To capture message content, set the
environment variable ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` to one of
``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, or ``SPAN_AND_EVENT``.

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    LangChainInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT,
    )

Prompts and completions can instead be uploaded to external storage via a completion hook: set
``OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK=upload`` with
``OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH`` (install the ``upload`` extra:
``pip install opentelemetry-util-genai[upload]``), or pass a custom ``CompletionHook``
programmatically, which takes precedence over the environment variable::

    LangChainInstrumentor().instrument(completion_hook=my_hook)

Known Limitations
-----------------

Custom runnables that override ``invoke`` without starting a run do not
inherit the parent run's context in multi-input ``batch`` or ``abatch`` calls.

References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `LangGraph <https://langchain-ai.github.io/langgraph/>`_
* `OpenTelemetry Python Examples <https://github.com/open-telemetry/opentelemetry-python/tree/main/docs/examples>`_
