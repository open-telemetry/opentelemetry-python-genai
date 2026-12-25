OpenTelemetry CrewAI Instrumentation
====================================

This library instruments `CrewAI <https://github.com/crewAIInc/crewAI>`_ agents
and tools with OpenTelemetry GenAI semantic conventions.

Recorded operations:

- ``invoke_workflow`` for ``Crew`` and ``Flow`` runs started with ``kickoff``,
  ``kickoff_async``, ``akickoff`` or the ``kickoff_for_each`` variants (one
  span per input). A crew run inside a flow step records its own
  ``invoke_workflow`` span under the flow's. The workflow name is the crew or
  flow ``name``, when set.
- ``invoke_agent`` for ``Agent.execute_task``, ``Agent.aexecute_task``,
  ``Agent.kickoff``, ``Agent.kickoff_async`` and ``Agent.akickoff``. This
  covers agents run by a ``Crew``.
- ``execute_tool`` for tools run through native function calling, the ReAct
  executor, or a direct ``run`` / ``arun`` call, including ``@tool``-decorated
  functions.

Model calls are not recorded here: CrewAI makes them through provider SDKs or
LiteLLM. Enable the instrumentation for the provider SDK (for example
``opentelemetry-instrumentation-genai-openai``) to record ``chat`` spans; they
are parented under the ``invoke_agent`` span.

CrewAI's built-in usage telemetry is not changed. See the
`CrewAI telemetry documentation <https://docs.crewai.com/en/telemetry>`_ to
opt out of it.

Installation
------------

::

    pip install opentelemetry-instrumentation-genai-crewai

Usage
-----

::

    from crewai import Agent
    from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor

    CrewAIInstrumentor().instrument()

    agent = Agent(
        role="Researcher",
        goal="Answer questions",
        backstory="You answer questions concisely.",
        llm="gpt-4o-mini",
    )
    agent.kickoff("What is OpenTelemetry?")

Configuration
-------------

By default, prompts and completions are not captured. To capture message content, set the
environment variable ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` to one of
``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, or ``SPAN_AND_EVENT``:

::

    export OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY

Agent and tool spans record content as span attributes only; they emit no
content events, so ``EVENT_ONLY`` captures nothing for this instrumentation.

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    CrewAIInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
    )

Captured content can also be forwarded to external storage with a completion
hook. Set ``OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK=upload`` together with
``OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH``, or pass a hook directly, which
takes precedence over the environment variable:

::

    CrewAIInstrumentor().instrument(completion_hook=my_completion_hook)

Limitations
-----------

- ``Flow.resume`` / ``resume_async`` record no ``invoke_workflow`` span. A run
  restored from a checkpoint is recorded like a new run.
- Agents configured with ``a2a`` and the LangGraph / OpenAI Agents adapters are
  not instrumented.
- ``gen_ai.tool.call.id`` is not recorded for tools run by agents with
  ``planning`` enabled.
- Files attached through ``crewai-files`` are not captured as message content.
- CrewAI releases before 1.15.18 reject multimodal ``Agent.kickoff`` messages.

References
----------

- `OpenTelemetry Generative AI semantic conventions <https://github.com/open-telemetry/semantic-conventions-genai>`_
- `Content capture and completion hook configuration <https://github.com/open-telemetry/opentelemetry-python-genai/tree/main/util/opentelemetry-util-genai>`_
