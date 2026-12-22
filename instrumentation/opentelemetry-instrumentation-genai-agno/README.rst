OpenTelemetry Agno Instrumentation
==================================

|pypi|

.. |pypi| image:: https://badge.fury.io/py/opentelemetry-instrumentation-genai-agno.svg
   :target: https://pypi.org/project/opentelemetry-instrumentation-genai-agno/

This library provides OpenTelemetry instrumentation for `Agno <https://github.com/agno-agi/agno>`_.

Installation
------------

::

    pip install opentelemetry-instrumentation-genai-agno

Usage
-----

.. code-block:: python

    from opentelemetry.instrumentation.genai.agno import AgnoInstrumentor

    # Instrument Agno
    AgnoInstrumentor().instrument()

Supported Operations
--------------------

The instrumentation automatically traces:

* ``Agent.run``, ``Agent.arun``, ``Agent.continue_run``, and ``Agent.acontinue_run``
* ``Team.run``, ``Team.arun``, ``Team.continue_run``, and ``Team.acontinue_run``
* ``Workflow.run``, ``Workflow.arun`` (including background executions), ``Workflow.continue_run``, and ``Workflow.acontinue_run``
* ``FunctionCall.execute`` and ``FunctionCall.aexecute``
* ``Knowledge.search`` and ``Knowledge.asearch``
* ``Embedder.get_embedding``, ``Embedder.get_embedding_and_usage``, ``Embedder.async_get_embedding``, and ``Embedder.async_get_embedding_and_usage``
* ``Model.response``, ``Model.aresponse``, ``Model.response_stream``, and ``Model.aresponse_stream`` emitting GenAI ``chat`` spans

Agent token usage
-----------------

Agent and Team invocation spans record the input and output token totals
reported by Agno. Input totals include cached input tokens. A continuation
reports only usage added by that continuation when its starting counters are
observable; a cumulative total is not reported as fresh usage. For streaming
runs, enable Agno's ``stream_events=True`` so completion events expose usage.
Usage is omitted when Agno does not expose it or when identical model
identifiers prevent the instrumentation from determining the accounting schema.

Configuration
-------------

Capture Message Content
***********************

By default, prompts and completions are not captured. To capture message content, set the
environment variable ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` to one of
``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, or ``SPAN_AND_EVENT``:

::

    export OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_AND_EVENT

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    AgnoInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT,
    )

References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `OpenTelemetry GenAI semantic conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_
* `Agno Documentation <https://docs.agno.com/>`_
* `Agno GitHub Repository <https://github.com/agno-agi/agno>`_
