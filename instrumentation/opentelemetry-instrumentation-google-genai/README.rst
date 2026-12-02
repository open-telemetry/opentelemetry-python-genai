OpenTelemetry Google GenAI SDK Instrumentation
==============================================

|pypi|

.. |pypi| image:: https://badge.fury.io/py/opentelemetry-instrumentation-google-genai.svg
   :target: https://pypi.org/project/opentelemetry-instrumentation-google-genai/

This library adds instrumentation to the `Google GenAI SDK library <https://pypi.org/project/google-genai/>`_
to emit telemetry data following `Semantic Conventions for GenAI systems <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_.
It adds trace spans for GenAI operations, events/logs for recording prompts/responses, and emits metrics that describe the
GenAI operations in aggregate.


Experimental
------------

The ``interactions`` and ``embed_content`` methods are newly instrumented and may contain issues.
Please treat the telemetry produced by these methods as experimental.

The ``interactions`` API currently does not support automatic function calling, so no ``execute_tool`` spans
are generated.

``interactions.create`` emits a ``chat`` span for model calls and an ``invoke_agent`` span for agent calls.

``interactions.get`` emits a ``fetch_response`` span. A fetch performs no inference, so the token
counts carried by the fetched interaction describe its original generation and are not recorded.

``with_raw_response.create`` and ``with_streaming_response.create`` emit request-only spans.
Reading or parsing the returned response does not add response attributes, output content or
token usage to those spans.

An ``interactions.create`` call that the SDK automatically continues across several requests emits
one span. Its token counts are summed across those requests, so ``gen_ai.usage.input_tokens``
includes the prompt re-sent with each one.

Installation
------------

If your application is already instrumented with OpenTelemetry, add this
package to your requirements.
::

    pip install opentelemetry-instrumentation-google-genai

If you don't have a Google GenAI SDK application, yet, try our `examples <examples>`_.

Check out `zero-code example <examples/zero-code>`_ for a quick start.


Usage
-----

This section describes how to set up Google GenAI SDK instrumentation if you're setting OpenTelemetry up manually.
Check out the `manual example <examples/manual>`_ for more details.


Instrumenting all clients
*************************

When using the instrumentor, all clients will automatically trace GenAI ``generate_content``, ``embed_content``, ``interactions.create`` and ``interactions.get`` operations.
You can also optionally capture prompts and responses as log events.

Make sure to configure OpenTelemetry tracing, logging, and metrics to capture all telemetry emitted by the instrumentation.

.. code-block:: python

    from opentelemetry.instrumentation.google_genai import GoogleGenAiSdkInstrumentor
    from google.genai import Client

    GoogleGenAiSdkInstrumentor().instrument()

    client = Client()
    response = client.models.generate_content(
        model="gemini-1.5-flash-002",
        contents="Write a short poem on OpenTelemetry."
    )


Limitations
***********

When using the Google GenAI SDK with automatic function calling enabled for ``generate_content``,
the OpenTelemetry instrumentation creates an ``execute_tool`` span for each tool call the SDK executes,
these spans are nested under the ``generate_content`` span.

Only tool calls that the SDK executes are traced, if you disable the automatic function calling and instead
do the function calling in your application, our instrumentation cannot trace them.


Enabling message content
************************

Message content is not captured by default. To capture message content set the environment variable
``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`` to one of ``NO_CONTENT``, ``SPAN_AND_EVENT``, ``SPAN_ONLY``, ``EVENT_ONLY``.
This controls whether the following content is captured on spans and/or events:

- Input messages to the LLM.
- Output messages from the LLM.
- System Instructions
- The result of tool calls and the tool call parameters (other tool call details and tool definitions are always captured).

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    GoogleGenAiSdkInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT,
    )


Configuration recording
***********************

The instrumentation can optionally record ``GenerateContentConfig`` parameters
as span and event attributes under the ``gcp.gen_ai.operation.config.*`` namespace.

By default, no config fields are recorded. You can control which fields are
captured using the following environment variables:

* ``OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_INCLUDES`` — A comma-separated
  list of config field names to include in the span attributes. For example:

  .. code-block:: bash

      export OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_INCLUDES=temperature,max_output_tokens

* ``OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_EXCLUDES`` — A comma-separated
  list of config field names to exclude from the span attributes:

  .. code-block:: bash

      export OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_EXCLUDES=stop_sequences

If both variables are set, the includes list is applied first, then the
excludes list filters the result further.


Adding extra attributes
***********************

Callers can attach extra attributes to the ``generate_content`` telemetry by
putting them on the OpenTelemetry ``context``.
Two public context keys are exported from
``opentelemetry.instrumentation.google_genai``:

* ``GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY`` — attributes recorded on
  both the ``generate_content`` span and the
  ``gen_ai.client.inference.operation.details`` event. They are not recorded on
  metrics.
* ``GENERATE_CONTENT_EVENT_ONLY_EXTRA_ATTRIBUTES_CONTEXT_KEY`` — attributes
  recorded only on the ``gen_ai.client.inference.operation.details`` event.
  They never appear on the span or on metrics. When the same attribute key is
  set through both channels, the event-only value wins on the event.

Attach the dictionary for the duration of the call using
``opentelemetry.context.attach`` / ``opentelemetry.context.detach``. The
instrumentation reads the value once per call; sync, async, streamed and
non-streamed variants are all covered:

.. code-block:: python

    from opentelemetry import context as context_api
    from opentelemetry.instrumentation.google_genai import (
        GENERATE_CONTENT_EVENT_ONLY_EXTRA_ATTRIBUTES_CONTEXT_KEY,
    )

    token = context_api.attach(
        context_api.set_value(
            GENERATE_CONTENT_EVENT_ONLY_EXTRA_ATTRIBUTES_CONTEXT_KEY,
            {"my.event.attribute": "value"},
        )
    )
    try:
        client.models.generate_content(
            model="gemini-1.5-flash-002",
            contents="Write a short poem on OpenTelemetry.",
        )
    finally:
        context_api.detach(token)


Uninstrument
************

To uninstrument clients, call the uninstrument method:

.. code-block:: python

    from opentelemetry.instrumentation.google_genai import GoogleGenAiSdkInstrumentor

    GoogleGenAiSdkInstrumentor().instrument()
    # ...

    # Uninstrument all clients
    GoogleGenAiSdkInstrumentor().uninstrument()


References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `OpenTelemetry GenAI semantic conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_
* `Google Gen AI SDK (Python) <https://github.com/googleapis/python-genai>`_
* `Google Gen AI SDK Documentation <https://ai.google.dev/gemini-api/docs/sdks>`_
* `Using Vertex AI with Google Gen AI SDK <https://cloud.google.com/vertex-ai/generative-ai/docs/sdks/overview>`_
