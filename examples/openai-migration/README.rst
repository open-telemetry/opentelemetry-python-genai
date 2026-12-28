Migrating from ``openai-v2`` to ``genai-openai``
================================================

This page lists the telemetry changes you will see when you move from the
``opentelemetry-instrumentation-openai-v2`` and
``opentelemetry-instrumentation-openai-agents-v2`` packages to
``opentelemetry-instrumentation-genai-openai`` and
``opentelemetry-instrumentation-genai-openai-agents``. Each change shows the old
name next to the new one, so you can update queries, dashboards and alerts.

The changes were observed by running the same small program against both stacks
(see `How these changes were checked`_). They do not replace the changelogs of
``opentelemetry-util-genai``, ``opentelemetry-instrumentation-genai-openai`` and
``opentelemetry-instrumentation-genai-openai-agents``.

.. note::
   The GenAI semantic conventions are in development, so names can change
   again between releases.

Packages and imports
--------------------

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before
     - After
   * - ``opentelemetry-instrumentation-openai-v2``
     - ``opentelemetry-instrumentation-genai-openai``
   * - ``opentelemetry-instrumentation-openai-agents-v2``
     - ``opentelemetry-instrumentation-genai-openai-agents``
   * - ``opentelemetry.instrumentation.openai_v2``
     - ``opentelemetry.instrumentation.genai.openai``
   * - ``opentelemetry.instrumentation.openai_agents``
     - ``opentelemetry.instrumentation.genai.openai_agents``

The instrumentor classes keep their names, ``OpenAIInstrumentor`` and
``OpenAIAgentsInstrumentor``. Only the import path changes.

Instrumentation scope names
---------------------------

The instrumentation scope name follows the new import path:

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before
     - After
   * - ``opentelemetry.instrumentation.openai_v2``
     - ``opentelemetry.instrumentation.genai.openai``
   * - ``opentelemetry.instrumentation.openai_agents``
     - ``opentelemetry.instrumentation.genai.openai_agents``

Any query that filters on the scope name needs the new value.

Spans
-----

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Before
     - After
     - Notes
   * - ``Agent workflow``
     - ``invoke_workflow``
     - The root span of an agent run. It now has ``gen_ai.agent.invocation.root = true``.
   * - ``unknown``
     - (not emitted)
     - The old agents package emitted spans named ``unknown`` in the test run.
   * - ``chat <model>`` (from both packages)
     - ``chat <model>`` (from ``genai-openai`` only)
     - With the old packages, a model call made through the OpenAI Agents SDK
       produced a ``chat`` span from each package. Now only ``genai-openai``
       emits it.

The same program produced 11 spans with the old packages and 6 with the new ones.

Span attributes
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Before
     - After
     - Notes
   * - ``gen_ai.system`` (``openai-v2``)
     - ``gen_ai.provider.name`` (``genai-openai``)
     - ``gen_ai.system`` is no longer set. The value for OpenAI is ``openai`` in both.
       This also applies to ``openai-v2`` metrics and log events.
   * - ``gen_ai.system`` and ``gen_ai.provider.name`` on every span (``openai-agents-v2``)
     - neither (``genai-openai-agents``)
     - The new ``invoke_workflow``, ``invoke_agent`` and ``execute_tool`` spans set
       no provider attribute. The ``chat`` spans from ``genai-openai`` do.
   * - (not set on ``chat`` spans from ``openai-v2``)
     - ``server.address``, ``server.port`` on ``chat`` spans
     -
   * - ``server.address`` and ``server.port`` on agents spans
     - (not set on agents spans)
     - In the test run, the old agents spans other than ``chat`` reported
       ``api.openai.com`` even though the requests went to another host.

Other attribute changes on the agents spans, seen in the test run:

* ``gen_ai.agent.id``, ``gen_ai.agent.description``, ``gen_ai.output.type`` and
  ``gen_ai.request.model`` are no longer set.
* ``gen_ai.agent.name`` is set on ``invoke_agent`` only, not on ``execute_tool``
  or ``chat``.
* ``invoke_agent`` now carries ``gen_ai.usage.input_tokens`` and
  ``gen_ai.usage.output_tokens``.
* From 1.5b0, ``execute_tool`` spans also record ``gen_ai.tool.call.id`` when you
  use ``openai-agents`` 0.28.0 or newer.

Metrics
-------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Before
     - After
   * - ``gen_ai.client.operation.duration``
     - ``gen_ai.client.inference.duration``
   * - ``gen_ai.client.token.usage`` (attribute ``gen_ai.token.type``)
     - ``gen_ai.client.inference.usage.input_tokens`` and
       ``gen_ai.client.inference.usage.output_tokens`` (attribute ``gen_ai.token.modality``),
       plus ``gen_ai.client.inference.operation.input_tokens`` and
       ``gen_ai.client.inference.operation.output_tokens`` (no ``gen_ai.token.modality``)

Embeddings calls use their own metrics now. Before, they shared the two metrics
above with chat calls.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Before
     - After
   * - ``gen_ai.client.operation.duration`` (embeddings calls)
     - ``gen_ai.client.embeddings.duration``
   * - ``gen_ai.client.token.usage`` (embeddings calls)
     - ``gen_ai.client.embeddings.operation.input_tokens``

``genai-openai-agents`` also emits new metrics:
``gen_ai.execute_tool.duration``, ``gen_ai.invoke_agent.duration``,
``gen_ai.invoke_agent.inference_calls`` and ``gen_ai.invoke_agent.tool_calls``.

The old ``openai-v2`` metrics carried ``gen_ai.system``. The new ``genai-openai``
metrics carry ``gen_ai.provider.name``, ``server.address`` and ``server.port``.

With the old packages, a model call made through the OpenAI Agents SDK was
counted twice in ``gen_ai.client.operation.duration`` and
``gen_ai.client.token.usage``, once under each package's scope. The new packages
record it once.

Streaming, other operations and errors
--------------------------------------

Streaming
~~~~~~~~~

The new package adds the attributes ``gen_ai.request.stream`` and
``gen_ai.response.time_to_first_chunk`` to streaming ``chat`` spans, and the metrics
``gen_ai.client.inference.time_to_first_chunk`` and
``gen_ai.client.inference.time_per_output_chunk``. Streaming spans now also set
``gen_ai.response.finish_reasons``, which the old ones did not. As before,
token counts appear only when the request sets
``stream_options={"include_usage": True}``.

More operations
~~~~~~~~~~~~~~~

``openai-v2`` instrumented chat completions and embeddings.
``genai-openai`` also instruments the following, which produced no spans before:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Call
     - Span
   * - ``client.completions.create``
     - ``text_completion <model>``
   * - ``client.responses.create``
     - ``chat <model>`` with ``openai.api.type = responses``

Helper methods
~~~~~~~~~~~~~~

``client.chat.completions.parse()`` and
``client.chat.completions.stream()`` produced no spans with ``openai-v2``. With
``openai-v2`` active, ``stream()`` also raised
``AttributeError: 'StreamWrapper' object has no attribute 'response'``. It worked
with no instrumentation, and it works with ``genai-openai``. Both helpers now
produce a ``chat <model>`` span. The ``parse()`` span sets
``gen_ai.output.type = json`` and the ``stream()`` span sets
``gen_ai.request.stream = true``.

OpenAI-compatible hosts
~~~~~~~~~~~~~~~~~~~~~~~

For a compatible host such as Ollama, both versions
set the provider to ``openai`` (``gen_ai.system`` before, ``gen_ai.provider.name``
after). Only the new version also sets ``server.address`` and ``server.port``, so
use those to tell hosts apart.

Request options
~~~~~~~~~~~~~~~

``gen_ai.request.temperature``, ``top_p``, ``max_tokens``,
``frequency_penalty``, ``presence_penalty``, ``seed`` and ``stop_sequences`` keep
their names. One attribute moved:

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before
     - After
   * - ``gen_ai.openai.request.response_format``
     - ``gen_ai.output.type``

Errors
~~~~~~

Failed calls still set the span status to ``ERROR`` and set
``error.type``, but the value is now prefixed with the module name:

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before
     - After
   * - ``InternalServerError``
     - ``openai.InternalServerError``

Update any alert or query that matches on ``error.type``.

Log events
----------

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before (``openai-v2``)
     - After (``genai-openai``)
   * - ``gen_ai.system.message``, ``gen_ai.user.message``,
       ``gen_ai.assistant.message``, ``gen_ai.tool.message`` and
       ``gen_ai.choice``, with ``gen_ai.system`` as an attribute
     - ``gen_ai.client.inference.operation.details``, one per model call

The new event is emitted even when content capture is off. In that case it holds
metadata only: model, token usage, finish reasons, response id, server and
provider. The old agents package emitted no events.

Message content
---------------

Content capture is off by default in the new packages. The old
``openai-agents-v2`` package recorded messages, system instructions and tool
arguments and results by default.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - Before (``openai-agents-v2``)
     - After (``genai-openai-agents``)
   * - Default
     - On (``SPAN_AND_EVENT``)
     - Off (``NO_CONTENT``)
   * - Environment variable
     - ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``
     - ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``
   * - Values
     - ``true`` (same as ``SPAN_AND_EVENT``), ``false``, ``SPAN_ONLY``,
       ``SPAN_AND_EVENT``, ``NO_CONTENT``
     - ``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, ``SPAN_AND_EVENT``

The new packages accept only the four names above. Any other value, including
``true`` and ``false``, logs a warning and uses ``NO_CONTENT``. To get content on
spans, set ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY``.

In the next release, ``opentelemetry-util-genai`` 1.5b0 (not released at the time
of writing), the variable is renamed to ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT``
and the completion hook variable ``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK``
becomes ``OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK``. The names used on this page
keep working as fallbacks and log a deprecation warning. The values are the same,
and ``true`` is still rejected.

``openai-v2`` never put content on spans. It emitted the message events listed
above on every call, with empty bodies by default. The bodies held content only
when the variable was exactly ``true``. In ``genai-openai``, content goes into the
``gen_ai.client.inference.operation.details`` event with ``EVENT_ONLY`` or
``SPAN_AND_EVENT``, and onto spans with ``SPAN_ONLY`` or ``SPAN_AND_EVENT``.

With ``SPAN_ONLY``, values that used to be JSON strings are now structured
values:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Attribute
     - Before
     - After
   * - ``gen_ai.input.messages``
     - string
     - list of objects
   * - ``gen_ai.output.messages``
     - string
     - list of objects
   * - ``gen_ai.tool.call.arguments``
     - string
     - object
   * - ``gen_ai.tool.call.result``
     - string
     - object (a string result stays a string)

In the new packages, ``gen_ai.input.messages`` and ``gen_ai.output.messages`` are
set on the ``chat`` spans from ``genai-openai``, not on the ``invoke_agent`` span.
Tool arguments and results stay on the ``execute_tool`` span.

Embeddings spans carry no message content in either version.

With ``SPAN_ONLY``, ``genai-openai`` records image URLs as ``uri`` parts. It
records image data URLs and audio input as ``blob`` parts that hold the decoded
bytes, so these spans can be large and can contain private data.

For chat completions, ``gen_ai.system_instructions`` is no longer set. System
prompts, including an agent's instructions when the agent uses chat completions,
appear as messages with the role ``system`` inside ``gen_ai.input.messages``.
For the Responses API, ``genai-openai`` still records ``instructions=`` in
``gen_ai.system_instructions``: on the span with ``SPAN_ONLY`` or
``SPAN_AND_EVENT``, and on the event with ``EVENT_ONLY`` or ``SPAN_AND_EVENT``.
Update queries that read instructions to look at both attributes.

Example queries
---------------

The metric queries below are PromQL. They were run against Prometheus 3.17.0,
scraping the OpenTelemetry Python Prometheus exporter. Other backends can name
things differently. The exporter turns dots into underscores, adds a unit suffix
such as ``_seconds``, and adds ``_total`` to counters.

95th percentile latency of chat calls, by model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before::

    histogram_quantile(0.95, sum by (le, gen_ai_request_model) (rate(gen_ai_client_operation_duration_seconds_bucket{gen_ai_operation_name="chat"}[1m])))

After::

    histogram_quantile(0.95, sum by (le, gen_ai_request_model) (rate(gen_ai_client_inference_duration_seconds_bucket{gen_ai_operation_name="chat"}[1m])))

Input tokens by model
~~~~~~~~~~~~~~~~~~~~~

Before::

    sum by (gen_ai_request_model) (increase(gen_ai_client_token_usage_sum{gen_ai_token_type="input"}[1m]))

After::

    sum by (gen_ai_request_model) (increase(gen_ai_client_inference_usage_input_tokens_total[1m]))

The old query also counted embeddings tokens. For those, use
``gen_ai_client_embeddings_operation_input_tokens_sum``.

Calls by provider
~~~~~~~~~~~~~~~~~

Before::

    sum by (gen_ai_system) (gen_ai_client_operation_duration_seconds_count{gen_ai_system="openai"})

After::

    sum by (gen_ai_provider_name) ({__name__=~"gen_ai_client_(inference|embeddings)_duration_seconds_count", gen_ai_provider_name="openai"})

The old metric counted embeddings calls too. The regular expression keeps them in
the total by reading both the chat and the embeddings series.

Errors by type
~~~~~~~~~~~~~~

Before::

    sum by (error_type) (gen_ai_client_operation_duration_seconds_count{error_type!=""})

After::

    sum by (error_type) ({__name__=~"gen_ai_client_(inference|embeddings)_duration_seconds_count", error_type!=""})

The values change too: ``InternalServerError`` becomes ``openai.InternalServerError``.

Embeddings calls
~~~~~~~~~~~~~~~~

Before::

    sum(gen_ai_client_operation_duration_seconds_count{gen_ai_operation_name="embeddings"})

After::

    sum(gen_ai_client_embeddings_duration_seconds_count)

Span filters need the same renames:

.. list-table::
   :header-rows: 1
   :widths: 45 45

   * - Before
     - After
   * - ``gen_ai.system = "openai"``
     - ``gen_ai.provider.name = "openai"``
   * - span name ``Agent workflow``
     - span name ``invoke_workflow``
   * - scope ``opentelemetry.instrumentation.openai_v2``
     - scope ``opentelemetry.instrumentation.genai.openai``
   * - ``error.type = "InternalServerError"``
     - ``error.type = "openai.InternalServerError"``

How these changes were checked
------------------------------

The same program ran against each stack, against a local fake OpenAI server: a
direct chat completion, a chat completion with request options, streaming with
and without usage, an async call, embeddings, a legacy completion, a Responses API
call, a failing call, image and audio input, the ``parse()`` and ``stream()``
helpers, and an agent run with one tool call. Chat calls also ran against a local
Ollama server (``llama3.1:8b``). Spans, metrics and log records were read from
in-memory exporters.

* Before: ``openai-v2`` 2.3b0 and ``openai-agents-v2`` 0.1.0.
* After: ``genai-openai`` 1.4b0 and ``genai-openai-agents`` 1.4b0.
* Both: ``opentelemetry-util-genai`` 1.4b0, ``openai`` 3.76.1, ``openai-agents``
  0.30.0, Python 3.14. The span and metric names also matched on Python 3.13.
* The old stack needed ``wrapt`` below 2.
* The renamed content variable and ``gen_ai.tool.call.id`` were checked against
  the ``main`` branch (1.5b0.dev).

These checks did not use the real OpenAI API or Azure OpenAI.
