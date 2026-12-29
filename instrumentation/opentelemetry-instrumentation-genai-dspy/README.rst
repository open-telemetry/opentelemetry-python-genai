OpenTelemetry DSPy Instrumentation
==================================

|pypi|

.. |pypi| image:: https://badge.fury.io/py/opentelemetry-instrumentation-genai-dspy.svg
   :target: https://pypi.org/project/opentelemetry-instrumentation-genai-dspy/

This package provides OpenTelemetry instrumentation for the
`DSPy framework <https://pypi.org/project/dspy/>`_, emitting Generative AI
semantic conventions for DSPy language models (``dspy.LM``), Tool executions,
ReAct agent loops (supporting both ``dspy.ReAct`` and ``dspy.ReActV2``),
retrieval operations (``dspy.Retrieve``, ``dspy.ColBERTv2``, and
``dspy.Embeddings``), and ``dspy.Embedder`` embedding operations.

Installation
------------

::

    pip install opentelemetry-instrumentation-genai-dspy

Usage
-----

.. code:: python

    from opentelemetry.instrumentation.genai.dspy import (
        DSPyInstrumentor,
    )

    DSPyInstrumentor().instrument()

This package requires DSPy 3.5.1 or newer (``< 4``). Instrumentation stays
active across ``dspy.configure(callbacks=...)`` and
``dspy.context(callbacks=...)``. Invoke modules and retrievers directly
(``module(...)``, or ``acall()`` for async modules); calling ``forward()`` or
``aforward()`` directly, including through
``dspy.syncify(..., in_place=False)``, does not emit a span for that call,
though nested calls still emit their own spans.

Tools named ``submit`` (the internal completion tool used by ``dspy.ReAct``)
are excluded from ``execute_tool`` spans and ``gen_ai.tool.definitions``,
while user tools named ``finish`` emit ``execute_tool`` spans and appear in
``gen_ai.tool.definitions``.

Message content capture is disabled by default. Set
``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` to one of
``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, or ``SPAN_AND_EVENT`` to record
prompts, completions, and module inputs/outputs.

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    DSPyInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT,
    )

Uploading prompts and completions
---------------------------------

Instead of recording message content inline, prompts and completions can be
uploaded to external storage via a completion hook. To enable the built-in
upload hook, set:

- ``OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK=upload``
- ``OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH`` to an ``fsspec``-compatible
  URI/path (e.g. ``/path/to/prompts`` or ``gs://my_bucket``), and install the
  ``upload`` extra (``pip install opentelemetry-util-genai[upload]``).

A custom ``CompletionHook`` can also be passed programmatically, taking
precedence over the environment variable::

    DSPyInstrumentor().instrument(completion_hook=my_hook)

References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `OpenTelemetry GenAI semantic conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_
* `DSPy <https://github.com/stanfordnlp/dspy>`_
