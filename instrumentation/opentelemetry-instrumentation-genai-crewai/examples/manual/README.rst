OpenTelemetry CrewAI Instrumentation Example
============================================

This is an example of how to instrument CrewAI agents and tools when configuring OpenTelemetry SDK and Instrumentations manually.

When `main.py <main.py>`_ is run, it exports traces and logs to an OTLP
compatible endpoint. Traces include an ``invoke_agent`` span per agent run, an ``execute_tool``
span per tool call, and the ``chat`` spans recorded by the OpenAI
instrumentation for the agent's model calls.

Note: `.env <.env>`_ file configures additional environment variables:

- ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=span_only`` configures the instrumentations to capture agent, tool and model contents on *span* attributes.
- ``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK`` (commented out) - uncomment along with ``OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH`` to upload prompts and completions to an ``fsspec``-compatible destination instead of recording them inline. Also uncomment the ``opentelemetry-util-genai[upload]`` line in `requirements.txt <requirements.txt>`_ and reinstall.

Setup
-----

Minimally, update the `.env <.env>`_ file with your ``OPENAI_API_KEY``. An
OTLP compatible endpoint should be listening for traces and logs on
http://localhost:4317. If not, update ``OTEL_EXPORTER_OTLP_ENDPOINT`` as well.

Next, set up a virtual environment like this:

::

    python3 -m venv .venv
    source .venv/bin/activate
    pip install "python-dotenv[cli]"
    pip install -r requirements.txt

Run
---

Run the example like this:

::

    dotenv run -- python main.py

You should see the agents' answers while traces and logs export to your
configured observability tool.

Custom completion hook
----------------------

`custom_hook.py <custom_hook.py>`_ is a variant of ``main.py`` that passes a
custom ``CompletionHook`` implementation programmatically via
``CrewAIInstrumentor().instrument(completion_hook=...)``. The example hook
prints agent inputs and outputs to stdout; real hooks typically forward content
to external storage and record reference URIs on the span/log_record.

Run it the same way:

::

    dotenv run -- python custom_hook.py
