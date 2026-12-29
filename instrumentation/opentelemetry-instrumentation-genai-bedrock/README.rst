OpenTelemetry Amazon Bedrock Instrumentation
============================================

This package provides OpenTelemetry instrumentation for Amazon Bedrock (via the AWS SDK for Python: ``boto3``, ``botocore``, ``aioboto3``, and ``aiobotocore``),
implementing the OpenTelemetry Generative AI semantic conventions.

Supported Operations
--------------------

* Synchronous and asynchronous chat via the Converse API (``client.converse``)
* Synchronous and asynchronous streaming chat via the ConverseStream API (``client.converse_stream``)
* Synchronous and asynchronous model invocation via the InvokeModel API (``client.invoke_model``)
* Synchronous and asynchronous streaming model invocation via the InvokeModelWithResponseStream API (``client.invoke_model_with_response_stream``)
* Synchronous and asynchronous embeddings via the InvokeModel API (``client.invoke_model`` with embedding models such as Amazon Titan and Cohere)
* Synchronous and asynchronous remote agent invocation via the Bedrock Agent Runtime API (``client.invoke_agent``)
* Synchronous and asynchronous remote inline agent invocation via the Bedrock Agent Runtime API (``client.invoke_inline_agent``)
* Synchronous and asynchronous Knowledge Base retrieval via the Bedrock Agent Runtime API (``client.retrieve``)
* Synchronous and asynchronous Knowledge Base RetrieveAndGenerate via the Bedrock Agent Runtime API (``client.retrieve_and_generate``)
* Synchronous and asynchronous streaming Knowledge Base RetrieveAndGenerateStream via the Bedrock Agent Runtime API (``client.retrieve_and_generate_stream``)

When you enable tracing with ``enableTrace=True`` on ``invoke_agent`` or ``invoke_inline_agent``,
the span sums input and output tokens from model calls in the trace events you consume.
Token counts are independent of message content capture.

Installation
------------

::

    pip install opentelemetry-instrumentation-genai-bedrock

Usage
-----

.. code-block:: python

    import boto3
    from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor

    # Enable instrumentation
    BedrockInstrumentor().instrument()

    # Use Bedrock runtime client normally
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    response = client.converse(
        modelId="amazon.nova-micro-v1:0",
        messages=[{"role": "user", "content": [{"text": "Hello, Bedrock!"}]}],
    )

Configuration
-------------

By default, prompts and completions are not captured. To capture message content, set the
environment variable ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` to one of
``NO_CONTENT``, ``SPAN_ONLY``, ``EVENT_ONLY``, or ``SPAN_AND_EVENT``:

::

    export OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY

Alternatively, content capture can be configured programmatically by passing a
``ContentCapturingMode`` as ``content_capturing_mode`` to ``instrument()``.
The supplied mode takes precedence over the environment variable. Omit it or
pass ``None`` to use the environment setting (default: ``NO_CONTENT``):

.. code-block:: python

    from opentelemetry.util.genai.types import ContentCapturingMode

    BedrockInstrumentor().instrument(
        content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT,
    )

Prompts and completions can also be redirected via a completion hook by
setting ``OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK`` or by passing
``instrument(completion_hook=...)``.

References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `OpenTelemetry GenAI semantic conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_
* `Amazon Bedrock Documentation <https://docs.aws.amazon.com/bedrock/>`_
* `Boto3 Documentation <https://boto3.amazonaws.com/v1/documentation/api/latest/index.html>`_
