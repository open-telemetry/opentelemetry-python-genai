# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT = (
    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
)

OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT = "OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT"
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT

.. deprecated:: 1.4b0
    Ignored. ``gen_ai.client.inference.operation.details`` events are emitted
    whenever the logger is enabled; use logger configuration to disable them.
"""

OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK = (
    "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK
"""

OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH = (
    "OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH

An :func:`fsspec.open` compatible URI/path for uploading prompts and responses. Can be a local
path like ``/path/to/prompts`` or a cloud storage URI such as ``gs://my_bucket``. For more
information, see

* `Instantiate a file-system
  <https://filesystem-spec.readthedocs.io/en/latest/usage.html#instantiate-a-file-system>`_ for supported values and how to
  install support for additional backend implementations.
* `Configuration
  <https://filesystem-spec.readthedocs.io/en/latest/features.html#configuration>`_ for
  configuring a backend with environment variables.
"""

OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT = (
    "OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT

The format to use when uploading prompt and response data. Must be one of ``json`` or
``jsonl``. Defaults to ``json``.
"""

OTEL_INSTRUMENTATION_GENAI_UPLOAD_MAX_QUEUE_SIZE = (
    "OTEL_INSTRUMENTATION_GENAI_UPLOAD_MAX_QUEUE_SIZE"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_UPLOAD_MAX_QUEUE_SIZE

The maximum number of concurrent uploads to queue. New uploads will be dropped if the queue is
full. Defaults to 20.
"""

OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE = (
    "OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE

The minimum payload size in bytes required to upload an attribute (serialized UTF-8 bytes) or,
when :envvar:`OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS` is enabled, a ``BlobPart`` (raw bytes).
Payloads smaller than this threshold are skipped and no ``*_ref`` attribute is stamped (under
``NO_CONTENT``, skipped attribute payloads are not recorded anywhere; skipped ``BlobPart``
entries remain inline in their message). Defaults to ``0`` (upload all non-empty payloads).
"""

OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS = (
    "OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS"
)
"""
.. envvar:: OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS

When set to ``true`` (case-insensitive), upload inline ``BlobPart`` payloads inside
``gen_ai.input.messages`` and ``gen_ai.output.messages`` as separate raw binary objects and
replace them with ``UriPart`` entries before whole-attribute upload and inline recording.
Reuses :envvar:`OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE` as the minimum raw byte size
threshold. Defaults to ``false``.
"""
