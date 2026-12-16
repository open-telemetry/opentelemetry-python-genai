# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT = (
    "OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT"
)
"""
.. envvar:: OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT

Set to ``true`` (case-insensitive) to disable the OpenAI Agents SDK's native trace export so
traces flow only through OpenTelemetry. Defaults to ``false``. An explicit
``disable_openai_trace_export`` argument to ``instrument()`` takes precedence.
"""
