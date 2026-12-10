# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT = (
    "OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT"
)
"""
.. envvar:: OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT

Set to ``true`` (case-insensitive) to disable the OpenAI Agents SDK's native trace export so
traces flow only through OpenTelemetry. Defaults to ``false``. An explicit
``disable_openai_trace_export`` argument to ``instrument()`` takes precedence.
"""


def _get_openai_agents_disable_trace_export() -> bool:
    """Gets whether OpenAI Agents native trace export is disabled from the associated envvar. Defaulting to ``False``."""
    envvar = (
        os.environ.get(OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT, "")
        .strip()
        .lower()
    )
    if envvar == "true":
        return True
    if envvar and envvar != "false":
        logger.warning(
            "%s is not a valid option for `%s` environment variable. Must be one of true, false. Defaulting to `false`.",
            envvar,
            OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT,
        )
    return False
