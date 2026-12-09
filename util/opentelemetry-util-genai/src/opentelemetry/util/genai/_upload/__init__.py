# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from os import environ

from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH,
    OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT,
    OTEL_INSTRUMENTATION_GENAI_UPLOAD_MAX_QUEUE_SIZE,
    OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE,
    OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS,
)

_logger = logging.getLogger(__name__)


def _parse_int_envvar(
    name: str, default: int, *, minimum: int, constraint: str
) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        _logger.warning(
            "%s is not a valid integer for %s. Defaulting to %s.",
            raw,
            name,
            default,
        )
        return default
    if value < minimum:
        _logger.warning(
            "%s is not a %s integer for %s. Defaulting to %s.",
            value,
            constraint,
            name,
            default,
        )
        return default
    return value


def _parse_bool_envvar(name: str, default: bool) -> bool:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    normalized = raw.lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    _logger.warning(
        "%s is not a valid boolean for %s. Must be 'true' or 'false'. Defaulting to %s.",
        raw,
        name,
        str(default).lower(),
    )
    return default


def upload_completion_hook() -> CompletionHook:
    base_path = environ.get(OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH)
    if not base_path:
        _logger.warning(
            "%s is required but not set, using no-op instead",
            OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH,
        )
        return _NoOpCompletionHook()

    # If fsspec is not installed the hook will be a no-op.
    try:
        # pylint: disable=import-outside-toplevel
        from opentelemetry.util.genai._upload.completion_hook import (
            _DEFAULT_FORMAT,
            _DEFAULT_MAX_QUEUE_SIZE,
            _DEFAULT_MIN_SIZE_BYTES,
            _DEFAULT_UPLOAD_PARTS,
            _FORMATS,
            UploadCompletionHook,
        )
    except ImportError:
        _logger.exception(
            "Failed to import `fsspec`. Falling back to `NoOpCompletionHook`."
        )
        return _NoOpCompletionHook()

    # A queue size below 1 cannot build the executor or the semaphore.
    environ_max_queue_size = _parse_int_envvar(
        OTEL_INSTRUMENTATION_GENAI_UPLOAD_MAX_QUEUE_SIZE,
        _DEFAULT_MAX_QUEUE_SIZE,
        minimum=1,
        constraint="positive",
    )
    environ_min_size = _parse_int_envvar(
        OTEL_INSTRUMENTATION_GENAI_UPLOAD_MIN_SIZE,
        _DEFAULT_MIN_SIZE_BYTES,
        minimum=0,
        constraint="non-negative",
    )
    environ_upload_parts = _parse_bool_envvar(
        OTEL_INSTRUMENTATION_GENAI_UPLOAD_PARTS,
        _DEFAULT_UPLOAD_PARTS,
    )

    environ_format = environ.get(
        OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT, _DEFAULT_FORMAT
    ).lower()

    if environ_format not in _FORMATS:
        _logger.warning(
            "%s is not a valid option for %s, should be be one of %s. Defaulting to %s.",
            environ_format,
            OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT,
            _FORMATS,
            _DEFAULT_FORMAT,
        )
        environ_format = _DEFAULT_FORMAT

    return UploadCompletionHook(
        base_path=base_path,
        max_queue_size=environ_max_queue_size,
        upload_format=environ_format,
        min_size_bytes=environ_min_size,
        upload_parts=environ_upload_parts,
    )
