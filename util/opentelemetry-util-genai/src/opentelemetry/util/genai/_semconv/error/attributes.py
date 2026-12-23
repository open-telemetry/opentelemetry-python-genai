# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from enum import Enum
from typing import Final

ERROR_TYPE: Final[str] = "error.type"
"""Describes a class of error the operation ended with."""


class ErrorTypeValues(str, Enum):
    """Known values for `error.type`."""

    OTHER = "_OTHER"
    """A fallback error value to be used when the instrumentation doesn't define a custom value."""


__all__ = [
    "ERROR_TYPE",
    "ErrorTypeValues",
]
