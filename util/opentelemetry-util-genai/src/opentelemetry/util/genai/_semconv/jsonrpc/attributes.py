# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from typing import Final

JSONRPC_PROTOCOL_VERSION: Final[str] = "jsonrpc.protocol.version"
"""Protocol version, as specified in the `jsonrpc` property of the request and its corresponding response."""

JSONRPC_REQUEST_ID: Final[str] = "jsonrpc.request.id"
"""A string representation of the `id` property of the request and its corresponding response."""

__all__ = [
    "JSONRPC_PROTOCOL_VERSION",
    "JSONRPC_REQUEST_ID",
]
