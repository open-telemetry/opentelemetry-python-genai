# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from typing import Final

SERVER_ADDRESS: Final[str] = "server.address"
"""Server domain name if available without reverse DNS lookup; otherwise, IP address or UNIX domain socket name."""

SERVER_PORT: Final[str] = "server.port"
"""Server port number."""

__all__ = [
    "SERVER_ADDRESS",
    "SERVER_PORT",
]
