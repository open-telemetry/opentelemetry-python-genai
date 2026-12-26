# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from typing import Final

CLIENT_ADDRESS: Final[str] = "client.address"
"""Client address - domain name if available without reverse DNS lookup; otherwise, IP address or UNIX domain socket name."""

CLIENT_PORT: Final[str] = "client.port"
"""Client port number."""

__all__ = [
    "CLIENT_ADDRESS",
    "CLIENT_PORT",
]
