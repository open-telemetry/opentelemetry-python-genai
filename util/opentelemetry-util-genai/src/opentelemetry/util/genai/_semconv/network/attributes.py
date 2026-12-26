# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from enum import Enum
from typing import Final

NETWORK_PROTOCOL_NAME: Final[str] = "network.protocol.name"
"""[OSI application layer](https://wikipedia.org/wiki/Application_layer) or non-OSI equivalent."""

NETWORK_PROTOCOL_VERSION: Final[str] = "network.protocol.version"
"""The actual version of the protocol used for network communication."""

NETWORK_TRANSPORT: Final[str] = "network.transport"
"""[OSI transport layer](https://wikipedia.org/wiki/Transport_layer) or [inter-process communication method](https://wikipedia.org/wiki/Inter-process_communication)."""


class NetworkTransportValues(str, Enum):
    """Known values for `network.transport`."""

    TCP = "tcp"
    """TCP"""
    UDP = "udp"
    """UDP"""
    PIPE = "pipe"
    """Named or anonymous pipe."""
    UNIX = "unix"
    """UNIX domain socket"""
    QUIC = "quic"
    """QUIC"""


__all__ = [
    "NETWORK_PROTOCOL_NAME",
    "NETWORK_PROTOCOL_VERSION",
    "NETWORK_TRANSPORT",
    "NetworkTransportValues",
]
