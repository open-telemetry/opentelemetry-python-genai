# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from enum import Enum
from typing import Final

A2A_MESSAGE_ID: Final[str] = "a2a.message.id"
"""The unique identifier of the A2A message."""

A2A_MESSAGE_REFERENCE_TASK_IDS: Final[str] = "a2a.message.reference_task_ids"
"""Task IDs referenced by the A2A request message."""

A2A_METHOD_NAME: Final[str] = "a2a.method.name"
"""The name of the A2A request method."""

A2A_PROTOCOL_VERSION: Final[str] = "a2a.protocol.version"
"""The version of the A2A protocol used."""

A2A_TASK_ID: Final[str] = "a2a.task.id"
"""The unique identifier of an A2A task."""

A2A_TASK_STATE: Final[str] = "a2a.task.state"
"""The state of an A2A task."""

A2A_TENANT: Final[str] = "a2a.tenant"
"""The opaque routing identifier of the target [A2A tenant](https://github.com/a2aproject/A2A/blob/main/docs/topics/multi-tenancy.md)."""


class A2aMethodNameValues(str, Enum):
    """Known values for `a2a.method.name`."""

    SEND_MESSAGE = "SendMessage"
    """Request to send a message to an agent and receive a non-streaming response."""
    SEND_STREAMING_MESSAGE = "SendStreamingMessage"
    """Request to send a message to an agent and receive a streaming response."""
    GET_TASK = "GetTask"
    """Request to get the current state of a task."""
    CANCEL_TASK = "CancelTask"
    """Request to cancel a task."""
    SUBSCRIBE_TO_TASK = "SubscribeToTask"
    """Request to subscribe to task updates."""
    LIST_TASKS = "ListTasks"
    """Request to list tasks."""
    CREATE_TASK_PUSH_NOTIFICATION_CONFIG = "CreateTaskPushNotificationConfig"
    """Request to create or update a task push notification configuration."""
    GET_TASK_PUSH_NOTIFICATION_CONFIG = "GetTaskPushNotificationConfig"
    """Request to get a task push notification configuration."""
    LIST_TASK_PUSH_NOTIFICATION_CONFIGS = "ListTaskPushNotificationConfigs"
    """Request to list task push notification configurations."""
    DELETE_TASK_PUSH_NOTIFICATION_CONFIG = "DeleteTaskPushNotificationConfig"
    """Request to delete a task push notification configuration."""
    GET_EXTENDED_AGENT_CARD = "GetExtendedAgentCard"
    """Request to get the extended agent card."""


class A2aTaskStateValues(str, Enum):
    """Known values for `a2a.task.state`."""

    TASK_STATE_SUBMITTED = "TASK_STATE_SUBMITTED"
    """The task has been submitted."""
    TASK_STATE_WORKING = "TASK_STATE_WORKING"
    """The task is being processed."""
    TASK_STATE_INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
    """The task requires additional input."""
    TASK_STATE_COMPLETED = "TASK_STATE_COMPLETED"
    """The task completed successfully."""
    TASK_STATE_CANCELED = "TASK_STATE_CANCELED"
    """The task was canceled."""
    TASK_STATE_FAILED = "TASK_STATE_FAILED"
    """The task failed."""
    TASK_STATE_REJECTED = "TASK_STATE_REJECTED"
    """The task was rejected."""
    TASK_STATE_AUTH_REQUIRED = "TASK_STATE_AUTH_REQUIRED"
    """The task requires authentication."""
    TASK_STATE_UNSPECIFIED = "TASK_STATE_UNSPECIFIED"
    """The task state is unspecified."""


__all__ = [
    "A2A_MESSAGE_ID",
    "A2A_MESSAGE_REFERENCE_TASK_IDS",
    "A2A_METHOD_NAME",
    "A2A_PROTOCOL_VERSION",
    "A2A_TASK_ID",
    "A2A_TASK_STATE",
    "A2A_TENANT",
    "A2aMethodNameValues",
    "A2aTaskStateValues",
]
