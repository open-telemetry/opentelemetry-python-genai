# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry ``gen_ai.agent.name`` on the OTel Context.

``AgentInvocation`` publishes its ``agent_name`` here (including ``None`` for
unnamed agents, so an inner unnamed agent does not leak an outer agent's name).
``ToolInvocation`` reads it at span creation time when ``agent_name`` is not
passed explicitly, so nested ``execute_tool`` spans carry ``gen_ai.agent.name``
at sampling time.
"""

from __future__ import annotations

from opentelemetry.context import (
    Context,
    create_key,
    get_value,
    set_value,
)

AGENT_NAME_KEY = create_key("opentelemetry.util.genai.agent_name")


def get_ambient_agent_name(
    context: Context | None = None,
) -> str | None:
    value = get_value(AGENT_NAME_KEY, context=context)
    return value if isinstance(value, str) and value else None


def with_agent_name(
    agent_name: str | None,
    context: Context | None = None,
) -> Context:
    return set_value(AGENT_NAME_KEY, agent_name, context=context)
