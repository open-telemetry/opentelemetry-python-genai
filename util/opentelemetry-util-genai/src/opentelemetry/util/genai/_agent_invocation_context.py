# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Track active in-process agent invocations on the OpenTelemetry Context.

Allows ``LocalAgentInvocation`` and ``WorkflowInvocation`` (as well as
external instrumentations that do not use ``TelemetryHandler``) to set
``gen_ai.agent.invocation.root`` to ``True`` only on the outermost in-process
invocation, regardless of whether its span is recorded.

Reference:
    https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md
"""

from __future__ import annotations

from typing import Final

from opentelemetry.context import (
    Context,
    create_key,
    get_value,
    set_value,
)

# Not yet available in opentelemetry.semconv._incubating.attributes.gen_ai_attributes
# (added in open-telemetry/semantic-conventions-genai#689).
GEN_AI_AGENT_INVOCATION_ROOT: Final = "gen_ai.agent.invocation.root"

_ACTIVE_AGENT_INVOCATION_KEY = create_key(
    "opentelemetry.util.genai.active_agent_invocation"
)


def has_active_agent_invocation(context: Context | None = None) -> bool:
    """Return whether ``context`` reports an active in-process agent invocation.

    Args:
        context: The OpenTelemetry Context to inspect, or ``None`` to inspect
            the current Context.

    Returns:
        ``True`` if an in-process agent invocation is marked active in
        ``context``, ``False`` otherwise.
    """
    return get_value(_ACTIVE_AGENT_INVOCATION_KEY, context=context) is True


def with_active_agent_invocation(context: Context | None = None) -> Context:
    """Return a Context reporting an active in-process agent invocation.

    Preserves all other values in ``context`` without mutating it.

    Args:
        context: The base OpenTelemetry Context, or ``None`` to derive from the
            current Context.

    Returns:
        A new Context marked with an active in-process agent invocation.
    """
    return set_value(_ACTIVE_AGENT_INVOCATION_KEY, True, context=context)
