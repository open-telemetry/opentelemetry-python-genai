OpenTelemetry GenAI Context
===========================

Lightweight, ``opentelemetry-api``-only context propagation helpers for
Generative AI instrumentations and native agent SDKs.

This package defines shared OpenTelemetry ``Context`` keys and helpers so agent
frameworks, native SDKs, and standalone LLM client instrumentations can
propagate GenAI execution state across package boundaries without depending on
``opentelemetry-util-genai`` or ``opentelemetry-sdk``.


Key Features
------------

- **Agent and runner scoping**: ``with_agent_invocation``,
  ``with_runner_invocation``, ``agent_invocation``, ``runner_invocation``, and
  ``with_main_agent`` propagate ``gen_ai.agent.name``,
  ``gen_ai.main_agent.name``, root-invocation state, and
  ``gen_ai.conversation.id`` through OpenTelemetry ``Context``.
- **Async generator scoping**: ``wrap_agent_async_generator`` and
  ``wrap_runner_async_generator`` capture context eagerly at call time and
  attach/detach around each step so context never leaks to callers or breaks
  across interleaved or cross-task streams.
- **Read helpers**: ``get_genai_context``, ``get_agent_name``,
  ``get_main_agent_name``, ``get_conversation_id``, ``is_root_invocation``, and
  ``get_agent_metric_attributes``.
- **Client leaf-operation suppression**: ``suppress_operation``,
  ``with_suppressed_operation``, ``is_operation_suppressed``,
  ``clear_client_operations``, ``with_tool_invocation``, and
  ``tool_invocation`` coordinate duplicate-span suppression across layered
  instrumentations via well-known plain-string Context keys.


Usage
-----

Propagating agent context into nested LLM calls:

.. code-block:: python

    from opentelemetry.genai.context import (
        agent_invocation,
        get_agent_metric_attributes,
    )

    with agent_invocation("root_agent", conversation_id="conv-1"):
        with agent_invocation("weather_specialist"):
            # {"gen_ai.agent.name": "weather_specialist",
            #  "gen_ai.main_agent.name": "root_agent"}
            attrs = get_agent_metric_attributes()

Wrapping async generator agent runs:

.. code-block:: python

    from opentelemetry.genai.context import (
        wrap_agent_async_generator,
        wrap_runner_async_generator,
    )

    stream = wrap_runner_async_generator(
        runner_run(),
        main_agent_name="root_agent",
    )

Suppressing duplicate nested client spans and resetting at tool boundaries:

.. code-block:: python

    from opentelemetry.genai.context import (
        is_operation_suppressed,
        suppress_operation,
        tool_invocation,
    )

    with suppress_operation("inference"):
        assert is_operation_suppressed("inference")
        with tool_invocation():
            assert not is_operation_suppressed("inference")


Installation
------------

::

    pip install opentelemetry-genai-context


References
----------

* `OpenTelemetry Project <https://opentelemetry.io/>`_
* `OpenTelemetry GenAI semantic conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/>`_
