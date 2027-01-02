# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Span mapping tests for the Claude Agent SDK instrumentation.

The SDK is driven through a replay transport (see ``_replay.py``), so every test
runs in-process without the ``claude`` CLI.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
from typing import Any

import anyio
import claude_agent_sdk
import pytest
from claude_agent_sdk import types as sdk_types
from claude_agent_sdk.types import ClaudeAgentOptions

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.instrumentation.genai.claude_agent_sdk import patch
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.util.genai._conversation_context import (
    with_conversation_id,
)
from opentelemetry.util.genai.handler import TelemetryHandler

from ._replay import (
    ReplayTransport,
    _message,
    assistant,
    result,
    single_turn,
    tool_result,
)

AGENT_SPAN = "invoke_agent claude-agent-sdk"


class CallerError(Exception):
    """A caller-side failure raised while the stream is being consumed."""


class _RecordingHook:
    """A completion hook that is not the no-op, so content capture turns on."""

    def on_completion(self, **kwargs: Any) -> None:
        return None


def claude_agent_sdk_instrumentor():
    from opentelemetry.instrumentation.genai.claude_agent_sdk import (
        ClaudeAgentSDKInstrumentor,
    )

    return ClaudeAgentSDKInstrumentor()


@pytest.fixture(params=["NO_CONTENT", "SPAN_ONLY"])
def capture(request, tracer_provider, meter_provider, monkeypatch):
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", request.param
    )
    instrumentor = claude_agent_sdk_instrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )
    yield request.param != "NO_CONTENT"
    instrumentor.uninstrument()


def open_stream(
    messages: list[dict[str, Any]],
    *,
    prompt: str = "Read /tmp/a.txt",
    options: Any = None,
    **transport_kwargs: Any,
):
    return claude_agent_sdk.query(
        prompt=prompt,
        options=options or ClaudeAgentOptions(),
        transport=ReplayTransport(messages, **transport_kwargs),
    )


def run_query(
    messages: list[dict[str, Any]],
    *,
    options: Any = None,
    **transport_kwargs: Any,
) -> None:
    async def _run() -> None:
        async for _ in open_stream(
            messages, options=options, **transport_kwargs
        ):
            pass

    anyio.run(_run)


def thinking_turn() -> list[dict[str, Any]]:
    return [
        _message(),
        assistant(
            [
                {
                    "type": "thinking",
                    "thinking": "Let me read the file first.",
                    "signature": "sig-1",
                },
                {"type": "text", "text": "Reading the file."},
            ],
            stop_reason="end_turn",
        ),
    ]


def agent_spans(span_exporter) -> list[Any]:
    return [
        span
        for span in span_exporter.get_finished_spans()
        if span.name.startswith("invoke_agent")
    ]


def exception_events(span) -> list[Any]:
    return [
        event for event in span.events if event.name.endswith(".exception")
    ]


def _result_reports_stop_reason() -> bool:
    return (
        "stop_reason" in inspect.signature(sdk_types.ResultMessage).parameters
    )


def _result_reports_errors() -> bool:
    return "errors" in inspect.signature(sdk_types.ResultMessage).parameters


def _result_reports_api_error_status() -> bool:
    return (
        "api_error_status"
        in inspect.signature(sdk_types.ResultMessage).parameters
    )


def _sdk_has_server_tool_blocks() -> bool:
    return hasattr(sdk_types, "ServerToolUseBlock")


def test_single_turn_emits_one_agent_span(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    run_query(single_turn())

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    assert span.name == AGENT_SPAN
    assert span.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert span.attributes["gen_ai.agent.name"] == "claude-agent-sdk"


def test_native_tracing_skips_instrumentation(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    options = ClaudeAgentOptions(
        env={
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
            "OTEL_TRACES_EXPORTER": "otlp",
        }
    )
    run_query(single_turn(), options=options)

    assert agent_spans(span_exporter) == []


def test_native_tracing_without_exporter_still_instruments(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    options = ClaudeAgentOptions(
        env={
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
        }
    )
    run_query(single_turn(), options=options)

    assert len(agent_spans(span_exporter)) == 1


def test_native_tracing_with_empty_exporter_still_instruments(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # An empty exporter means unset: the CLI exports nothing, so the span has
    # to come from this instrumentation.
    options = ClaudeAgentOptions(
        env={
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
            "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
            "OTEL_TRACES_EXPORTER": "",
        }
    )
    run_query(single_turn(), options=options)

    assert len(agent_spans(span_exporter)) == 1


def test_suppressed_query_emits_no_telemetry(
    span_exporter, metric_reader, instrument_claude_agent_sdk
) -> None:
    async def _run() -> list[Any]:
        with suppress_instrumentation():
            return [message async for message in open_stream(single_turn())]

    messages = anyio.run(_run)

    # The suppressed call still returns the SDK stream; only telemetry is off.
    assert len(messages) == len(single_turn())
    assert span_exporter.get_finished_spans() == ()
    assert metric_reader.get_metrics_data() is None


def test_session_id_reported_as_conversation_id(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    run_query(single_turn())

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.conversation.id"] == "session-1"


def test_conversation_id_falls_back_to_result_message(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            assistant([{"type": "text", "text": "hi"}]),
            result(session_id="session-from-result"),
        ]
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.conversation.id"] == "session-from-result"


def test_sdk_session_id_overrides_inherited_conversation_id(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    token = otel_context.attach(with_conversation_id("parent-conversation"))
    try:
        run_query(single_turn())
    finally:
        otel_context.detach(token)

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.conversation.id"] == "session-1"


class _NestedTelemetryTransport(ReplayTransport):
    """Starts an instrumented call on every read of the stream.

    Stands in for a hook or a nested library that emits telemetry while the
    caller is consuming ``query()``.
    """

    def __init__(self, messages: list[dict[str, Any]], handler: Any) -> None:
        super().__init__(messages)
        self._handler = handler

    def read_messages(self):
        inner = super().read_messages()

        async def gen():
            async for message in inner:
                invocation = self._handler.invoke_local_agent(
                    agent_name="nested"
                )
                invocation.stop()
                yield message

        return gen()


def _run_with_nested_telemetry(
    messages: list[dict[str, Any]], options: Any, handler: Any
) -> None:
    async def _run() -> None:
        stream = claude_agent_sdk.query(
            prompt="continue",
            options=options,
            transport=_NestedTelemetryTransport(messages, handler),
        )
        async for _ in stream:
            pass

    anyio.run(_run)


def _nested_conversation_ids(span_exporter) -> set[Any]:
    nested = [
        span
        for span in agent_spans(span_exporter)
        if span.attributes.get("gen_ai.agent.name") == "nested"
    ]
    assert nested
    return {span.attributes["gen_ai.conversation.id"] for span in nested}


def _resumed_messages() -> list[dict[str, Any]]:
    return [
        _message(session_id="session-resumed"),
        assistant(
            [{"type": "text", "text": "hi"}], session_id="session-resumed"
        ),
        result(session_id="session-resumed"),
    ]


def test_resumed_session_scopes_nested_telemetry(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    # A resumed run continues a known session, so telemetry started while its
    # stream is read belongs to that session rather than to an ambient one.
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    token = otel_context.attach(with_conversation_id("ambient-conversation"))
    try:
        _run_with_nested_telemetry(
            _resumed_messages(),
            ClaudeAgentOptions(resume="session-resumed"),
            handler,
        )
    finally:
        otel_context.detach(token)

    assert _nested_conversation_ids(span_exporter) == {"session-resumed"}


def test_forked_session_does_not_take_the_resumed_id(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    # fork_session starts a new conversation, so the resumed session's id
    # must not be pushed onto telemetry of the forking run.
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    token = otel_context.attach(with_conversation_id("ambient-conversation"))
    try:
        _run_with_nested_telemetry(
            _resumed_messages(),
            ClaudeAgentOptions(resume="session-resumed", fork_session=True),
            handler,
        )
    finally:
        otel_context.detach(token)

    assert _nested_conversation_ids(span_exporter) == {"ambient-conversation"}


def test_usage_comes_from_result_message(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # Assistant messages add up to 20/38; the ResultMessage says 32/38. Counting
    # both would report 52/76, so this pins the authoritative source.
    run_query(single_turn(assistant_usage=(12, 30), result_usage=(32, 38)))

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == 32
    assert span.attributes["gen_ai.usage.output_tokens"] == 38


def test_cache_tokens_are_counted_as_input(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            _message(),
            assistant(
                [{"type": "text", "text": "hi"}],
                usage=(10, 5),
                cache_read=1000,
                cache_creation=200,
                stop_reason="end_turn",
            ),
            result(usage=(10, 5), cache_read=1000, cache_creation=200),
        ]
    )

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.usage.input_tokens"] == 1210
    assert span.attributes["gen_ai.usage.output_tokens"] == 5


@pytest.mark.skipif(
    not _result_reports_stop_reason(),
    reason="this claude-agent-sdk release does not report stop_reason",
)
@pytest.mark.parametrize(
    ("raw_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_call"),
        ("pause_turn", "pause_turn"),
    ],
)
def test_finish_reason_normalized_to_finish_reason_vocabulary(
    span_exporter, instrument_claude_agent_sdk, raw_reason, expected
) -> None:
    messages = single_turn()
    messages[-1] = result(stop_reason=raw_reason)

    run_query(messages)

    span = agent_spans(span_exporter)[0]
    assert span.attributes["gen_ai.response.finish_reasons"] == (expected,)


def test_result_without_usage_exports_no_tokens(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # Assistant messages report usage, but the terminal ResultMessage carries
    # none: the fallback must not turn unavailable totals into token counts.
    messages = single_turn()
    messages[-1] = result(usage=None)
    run_query(messages)

    span = agent_spans(span_exporter)[0]
    assert "gen_ai.usage.input_tokens" not in span.attributes
    assert "gen_ai.usage.output_tokens" not in span.attributes


def test_result_error_marks_agent_span_failed(
    span_exporter, metric_reader, capture
) -> None:
    # The SDK reports a failed run through ResultMessage.is_error without
    # raising, so the span must not stay UNSET.
    messages = single_turn()
    messages[-1] = result(
        usage=(20, 38),
        is_error=True,
        errors=["the agent run failed"],
    )
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "error_during_execution"
    assert agent.attributes["gen_ai.usage.input_tokens"] == 20
    assert agent.attributes["gen_ai.usage.output_tokens"] == 38
    assert exception_events(agent) == []
    _assert_call_counts(metric_reader, inference_calls=2, tool_calls=1)


def test_result_error_with_success_subtype(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # A failed API call is reported with subtype "success"; recording that as
    # error.type would claim the run succeeded, so it falls back to _OTHER.
    messages = single_turn()
    messages[-1] = result(is_error=True, subtype="success")
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "_OTHER"


@pytest.mark.skipif(
    _result_reports_api_error_status(),
    reason="this claude-agent-sdk release reports api_error_status",
)
def test_result_error_falls_back_without_api_status_field(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # Releases before the field existed have no attribute to read at all:
    # getattr must leave error.type at _OTHER instead of raising.
    messages = single_turn()
    messages[-1] = result(is_error=True, subtype="success")
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "_OTHER"


@pytest.mark.skipif(
    not _result_reports_api_error_status(),
    reason="this claude-agent-sdk release does not report api_error_status",
)
def test_result_error_with_success_subtype_uses_api_status(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    # The HTTP status of the failing call separates a 429 from a 529, so it is
    # a better error.type than the generic fallback when the SDK reports it.
    messages = single_turn()
    messages[-1] = result(
        is_error=True, subtype="success", api_error_status=429
    )
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "429"
    assert agent.status.description == "429"


@pytest.mark.skipif(
    not _result_reports_errors(),
    reason="this claude-agent-sdk release does not report errors",
)
@pytest.mark.parametrize(
    ("mode", "hook"),
    [
        ("SPAN_ONLY", False),
        ("SPAN_AND_EVENT", False),
        ("EVENT_ONLY", False),
        ("NO_CONTENT", True),
    ],
)
def test_result_error_description_uses_subtype_only(
    span_exporter, tracer_provider, monkeypatch, mode, hook
) -> None:
    # The per-error text is user data; no capture mode may put it in the span.
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode
    )
    instrumentor = claude_agent_sdk_instrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        completion_hook=_RecordingHook() if hook else None,
    )
    try:
        messages = single_turn()
        messages[-1] = result(
            usage=(20, 38),
            is_error=True,
            errors=["the agent run failed"],
        )
        run_query(messages)
    finally:
        instrumentor.uninstrument()

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert agent.status.description == "error_during_execution"
    assert "the agent run failed" not in agent.status.description


def test_stream_error_marks_agent_span_failed(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    messages = single_turn()
    with pytest.raises(Exception, match="transport broke") as excinfo:
        run_query(messages, fail_after=2)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    # Newer SDK releases surface this as RuntimeError, older ones raise a plain
    # Exception; the span must report whichever reached the caller.
    assert agent.attributes["error.type"] == type(excinfo.value).__name__


def test_query_argument_error_ends_span_and_restores_context(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(TypeError):
            claude_agent_sdk.query()
        # The failed invocation must not stay current in the caller's context.
        assert trace.get_current_span() is caller

    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "TypeError"


def test_caller_closing_early_ends_span(
    span_exporter, metric_reader, capture
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        async for message in stream:
            if isinstance(message, sdk_types.AssistantMessage):
                break
        await stream.aclose()

    anyio.run(_run)

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    # Early-close semantics are tracked upstream; pin today's behaviour only.
    assert spans[0].status.status_code.name == "UNSET"
    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=1)


def test_thinking_block_as_reasoning_part(span_exporter, capture) -> None:
    run_query(thinking_turn())

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.output.messages" not in span.attributes
        return
    messages = get_content_attribute(span.attributes, "gen_ai.output.messages")
    assert messages[0]["parts"][0] == {
        "content": "Let me read the file first.",
        "type": "reasoning",
    }


def test_input_prompt_capture(span_exporter, capture) -> None:
    run_query(single_turn(), prompt="Read /tmp/a.txt")

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.input.messages" not in span.attributes
        return
    messages = get_content_attribute(span.attributes, "gen_ai.input.messages")
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"] == [
        {"content": "Read /tmp/a.txt", "type": "text"}
    ]


def test_output_messages_capture(span_exporter, capture) -> None:
    run_query(single_turn())

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.output.messages" not in span.attributes
        return
    messages = get_content_attribute(span.attributes, "gen_ai.output.messages")
    # One message per SDK message keeps the turn boundaries the model saw.
    assert [message["role"] for message in messages] == [
        "assistant",
        "tool",
        "assistant",
    ]
    text_part, call_part = messages[0]["parts"]
    assert text_part == {"content": "Reading the file.", "type": "text"}
    assert call_part == {
        "arguments": {"file_path": "/tmp/a.txt"},
        "name": "Read",
        "id": "toolu_1",
        "type": "tool_call",
    }
    assert messages[1]["parts"] == [
        {"response": "hello", "id": "toolu_1", "type": "tool_call_response"}
    ]
    assert messages[2]["parts"] == [{"content": "Done: hello", "type": "text"}]


@pytest.mark.skipif(
    not _sdk_has_server_tool_blocks(),
    reason="this claude-agent-sdk release has no server-side tool blocks",
)
def test_server_tool_use_captured_as_tool_call(span_exporter, capture) -> None:
    # API-side tools (advisor, web search, ...) arrive as their own block
    # type; the model requested them, so they belong in the output messages.
    messages = single_turn()
    messages[1] = assistant(
        [
            {
                "type": "server_tool_use",
                "id": "srv_1",
                "name": "advisor",
                "input": {"question": "what now"},
            }
        ]
    )
    run_query(messages)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.output.messages" not in span.attributes
        return
    outputs = get_content_attribute(span.attributes, "gen_ai.output.messages")
    assert outputs[0]["parts"] == [
        {
            "name": "advisor",
            "id": "srv_1",
            "server_tool_call": {"question": "what now", "type": "advisor"},
            "type": "server_tool_call",
        }
    ]


@pytest.mark.skipif(
    not _sdk_has_server_tool_blocks(),
    reason="this claude-agent-sdk release has no server-side tool blocks",
)
def test_server_tool_result_captured_as_tool_response(
    span_exporter, capture
) -> None:
    # An API-side tool's result comes back inside an assistant message; it
    # answers a call the model made, so it is a tool response part.
    messages = single_turn()
    messages.insert(
        2,
        assistant(
            [
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "toolu_1",
                    "content": {"type": "advisor_result", "text": "advice"},
                }
            ]
        ),
    )
    run_query(messages)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.output.messages" not in span.attributes
        return
    outputs = get_content_attribute(span.attributes, "gen_ai.output.messages")
    assert outputs[1]["parts"] == [
        {
            "server_tool_call_response": {
                "type": "advisor",
                "text": "advice",
            },
            "id": "toolu_1",
            "type": "server_tool_call_response",
        }
    ]


@pytest.mark.skipif(
    not _sdk_has_server_tool_blocks(),
    reason="this claude-agent-sdk release has no server-side tool blocks",
)
def test_unrecognised_server_tool_result_keeps_its_type(
    span_exporter, capture
) -> None:
    # Only results that name a server tool this instrumentation knows are
    # rewritten; anything else is reported as the provider sent it.
    messages = single_turn()
    messages.insert(
        2,
        assistant(
            [
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "toolu_1",
                    "content": {"type": "future_tool_result", "value": 1},
                }
            ]
        ),
    )
    run_query(messages)

    span = agent_spans(span_exporter)[0]
    if not capture:
        assert "gen_ai.output.messages" not in span.attributes
        return
    outputs = get_content_attribute(span.attributes, "gen_ai.output.messages")
    assert outputs[1]["parts"] == [
        {
            "server_tool_call_response": {
                "type": "future_tool_result",
                "value": 1,
            },
            "id": "toolu_1",
            "type": "server_tool_call_response",
        }
    ]


def test_subagent_messages_not_in_output(span_exporter, capture) -> None:
    # Sub-agent turns are skipped until they get their own spans, so their
    # text must not leak into this agent's output messages.
    messages = single_turn()
    sub = assistant([{"type": "text", "text": "sub-agent step"}])
    sub["parent_tool_use_id"] = "toolu_1"
    messages.insert(2, sub)
    run_query(messages)

    span = agent_spans(span_exporter)[0]
    if capture:
        assert (
            "sub-agent step" not in span.attributes["gen_ai.output.messages"]
        )


def test_agent_span_starts_in_creator_context(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("creator") as creator:
        stream = open_stream(single_turn())

    async def _drain() -> None:
        async for _ in stream:
            pass

    anyio.run(_drain)

    (agent,) = agent_spans(span_exporter)
    assert agent.parent is not None
    assert agent.parent.span_id == creator.get_span_context().span_id


def test_caller_context_restored_between_reads(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    tracer = tracer_provider.get_tracer("test")
    seen: list[int] = []

    async def _run() -> int:
        with tracer.start_as_current_span("caller") as caller:
            async for _ in open_stream(single_turn()):
                span_context = trace.get_current_span().get_span_context()
                seen.append(span_context.span_id)
            return caller.get_span_context().span_id

    caller_id = anyio.run(_run)

    assert seen
    assert set(seen) == {caller_id}
    (agent,) = agent_spans(span_exporter)
    assert agent.parent.span_id == caller_id


def test_caller_context_kept_while_stream_is_idle(
    span_exporter, tracer_provider, instrument_claude_agent_sdk
) -> None:
    # The agent span is only current while a chunk is read: it must not leak
    # into the caller's context after query() returns, after the stream is
    # drained, or after a read raises.
    tracer = tracer_provider.get_tracer("test")
    seen: list[int] = []

    async def _run() -> int:
        with tracer.start_as_current_span("caller") as caller:
            caller_id = caller.get_span_context().span_id
            stream = open_stream(single_turn())
            seen.append(trace.get_current_span().get_span_context().span_id)
            async for _ in stream:
                pass
            seen.append(trace.get_current_span().get_span_context().span_id)
            with pytest.raises(Exception, match="transport broke"):
                async for _ in open_stream(single_turn(), fail_after=2):
                    pass
            seen.append(trace.get_current_span().get_span_context().span_id)
            return caller_id

    caller_id = anyio.run(_run)

    assert seen == [caller_id, caller_id, caller_id]
    assert len(agent_spans(span_exporter)) == 2


def test_caller_exception_inside_aclosing_ends_agent_span(
    span_exporter, metric_reader, tracer_provider, capture
) -> None:
    tracer = tracer_provider.get_tracer("test")

    async def _run() -> tuple[int, int]:
        with tracer.start_as_current_span("caller") as caller:
            with pytest.raises(CallerError):
                stream = open_stream(single_turn())
                async with contextlib.aclosing(stream):
                    async for message in stream:
                        if isinstance(message, sdk_types.AssistantMessage):
                            raise CallerError("caller failed")
            current = trace.get_current_span().get_span_context()
            return caller.get_span_context().span_id, current.span_id

    caller_id, current_id = anyio.run(_run)

    # The caller's error only reaches the stream as aclose(), an early end.
    assert current_id == caller_id
    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "UNSET"
    assert "error.type" not in agent.attributes
    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=1)


@pytest.mark.parametrize("raise_error", [True, False])
@pytest.mark.parametrize(
    ("stop_after", "expected_calls"),
    [
        (sdk_types.SystemMessage, 0),
        (sdk_types.AssistantMessage, 1),
    ],
)
def test_dropped_stream_ends_agent_span_as_abandoned(
    span_exporter,
    metric_reader,
    tracer_provider,
    capture,
    raise_error,
    stop_after,
    expected_calls,
) -> None:
    tracer = tracer_provider.get_tracer("test")

    async def _run() -> tuple[int, int]:
        with tracer.start_as_current_span("caller") as caller:
            stream = open_stream(single_turn())
            error = CallerError("caller failed")
            message = None
            try:
                async for message in stream:
                    if isinstance(message, stop_after):
                        if raise_error:
                            raise error
                        break
            except CallerError as caught:
                assert caught is error
            else:
                assert not raise_error
            del stream, message
            gc.collect()
            current = trace.get_current_span().get_span_context()
            return caller.get_span_context().span_id, current.span_id

    caller_id, current_id = anyio.run(_run)

    assert current_id == caller_id
    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"] == "_OTHER"
    _assert_call_counts(
        metric_reader,
        inference_calls=expected_calls,
        tool_calls=expected_calls,
    )


def test_cancellation_marks_agent_span_failed(
    span_exporter, instrument_claude_agent_sdk
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn(), delay=5)
        with anyio.move_on_after(0.05):
            async for _ in stream:
                pass

    anyio.run(_run)

    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "ERROR"
    assert agent.attributes["error.type"].endswith("CancelledError")


def test_closing_twice_does_not_duplicate_spans(
    span_exporter, metric_reader, capture
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        async for message in stream:
            if isinstance(message, sdk_types.AssistantMessage):
                break
        await stream.aclose()
        await stream.aclose()

    anyio.run(_run)

    assert len(agent_spans(span_exporter)) == 1
    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=1)


def test_close_before_first_read_ends_span(
    span_exporter, metric_reader, capture
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        await stream.aclose()

    anyio.run(_run)

    assert len(agent_spans(span_exporter)) == 1
    _assert_call_counts(metric_reader, inference_calls=0, tool_calls=0)


def _metric_points(metric_reader) -> dict[str, list[Any]]:
    data = metric_reader.get_metrics_data()
    if data is None:
        return {}
    points: dict[str, list[Any]] = {}
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                points.setdefault(metric.name, []).extend(
                    metric.data.data_points
                )
    return points


def _assert_call_counts(
    metric_reader,
    *,
    inference_calls: int | None,
    tool_calls: int,
) -> None:
    points = _metric_points(metric_reader)
    if inference_calls is None or not patch._ASSISTANT_HAS_MESSAGE_ID:
        assert "gen_ai.invoke_agent.inference_calls" not in points
    else:
        assert [
            (p.count, p.sum)
            for p in points["gen_ai.invoke_agent.inference_calls"]
        ] == [(1, inference_calls)]
    assert [
        (p.count, p.sum) for p in points["gen_ai.invoke_agent.tool_calls"]
    ] == [(1, tool_calls)]


def test_call_counts_deduped_and_reported_regardless_of_capture(
    metric_reader, capture
) -> None:
    messages: list[dict[str, Any]] = [
        _message(),
        assistant(
            [
                {"type": "text", "text": "Step 1"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Read",
                    "input": {"file_path": "/tmp/a.txt"},
                },
            ],
            message_id="msg-1",
        ),
        assistant(
            [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Read",
                    "input": {"file_path": "/tmp/a.txt"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "Read",
                    "input": {"file_path": "/tmp/b.txt"},
                },
            ],
            message_id="msg-1",
        ),
        tool_result("toolu_1"),
        tool_result("toolu_2"),
        {
            **assistant(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_sub",
                        "name": "Read",
                        "input": {"file_path": "/tmp/sub.txt"},
                    }
                ],
                message_id="msg-sub",
            ),
            "parent_tool_use_id": "toolu_1",
        },
        assistant(
            [{"type": "text", "text": "Done"}],
            stop_reason="end_turn",
            message_id="msg-2",
        ),
        result(),
    ]
    run_query(messages)

    _assert_call_counts(metric_reader, inference_calls=2, tool_calls=2)


def test_call_counts_zero_tools(
    metric_reader, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            _message(),
            assistant(
                [{"type": "text", "text": "Hi"}],
                stop_reason="end_turn",
                message_id="msg-1",
            ),
            result(),
        ]
    )

    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=0)


def test_call_counts_recorded_on_stream_error(metric_reader, capture) -> None:
    messages = [
        _message(),
        assistant(
            [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Read",
                    "input": {"file_path": "/tmp/a.txt"},
                }
            ],
            message_id="msg-1",
        ),
        result(),
    ]
    with pytest.raises(Exception, match="transport broke"):
        run_query(messages, fail_after=2)

    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=1)


@pytest.mark.parametrize(
    "message_ids",
    [(None,), (None, "msg-2"), ("msg-1", None)],
)
def test_call_counts_inference_calls_unset_when_message_id_missing(
    metric_reader, instrument_claude_agent_sdk, message_ids
) -> None:
    messages: list[dict[str, Any]] = [_message()]
    for index, message_id in enumerate(message_ids, start=1):
        tool_id = f"toolu_{index}"
        messages.append(
            assistant(
                [
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": "Read",
                        "input": {"file_path": f"/tmp/{index}.txt"},
                    }
                ],
                message_id=message_id,
            )
        )
        messages.append(tool_result(tool_id))
    messages.append(result())
    run_query(messages)

    _assert_call_counts(
        metric_reader, inference_calls=None, tool_calls=len(message_ids)
    )


def test_call_counts_inference_calls_unset_without_sdk_message_id_field(
    monkeypatch, metric_reader, instrument_claude_agent_sdk
) -> None:
    monkeypatch.setattr(
        "opentelemetry.instrumentation.genai.claude_agent_sdk.patch._ASSISTANT_HAS_MESSAGE_ID",
        False,
        raising=False,
    )
    run_query(single_turn())

    _assert_call_counts(metric_reader, inference_calls=None, tool_calls=1)


def test_call_counts_skips_synthetic_non_error_message(
    metric_reader, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            _message(),
            assistant(
                [{"type": "text", "text": "Total cost: $0.00"}],
                model="<synthetic>",
                stop_reason="end_turn",
                message_id="msg-synthetic",
            ),
            result(),
        ]
    )

    _assert_call_counts(metric_reader, inference_calls=0, tool_calls=0)


def test_call_counts_mixed_real_and_synthetic_messages(
    metric_reader, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            _message(),
            assistant(
                [{"type": "text", "text": "Notice"}],
                model="<synthetic>",
                stop_reason="end_turn",
                message_id=None,
            ),
            assistant(
                [{"type": "text", "text": "Hi"}],
                stop_reason="end_turn",
                message_id="msg-1",
            ),
            assistant(
                [{"type": "text", "text": "Trailing"}],
                model="<synthetic>",
                stop_reason="end_turn",
                message_id="msg-synthetic",
            ),
            result(),
        ]
    )

    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=0)


def test_call_counts_counts_synthetic_error_message(
    metric_reader, instrument_claude_agent_sdk
) -> None:
    run_query(
        [
            _message(),
            assistant(
                [{"type": "text", "text": "API error: rate limited"}],
                model="<synthetic>",
                error="rate_limit",
                stop_reason="end_turn",
                message_id="msg-err",
            ),
            result(is_error=True),
        ]
    )

    _assert_call_counts(metric_reader, inference_calls=1, tool_calls=0)
