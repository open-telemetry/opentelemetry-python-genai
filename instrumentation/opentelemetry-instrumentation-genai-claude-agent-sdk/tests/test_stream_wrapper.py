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
from collections.abc import AsyncIterator, Callable, Generator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, cast

import anyio
import claude_agent_sdk
import pytest
from claude_agent_sdk import types as sdk_types
from claude_agent_sdk.types import ClaudeAgentOptions

from opentelemetry import context as otel_context
from opentelemetry import trace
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
)

if TYPE_CHECKING:
    from opentelemetry._logs import LogRecord
    from opentelemetry.instrumentation.genai.claude_agent_sdk import (
        ClaudeAgentSDKInstrumentor,
    )
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.trace import Span
    from opentelemetry.util.genai.types import (
        InputMessage,
        MessagePart,
        OutputMessage,
        ToolDefinition,
    )
    from opentelemetry.util.types import AttributeValue

AGENT_SPAN = "invoke_agent claude-agent-sdk"


class _CloseableMessageStream(Protocol):
    def __aiter__(self) -> _CloseableMessageStream: ...
    async def __anext__(self) -> sdk_types.Message: ...
    async def aclose(self) -> None: ...


class CallerError(Exception):
    """A caller-side failure raised while the stream is being consumed."""


class _RecordingHook:
    """A completion hook that is not the no-op, so content capture turns on."""

    def on_completion(
        self,
        *,
        inputs: list[InputMessage],
        outputs: list[OutputMessage],
        system_instruction: list[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
        span: Span | None = None,
        log_record: LogRecord | None = None,
    ) -> None:
        return None


def claude_agent_sdk_instrumentor() -> ClaudeAgentSDKInstrumentor:
    from opentelemetry.instrumentation.genai.claude_agent_sdk import (
        ClaudeAgentSDKInstrumentor,
    )

    return ClaudeAgentSDKInstrumentor()


@pytest.fixture(params=["NO_CONTENT", "SPAN_ONLY"])
def capture(
    request: pytest.FixtureRequest,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[bool, None, None]:
    mode = cast("str", request.param)
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode
    )
    instrumentor = claude_agent_sdk_instrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider)
    yield mode != "NO_CONTENT"
    instrumentor.uninstrument()


def open_stream(
    messages: list[dict[str, Any]],
    *,
    prompt: str = "Read /tmp/a.txt",
    options: ClaudeAgentOptions | None = None,
    delay: float = 0,
    fail_after: int | None = None,
) -> _CloseableMessageStream:
    return cast(
        "_CloseableMessageStream",
        claude_agent_sdk.query(
            prompt=prompt,
            options=options or ClaudeAgentOptions(),
            transport=ReplayTransport(
                messages, delay=delay, fail_after=fail_after
            ),
        ),
    )


def run_query(
    messages: list[dict[str, Any]],
    *,
    prompt: str = "Read /tmp/a.txt",
    options: ClaudeAgentOptions | None = None,
    delay: float = 0,
    fail_after: int | None = None,
) -> None:
    async def _run() -> None:
        async for _ in open_stream(
            messages,
            prompt=prompt,
            options=options,
            delay=delay,
            fail_after=fail_after,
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


def agent_spans(span_exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [
        span
        for span in span_exporter.get_finished_spans()
        if span.name.startswith("invoke_agent")
    ]


def _attrs(span: ReadableSpan) -> Mapping[str, AttributeValue]:
    assert span.attributes is not None
    return span.attributes


def exception_events(span: ReadableSpan) -> list[Event]:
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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    run_query(single_turn())

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    span = spans[0]
    attrs = _attrs(span)
    assert span.name == AGENT_SPAN
    assert attrs["gen_ai.operation.name"] == "invoke_agent"
    assert attrs["gen_ai.agent.name"] == "claude-agent-sdk"


def test_native_tracing_skips_instrumentation(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    async def _run() -> list[sdk_types.Message]:
        with suppress_instrumentation():
            return [message async for message in open_stream(single_turn())]

    messages = anyio.run(_run)

    # The suppressed call still returns the SDK stream; only telemetry is off.
    assert len(messages) == len(single_turn())
    assert span_exporter.get_finished_spans() == ()
    assert metric_reader.get_metrics_data() is None


def test_session_id_reported_as_conversation_id(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    run_query(single_turn())

    span = agent_spans(span_exporter)[0]
    assert _attrs(span)["gen_ai.conversation.id"] == "session-1"


def test_conversation_id_falls_back_to_result_message(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    run_query(
        [
            assistant([{"type": "text", "text": "hi"}]),
            result(session_id="session-from-result"),
        ]
    )

    span = agent_spans(span_exporter)[0]
    assert _attrs(span)["gen_ai.conversation.id"] == "session-from-result"


def test_sdk_session_id_overrides_inherited_conversation_id(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    token = otel_context.attach(with_conversation_id("parent-conversation"))
    try:
        run_query(single_turn())
    finally:
        otel_context.detach(token)

    span = agent_spans(span_exporter)[0]
    assert _attrs(span)["gen_ai.conversation.id"] == "session-1"


class _NestedTelemetryTransport(ReplayTransport):
    """Starts an instrumented call on every read of the stream.

    Stands in for a hook or a nested library that emits telemetry while the
    caller is consuming ``query()``.
    """

    def __init__(
        self, messages: list[dict[str, Any]], handler: TelemetryHandler
    ) -> None:
        super().__init__(messages)
        self._handler = handler

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        inner = super().read_messages()

        async def gen() -> AsyncIterator[dict[str, Any]]:
            async for message in inner:
                invocation = self._handler.invoke_local_agent(
                    agent_name="nested"
                )
                invocation.stop()
                yield message

        return gen()


def _run_with_nested_telemetry(
    messages: list[dict[str, Any]],
    options: ClaudeAgentOptions,
    handler: TelemetryHandler,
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


def _nested_conversation_ids(
    span_exporter: InMemorySpanExporter,
) -> set[str]:
    nested = [
        span
        for span in agent_spans(span_exporter)
        if _attrs(span).get("gen_ai.agent.name") == "nested"
    ]
    assert nested
    ids: set[str] = set()
    for span in nested:
        conversation_id = _attrs(span)["gen_ai.conversation.id"]
        assert isinstance(conversation_id, str)
        ids.add(conversation_id)
    return ids


def _resumed_messages() -> list[dict[str, Any]]:
    return [
        _message(session_id="session-resumed"),
        assistant(
            [{"type": "text", "text": "hi"}], session_id="session-resumed"
        ),
        result(session_id="session-resumed"),
    ]


def test_resumed_session_scopes_nested_telemetry(
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    # Assistant messages add up to 20/38; the ResultMessage says 32/38. Counting
    # both would report 52/76, so this pins the authoritative source.
    run_query(single_turn(assistant_usage=(12, 30), result_usage=(32, 38)))

    attrs = _attrs(agent_spans(span_exporter)[0])
    assert attrs["gen_ai.usage.input_tokens"] == 32
    assert attrs["gen_ai.usage.output_tokens"] == 38


def test_cache_tokens_are_counted_as_input(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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

    attrs = _attrs(agent_spans(span_exporter)[0])
    assert attrs["gen_ai.usage.input_tokens"] == 1210
    assert attrs["gen_ai.usage.output_tokens"] == 5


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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
    raw_reason: str,
    expected: str,
) -> None:
    messages = single_turn()
    messages[-1] = result(stop_reason=raw_reason)

    run_query(messages)

    span = agent_spans(span_exporter)[0]
    assert _attrs(span)["gen_ai.response.finish_reasons"] == (expected,)


def test_result_without_usage_exports_no_tokens(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    # Assistant messages report usage, but the terminal ResultMessage carries
    # none: the fallback must not turn unavailable totals into token counts.
    messages = single_turn()
    messages[-1] = result(usage=None)
    run_query(messages)

    attrs = _attrs(agent_spans(span_exporter)[0])
    assert "gen_ai.usage.input_tokens" not in attrs
    assert "gen_ai.usage.output_tokens" not in attrs


def test_result_error_marks_agent_span_failed(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    attrs = _attrs(agent)
    assert agent.status.status_code.name == "ERROR"
    assert attrs["error.type"] == "error_during_execution"
    assert attrs["gen_ai.usage.input_tokens"] == 20
    assert attrs["gen_ai.usage.output_tokens"] == 38
    assert exception_events(agent) == []


def test_result_error_with_success_subtype(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    # A failed API call is reported with subtype "success"; recording that as
    # error.type would claim the run succeeded, so it falls back to _OTHER.
    messages = single_turn()
    messages[-1] = result(is_error=True, subtype="success")
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert _attrs(agent)["error.type"] == "_OTHER"


@pytest.mark.skipif(
    _result_reports_api_error_status(),
    reason="this claude-agent-sdk release reports api_error_status",
)
def test_result_error_falls_back_without_api_status_field(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    # Releases before the field existed have no attribute to read at all:
    # getattr must leave error.type at _OTHER instead of raising.
    messages = single_turn()
    messages[-1] = result(is_error=True, subtype="success")
    run_query(messages)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    assert _attrs(agent)["error.type"] == "_OTHER"


@pytest.mark.skipif(
    not _result_reports_api_error_status(),
    reason="this claude-agent-sdk release does not report api_error_status",
)
def test_result_error_with_success_subtype_uses_api_status(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    assert _attrs(agent)["error.type"] == "429"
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
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    hook: bool,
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
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    messages = single_turn()
    with pytest.raises(Exception, match="transport broke") as excinfo:
        run_query(messages, fail_after=2)

    agent = agent_spans(span_exporter)[0]
    assert agent.status.status_code.name == "ERROR"
    # Newer SDK releases surface this as RuntimeError, older ones raise a plain
    # Exception; the span must report whichever reached the caller.
    assert _attrs(agent)["error.type"] == type(excinfo.value).__name__


def test_query_argument_error_ends_span_and_restores_context(
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    tracer = tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("caller") as caller:
        with pytest.raises(TypeError):
            cast("Callable[[], object]", claude_agent_sdk.query)()
        # The failed invocation must not stay current in the caller's context.
        assert trace.get_current_span() is caller

    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "ERROR"
    assert _attrs(agent)["error.type"] == "TypeError"


def test_caller_closing_early_ends_span(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        async for _ in stream:
            break
        await stream.aclose()

    anyio.run(_run)

    spans = agent_spans(span_exporter)
    assert len(spans) == 1
    # Early-close semantics are tracked upstream; pin today's behaviour only.
    assert spans[0].status.status_code.name == "UNSET"


def test_thinking_block_as_reasoning_part(
    span_exporter: InMemorySpanExporter, capture: bool
) -> None:
    run_query(thinking_turn())

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.output.messages" not in attrs
        return
    messages = get_content_attribute(attrs, "gen_ai.output.messages")
    assert messages[0]["parts"][0] == {
        "content": "Let me read the file first.",
        "type": "reasoning",
    }


def test_input_prompt_capture(
    span_exporter: InMemorySpanExporter, capture: bool
) -> None:
    run_query(single_turn(), prompt="Read /tmp/a.txt")

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.input.messages" not in attrs
        return
    messages = get_content_attribute(attrs, "gen_ai.input.messages")
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"] == [
        {"content": "Read /tmp/a.txt", "type": "text"}
    ]


def test_output_messages_capture(
    span_exporter: InMemorySpanExporter, capture: bool
) -> None:
    run_query(single_turn())

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.output.messages" not in attrs
        return
    messages = get_content_attribute(attrs, "gen_ai.output.messages")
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
def test_server_tool_use_captured_as_tool_call(
    span_exporter: InMemorySpanExporter, capture: bool
) -> None:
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

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.output.messages" not in attrs
        return
    outputs = get_content_attribute(attrs, "gen_ai.output.messages")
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
    span_exporter: InMemorySpanExporter, capture: bool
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

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.output.messages" not in attrs
        return
    outputs = get_content_attribute(attrs, "gen_ai.output.messages")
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
    span_exporter: InMemorySpanExporter, capture: bool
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

    attrs = _attrs(agent_spans(span_exporter)[0])
    if not capture:
        assert "gen_ai.output.messages" not in attrs
        return
    outputs = get_content_attribute(attrs, "gen_ai.output.messages")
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


def test_subagent_messages_not_in_output(
    span_exporter: InMemorySpanExporter, capture: bool
) -> None:
    # Sub-agent turns are skipped until they get their own spans, so their
    # text must not leak into this agent's output messages.
    messages = single_turn()
    sub = assistant([{"type": "text", "text": "sub-agent step"}])
    sub["parent_tool_use_id"] = "toolu_1"
    messages.insert(2, sub)
    run_query(messages)

    attrs = _attrs(agent_spans(span_exporter)[0])
    if capture:
        outputs = get_content_attribute(attrs, "gen_ai.output.messages")
        assert all(
            part.get("content") != "sub-agent step"
            for message in outputs
            for part in message["parts"]
        )


def test_agent_span_starts_in_creator_context(
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    assert agent.parent is not None
    assert agent.parent.span_id == caller_id


def test_caller_context_kept_while_stream_is_idle(
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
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
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    tracer = tracer_provider.get_tracer("test")

    async def _run() -> tuple[int, int]:
        with tracer.start_as_current_span("caller") as caller:
            with pytest.raises(CallerError):
                stream = open_stream(single_turn())
                async with contextlib.aclosing(stream):
                    seen = 0
                    async for _ in stream:
                        seen += 1
                        if seen == 2:
                            raise CallerError("caller failed")
            current = trace.get_current_span().get_span_context()
            return caller.get_span_context().span_id, current.span_id

    caller_id, current_id = anyio.run(_run)

    # The caller's error only reaches the stream as aclose(), an early end.
    assert current_id == caller_id
    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "UNSET"
    assert "error.type" not in _attrs(agent)


@pytest.mark.parametrize("raise_error", [True, False])
def test_dropped_stream_ends_agent_span_as_abandoned(
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
    raise_error: bool,
) -> None:
    tracer = tracer_provider.get_tracer("test")

    async def _run() -> tuple[int, int]:
        with tracer.start_as_current_span("caller") as caller:
            stream = open_stream(single_turn())
            error = CallerError("caller failed")
            message: sdk_types.Message | None = None
            try:
                async for message in stream:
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
    assert _attrs(agent)["error.type"] == "_OTHER"


def test_cancellation_marks_agent_span_failed(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn(), delay=5)
        with anyio.move_on_after(0.05):
            async for _ in stream:
                pass

    anyio.run(_run)

    (agent,) = agent_spans(span_exporter)
    assert agent.status.status_code.name == "ERROR"
    error_type = _attrs(agent)["error.type"]
    assert isinstance(error_type, str)
    assert error_type.endswith("CancelledError")


def test_closing_twice_does_not_duplicate_spans(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        async for _ in stream:
            break
        await stream.aclose()
        await stream.aclose()

    anyio.run(_run)

    assert len(agent_spans(span_exporter)) == 1


def test_close_before_first_read_ends_span(
    span_exporter: InMemorySpanExporter,
    instrument_claude_agent_sdk: ClaudeAgentSDKInstrumentor,
) -> None:
    async def _run() -> None:
        stream = open_stream(single_turn())
        await stream.aclose()

    anyio.run(_run)

    assert len(agent_spans(span_exporter)) == 1
