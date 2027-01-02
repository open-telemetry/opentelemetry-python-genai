# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
"""Instrumentation for ``claude_agent_sdk.query``."""

from __future__ import annotations

import importlib
import os
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any, cast

from claude_agent_sdk.types import (
    AssistantMessage,
    ClaudeAgentOptions,
    Message,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.utils import (
    is_instrumentation_enabled,
    unwrap,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import LocalAgentInvocation
from opentelemetry.util.genai.iterator_capture import IteratorCapture
from opentelemetry.util.genai.stream import AsyncStreamWrapper
from opentelemetry.util.genai.types import (
    BlobPart,
    Error,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    ReasoningPart,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
)
from opentelemetry.util.genai.utils import decode_base64, image_from_url

if TYPE_CHECKING:
    from claude_agent_sdk.types import (
        ConversationResetMessage,
        ModelUsage,
        ServerToolResultBlock,
        ServerToolUseBlock,
    )
else:
    try:  # server-side tool blocks only exist in newer SDK releases
        from claude_agent_sdk.types import (
            ServerToolResultBlock,
            ServerToolUseBlock,
        )
    except ImportError:  # pragma: no cover - runs on the oldest supported SDK

        class ServerToolUseBlock:
            pass

        class ServerToolResultBlock:
            pass

    try:  # only exists in newer SDK releases
        from claude_agent_sdk.types import ConversationResetMessage
    except ImportError:  # pragma: no cover - runs on the oldest supported SDK

        class ConversationResetMessage:
            pass


DEFAULT_AGENT_NAME = "claude-agent-sdk"

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_call",
}

# Server-side tools the model can invoke. The payload's `type` carries the
# tool name, the same way the Anthropic instrumentation emits it. Spelled
# out here because the SDK's ServerToolName literal lives in a module the
# oldest supported release does not ship.
_SERVER_TOOL_NAMES = frozenset(
    {
        "advisor",
        "web_search",
        "web_fetch",
        "code_execution",
        "bash_code_execution",
        "text_editor_code_execution",
        "tool_search_tool_regex",
        "tool_search_tool_bm25",
    }
)


def _server_tool_response(content: dict[str, Any]) -> dict[str, Any]:
    """Replace a server tool result's type with the tool that produced it.

    The Anthropic instrumentation emits the tool name as the payload's
    `type` (`web_search_tool_result` becomes `web_search`). Here the SDK
    hands over the provider's content, whose type is the result type
    (`advisor_result` for `advisor`), so the rewrite starts from that.
    Result types that do not name a known server tool pass through as they
    are, which is what that instrumentation does for unrecognised results.
    """
    response = dict(content)
    result_type = response.get("type")
    if isinstance(result_type, str) and result_type.endswith("_result"):
        name = result_type[: -len("_result")]
        if name in _SERVER_TOOL_NAMES:
            response["type"] = name
    return response


def _finish_reason(stop_reason: str) -> str:
    return _FINISH_REASONS.get(stop_reason, stop_reason)


def _input_tokens(usage: dict[str, Any]) -> int | None:
    components = [
        usage.get("input_tokens"),
        usage.get("cache_read_input_tokens"),
        usage.get("cache_creation_input_tokens"),
    ]
    if all(component is None for component in components):
        return None
    return sum(component or 0 for component in components)


def _model_usage_input_tokens(usage: ModelUsage) -> int:
    return sum(
        usage.get(key) or 0
        for key in (
            "inputTokens",
            "cacheReadInputTokens",
            "cacheCreationInputTokens",
        )
    )


def _add_tokens(total: int | None, tokens: int | None) -> int | None:
    if tokens is None:
        return total
    return (total or 0) + tokens


def _token_totals(
    model_usage: dict[str, ModelUsage] | None,
    turn_input_tokens: int | None,
    turn_output_tokens: int | None,
    use_turn_totals: bool,
) -> tuple[int | None, int | None]:
    """Token totals for the whole run.

    A streaming prompt runs several turns inside one span. ``usage`` on a
    result covers only its own turn, while ``modelUsage`` is a running total
    for the run and the field the SDK recommends for accounting, subagents
    included.

    ``modelUsage`` is not always this run's own total: a resumed or forked
    session "continues from the totals its transcript saved, when they have
    them (so the first result already carries the earlier turns)", per the SDK
    types. An earlier run's baseline is never visible here, so the difference
    cannot be taken; such a run sums per-turn usage instead, which is this
    run's own spend but excludes subagent calls. A conversation reset zeroes
    ``modelUsage`` mid-run, so the caller takes these totals once per
    conversation and adds them up.
    """
    if model_usage and not use_turn_totals:
        return (
            sum(
                _model_usage_input_tokens(entry)
                for entry in model_usage.values()
            ),
            sum(
                entry.get("outputTokens") or 0
                for entry in model_usage.values()
            ),
        )
    return turn_input_tokens, turn_output_tokens


def _as_mapping(value: object) -> Mapping[str, object]:
    """Read a JSON object as a mapping; anything else reads as empty."""
    return (
        cast("Mapping[str, object]", value)
        if isinstance(value, Mapping)
        else {}
    )


def _image_part(source: object) -> MessagePart | None:
    """Part for an inline or URL image; other sources and bad data are skipped."""
    source_map = _as_mapping(source)
    if source_map.get("type") == "url":
        url = source_map.get("url")
        return image_from_url(url) if isinstance(url, str) and url else None
    data = source_map.get("data")
    if source_map.get("type") != "base64" or not isinstance(data, str):
        return None
    content = decode_base64(data)
    if content is None:
        return None
    mime_type = source_map.get("media_type")
    return BlobPart(
        mime_type=mime_type if isinstance(mime_type, str) else None,
        modality=Modality.IMAGE,
        content=content,
    )


def _prompt_message(item: object) -> InputMessage | None:
    """Input message for one streamed prompt, if it carries user content."""
    message = _as_mapping(item)
    if message.get("type", "user") != "user":
        return None
    content = _as_mapping(message.get("message")).get("content")
    parts: list[MessagePart] = []
    if isinstance(content, str):
        parts.append(TextPart(content=content))
    elif isinstance(content, list):
        for block in cast("list[object]", content):
            block_map = _as_mapping(block)
            text = block_map.get("text", "")
            if block_map.get("type") == "text" and isinstance(text, str):
                parts.append(TextPart(content=text))
            elif block_map.get("type") == "image":
                image = _image_part(block_map.get("source"))
                if image is not None:
                    parts.append(image)
    else:
        return None
    if not parts:
        return None
    return InputMessage(role="user", parts=parts)


def _input_messages(snapshot: object) -> list[InputMessage]:
    """Input messages for a prompt, which is either text or a stream of them."""
    if isinstance(snapshot, str):
        return [InputMessage(role="user", parts=[TextPart(content=snapshot)])]
    if not isinstance(snapshot, list):
        return []
    messages: list[InputMessage] = []
    for item in cast("list[object]", snapshot):
        message = _prompt_message(item)
        if message is not None:
            messages.append(message)
    return messages


def _record_prompts(
    invocation: LocalAgentInvocation, capture: IteratorCapture
) -> None:
    """Record the prompts the SDK consumed, if any."""
    messages = capture.extract(_input_messages)
    if messages:
        invocation.input_messages = messages


def _seeded_with_prior_totals(options: ClaudeAgentOptions | None) -> bool:
    """Whether ``modelUsage`` starts from totals an earlier run already spent.

    Every entry point that continues an existing transcript does: an explicit
    ``resume``, a fork of one, and ``continue_conversation``, which picks up the
    most recent conversation in the directory. ``resume_session_at`` and
    ``resume_drops_turn`` only narrow a ``resume``, so they add nothing here.

    The same flags can also be passed through ``extra_args``, where a key may
    hold its value (``resume=<id>``). The SDK's own resume check reads them the
    same way, and counts ``from-pr`` as a resume too.
    """
    if options is None:
        return False
    extra_flags = {key.partition("=")[0] for key in options.extra_args}
    return bool(
        options.resume
        or options.fork_session
        or options.continue_conversation
        or extra_flags & {"resume", "continue", "from-pr"}
    )


def _resumed_session_id(options: ClaudeAgentOptions | None) -> str | None:
    """Id of the session this run resumes; a forked run starts a new one.

    Seeded up front: an id assigned after start doesn't reach the context.
    """
    if options is None or options.fork_session:
        return None
    return options.resume or None


def _native_tracing_enabled(options: ClaudeAgentOptions | None) -> bool:
    env = {**os.environ, **(options.env if options else {})}
    return (
        env.get("CLAUDE_CODE_ENABLE_TELEMETRY") == "1"
        and env.get("CLAUDE_CODE_ENHANCED_TELEMETRY_BETA") == "1"
        and (env.get("OTEL_TRACES_EXPORTER") or "none") != "none"
    )


class ClaudeAgentStreamWrapper(AsyncStreamWrapper[Message]):
    def __init__(
        self,
        stream: AsyncIterator[Message],
        invocation: LocalAgentInvocation,
        *,
        prompts_capture: IteratorCapture,
        carries_prior_totals: bool = False,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_invocation = invocation
        self._self_prompts_capture = prompts_capture
        self._self_outputs: list[OutputMessage] = []
        self._self_turn_input_tokens: int | None = None
        self._self_turn_output_tokens: int | None = None
        self._self_model_usage: dict[str, ModelUsage] | None = None
        self._self_use_turn_totals = carries_prior_totals
        # Totals of the conversations a reset has already closed.
        self._self_closed_input_tokens: int | None = None
        self._self_closed_output_tokens: int | None = None
        self._self_result_error: Error | None = None
        self._self_sdk_session_seen = False

    def _process_chunk(self, chunk: Message) -> None:
        # Sub-agent messages are skipped until sub-agents get their own spans.
        if isinstance(chunk, AssistantMessage):
            if chunk.parent_tool_use_id is None:
                self._handle_assistant(chunk)
        elif isinstance(chunk, UserMessage):
            if chunk.parent_tool_use_id is None:
                self._handle_user(chunk)
        elif isinstance(chunk, ResultMessage):
            self._handle_result(chunk)
        elif isinstance(chunk, SystemMessage):
            self._handle_system(chunk)
        elif isinstance(chunk, ConversationResetMessage):
            self._close_conversation()

    def _set_conversation_id(self, session_id: str) -> None:
        # The first SDK session id wins; the init message and the result agree.
        if self._self_sdk_session_seen:
            return
        self._self_invocation.conversation_id = session_id
        self._self_sdk_session_seen = True

    def _handle_system(self, chunk: SystemMessage) -> None:
        if chunk.subtype != "init":
            return
        session_id = chunk.data.get("session_id")
        if isinstance(session_id, str) and session_id:
            self._set_conversation_id(session_id)

    def _handle_assistant(self, chunk: AssistantMessage) -> None:
        parts: list[MessagePart] = []
        for block in chunk.content:
            if isinstance(block, TextBlock) and block.text:
                if self._self_invocation.should_capture_content:
                    parts.append(TextPart(content=block.text))
            elif isinstance(block, ThinkingBlock) and block.thinking:
                if self._self_invocation.should_capture_content:
                    parts.append(ReasoningPart(content=block.thinking))
            elif isinstance(block, ToolUseBlock):
                if self._self_invocation.should_capture_content:
                    parts.append(
                        ToolCallRequestPart(
                            arguments=block.input,
                            name=block.name,
                            id=block.id,
                        )
                    )
            elif isinstance(block, ServerToolUseBlock):
                # API-side tools (advisor, web search, ...) are requested by
                # the model like any other tool; the API runs them, so the
                # caller never supplies a result.
                if self._self_invocation.should_capture_content:
                    parts.append(
                        ServerToolCallPart(
                            name=block.name,
                            server_tool_call={
                                **block.input,
                                "type": block.name,
                            },
                            id=block.id,
                        )
                    )
            elif isinstance(block, ServerToolResultBlock):
                # The API ran the tool, so its output is the response to the
                # call above rather than a client-side tool result.
                if self._self_invocation.should_capture_content:
                    parts.append(
                        ServerToolCallResponsePart(
                            server_tool_call_response=_server_tool_response(
                                block.content
                            ),
                            id=block.tool_use_id,
                        )
                    )
        if parts:
            self._self_outputs.append(
                OutputMessage(role="assistant", parts=parts)
            )

    def _handle_user(self, chunk: UserMessage) -> None:
        parts: list[MessagePart] = []
        if isinstance(chunk.content, list):
            for block in chunk.content:
                if isinstance(block, ToolResultBlock):
                    if self._self_invocation.should_capture_content:
                        parts.append(
                            ToolCallResponsePart(
                                response=block.content,
                                id=block.tool_use_id,
                            )
                        )
        if parts:
            self._self_outputs.append(OutputMessage(role="tool", parts=parts))

    def _handle_result(self, chunk: ResultMessage) -> None:
        if chunk.session_id:
            self._set_conversation_id(chunk.session_id)
        if chunk.usage:
            # Summed on arrival: keeping every turn's usage would grow with the
            # session just to compute these two numbers at the end.
            tokens = _input_tokens(chunk.usage)
            if tokens is not None:
                self._self_turn_input_tokens = (
                    self._self_turn_input_tokens or 0
                ) + tokens
            output = chunk.usage.get("output_tokens")
            if output is not None:
                self._self_turn_output_tokens = (
                    self._self_turn_output_tokens or 0
                ) + output
        # ``model_usage`` only exists in newer SDK releases. It is a running
        # total, so a result that omits it ends the cumulative series; keeping
        # an earlier snapshot would under-report the turns that followed.
        model_usage = getattr(chunk, "model_usage", None)
        self._self_model_usage = dict(model_usage) if model_usage else None
        # ``stop_reason`` only exists in newer SDK releases.
        stop_reason = getattr(chunk, "stop_reason", None)
        if stop_reason:
            self._self_invocation.finish_reasons = [
                _finish_reason(stop_reason)
            ]
        if chunk.is_error:
            # Failed API calls are reported with subtype "success". The
            # per-error text is user data, so only the type reaches the status.
            # Newer SDKs also carry the HTTP status of the failing call, which
            # tells a 429 from a 529; older SDKs and CLIs omit it.
            error_type = chunk.subtype
            if error_type == "success":
                status = getattr(chunk, "api_error_status", None)
                error_type = str(status) if status else "_OTHER"
            self._self_result_error = Error(
                message=error_type, type=error_type
            )

    def _run_totals(self) -> tuple[int | None, int | None]:
        """Closed conversations plus the current one."""
        input_tokens, output_tokens = _token_totals(
            self._self_model_usage,
            self._self_turn_input_tokens,
            self._self_turn_output_tokens,
            self._self_use_turn_totals,
        )
        return (
            _add_tokens(self._self_closed_input_tokens, input_tokens),
            _add_tokens(self._self_closed_output_tokens, output_tokens),
        )

    def _close_conversation(self) -> None:
        """Keep the totals so far; a reset starts ``modelUsage`` from zero."""
        (
            self._self_closed_input_tokens,
            self._self_closed_output_tokens,
        ) = self._run_totals()
        self._self_turn_input_tokens = None
        self._self_turn_output_tokens = None
        self._self_model_usage = None
        # Totals inherited from a resumed session are zeroed as well.
        self._self_use_turn_totals = False

    def _apply_usage(self) -> None:
        input_tokens, output_tokens = self._run_totals()
        if input_tokens is not None:
            self._self_invocation.input_tokens = input_tokens
        if output_tokens is not None:
            self._self_invocation.output_tokens = output_tokens

    def _apply_output(self) -> None:
        if self._self_outputs:
            self._self_invocation.output_messages = self._self_outputs
            self._self_outputs = []

    def _apply_input(self) -> None:
        _record_prompts(self._self_invocation, self._self_prompts_capture)

    def _on_stream_end(self) -> None:
        self._finalize(self._self_result_error)

    def _on_stream_error(self, error: BaseException) -> None:
        self._finalize(error)

    def _finalize(self, error: Error | BaseException | None) -> None:
        self._apply_input()
        self._apply_usage()
        self._apply_output()
        if error is None:
            self._self_invocation.stop()
        else:
            self._self_invocation.fail(error)


def _wrap_query(handler: TelemetryHandler) -> Any:
    def wrapper(
        wrapped: Any,
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        options = kwargs.get("options")
        if not is_instrumentation_enabled() or _native_tracing_enabled(
            options
        ):
            return wrapped(*args, **kwargs)
        invocation = handler.invoke_local_agent(
            request_model=options.model if options else None,
            agent_name=DEFAULT_AGENT_NAME,
            _attach_to_context=False,
            conversation_id=_resumed_session_id(options),
        )
        prompts_capture = IteratorCapture.from_property(
            kwargs, "prompt", enabled=invocation.should_capture_content
        )
        try:
            stream = wrapped(*args, **kwargs)
        except BaseException as exc:
            # Argument binding happens here, so a bad call still owns the span.
            _record_prompts(invocation, prompts_capture)
            invocation.fail(exc)
            raise
        return ClaudeAgentStreamWrapper(
            stream,
            invocation,
            prompts_capture=prompts_capture,
            carries_prior_totals=_seeded_with_prior_totals(options),
        )

    return wrapper


_TARGET_MODULES = ("claude_agent_sdk.query", "claude_agent_sdk")


def instrument(handler: TelemetryHandler) -> None:
    for module_name in _TARGET_MODULES:
        wrap_function_wrapper(module_name, "query", _wrap_query(handler))


def uninstrument() -> None:
    # Pass the module object: `claude_agent_sdk.query` as a dotted string
    # resolves to the function, which shadows the submodule.
    for module_name in _TARGET_MODULES:
        unwrap(importlib.import_module(module_name), "query")
