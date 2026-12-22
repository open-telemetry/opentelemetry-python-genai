# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from logging import getLogger
from typing import TYPE_CHECKING, Any

from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
    InferenceInvocation,
    RemoteAgentInvocation,
)
from opentelemetry.util.genai.stream import (
    AbandonedStreamError,
    AsyncStreamWrapper,
    SyncStreamWrapper,
)
from opentelemetry.util.genai.types import (
    MessagePart,
    OutputMessage,
    ReasoningPart,
    Role,
    TextPart,
    ToolCallRequestPart,
)

from .extractors import (
    _extract_choice_finish_reason,
    _first_not_none,
    _is_dict,
    _is_list,
    _parse_body,
    _parse_tool_arguments,
    _safe_int,
    _total_input_tokens,
    extract_embedding_response,
    extract_invoke_model_response,
    map_finish_reason,
)

_logger = getLogger(__name__)

if TYPE_CHECKING:

    class _ObjectProxy:
        __wrapped__: Any

        def __init__(self, wrapped: object) -> None: ...

else:
    from wrapt import ObjectProxy as _ObjectProxy


def _build_stream_parts(
    all_indices: list[int],
    text_blocks: dict[int, str],
    reasoning_blocks: dict[int, str],
    tool_blocks: dict[int, dict[str, Any]],
) -> list[MessagePart]:
    parts: list[MessagePart] = []
    for idx in sorted(all_indices):
        if idx in reasoning_blocks:
            parts.append(ReasoningPart(content=reasoning_blocks[idx]))
        if idx in text_blocks:
            parts.append(TextPart(content=text_blocks[idx]))
        if idx in tool_blocks:
            tool_info = tool_blocks[idx]
            raw_input = "".join(tool_info.get("input_chunks", []))
            args = _parse_tool_arguments(raw_input)
            parts.append(
                ToolCallRequestPart(
                    id=tool_info.get("id") or tool_info.get("toolUseId"),
                    name=tool_info.get("name", ""),
                    arguments=args,
                )
            )
    return parts


class _BedrockConverseStreamMixin:
    _self_invocation: InferenceInvocation
    _self_capture_content: bool
    _self_role: str
    _self_stop_reason: str | None
    _self_input_tokens: int | None
    _self_output_tokens: int | None
    _self_cache_read_input_tokens: int | None
    _self_cache_write_input_tokens: int | None
    _self_text_blocks: dict[int, str]
    _self_reasoning_blocks: dict[int, str]
    _self_tool_blocks: dict[int, dict[str, Any]]
    _self_all_block_indices: list[int]

    def _init_converse_stream(
        self,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        self._self_invocation = invocation
        self._self_capture_content = capture_content
        self._self_role = Role.ASSISTANT.value
        self._self_stop_reason = None
        self._self_input_tokens = None
        self._self_output_tokens = None
        self._self_cache_read_input_tokens = None
        self._self_cache_write_input_tokens = None
        self._self_text_blocks = {}
        self._self_reasoning_blocks = {}
        self._self_tool_blocks = {}
        self._self_all_block_indices = []

    def _process_chunk(self, chunk: dict[str, Any]) -> None:
        if "messageStart" in chunk and "role" in chunk["messageStart"]:
            self._self_role = chunk["messageStart"]["role"]

        if self._self_capture_content and "contentBlockStart" in chunk:
            cb_start = chunk["contentBlockStart"]
            idx = cb_start.get("contentBlockIndex", 0)
            if idx not in self._self_all_block_indices:
                self._self_all_block_indices.append(idx)
            start = cb_start.get("start", {})
            if "toolUse" in start:
                tool_use = start["toolUse"]
                self._self_tool_blocks[idx] = {
                    "toolUseId": tool_use.get("toolUseId"),
                    "name": tool_use.get("name", ""),
                    "input_chunks": [],
                }

        if self._self_capture_content and "contentBlockDelta" in chunk:
            cb_delta = chunk["contentBlockDelta"]
            idx = cb_delta.get("contentBlockIndex", 0)
            if idx not in self._self_all_block_indices:
                self._self_all_block_indices.append(idx)
            delta = cb_delta.get("delta", {})
            if "text" in delta:
                self._self_text_blocks[idx] = (
                    self._self_text_blocks.get(idx, "") + delta["text"]
                )
            elif "reasoningContent" in delta:
                rc_delta = delta["reasoningContent"]
                if _is_dict(rc_delta) and "text" in rc_delta:
                    self._self_reasoning_blocks[idx] = (
                        self._self_reasoning_blocks.get(idx, "")
                        + rc_delta["text"]
                    )
            elif "toolUse" in delta:
                tool_delta = delta["toolUse"]
                input_str = tool_delta.get("input", "")
                if idx not in self._self_tool_blocks:
                    self._self_tool_blocks[idx] = {
                        "toolUseId": None,
                        "name": "",
                        "input_chunks": [],
                    }
                self._self_tool_blocks[idx]["input_chunks"].append(input_str)

        if "messageStop" in chunk:
            msg_stop = chunk["messageStop"]
            if "stopReason" in msg_stop:
                self._self_stop_reason = msg_stop["stopReason"]

        if "metadata" in chunk:
            metadata = chunk["metadata"]
            usage = metadata.get("usage", {})
            if "inputTokens" in usage:
                self._self_input_tokens = _safe_int(usage["inputTokens"])
            if "outputTokens" in usage:
                self._self_output_tokens = _safe_int(usage["outputTokens"])
            if "cacheReadInputTokens" in usage:
                self._self_cache_read_input_tokens = _safe_int(
                    usage["cacheReadInputTokens"]
                )
            if "cacheWriteInputTokens" in usage:
                self._self_cache_write_input_tokens = _safe_int(
                    usage["cacheWriteInputTokens"]
                )

    def _on_stream_end(self) -> None:
        finish_reason = map_finish_reason(self._self_stop_reason)
        if finish_reason:
            self._self_invocation.finish_reasons = [finish_reason]

        if self._self_capture_content:
            parts = _build_stream_parts(
                self._self_all_block_indices,
                self._self_text_blocks,
                self._self_reasoning_blocks,
                self._self_tool_blocks,
            )

            if parts or finish_reason:
                self._self_invocation.output_messages = [
                    OutputMessage(
                        role=self._self_role,
                        parts=parts,
                        finish_reason=finish_reason or "error",
                    )
                ]
        self._self_invocation.input_tokens = _total_input_tokens(
            self._self_input_tokens,
            self._self_cache_read_input_tokens,
            self._self_cache_write_input_tokens,
        )
        self._self_invocation.output_tokens = self._self_output_tokens
        self._self_invocation.cache_read_input_tokens = (
            self._self_cache_read_input_tokens
        )
        self._self_invocation.cache_write_input_tokens = (
            self._self_cache_write_input_tokens
        )

        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class BedrockConverseStreamWrapper(
    _BedrockConverseStreamMixin,
    SyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for Bedrock converse_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_converse_stream(invocation, capture_content=capture_content)


class AsyncBedrockConverseStreamWrapper(
    _BedrockConverseStreamMixin,
    AsyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for async Bedrock converse_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_converse_stream(invocation, capture_content=capture_content)


class _StreamToolCallState:
    id: str | None
    name: str
    argument_chunks: list[str]

    def __init__(self) -> None:
        self.id = None
        self.name = ""
        self.argument_chunks = []


class _StreamChoiceState:
    role: str
    text: list[str]
    reasoning: list[str]
    refusal: list[str]
    tool_calls: dict[int, _StreamToolCallState]
    tool_call_order: list[int]

    def __init__(self) -> None:
        self.role = "assistant"
        self.text = []
        self.reasoning = []
        self.refusal = []
        self.tool_calls = {}
        self.tool_call_order = []


class _BedrockInvokeModelStreamMixin:
    _self_invocation: InferenceInvocation
    _self_capture_content: bool
    _self_role: str
    _self_stop_reason: str | None
    _self_input_tokens: int | None
    _self_output_tokens: int | None
    _self_cache_read_input_tokens: int | None
    _self_cache_write_input_tokens: int | None
    _self_accumulated_text: list[str]
    _self_text_blocks: dict[int, str]
    _self_reasoning_blocks: dict[int, str]
    _self_tool_blocks: dict[int, dict[str, Any]]
    _self_all_block_indices: list[int]
    _self_choice_finish_reasons: dict[int, str]
    _self_choices: dict[int, _StreamChoiceState]

    def _init_invoke_model_stream(
        self,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        self._self_invocation = invocation
        self._self_capture_content = capture_content
        self._self_role = "assistant"
        self._self_stop_reason = None
        self._self_input_tokens = None
        self._self_output_tokens = None
        self._self_cache_read_input_tokens = None
        self._self_cache_write_input_tokens = None
        self._self_accumulated_text = []
        self._self_text_blocks = {}
        self._self_reasoning_blocks = {}
        self._self_tool_blocks = {}
        self._self_all_block_indices = []
        self._self_choice_finish_reasons = {}
        self._self_choices = {}

    def _process_chunk(self, chunk: dict[str, Any]) -> None:
        raw_bytes = (
            chunk.get("chunk", {}).get("bytes")
            if _is_dict(chunk.get("chunk"))
            else chunk.get("bytes")
        )
        if not raw_bytes:
            return

        chunk_data = _parse_body(raw_bytes)
        if not _is_dict(chunk_data):
            return

        # 1. Check amazon-bedrock-invocationMetrics
        metrics = chunk_data.get("amazon-bedrock-invocationMetrics")
        if _is_dict(metrics):
            if "inputTokenCount" in metrics:
                self._self_input_tokens = _safe_int(metrics["inputTokenCount"])
            if "outputTokenCount" in metrics:
                self._self_output_tokens = _safe_int(
                    metrics["outputTokenCount"]
                )

        # 2. Anthropic Messages format
        msg_type = chunk_data.get("type")
        if msg_type == "message_start":
            message = chunk_data.get("message", {})
            if _is_dict(message):
                if "role" in message:
                    self._self_role = message["role"]
                usage = message.get("usage", {})
                if _is_dict(usage):
                    if "input_tokens" in usage or "inputTokens" in usage:
                        self._self_input_tokens = _safe_int(
                            _first_not_none(
                                usage.get("input_tokens"),
                                usage.get("inputTokens"),
                            )
                        )
                    if (
                        "cache_read_input_tokens" in usage
                        or "cacheReadInputTokens" in usage
                    ):
                        self._self_cache_read_input_tokens = _safe_int(
                            _first_not_none(
                                usage.get("cache_read_input_tokens"),
                                usage.get("cacheReadInputTokens"),
                            )
                        )
                    if (
                        "cache_creation_input_tokens" in usage
                        or "cacheWriteInputTokens" in usage
                    ):
                        self._self_cache_write_input_tokens = _safe_int(
                            _first_not_none(
                                usage.get("cache_creation_input_tokens"),
                                usage.get("cacheWriteInputTokens"),
                            )
                        )
        elif msg_type == "content_block_start":
            if self._self_capture_content:
                idx = chunk_data.get("index", 0)
                if idx not in self._self_all_block_indices:
                    self._self_all_block_indices.append(idx)
                cb = chunk_data.get("content_block", {})
                if _is_dict(cb):
                    cb_type = cb.get("type")
                    if cb_type == "tool_use":
                        self._self_tool_blocks[idx] = {
                            "id": cb.get("id"),
                            "name": cb.get("name", ""),
                            "input_chunks": [],
                        }
                    elif cb_type == "text" and "text" in cb:
                        self._self_text_blocks[idx] = cb["text"]
                    elif cb_type in ("thinking", "redacted_thinking"):
                        thinking = cb.get("thinking") or cb.get("data") or ""
                        self._self_reasoning_blocks[idx] = thinking
        elif msg_type == "content_block_delta":
            delta = chunk_data.get("delta", {})
            if _is_dict(delta) and self._self_capture_content:
                idx = chunk_data.get("index", 0)
                if idx not in self._self_all_block_indices:
                    self._self_all_block_indices.append(idx)
                delta_type = delta.get("type")
                if delta_type == "text_delta" and "text" in delta:
                    self._self_text_blocks[idx] = (
                        self._self_text_blocks.get(idx, "") + delta["text"]
                    )
                elif delta_type == "thinking_delta" and "thinking" in delta:
                    self._self_reasoning_blocks[idx] = (
                        self._self_reasoning_blocks.get(idx, "")
                        + delta["thinking"]
                    )
                elif (
                    delta_type == "input_json_delta"
                    and "partial_json" in delta
                ):
                    if idx not in self._self_tool_blocks:
                        self._self_tool_blocks[idx] = {
                            "id": None,
                            "name": "",
                            "input_chunks": [],
                        }
                    self._self_tool_blocks[idx]["input_chunks"].append(
                        delta["partial_json"]
                    )
                elif "text" in delta:
                    self._self_text_blocks[idx] = (
                        self._self_text_blocks.get(idx, "") + delta["text"]
                    )
        elif msg_type == "message_delta":
            delta = chunk_data.get("delta", {})
            if _is_dict(delta) and "stop_reason" in delta:
                self._self_stop_reason = delta["stop_reason"]
            usage = chunk_data.get("usage", {})
            if _is_dict(usage) and "output_tokens" in usage:
                self._self_output_tokens = _safe_int(usage["output_tokens"])

        # 3. Legacy Claude / Titan / Llama / Mistral / Cohere stream chunks
        if "completion" in chunk_data and isinstance(
            chunk_data["completion"], str
        ):
            if self._self_capture_content:
                self._self_accumulated_text.append(chunk_data["completion"])
            if "stop_reason" in chunk_data:
                self._self_stop_reason = chunk_data["stop_reason"]
        elif "outputText" in chunk_data and isinstance(
            chunk_data["outputText"], str
        ):
            if self._self_capture_content:
                self._self_accumulated_text.append(chunk_data["outputText"])
            if "completionReason" in chunk_data:
                self._self_stop_reason = chunk_data["completionReason"]
        elif "generation" in chunk_data and isinstance(
            chunk_data["generation"], str
        ):
            if self._self_capture_content:
                self._self_accumulated_text.append(chunk_data["generation"])
            if "stop_reason" in chunk_data:
                self._self_stop_reason = chunk_data["stop_reason"]
        elif (
            "outputs" in chunk_data
            and _is_list(chunk_data["outputs"])
            and chunk_data["outputs"]
        ):
            out = chunk_data["outputs"][0]
            if _is_dict(out):
                if (
                    self._self_capture_content
                    and "text" in out
                    and isinstance(out["text"], str)
                ):
                    self._self_accumulated_text.append(out["text"])
                if "stop_reason" in out and isinstance(
                    out["stop_reason"], str
                ):
                    self._self_stop_reason = out["stop_reason"]
        elif (
            "text" in chunk_data
            and isinstance(chunk_data["text"], str)
            and msg_type is None
        ):
            if self._self_capture_content:
                self._self_accumulated_text.append(chunk_data["text"])
            if chunk_data.get("is_finished"):
                self._self_stop_reason = "COMPLETE"
        elif "choices" in chunk_data and _is_list(chunk_data["choices"]):
            self._process_choices_chunk(chunk_data["choices"])

    def _process_choices_chunk(self, choices: Sequence[Any]) -> None:
        for pos, choice in enumerate(choices):
            if not _is_dict(choice):
                continue
            raw_idx = choice.get("index")
            choice_idx = (
                raw_idx
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
                else pos
            )
            choice_finish = _extract_choice_finish_reason(choice)
            if choice_finish is not None:
                self._self_choice_finish_reasons[choice_idx] = choice_finish

            if not self._self_capture_content:
                continue

            delta = choice.get("delta")
            message = choice.get("message")
            payload = (
                delta
                if _is_dict(delta)
                else message
                if _is_dict(message)
                else None
            )
            if payload is not None:
                state = self._self_choices.setdefault(
                    choice_idx, _StreamChoiceState()
                )
                raw_role = payload.get("role")
                if isinstance(raw_role, str) and raw_role:
                    state.role = raw_role
                reasoning = payload.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    state.reasoning.append(reasoning)
                content = payload.get("content")
                if isinstance(content, str) and content:
                    state.text.append(content)
                refusal = payload.get("refusal")
                if isinstance(refusal, str) and refusal:
                    state.refusal.append(refusal)
                raw_tool_calls = payload.get("tool_calls")
                if _is_list(raw_tool_calls):
                    for tc in raw_tool_calls:
                        if not _is_dict(tc):
                            continue
                        raw_tc_idx = tc.get("index")
                        if isinstance(raw_tc_idx, int) and not isinstance(
                            raw_tc_idx, bool
                        ):
                            tc_idx = raw_tc_idx
                        elif (
                            tc.get("id") is not None
                            or not state.tool_call_order
                        ):
                            tc_idx = max(state.tool_calls, default=-1) + 1
                        else:
                            tc_idx = state.tool_call_order[-1]
                        if tc_idx not in state.tool_calls:
                            state.tool_calls[tc_idx] = _StreamToolCallState()
                            state.tool_call_order.append(tc_idx)
                        tc_state = state.tool_calls[tc_idx]
                        if tc.get("id") is not None:
                            tc_state.id = str(tc["id"])
                        func = tc.get("function")
                        if _is_dict(func):
                            tc_name = func.get("name")
                            tc_args = func.get("arguments")
                        else:
                            tc_name = tc.get("name")
                            tc_args = tc.get("arguments")
                        if (
                            not tc_state.name
                            and isinstance(tc_name, str)
                            and tc_name
                        ):
                            tc_state.name = tc_name
                        if isinstance(tc_args, str) and tc_args:
                            tc_state.argument_chunks.append(tc_args)
                        elif _is_dict(tc_args):
                            tc_state.argument_chunks.append(
                                json.dumps(tc_args)
                            )
            else:
                text = choice.get("text")
                if isinstance(text, str) and text:
                    state = self._self_choices.setdefault(
                        choice_idx, _StreamChoiceState()
                    )
                    state.text.append(text)

    def _build_choice_output_messages(self) -> list[OutputMessage]:
        output_messages: list[OutputMessage] = []
        all_choice_indices = sorted(
            set(self._self_choices) | set(self._self_choice_finish_reasons)
        )
        for idx in all_choice_indices:
            choice_state = self._self_choices.get(idx)
            parts: list[MessagePart] = []
            role = "assistant"
            if choice_state is not None:
                role = choice_state.role
                if choice_state.reasoning:
                    parts.append(
                        ReasoningPart(content="".join(choice_state.reasoning))
                    )
                if choice_state.text:
                    parts.append(TextPart(content="".join(choice_state.text)))
                if choice_state.refusal:
                    parts.append(
                        TextPart(content="".join(choice_state.refusal))
                    )
                for tc_idx in choice_state.tool_call_order:
                    tc = choice_state.tool_calls[tc_idx]
                    parts.append(
                        ToolCallRequestPart(
                            id=tc.id,
                            name=tc.name,
                            arguments=_parse_tool_arguments(
                                "".join(tc.argument_chunks)
                            ),
                        )
                    )
            choice_finish = self._self_choice_finish_reasons.get(idx)
            if parts or choice_finish:
                output_messages.append(
                    OutputMessage(
                        role=role,
                        parts=parts,
                        finish_reason=choice_finish,
                    )
                )
        return output_messages

    def _on_stream_end(self) -> None:
        finish_reason: str | None = None
        if self._self_choice_finish_reasons:
            self._self_invocation.finish_reasons = [
                self._self_choice_finish_reasons[idx]
                for idx in sorted(self._self_choice_finish_reasons)
            ]
        else:
            finish_reason = map_finish_reason(self._self_stop_reason)
            if finish_reason:
                self._self_invocation.finish_reasons = [finish_reason]

        self._self_invocation.input_tokens = _total_input_tokens(
            self._self_input_tokens,
            self._self_cache_read_input_tokens,
            self._self_cache_write_input_tokens,
        )
        if self._self_output_tokens is not None:
            self._self_invocation.output_tokens = self._self_output_tokens
        if self._self_cache_read_input_tokens is not None:
            self._self_invocation.cache_read_input_tokens = (
                self._self_cache_read_input_tokens
            )
        if self._self_cache_write_input_tokens is not None:
            self._self_invocation.cache_write_input_tokens = (
                self._self_cache_write_input_tokens
            )

        if self._self_capture_content:
            if self._self_choices or self._self_choice_finish_reasons:
                output_messages = self._build_choice_output_messages()
                if output_messages:
                    self._self_invocation.output_messages = output_messages
            else:
                parts: list[MessagePart] = []
                if self._self_all_block_indices:
                    parts = _build_stream_parts(
                        self._self_all_block_indices,
                        self._self_text_blocks,
                        self._self_reasoning_blocks,
                        self._self_tool_blocks,
                    )
                elif self._self_accumulated_text:
                    parts.append(
                        TextPart(content="".join(self._self_accumulated_text))
                    )

                if parts or finish_reason:
                    self._self_invocation.output_messages = [
                        OutputMessage(
                            role=self._self_role,
                            parts=parts,
                            finish_reason=finish_reason or "error",
                        )
                    ]

        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class BedrockInvokeModelStreamWrapper(
    _BedrockInvokeModelStreamMixin,
    SyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for Bedrock invoke_model_with_response_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_invoke_model_stream(
            invocation, capture_content=capture_content
        )


class AsyncBedrockInvokeModelStreamWrapper(
    _BedrockInvokeModelStreamMixin,
    AsyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for async Bedrock invoke_model_with_response_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_invoke_model_stream(
            invocation, capture_content=capture_content
        )


class AsyncBedrockStreamingBodyWrapper(_ObjectProxy):
    """Wrapper for aiobotocore's AioStreamingBody that handles telemetry."""

    _self_invocation: InferenceInvocation | EmbeddingInvocation
    _self_response: dict[str, Any]
    _self_capture_content: bool
    _self_chunks: list[bytes]
    _self_bytes_read: int
    _self_content_length: int | None
    _self_finalized: bool
    _self_body_class: Any

    def __init__(
        self,
        body: Any,
        invocation: InferenceInvocation | EmbeddingInvocation,
        response: dict[str, Any],
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(body)
        self._self_invocation = invocation
        self._self_response = response
        self._self_capture_content = capture_content
        self._self_chunks = []
        self._self_bytes_read = 0
        self._self_content_length = _safe_int(
            _first_not_none(
                getattr(body, "_content_length", None),
                getattr(body, "_self_content_length", None),
            )
        )
        self._self_finalized = False
        self._self_body_class = type(body)

    @property
    def __class__(self) -> type:
        return self._self_body_class

    @__class__.setter
    def __class__(self, cls: type) -> None:
        self._self_body_class = cls

    def _finalize(self, full_bytes: bytes) -> None:
        if self._self_finalized:
            return
        self._self_finalized = True
        self._self_chunks.clear()
        try:
            if isinstance(self._self_invocation, EmbeddingInvocation):
                extract_embedding_response(
                    self._self_response,
                    full_bytes,
                    self._self_invocation,
                )
            else:
                extract_invoke_model_response(
                    self._self_response,
                    full_bytes,
                    self._self_invocation,
                    capture_content=self._self_capture_content,
                )
        except Exception:
            _logger.debug(
                "Error extracting Bedrock invoke_model response",
                exc_info=True,
            )
        self._self_invocation.stop()

    def _finalize_error(self, exc: BaseException) -> None:
        if self._self_finalized:
            return
        self._self_finalized = True
        self._self_chunks.clear()
        self._self_invocation.fail(exc)

    async def read(self, amt: int | None = None) -> bytes:
        with self._self_invocation.activate():
            try:
                chunk: bytes = await self.__wrapped__.read(amt)
            except BaseException as exc:
                self._finalize_error(exc)
                raise

            if amt == 0:
                return chunk

            if chunk:
                self._self_chunks.append(chunk)
                self._self_bytes_read += len(chunk)

            reached_content_length = (
                self._self_content_length is not None
                and self._self_content_length > 0
                and self._self_bytes_read >= self._self_content_length
            )
            if amt is None or amt < 0 or not chunk or reached_content_length:
                self._finalize(b"".join(self._self_chunks))

            return chunk

    async def readinto(self, b: bytearray) -> int:
        # Reimplemented on top of read() because the SDK's readinto pulls from
        # the raw stream directly, which would skip chunk collection.
        chunk = await self.read(len(b))
        b[: len(chunk)] = chunk
        return len(chunk)

    # The SDK funnels every async read path through self.read(). Calling the
    # wrapped implementations with the proxy as self therefore routes them
    # through the instrumented read() above, rather than reimplementing the
    # SDK's iteration and line-splitting here.
    def iter_chunks(self, *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        return self._self_body_class.iter_chunks(self, *args, **kwargs)

    def iter_lines(self, *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        return self._self_body_class.iter_lines(self, *args, **kwargs)

    async def readlines(self) -> list[bytes]:
        return await self._self_body_class.readlines(self)

    def __aiter__(self) -> AsyncIterator[bytes]:
        # ObjectProxy cannot forward this: Python looks special methods up on
        # the type, so without it 'async for' rejects the wrapper outright.
        return self._self_body_class.__aiter__(self)

    async def __anext__(self) -> bytes:
        return await self._self_body_class.__anext__(self)

    anext = __anext__

    async def __aenter__(self) -> AsyncBedrockStreamingBodyWrapper:
        # Returning self is what keeps `async with body as b` instrumented;
        # ObjectProxy would otherwise bind the unwrapped SDK body to b.
        await self.__wrapped__.__aenter__()
        return self

    async def aclose(self) -> None:
        with self._self_invocation.activate():
            try:
                if hasattr(self.__wrapped__, "aclose"):
                    await self.__wrapped__.aclose()
                elif hasattr(self.__wrapped__, "close"):
                    self.__wrapped__.close()
            except BaseException as exc:
                self._finalize_error(exc)
                raise
            if not self._self_finalized:
                self._finalize(b"".join(self._self_chunks))

    def close(self) -> None:
        with self._self_invocation.activate():
            try:
                if hasattr(self.__wrapped__, "close"):
                    self.__wrapped__.close()
            except BaseException as exc:
                self._finalize_error(exc)
                raise
            if not self._self_finalized:
                self._finalize(b"".join(self._self_chunks))

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        with self._self_invocation.activate():
            try:
                if hasattr(self.__wrapped__, "__aexit__"):
                    await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)
                elif hasattr(self.__wrapped__, "aclose"):
                    await self.__wrapped__.aclose()
                elif hasattr(self.__wrapped__, "close"):
                    self.__wrapped__.close()
            except BaseException as close_exc:
                self._finalize_error(
                    exc_val if exc_val is not None else close_exc
                )
                raise
            if exc_val is not None:
                self._finalize_error(exc_val)
            elif not self._self_finalized:
                self._finalize(b"".join(self._self_chunks))

    def __del__(self) -> None:
        if getattr(self, "_self_finalized", True):
            return
        try:
            self._finalize_error(AbandonedStreamError())
        except BaseException:  # pylint: disable=broad-exception-caught
            # Mirrors _StreamTelemetry.__del__: suppress errors during GC or
            # interpreter shutdown so sys.unraisablehook is not triggered.
            pass


class _BedrockAgentEventStreamMixin:
    _self_invocation: RemoteAgentInvocation
    _self_capture_content: bool
    _self_accumulated_text: list[str]

    def _init_agent_stream(
        self,
        invocation: RemoteAgentInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        self._self_invocation = invocation
        self._self_capture_content = capture_content
        self._self_accumulated_text = []

    def _process_chunk(self, chunk: dict[str, Any]) -> None:
        if not self._self_capture_content or not _is_dict(chunk):
            return
        chunk_obj = chunk.get("chunk")
        if _is_dict(chunk_obj):
            raw_bytes = chunk_obj.get("bytes")
            if isinstance(raw_bytes, (bytes, bytearray)):
                self._self_accumulated_text.append(
                    bytes(raw_bytes).decode("utf-8", errors="replace")
                )
            elif isinstance(raw_bytes, str):
                self._self_accumulated_text.append(raw_bytes)

    def _on_stream_end(self) -> None:
        if self._self_capture_content and self._self_accumulated_text:
            content = "".join(self._self_accumulated_text)
            self._self_invocation.output_messages = [
                OutputMessage(
                    role=Role.ASSISTANT.value,
                    parts=[TextPart(content=content)],
                )
            ]
        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class BedrockAgentEventStreamWrapper(
    _BedrockAgentEventStreamMixin,
    SyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for Bedrock invoke_agent EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: RemoteAgentInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_agent_stream(invocation, capture_content=capture_content)


class AsyncBedrockAgentEventStreamWrapper(
    _BedrockAgentEventStreamMixin,
    AsyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for async Bedrock invoke_agent EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: RemoteAgentInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_agent_stream(invocation, capture_content=capture_content)


class _BedrockRetrieveAndGenerateStreamMixin:
    _self_invocation: InferenceInvocation
    _self_capture_content: bool
    _self_accumulated_text: list[str]
    _self_guardrail_intervened: bool

    def _init_rag_stream(
        self,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        self._self_invocation = invocation
        self._self_capture_content = capture_content
        self._self_accumulated_text = []
        self._self_guardrail_intervened = False

    def _process_chunk(self, chunk: dict[str, Any]) -> None:
        if not _is_dict(chunk):
            return
        guardrail = chunk.get("guardrail")
        if _is_dict(guardrail) and guardrail.get("action") == "INTERVENED":
            self._self_guardrail_intervened = True

        if self._self_capture_content:
            output = chunk.get("output")
            if _is_dict(output):
                text = output.get("text")
                if isinstance(text, str):
                    self._self_accumulated_text.append(text)

    def _on_stream_end(self) -> None:
        finish_reason = (
            "content_filter" if self._self_guardrail_intervened else "stop"
        )
        self._self_invocation.finish_reasons = [finish_reason]
        if self._self_capture_content and self._self_accumulated_text:
            content = "".join(self._self_accumulated_text)
            self._self_invocation.output_messages = [
                OutputMessage(
                    role=Role.ASSISTANT.value,
                    parts=[TextPart(content=content)],
                    finish_reason=finish_reason,
                )
            ]
        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class BedrockRetrieveAndGenerateStreamWrapper(
    _BedrockRetrieveAndGenerateStreamMixin,
    SyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for Bedrock retrieve_and_generate_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_rag_stream(invocation, capture_content=capture_content)


class AsyncBedrockRetrieveAndGenerateStreamWrapper(
    _BedrockRetrieveAndGenerateStreamMixin,
    AsyncStreamWrapper[dict[str, Any]],
):
    """Wrapper for async Bedrock retrieve_and_generate_stream EventStream."""

    def __init__(
        self,
        stream: Any,
        invocation: InferenceInvocation,
        *,
        capture_content: bool = True,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._init_rag_stream(invocation, capture_content=capture_content)
