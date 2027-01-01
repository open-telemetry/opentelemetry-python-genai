# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import cast

from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall


class ToolCallBuffer:
    def __init__(
        self,
        index: int,
        tool_call_id: str | None,
        function_name: str | None,
    ) -> None:
        self.index: int = index
        self.function_name: str | None = function_name
        self.tool_call_id: str | None = tool_call_id
        self.arguments: list[str] = []

    def append_arguments(self, arguments: str | None) -> None:
        if arguments is not None:
            self.arguments.append(arguments)


class ChoiceBuffer:
    def __init__(self, index: int) -> None:
        self.index: int = index
        self.finish_reason: str | None = None
        self.text_content: list[str] = []
        self.refusal: list[str] = []
        self.tool_calls_buffers: list[ToolCallBuffer | None] = []
        self._tool_call_index_by_id: dict[str, int] = {}
        self._last_tool_call_index: int = 0

    def append_text_content(self, content: str) -> None:
        self.text_content.append(content)

    def append_refusal(self, refusal: str) -> None:
        self.refusal.append(refusal)

    def _resolve_tool_call_index(self, tool_call: ChoiceDeltaToolCall) -> int:
        # Typed as int, but some OpenAI-compatible APIs (e.g. Gemini) omit it.
        index = cast("int | None", tool_call.index)
        if index is not None:
            return index

        next_index = len(self.tool_calls_buffers)
        if tool_call.id:
            return self._tool_call_index_by_id.get(tool_call.id, next_index)
        if tool_call.function and tool_call.function.name:
            return next_index
        return self._last_tool_call_index

    def append_tool_call(self, tool_call: ChoiceDeltaToolCall) -> None:
        idx = self._resolve_tool_call_index(tool_call)
        self._last_tool_call_index = idx
        for _ in range(len(self.tool_calls_buffers), idx + 1):
            self.tool_calls_buffers.append(None)

        function = tool_call.function
        buffer = self.tool_calls_buffers[idx]
        if buffer is None:
            buffer = ToolCallBuffer(
                idx,
                tool_call.id,
                function.name if function else None,
            )
            self.tool_calls_buffers[idx] = buffer

        if tool_call.id:
            buffer.tool_call_id = buffer.tool_call_id or tool_call.id
            self._tool_call_index_by_id.setdefault(tool_call.id, idx)

        if function:
            buffer.append_arguments(function.arguments)
