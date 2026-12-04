# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Observe QwenPaw 2.x's request and SSE envelope boundary."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from enum import Enum
from typing import cast
from urllib.parse import urlsplit

from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import LocalAgentInvocation
from opentelemetry.util.genai.iterator_capture import IteratorCapture
from opentelemetry.util.genai.stream import AsyncStreamWrapper
from opentelemetry.util.genai.types import (
    Error,
    InputMessage,
    MessagePart,
    OutputMessage,
    ReasoningPart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
)
from opentelemetry.util.genai.utils import image_from_url

from .utils import non_empty_str


def _field(value: object, name: str, default: object = None) -> object:
    if isinstance(value, dict):
        result = cast("dict[str, object]", value).get(name, default)
    else:
        result = getattr(value, name, default)
    return result.value if isinstance(result, Enum) else result


def _items(value: object) -> list[object]:
    if isinstance(value, (list, tuple)):
        return list(cast("list[object]", value))
    return []


def _json_value(value: object) -> object:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _part(
    block: object, message_type: object, *, parse_arguments: bool = True
) -> MessagePart | None:
    kind = _field(block, "type")
    text = _field(block, "text")
    if kind == "text" and isinstance(text, str):
        if message_type == "reasoning":
            return ReasoningPart(content=text)
        return TextPart(content=text)
    if kind == "refusal" and isinstance(
        refusal := _field(block, "refusal"), str
    ):
        return TextPart(content=refusal)
    if kind == "data":
        data = _field(block, "data")
        call_id = non_empty_str(_field(data, "call_id"))
        if message_type in ("function_call", "mcp_tool_call", "plugin_call"):
            name = non_empty_str(_field(data, "name"))
            if name:
                arguments = _field(data, "arguments")
                return ToolCallRequestPart(
                    name=name,
                    id=call_id,
                    arguments=_json_value(arguments)
                    if parse_arguments
                    else arguments,
                )
        if message_type in (
            "function_call_output",
            "mcp_tool_call_output",
            "plugin_call_output",
        ):
            return ToolCallResponsePart(
                id=call_id, response=_field(data, "output")
            )
    uri_field = {
        "image": "image_url",
        "audio": "data",
        "video": "video_url",
        "file": "file_url",
    }.get(str(kind))
    if uri_field:
        uri = _field(block, uri_field)
        if isinstance(uri, str) and uri:
            audio_format = _field(block, "format")
            if (
                kind == "audio"
                and isinstance(audio_format, str)
                and audio_format
            ):
                try:
                    if not urlsplit(uri).scheme:
                        part = image_from_url(
                            f"data:audio/{audio_format};base64,{uri}",
                            modality="audio",
                        )
                        if part is not None:
                            return part
                except ValueError:
                    pass
            return image_from_url(
                uri,
                modality="document" if kind == "file" else str(kind),
            )
    return None


def _parts(message: object) -> list[MessagePart]:
    return [
        part
        for block in _items(_field(message, "content"))
        if (part := _part(block, _field(message, "type"))) is not None
    ]


def input_messages_from_request(request: object) -> list[InputMessage]:
    """Read envelope messages without normalizing or mutating the request."""
    return [
        InputMessage(role=str(_field(message, "role") or "user"), parts=parts)
        for message in _items(_field(request, "input"))
        if (parts := _parts(message))
    ]


class _ContentBlock:
    def __init__(self, part: MessagePart) -> None:
        self.part: MessagePart = part
        self.deltas: list[str] = []

    def finish(self) -> MessagePart:
        part = self.part
        if isinstance(part, ToolCallRequestPart):
            arguments = part.arguments
            if self.deltas:
                prefix = arguments if isinstance(arguments, str) else ""
                arguments = prefix + "".join(self.deltas)
            return ToolCallRequestPart(
                name=part.name, id=part.id, arguments=_json_value(arguments)
            )
        if self.deltas and isinstance(part, (TextPart, ReasoningPart)):
            return type(part)(content=part.content + "".join(self.deltas))
        return part


class RuntimeStreamWrapper(AsyncStreamWrapper[object]):
    """Track envelope snapshots and deltas while preserving the lazy stream."""

    def __init__(
        self,
        stream: AsyncGenerator[object, None],
        invocation: LocalAgentInvocation,
        input_capture: IteratorCapture,
    ) -> None:
        super().__init__(stream, invocation)
        self._self_invocation = invocation
        self._self_input_capture = input_capture
        self._self_blocks: dict[
            str, dict[tuple[object, object], _ContentBlock]
        ] = {}
        self._self_message_types: dict[str, object] = {}
        self._self_message_roles: dict[str, str] = {}
        self._self_error: Error | None = None

    def _process_chunk(self, chunk: object) -> None:
        invocation = self._self_invocation
        if _field(chunk, "object") == "response":
            session_id = non_empty_str(_field(chunk, "session_id"))
            if session_id:
                invocation.conversation_id = session_id
            status = _field(chunk, "status")
            if status in ("failed", "cancelled"):
                error = _field(chunk, "error")
                self._self_error = Error(
                    type=non_empty_str(_field(error, "code")) or str(status),
                    message=non_empty_str(_field(error, "message")),
                )
            if invocation.should_capture_content and status in (
                "completed",
                "failed",
                "cancelled",
            ):
                for message in _items(_field(chunk, "output")):
                    self._capture_message(message)
        elif invocation.should_capture_content:
            if _field(chunk, "object") == "message":
                self._capture_message(chunk)
            elif _field(chunk, "object") == "content":
                self._capture_content(chunk)

    def _capture_message(self, message: object) -> None:
        role = _field(message, "role")
        if role not in ("assistant", "tool"):
            return
        message_id = non_empty_str(_field(message, "id"))
        if message_id is None:
            return
        message_type = _field(message, "type")
        blocks: dict[tuple[object, object], _ContentBlock] = {}
        for position, block in enumerate(_items(_field(message, "content"))):
            part = _part(block, message_type, parse_arguments=False)
            if part is not None:
                index = _field(block, "index")
                key = (
                    _field(block, "type"),
                    position if index is None else index,
                )
                blocks[key] = _ContentBlock(part)
        # Snapshots order completed blocks but can omit an unfinished block.
        for key, part in self._self_blocks.get(message_id, {}).items():
            blocks.setdefault(key, part)
        if blocks:
            self._self_blocks[message_id] = blocks
        self._self_message_types[message_id] = message_type
        self._self_message_roles[message_id] = str(role)

    def _capture_content(self, content: object) -> None:
        message_id = non_empty_str(_field(content, "msg_id"))
        if message_id is None:
            return
        # QwenPaw numbers text separately from media, so their indexes can collide.
        key = (_field(content, "type"), _field(content, "index", 0))
        blocks = self._self_blocks.get(message_id)
        previous = blocks.get(key) if blocks is not None else None
        if previous is not None and _field(content, "delta") is True:
            delta = None
            if isinstance(previous.part, ToolCallRequestPart):
                delta = _field(_field(content, "data"), "arguments")
            elif isinstance(previous.part, (TextPart, ReasoningPart)):
                delta = _field(content, "text")
            if isinstance(delta, str):
                previous.deltas.append(delta)
                return
        part = _part(
            content,
            self._self_message_types.get(message_id),
            parse_arguments=False,
        )
        if part is not None:
            self._self_blocks.setdefault(message_id, {})[key] = _ContentBlock(
                part
            )

    def _output_messages(self) -> list[OutputMessage]:
        return [
            OutputMessage(
                role=self._self_message_roles.get(message_id, "assistant"),
                parts=[block.finish() for block in blocks.values()],
            )
            for message_id, blocks in self._self_blocks.items()
        ]

    def _on_stream_end(self) -> None:
        invocation = self._self_invocation
        self._apply_messages()
        if self._self_error is not None:
            invocation.fail(self._self_error)
        else:
            invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._apply_messages()
        self._self_invocation.fail(error)

    def _apply_messages(self) -> None:
        self._self_invocation.input_messages = (
            self._self_input_capture.extract(
                lambda messages: input_messages_from_request(
                    {"input": messages}
                )
            )
            or []
        )
        self._self_invocation.output_messages = self._output_messages()


def make_runtime_wrapper(
    handler: TelemetryHandler,
) -> Callable[..., RuntimeStreamWrapper]:
    """Build the wrapt wrapper for ``Runtime.run(request)``."""

    def runtime_wrapper(
        wrapped: Callable[..., AsyncGenerator[object, None]],
        instance: object,
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> RuntimeStreamWrapper:
        request = args[0] if args else kwargs.get("request")
        workspace = getattr(instance, "workspace", None)
        # Workspace.config can load from disk; use only the cached configuration.
        config = getattr(workspace, "_config", None)
        invocation = handler.invoke_local_agent(
            agent_name=non_empty_str(getattr(config, "name", None)),
            conversation_id=non_empty_str(_field(request, "session_id")),
            _attach_to_context=False,
        )
        request_input = _field(request, "input")
        properties = (
            dict(cast("dict[str, object]", request))
            if isinstance(request, dict)
            else {"input": request_input}
        )
        input_capture = IteratorCapture.from_property(
            properties, "input", enabled=invocation.should_capture_content
        )
        if (
            isinstance(request, dict)
            and input_capture.wrapped is not request_input
        ):
            if args:
                args = (properties, *args[1:])
            else:
                kwargs["request"] = properties
        with invocation.activate():
            stream = wrapped(*args, **kwargs)
        return RuntimeStreamWrapper(stream, invocation, input_capture)

    return runtime_wrapper
