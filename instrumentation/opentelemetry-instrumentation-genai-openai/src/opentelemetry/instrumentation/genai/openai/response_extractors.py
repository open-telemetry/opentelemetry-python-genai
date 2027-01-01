# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)

from ._raw_response import RawResponseLike
from .utils import (
    _content_to_parts,
    _get_float,
    _openai_response_format_to_output_type,
    _tool_response_to_data,
    get_property_value,
    get_request_service_tier,
    get_served_model,
    get_server_address_and_port,
)

if TYPE_CHECKING:
    from openai.types.responses.response import Response
    from openai.types.responses.response_output_item import ResponseOutputItem
    from openai.types.responses.response_reasoning_item import (
        ResponseReasoningItem,
    )
    from openai.types.responses.response_reasoning_item_param import (
        ResponseReasoningItemParam,
    )
    from openai.types.responses.response_usage import ResponseUsage
    from openai.types.responses.tool_param import ToolParam

    from opentelemetry.util.genai.invocation import (
        FetchResponseInvocation,
        InferenceInvocation,
    )

try:
    from openai.types.responses.response import Response
    from openai.types.responses.response_function_tool_call import (
        ResponseFunctionToolCall,
    )
    from openai.types.responses.response_output_message import (
        ResponseOutputMessage,
    )
    from openai.types.responses.response_output_refusal import (
        ResponseOutputRefusal,
    )
    from openai.types.responses.response_output_text import ResponseOutputText
    from openai.types.responses.response_reasoning_item import (
        ResponseReasoningItem,
    )
    from openai.types.responses.response_usage import ResponseUsage
except ImportError:
    Response = None
    ResponseFunctionToolCall = None
    ResponseOutputMessage = None
    ResponseOutputRefusal = None
    ResponseOutputText = None
    ResponseReasoningItem = None
    ResponseUsage = None

# `custom_tool_call` arrived in openai 1.99.2, later than the rest of the
# Responses types, so a shared import block would disable all of them on the
# versions in between.
try:
    from openai.types.responses.response_custom_tool_call import (
        ResponseCustomToolCall,
    )
except ImportError:
    ResponseCustomToolCall = None

try:
    from openai.types.responses.response_computer_tool_call import (
        ResponseComputerToolCall,
    )
except ImportError:
    ResponseComputerToolCall = None


from opentelemetry.util.genai.types import (
    Error,
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    OutputMessage,
    ReasoningPart,
    Role,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    TextPart,
    ToolCallResponsePart,
    ToolDefinition,
)
from opentelemetry.util.genai.types import (
    ToolCallRequestPart as ToolCall,
)


@dataclass
class ResponseRequestParams:
    model: str | None = None
    instructions: str | None = None
    input: str | Sequence[object] | None = None
    conversation_id: str | None = None
    max_output_tokens: int | None = None
    service_tier: str | None = None
    temperature: float | None = None
    output_type: str | None = None
    tools: Sequence[ToolParam] | None = None
    top_p: float | None = None


@dataclass
class UsageTokens:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    thinking_tokens: int | None = None


def _get_field(value: object, field_name: str) -> object | None:
    if isinstance(value, Mapping):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _get_sequence(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return value
    return ()


def _get_tools(value: object) -> Sequence[ToolParam] | None:
    """Materialize a request's ``tools`` without draining a one-shot iterable.

    The SDK accepts any ``Iterable[ToolParam]``, so a plain ``Sequence`` check
    would drop set- and view-backed collections. An ``Iterator`` is skipped
    rather than consumed: draining it here would leave the SDK with no tools to
    send.
    """
    if isinstance(value, (str, bytes, bytearray, Iterator)):
        return None
    if isinstance(value, Iterable):
        return cast("Sequence[ToolParam]", list(value)) or None
    return None


def _get_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _extract_output_type_from_value(text_config: object) -> str | None:
    format_config = _get_field(text_config, "format")
    if format_config is None:
        return None

    format_type = _get_field(format_config, "type")
    if isinstance(format_type, str):
        return _openai_response_format_to_output_type(format_type)
    return None


def _extract_conversation_id(conversation: object) -> str | None:
    """Return the conversation id the ``conversation`` parameter names."""
    if isinstance(conversation, str):
        return conversation or None

    conversation_id = _get_field(conversation, "id")
    if isinstance(conversation_id, str) and conversation_id:
        return conversation_id
    return None


def _has_compaction_item(items: object) -> bool:
    return any(
        _get_field(item, "type") == "compaction"
        for item in _get_sequence(items)
    )


_OUTPUT_ITEM_EVENT_TYPES = frozenset(
    {"response.output_item.added", "response.output_item.done"}
)


def set_stream_event_attributes(
    invocation: InferenceInvocation | FetchResponseInvocation, event: object
) -> None:
    """Record what a stream event settles before the terminal response.

    A stream closed or interrupted early never delivers the terminal response,
    so a compaction item already streamed must be recorded as it arrives.
    """
    if _get_field(event, "type") in _OUTPUT_ITEM_EVENT_TYPES and (
        _has_compaction_item([_get_field(event, "item")])
    ):
        invocation.conversation_compacted = True


def extract_params(
    *,
    model: str | None = None,
    instructions: str | None = None,
    input_items: str | Sequence[object] | None = None,
    conversation: object | None = None,
    max_output_tokens: int | None = None,
    service_tier: str | None = None,
    temperature: float | None = None,
    text: object | None = None,
    text_format: object | None = None,
    tools: Iterable[ToolParam] | None = None,
    top_p: float | None = None,
    **_kwargs: object,
) -> ResponseRequestParams:
    if input_items is None and "input" in _kwargs:
        input_items = _kwargs["input"]

    return ResponseRequestParams(
        model=model if isinstance(model, str) else None,
        instructions=instructions if isinstance(instructions, str) else None,
        input=(
            input_items
            if isinstance(input_items, str)
            or (
                isinstance(input_items, Sequence)
                and not isinstance(input_items, (str, bytes, bytearray))
            )
            else None
        ),
        conversation_id=_extract_conversation_id(conversation),
        max_output_tokens=_get_int(max_output_tokens),
        service_tier=get_request_service_tier(
            service_tier, _kwargs.get("extra_body")
        ),
        temperature=_get_float(temperature),
        output_type=(
            _extract_output_type_from_value(text)
            or (
                GenAIAttributes.GenAiOutputTypeValues.JSON.value
                if isinstance(text_format, type)
                else None
            )
        ),
        tools=_get_tools(tools),
        top_p=_get_float(top_p),
    )


def get_system_instruction(instructions: str | None) -> list[TextPart]:
    if TextPart is None or instructions is None:
        return []
    return [TextPart(content=instructions)]


def _parse_tool_call_arguments(arguments: str | None) -> object:
    if arguments is None:
        return None

    try:
        return json.loads(arguments)
    except (TypeError, ValueError):
        return arguments


def _get_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _get_call_id(item: object) -> str | None:
    """Return the pairing id; ``id`` covers a provider omitting ``call_id``."""
    return _get_str(_get_field(item, "call_id")) or _get_str(
        _get_field(item, "id")
    )


def _extract_reasoning_parts(
    item: ResponseReasoningItem | ResponseReasoningItemParam,
) -> list[ReasoningPart]:
    parts: list[ReasoningPart] = []
    for block in _get_sequence(_get_field(item, "summary")):
        text = _get_field(block, "text")
        if isinstance(text, str):
            parts.append(ReasoningPart(content=text))
    for block in _get_sequence(_get_field(item, "content")):
        if _get_field(block, "type") == "reasoning_text":
            text = _get_field(block, "text")
            if isinstance(text, str):
                parts.append(ReasoningPart(content=text))
    return parts


# Client-side tool calls, by the field holding the call's arguments. A custom
# tool takes free-form text where a function takes a JSON arguments string.
_TOOL_CALL_ARGUMENT_FIELDS = {
    "function_call": "arguments",
    "custom_tool_call": "input",
}
_TOOL_OUTPUT_TYPES: frozenset[str] = frozenset(
    {
        "function_call_output",
        "custom_tool_call_output",
        "computer_call_output",
    }
)


def _get_input_message(item: object) -> InputMessage | None:
    """Convert one input item; a tool-call turn is flat, not a message."""
    if InputMessage is None or Role is None:
        return None

    item_type = _get_str(_get_field(item, "type"))

    if item_type in _TOOL_CALL_ARGUMENT_FIELDS and ToolCall is not None:
        raw = _get_field(item, _TOOL_CALL_ARGUMENT_FIELDS[item_type])
        return InputMessage(
            role=Role.ASSISTANT.value,
            parts=[
                ToolCall(
                    id=_get_call_id(item),
                    name=_get_str(_get_field(item, "name")) or "",
                    arguments=(
                        _parse_tool_call_arguments(raw)
                        if item_type == "function_call"
                        and isinstance(raw, str)
                        else _tool_response_to_data(raw)
                    ),
                )
            ],
        )

    if item_type == "computer_call" and ToolCall is not None:
        return InputMessage(
            role=Role.ASSISTANT.value,
            parts=[
                ToolCall(
                    id=_get_call_id(item),
                    name="computer",
                    arguments=_computer_tool_arguments(item),
                )
            ],
        )

    if item_type in _TOOL_OUTPUT_TYPES and ToolCallResponsePart is not None:
        return InputMessage(
            role=Role.TOOL.value,
            parts=[
                ToolCallResponsePart(
                    id=_get_call_id(item),
                    response=_tool_response_to_data(
                        _get_field(item, "output")
                    ),
                )
            ],
        )

    if item_type == "reasoning":
        parts = _extract_reasoning_parts(item)
        if not parts:
            return None
        return InputMessage(
            role=Role.ASSISTANT.value,
            parts=parts,
        )

    role = _get_field(item, "role")
    if not isinstance(role, str):
        return None
    parts = _content_to_parts(_get_field(item, "content"))
    if not parts:
        return None
    name = _get_field(item, "name")
    return InputMessage(
        role=role,
        parts=parts,
        name=str(name) if name is not None else None,
    )


def _is_tool_call_turn(message: InputMessage | OutputMessage) -> bool:
    """Whether a message is an assistant turn holding only tool calls."""
    return (
        ToolCall is not None
        and Role is not None
        and message.role == Role.ASSISTANT.value
        and bool(message.parts)
        and all(isinstance(part, ToolCall) for part in message.parts)
    )


def get_input_messages(
    input_value: str | Sequence[object] | None,
) -> list[InputMessage]:
    if InputMessage is None or TextPart is None:
        return []

    if isinstance(input_value, str):
        return [
            InputMessage(
                role=Role.USER.value, parts=[TextPart(content=input_value)]
            )
        ]

    messages: list[InputMessage] = []
    for item in _get_sequence(input_value):
        message = _get_input_message(item)
        if message is None:
            continue
        # Parallel tool calls are one turn that the flat item list splits up.
        if (
            messages
            and _is_tool_call_turn(message)
            and _is_tool_call_turn(messages[-1])
        ):
            messages[-1].parts.extend(message.parts)
            continue
        messages.append(message)

    return messages


def _extract_output_parts(content_blocks: Sequence[object]) -> list[TextPart]:
    if (
        TextPart is None
        or ResponseOutputText is None
        or ResponseOutputRefusal is None
    ):
        return []

    parts: list[TextPart] = []
    for block in content_blocks:
        if isinstance(block, ResponseOutputText):
            parts.append(TextPart(content=block.text))
        elif isinstance(block, ResponseOutputRefusal):
            parts.append(TextPart(content=block.refusal))
    return parts


_SERVER_TOOL_NAMES = {
    "code_interpreter_call": "code_interpreter",
    "file_search_call": "file_search",
    "image_generation_call": "image_generation",
    "mcp_call": "mcp",
    "mcp_list_tools": "mcp_list_tools",
    "tool_search_call": "tool_search",
    "web_search_call": "web_search",
}

_SERVER_TOOL_RESPONSE_NAMES: dict[str, str] = {
    "tool_search_output": "tool_search",
}


def _extract_server_tool_part(
    item: ResponseOutputItem,
) -> tuple[ServerToolCallPart | ServerToolCallResponsePart, str] | None:
    if ServerToolCallPart is None or ServerToolCallResponsePart is None:
        return None

    item_type = item.type
    tool_name = _SERVER_TOOL_NAMES.get(item_type)
    response_name = _SERVER_TOOL_RESPONSE_NAMES.get(item_type)
    if tool_name is None and response_name is None:
        return None
    if (
        item_type
        in (
            "tool_search_call",
            "tool_search_output",
        )
        and item.execution != "server"
    ):
        return None

    finish_reason = _server_tool_finish_reason(item)
    if finish_reason is None:
        return None

    payload = item.model_dump(exclude_none=True, mode="json")

    item_id = payload.pop("id", None)
    call_id = payload.pop("call_id", None)
    part_id = call_id if isinstance(call_id, str) else item_id
    payload.pop("type", None)
    name = payload.pop("name", None)
    canonical_name = tool_name or response_name
    if canonical_name is None:
        return None
    payload["type"] = canonical_name
    if response_name is not None:
        return (
            ServerToolCallResponsePart(
                server_tool_call_response=payload,
                id=call_id if isinstance(call_id, str) else None,
            ),
            finish_reason,
        )
    return (
        ServerToolCallPart(
            name=name if isinstance(name, str) else canonical_name,
            server_tool_call=payload,
            id=part_id if isinstance(part_id, str) else None,
        ),
        finish_reason,
    )


def _server_tool_finish_reason(item: ResponseOutputItem) -> str | None:
    match item.type:
        case "mcp_list_tools":
            return "error" if item.error else "stop"
        case (
            "code_interpreter_call"
            | "file_search_call"
            | "image_generation_call"
            | "mcp_call"
            | "tool_search_call"
            | "tool_search_output"
            | "web_search_call"
        ):
            return (
                _finish_reason_from_status(item.status)
                if item.status is not None
                else None
            )
        case _:
            return None


# `incomplete_details.reason` values that map onto a cross-provider finish
# reason; an unrecognized reason is reported as-is.
_INCOMPLETE_REASON_TO_FINISH_REASON = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}


def _finish_reason_from_status(
    status: str | None,
    incomplete_reason: str | None = None,
) -> str | None:
    if status == "completed":
        return "stop"
    if status in {"failed", "cancelled"}:
        return "error"
    if status == "incomplete":
        if incomplete_reason is None:
            return status
        return _INCOMPLETE_REASON_TO_FINISH_REASON.get(
            incomplete_reason, incomplete_reason
        )
    return None


def get_tool_definitions(
    tools: Iterable[ToolParam] | None,
) -> list[ToolDefinition] | None:
    """Map Responses API tool entries onto tool definition models.

    Responses API tools are flat -- a function tool holds ``name``,
    ``description`` and ``parameters`` directly, unlike the Chat Completions
    shape that nests them under ``function``. Built-in tools (``web_search``,
    ``file_search``, ...) are identified by ``type`` alone and carry no name,
    so they are reported as generic definitions keyed by their type.
    """
    if (
        not tools
        or FunctionToolDefinition is None
        or GenericToolDefinition is None
    ):
        return None

    definitions: list[ToolDefinition] = []
    for tool in tools:
        tool_type = get_property_value(tool, "type")
        if not isinstance(tool_type, str):
            continue
        name = get_property_value(tool, "name")
        if tool_type == "function":
            definitions.append(
                FunctionToolDefinition(
                    name=name if isinstance(name, str) else "",
                    description=get_property_value(tool, "description"),
                    parameters=get_property_value(tool, "parameters"),
                )
            )
        else:
            definitions.append(
                GenericToolDefinition(
                    name=name if isinstance(name, str) else tool_type,
                    type=tool_type,
                )
            )
    return definitions or None


def get_tool_definitions_from_response(
    response: Response | None,
) -> list[ToolDefinition] | None:
    """Return the tool definitions carried on a fetched response."""
    if Response is None or not isinstance(response, Response):
        return None
    return get_tool_definitions(response.tools)


# Empty when the SDK predates these types, which makes every check below False.
_TOOL_CALL_MODELS: tuple[type[object], ...] = tuple(
    model
    for model in (
        ResponseFunctionToolCall,
        ResponseCustomToolCall,
        ResponseComputerToolCall,
    )
    if model is not None
)


def _is_tool_call_item(item: object) -> bool:
    """Whether a response output item is a client-side tool call."""
    return bool(_TOOL_CALL_MODELS) and isinstance(item, _TOOL_CALL_MODELS)


def _tool_call_arguments(item: object) -> object:
    """Return arguments in the GenAI shape used for tool calls."""
    if getattr(item, "type", None) == "computer_call":
        return _computer_tool_arguments(item)
    arguments = getattr(item, "arguments", None)
    if isinstance(arguments, str):
        return _parse_tool_call_arguments(arguments)
    return _tool_response_to_data(getattr(item, "input", None))


def _computer_tool_arguments(item: object) -> dict[str, object]:
    model_dump = getattr(item, "model_dump", None)
    if callable(model_dump):
        item = model_dump(exclude_none=True, mode="json")
    return {
        field_name: _tool_response_to_data(value)
        for field_name in ("action", "actions")
        if (value := _get_field(item, field_name)) is not None
    }


_TERMINAL_TOOL_CALL_STATUSES = frozenset({"completed", "incomplete"})


def _tool_call_is_terminal(item: object) -> bool:
    """Whether a tool-call output item finished.

    ``status`` is undeclared on ``custom_tool_call``, so treat its absence as
    terminal rather than skipping the item.
    """
    status = getattr(item, "status", None)
    return status is None or status in _TERMINAL_TOOL_CALL_STATUSES


_MERGEABLE_OUTPUT_PARTS = tuple(
    part for part in (TextPart, ToolCall) if part is not None
)
_MERGEABLE_FINISH_REASONS = frozenset({"stop", "tool_call"})


def _absorbs_tool_call(message: OutputMessage) -> bool:
    """Whether a tool call from the same generation belongs on this message."""
    return (
        bool(_MERGEABLE_OUTPUT_PARTS)
        and Role is not None
        and message.role == Role.ASSISTANT.value
        and message.finish_reason in _MERGEABLE_FINISH_REASONS
        and all(
            isinstance(part, _MERGEABLE_OUTPUT_PARTS) for part in message.parts
        )
    )


def _response_types_available() -> bool:
    return (
        Response is not None
        and ResponseOutputMessage is not None
        and ResponseFunctionToolCall is not None
        and ResponseReasoningItem is not None
    )


def get_output_messages_from_response(
    response: Response | None,
) -> list[OutputMessage]:
    if (
        not _response_types_available()
        or not isinstance(response, Response)
        or OutputMessage is None
        or TextPart is None
    ):
        return []

    messages: list[OutputMessage] = []
    for item in response.output:
        if isinstance(item, ResponseOutputMessage):
            finish_reason = _finish_reason_from_status(item.status)
            if finish_reason is None:
                continue

            messages.append(
                OutputMessage(
                    role=item.role,
                    parts=_extract_output_parts(item.content),
                    finish_reason=finish_reason,
                )
            )
            continue

        if _is_tool_call_item(item):
            if ToolCall is None or not _tool_call_is_terminal(item):
                continue

            part = ToolCall(
                id=item.call_id if item.call_id else item.id,
                name=(
                    "computer" if item.type == "computer_call" else item.name
                ),
                arguments=_tool_call_arguments(item),
            )
            if messages and _absorbs_tool_call(messages[-1]):
                messages[-1].parts.append(part)
                messages[-1].finish_reason = "tool_call"
                continue

            messages.append(
                OutputMessage(
                    role=Role.ASSISTANT.value,
                    parts=[part],
                    finish_reason="tool_call",
                )
            )
            continue

        if isinstance(item, ResponseReasoningItem):
            incomplete_details = response.incomplete_details
            finish_reason = _finish_reason_from_status(
                item.status or response.status,
                incomplete_details.reason
                if item.status is None and incomplete_details is not None
                else None,
            )
            if finish_reason is None:
                continue

            parts = _extract_reasoning_parts(item)
            if parts:
                messages.append(
                    OutputMessage(
                        role=Role.ASSISTANT.value,
                        parts=parts,
                        finish_reason=finish_reason,
                    )
                )
            continue

        if server_tool := _extract_server_tool_part(item):
            server_tool_part, finish_reason = server_tool
            messages.append(
                OutputMessage(
                    role=Role.ASSISTANT.value,
                    parts=[server_tool_part],
                    finish_reason=finish_reason,
                )
            )

    return messages


def extract_finish_reasons(response: Response | None) -> list[str]:
    if (
        Response is None
        or ResponseOutputMessage is None
        or ResponseFunctionToolCall is None
        or not isinstance(response, Response)
    ):
        return []

    incomplete_details = response.incomplete_details
    response_finish_reason = _finish_reason_from_status(
        response.status,
        incomplete_details.reason if incomplete_details is not None else None,
    )
    if response.status in {"failed", "cancelled", "incomplete"}:
        return [response_finish_reason] if response_finish_reason else []
    if response.status in {"queued", "in_progress"}:
        return []

    finish_reasons: list[str] = []
    for item in response.output:
        if _is_tool_call_item(item) and _tool_call_is_terminal(item):
            finish_reasons.append("tool_call")
            continue

        if not isinstance(item, ResponseOutputMessage):
            continue
        finish_reason = _finish_reason_from_status(item.status)
        if finish_reason is not None:
            finish_reasons.append(finish_reason)
    finish_reasons = list(dict.fromkeys(finish_reasons))
    if finish_reasons:
        return finish_reasons
    return [response_finish_reason] if response_finish_reason else []


def get_response_error(
    response: object,
    request_kwargs: dict[str, object] | None = None,
) -> Error | None:
    """Return an ``Error`` when the response failed, else ``None``.

    A failed response carries a ``ResponseError`` (``code`` + ``message``).
    Incomplete responses (``incomplete_details``) are *not* errors — they
    surface as a finish reason instead.
    """
    response = _parse_raw_response(response, request_kwargs)

    if Response is None or Error is None or not isinstance(response, Response):
        return None
    error = response.error
    if error is None:
        return None
    return Error(type=error.code, message=error.message)


def get_inference_creation_kwargs(
    params: ResponseRequestParams,
    client_instance: object,
) -> dict[str, object]:
    address, port = get_server_address_and_port(client_instance)

    creation_kwargs: dict[str, object] = {
        "provider": GenAIAttributes.GenAiProviderNameValues.OPENAI.value,
    }
    if params.model is not None:
        creation_kwargs["request_model"] = params.model
    if address is not None:
        creation_kwargs["server_address"] = address
    if port is not None:
        creation_kwargs["server_port"] = port
    if params.conversation_id is not None:
        creation_kwargs["conversation_id"] = params.conversation_id
    return creation_kwargs


def get_fetch_response_creation_kwargs(
    response_id: str,
    client_instance: object,
) -> dict[str, object]:
    """Return ``handler.fetch_response()`` kwargs for a ``responses.retrieve`` call."""
    address, port = get_server_address_and_port(client_instance)

    creation_kwargs: dict[str, object] = {
        "provider": GenAIAttributes.GenAiProviderNameValues.OPENAI.value,
        "response_id": response_id,
    }
    if address is not None:
        creation_kwargs["server_address"] = address
    if port is not None:
        creation_kwargs["server_port"] = port
    return creation_kwargs


def apply_request_attributes(
    invocation,
    params: ResponseRequestParams,
    capture_content: bool,
) -> None:
    invocation.attributes[OpenAIAttributes.OPENAI_API_TYPE] = (
        OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    invocation.temperature = params.temperature
    invocation.top_p = params.top_p
    invocation.max_tokens = params.max_output_tokens

    invocation.request_service_tier = params.service_tier

    if params.output_type is not None:
        invocation.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] = (
            params.output_type
        )

    if _has_compaction_item(params.input):
        invocation.conversation_compacted = True

    if capture_content:
        invocation.system_instruction = get_system_instruction(
            params.instructions
        )
        invocation.input_messages = get_input_messages(params.input)
        invocation.tool_definitions = get_tool_definitions(params.tools)


def extract_usage_tokens(usage: ResponseUsage | None) -> UsageTokens:
    if (
        ResponseUsage is None
        or usage is None
        or not isinstance(usage, ResponseUsage)
    ):
        return UsageTokens()

    details = usage.input_tokens_details
    cache_creation = (
        details.cache_creation_input_tokens
        if details is not None
        and hasattr(details, "cache_creation_input_tokens")
        else None
    )
    cache_write = (
        getattr(details, "cache_write_tokens", None)
        if details is not None
        else None
    )
    if cache_write is None:
        cache_write = cache_creation
    return UsageTokens(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation_input_tokens=cache_creation,
        cache_write_input_tokens=cache_write,
        cache_read_input_tokens=(
            getattr(details, "cached_tokens", None)
            if details is not None
            else None
        ),
        thinking_tokens=getattr(
            usage.output_tokens_details, "reasoning_tokens", None
        ),
    )


_RAW_RESPONSE_HEADER = "x-stainless-raw-response"


def is_streamed_raw_response(
    request_kwargs: dict[str, object] | None,
) -> bool:
    if request_kwargs is None:
        return False
    extra_headers = request_kwargs.get("extra_headers")
    if not isinstance(extra_headers, Mapping):
        return False
    return any(
        key.lower() == _RAW_RESPONSE_HEADER and value == "stream"
        for key, value in extra_headers.items()
    )


def _parse_raw_response(
    response: object,
    request_kwargs: dict[str, object] | None,
) -> object:
    """Return the payload of a non-streaming ``with_raw_response`` result."""
    if is_streamed_raw_response(request_kwargs) or not isinstance(
        response, RawResponseLike
    ):
        return response
    try:
        payload = json.loads(response.http_response.content)
    except (TypeError, ValueError, AttributeError):
        return None
    if Response is None:
        return None
    try:
        return Response.model_construct(**payload)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _set_response_usage(
    invocation: InferenceInvocation | FetchResponseInvocation,
    response: Response,
) -> None:
    tokens = extract_usage_tokens(response.usage)
    invocation.input_tokens = tokens.input_tokens
    invocation.output_tokens = tokens.output_tokens
    invocation.cache_write_input_tokens = tokens.cache_write_input_tokens
    invocation.cache_read_input_tokens = tokens.cache_read_input_tokens
    invocation.thinking_tokens = tokens.thinking_tokens


def set_invocation_response_attributes(
    invocation: InferenceInvocation | FetchResponseInvocation,
    response: object,
    capture_content: bool,
    request_kwargs: dict[str, object] | None = None,
) -> None:
    served_model = get_served_model(getattr(response, "headers", None))
    response = _parse_raw_response(response, request_kwargs)

    if Response is None or not isinstance(response, Response):
        return
    if served_model:
        invocation.response_model_name = served_model
    else:
        invocation.response_model_name = response.model
    invocation.response_id = response.id

    invocation.response_service_tier = response.service_tier

    _set_response_usage(invocation, response)

    finish_reasons = extract_finish_reasons(response)
    if finish_reasons:
        invocation.finish_reasons = finish_reasons

    if _has_compaction_item(response.output):
        invocation.conversation_compacted = True

    if capture_content:
        output_messages = get_output_messages_from_response(response)
        if output_messages:
            invocation.output_messages = output_messages


def set_fetch_response_attributes(
    invocation: InferenceInvocation | FetchResponseInvocation,
    response: object,
    capture_content: bool,
    request_kwargs: dict[str, object] | None = None,
) -> None:
    """Record a fetched response on a ``fetch_response`` invocation.

    The span describes the original usage without emitting usage metrics.
    The original input messages are not part of the fetched response either, so
    only the system instructions and output messages it carries are captured.
    """
    served_model = get_served_model(getattr(response, "headers", None))
    response = _parse_raw_response(response, request_kwargs)

    if Response is None or not isinstance(response, Response):
        return

    invocation.response_model_name = served_model or response.model
    invocation.response_status = response.status
    _set_response_usage(invocation, response)
    invocation.finish_reasons = extract_finish_reasons(response) or None

    # `service_tier` is absent from the Response model on some supported SDK
    # versions, so keep this attribute access guarded.
    invocation.response_service_tier = getattr(response, "service_tier", None)

    if capture_content:
        invocation.system_instruction = get_system_instruction(
            response.instructions
            if isinstance(response.instructions, str)
            else None
        )
        invocation.output_messages = get_output_messages_from_response(
            response
        )
        invocation.tool_definitions = get_tool_definitions_from_response(
            response
        )
