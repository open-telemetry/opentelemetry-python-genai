# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Get/extract helpers for Anthropic Messages instrumentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast, get_origin
from urllib.parse import urlparse

try:
    import httpx2 as _http_lib
except ImportError:
    import httpx as _http_lib
from anthropic import NotGiven, Omit
from anthropic.types import MessageDeltaUsage

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.util.genai.invocation import InferenceInvocation
from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    OutputMessage,
    SystemInstructionPart,
    TextPart,
    ToolDefinition,
)
from opentelemetry.util.types import AttributeValue

from .utils import (
    convert_content_to_parts,
    normalize_finish_reason,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from anthropic.resources.beta.messages import (
        AsyncMessages as AsyncBetaMessages,
    )
    from anthropic.resources.beta.messages import (
        Messages as BetaMessages,
    )
    from anthropic.resources.messages import AsyncMessages, Messages
    from anthropic.types import (
        JSONOutputFormatParam,
        Message,
        MessageParam,
        MetadataParam,
        OutputConfigParam,
        TextBlockParam,
        ThinkingConfigParam,
        ToolChoiceParam,
        ToolUnionParam,
        Usage,
    )
    from anthropic.types.beta import (
        BetaJSONOutputFormatParam,
        BetaMessage,
        BetaMessageParam,
        BetaMetadataParam,
        BetaOutputConfigParam,
        BetaTextBlockParam,
        BetaThinkingConfigParam,
        BetaToolChoiceParam,
        BetaToolUnionParam,
        BetaUsage,
    )


@dataclass
class MessageRequestParams:
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    stop_sequences: Sequence[str] | None = None
    stream: bool | None = None
    service_tier: str | None = None
    output_type: str | None = None
    messages: Iterable[MessageParam | BetaMessageParam] | None = None
    system: str | Iterable[TextBlockParam | BetaTextBlockParam] | None = None
    tools: Iterable[ToolUnionParam | BetaToolUnionParam] | None = None


@dataclass
class UsageTokens:
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


def extract_usage_tokens(
    usage: Usage | BetaUsage | MessageDeltaUsage | None,
) -> UsageTokens:
    if usage is None:
        return UsageTokens()

    input_tokens = usage.input_tokens
    output_tokens = usage.output_tokens
    output_tokens_details = getattr(usage, "output_tokens_details", None)
    thinking_tokens = getattr(output_tokens_details, "thinking_tokens", None)
    cache_creation_input_tokens = usage.cache_creation_input_tokens
    cache_read_input_tokens = usage.cache_read_input_tokens

    if (
        input_tokens is None
        and cache_creation_input_tokens is None
        and cache_read_input_tokens is None
    ):
        total_input_tokens = None
    else:
        total_input_tokens = (
            (input_tokens or 0)
            + (cache_creation_input_tokens or 0)
            + (cache_read_input_tokens or 0)
        )

    return UsageTokens(
        input_tokens=total_input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
    )


def get_input_messages(
    messages: Iterable[MessageParam | BetaMessageParam] | None,
) -> list[InputMessage]:
    if messages is None:
        return []
    result: list[InputMessage] = []
    for message in messages:
        if "role" not in message or "content" not in message:
            continue
        role = message["role"]
        parts = convert_content_to_parts(message["content"])
        result.append(InputMessage(role=role, parts=parts))
    return result


def get_system_instruction(
    system: str | Iterable[TextBlockParam | BetaTextBlockParam] | None,
) -> list[SystemInstructionPart]:
    if system is None:
        return []
    if isinstance(system, str):
        return [TextPart(content=system)] if system else []
    parts: list[SystemInstructionPart] = []
    for block in system:
        text = _get_field(block, "text")
        if isinstance(text, str) and text:
            parts.append(TextPart(content=text))
    return parts


def _get_field(value: object, key: str) -> object:
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value).get(key)
    return getattr(value, key, None)


def get_tool_definitions(
    tools: Iterable[ToolUnionParam | BetaToolUnionParam] | None,
) -> list[ToolDefinition] | None:
    """Convert the request's ``tools`` into semconv tool definitions.

    A custom tool carries its JSON schema in ``input_schema`` and maps onto a
    function definition. Server tools are identified by a versioned ``type``
    (``web_search_20250305``, ``bash_20250124``, ...) and toolsets
    (``computer_toolset_20260801``, ...) carry no ``name`` at all, so their type
    stands in for the name.
    """
    if tools is None:
        return None

    definitions: list[ToolDefinition] = []
    for tool in tools:
        name = _get_field(tool, "name")
        tool_type = _get_field(tool, "type")
        input_schema = _get_field(tool, "input_schema")
        if input_schema is not None or tool_type in (None, "custom"):
            description = _get_field(tool, "description")
            definitions.append(
                FunctionToolDefinition(
                    name=name if isinstance(name, str) else "",
                    description=(
                        description if isinstance(description, str) else None
                    ),
                    # The schema requires an object; drop anything else rather
                    # than emit a tool definition that fails validation.
                    parameters=(
                        input_schema
                        if isinstance(input_schema, Mapping)
                        else None
                    ),
                )
            )
        elif isinstance(tool_type, str):
            definitions.append(
                GenericToolDefinition(
                    name=name if isinstance(name, str) else tool_type,
                    type=tool_type,
                )
            )
    return definitions or None


def get_output_messages_from_message(
    message: Message | BetaMessage | None,
) -> list[OutputMessage]:
    if message is None:
        return []

    parts = convert_content_to_parts(message.content)
    finish_reason = normalize_finish_reason(message.stop_reason)
    return [
        OutputMessage(
            role=message.role,
            parts=parts,
            finish_reason=finish_reason,
        )
    ]


def set_invocation_response_attributes(
    invocation: InferenceInvocation,
    message: Message | BetaMessage | None,
    capture_content: bool,
) -> None:
    if message is None:
        return

    invocation.response_model_name = message.model
    invocation.response_id = message.id

    finish_reason = normalize_finish_reason(message.stop_reason)
    if finish_reason:
        invocation.finish_reasons = [finish_reason]

    tokens = extract_usage_tokens(message.usage)
    invocation.input_tokens = tokens.input_tokens
    invocation.output_tokens = tokens.output_tokens
    invocation.thinking_tokens = tokens.thinking_tokens
    invocation.cache_write_input_tokens = tokens.cache_creation_input_tokens
    invocation.cache_read_input_tokens = tokens.cache_read_input_tokens
    set_response_service_tier(invocation, message.usage)

    if capture_content:
        invocation.output_messages = get_output_messages_from_message(message)


def set_response_service_tier(
    invocation: InferenceInvocation, usage: Usage | BetaUsage
) -> None:
    # Not present on Usage in the oldest supported SDK versions.
    service_tier = getattr(usage, "service_tier", None)
    if isinstance(service_tier, str) and service_tier:
        invocation.response_service_tier = service_tier


_T = TypeVar("_T")

_UNSET_TYPES = (NotGiven, Omit)


def _none_if_unset(value: _T) -> _T | None:
    return None if isinstance(value, _UNSET_TYPES) else value


def _output_type_from_format_mapping(
    format_spec: JSONOutputFormatParam
    | BetaJSONOutputFormatParam
    | Mapping[str, object]
    | None,
) -> str | None:
    if format_spec is not None and format_spec.get("type") == "json_schema":
        return GenAIAttributes.GenAiOutputTypeValues.JSON.value
    return None


def _extract_output_type_from_config(
    output_config: OutputConfigParam
    | BetaOutputConfigParam
    | Mapping[str, object]
    | None,
) -> str | None:
    if output_config is None:
        return None
    format_spec = _none_if_unset(output_config.get("format"))
    if isinstance(format_spec, Mapping):
        return _output_type_from_format_mapping(
            cast("Mapping[str, object]", format_spec)
        )
    return None


def extract_params(  # pylint: disable=too-many-locals
    *,
    max_tokens: int | None = None,
    messages: Iterable[MessageParam | BetaMessageParam] | None = None,
    model: str | None = None,
    metadata: MetadataParam | BetaMetadataParam | None = None,
    output_config: OutputConfigParam | BetaOutputConfigParam | None = None,
    output_format: object | None = None,
    service_tier: str | None = None,
    stop_sequences: Sequence[str] | None = None,
    stream: bool | None = None,
    system: str | Iterable[TextBlockParam | BetaTextBlockParam] | None = None,
    temperature: float | None = None,
    thinking: ThinkingConfigParam | BetaThinkingConfigParam | None = None,
    tool_choice: ToolChoiceParam | BetaToolChoiceParam | None = None,
    tools: Iterable[ToolUnionParam | BetaToolUnionParam] | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    extra_headers: Mapping[str, str] | None = None,
    extra_query: Mapping[str, object] | None = None,
    extra_body: object | None = None,
    timeout: float | _http_lib.Timeout | None = None,
    **_kwargs: object,
) -> MessageRequestParams:
    max_tokens = _none_if_unset(max_tokens)
    model = _none_if_unset(model)
    stop_sequences = _none_if_unset(stop_sequences)
    temperature = _none_if_unset(temperature)
    top_k = _none_if_unset(top_k)
    top_p = _none_if_unset(top_p)
    service_tier = _none_if_unset(service_tier)
    effective_output_config: (
        OutputConfigParam | BetaOutputConfigParam | Mapping[str, object] | None
    ) = _none_if_unset(output_config)
    effective_extra_output_format: Mapping[str, object] | None = None
    output_config_overridden = False

    if isinstance(extra_body, Mapping):
        body = cast(Mapping[object, object], extra_body)
        body_temperature = body.get("temperature")
        if (
            temperature is None
            and isinstance(body_temperature, (int, float))
            and not isinstance(body_temperature, bool)
        ):
            temperature = float(body_temperature)

        body_top_p = body.get("top_p")
        if (
            top_p is None
            and isinstance(body_top_p, (int, float))
            and not isinstance(body_top_p, bool)
        ):
            top_p = float(body_top_p)

        body_top_k = body.get("top_k")
        if (
            top_k is None
            and isinstance(body_top_k, int)
            and not isinstance(body_top_k, bool)
        ):
            top_k = body_top_k

        # The SDK merges extra_body over the request body, so it wins.
        body_service_tier = body.get("service_tier")
        if isinstance(body_service_tier, str):
            service_tier = body_service_tier

        # The SDK shallow-merges extra_body over the body dict, so an
        # output_config key in extra_body replaces any named output_config or
        # parsed output_format completely.
        if "output_config" in body:
            body_output_config = _none_if_unset(body["output_config"])
            effective_output_config = (
                cast("Mapping[str, object]", body_output_config)
                if isinstance(body_output_config, Mapping)
                else None
            )
            output_config_overridden = True
        if "output_format" in body:
            body_output_format = _none_if_unset(body["output_format"])
            effective_extra_output_format = (
                cast("Mapping[str, object]", body_output_format)
                if isinstance(body_output_format, Mapping)
                else None
            )

    output_type = _extract_output_type_from_config(effective_output_config)
    if output_type is None and not output_config_overridden:
        resolved_output_format = _none_if_unset(output_format)
        if (
            isinstance(resolved_output_format, type)
            or get_origin(resolved_output_format) is not None
        ):
            output_type = GenAIAttributes.GenAiOutputTypeValues.JSON.value
    if output_type is None:
        output_type = _output_type_from_format_mapping(
            effective_extra_output_format
        )

    return MessageRequestParams(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop_sequences=stop_sequences,
        stream=stream,
        service_tier=service_tier,
        output_type=output_type,
        messages=messages,
        system=system,
        tools=tools,
    )


def get_server_address_and_port(
    client_instance: Messages
    | AsyncMessages
    | BetaMessages
    | AsyncBetaMessages,
) -> tuple[str | None, int | None]:
    base_client = getattr(client_instance, "_client", None)
    base_url = getattr(base_client, "base_url", None)
    if not base_url:
        return None, None

    server_address = getattr(base_url, "host", None)
    server_port = getattr(base_url, "port", None)

    if server_address is None:
        parsed = urlparse(str(base_url))
        server_address = parsed.hostname
        server_port = parsed.port

    if server_port in (80, 443):
        server_port = None

    return server_address, server_port


def get_llm_request_attributes(
    params: MessageRequestParams,
    client_instance: Messages
    | AsyncMessages
    | BetaMessages
    | AsyncBetaMessages,
) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue | None] = {
        GenAIAttributes.GEN_AI_OPERATION_NAME: GenAIAttributes.GenAiOperationNameValues.CHAT.value,
        GenAIAttributes.GEN_AI_PROVIDER_NAME: (
            GenAIAttributes.GenAiProviderNameValues.ANTHROPIC.value
        ),
        GenAIAttributes.GEN_AI_REQUEST_MODEL: params.model,
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS: params.max_tokens,
        GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE: params.temperature,
        GenAIAttributes.GEN_AI_REQUEST_TOP_P: params.top_p,
        GenAIAttributes.GEN_AI_REQUEST_TOP_K: params.top_k,
        GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES: params.stop_sequences,
    }
    address, port = get_server_address_and_port(client_instance)
    if address is not None:
        attributes[ServerAttributes.SERVER_ADDRESS] = address
    if port is not None:
        attributes[ServerAttributes.SERVER_PORT] = port
    return {k: v for k, v in attributes.items() if v is not None}
