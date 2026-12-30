# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import mimetypes
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import openai
from openai import NotGiven
from openai.types import CompletionUsage

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    FilePart,
    FinishReason,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    Role,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
    UriPart,
)
from opentelemetry.util.genai.utils import decode_base64, image_from_url

if TYPE_CHECKING:
    from openai.resources.completions import AsyncCompletions, Completions

_OpenAIOmit = getattr(openai, "Omit", None)

SUPPORTED_RAPI_RESPONSE_HEADERS = ("x-ms-served-model",)

# semconv defines no `openai.api.type` value for the legacy Completions API.
_COMPLETIONS_API_TYPE = "completions"


def get_served_model(headers: Mapping[str, str] | None) -> str | None:
    """Responses API (RAPI) may include the served model in the
    response headers, which accurately returns the served
    model name for the request."""
    if not isinstance(headers, Mapping):
        return None
    for name, value in headers.items():
        if (
            isinstance(name, str)
            and name.lower() in SUPPORTED_RAPI_RESPONSE_HEADERS
            and isinstance(value, str)
            and value.strip()
        ):
            return str(value)
    return None


def get_property_value(obj, property_name):
    if isinstance(obj, Mapping):
        return obj.get(property_name, None)

    return getattr(obj, property_name, None)


def set_chat_usage(
    invocation: InferenceInvocation, usage: CompletionUsage
) -> None:
    invocation.input_tokens = usage.prompt_tokens
    invocation.output_tokens = usage.completion_tokens
    prompt_details: object = get_property_value(
        obj=usage, property_name="prompt_tokens_details"
    )
    completion_details: object = get_property_value(
        obj=usage, property_name="completion_tokens_details"
    )
    invocation.cache_read_input_tokens = get_property_value(
        obj=prompt_details, property_name="cached_tokens"
    )
    invocation.cache_write_input_tokens = get_property_value(
        obj=prompt_details, property_name="cache_write_tokens"
    )
    invocation.thinking_tokens = get_property_value(
        obj=completion_details, property_name="reasoning_tokens"
    )
    invocation.set_input_tokens(
        entries=(
            (
                "audio",
                get_property_value(
                    obj=prompt_details,
                    property_name="audio_tokens",
                ),
            ),
        )
    )
    invocation.set_output_tokens(
        entries=(
            (
                "audio",
                get_property_value(
                    obj=completion_details,
                    property_name="audio_tokens",
                ),
            ),
        )
    )


def get_server_address_and_port(
    client_instance,
) -> tuple[str | None, int | None]:
    base_client = getattr(client_instance, "_client", None)
    base_url = getattr(base_client, "base_url", None)
    if not base_url:
        return None, None

    # Use getattr rather than isinstance(base_url, httpx.URL): openai v1/v2
    # uses httpx.URL while v3 uses httpx2.URL; both expose .host and .port.
    address = getattr(base_url, "host", None)
    port = getattr(base_url, "port", None)
    if not address:
        url = urlparse(str(base_url))
        address = url.hostname
        port = url.port

    if port == 443:
        port = None

    return address, port


def is_streaming(kwargs):
    return non_numerical_value_is_set(kwargs.get("stream"))


def non_numerical_value_is_set(value: bool | str | NotGiven | None):
    return bool(value) and value_is_set(value)


def value_is_set(value):
    if _OpenAIOmit is not None and isinstance(value, _OpenAIOmit):
        return False
    return value is not None and not isinstance(value, NotGiven)


def _openai_response_format_to_output_type(response_format_type: str) -> str:
    if response_format_type in ("json_object", "json_schema"):
        return GenAIAttributes.GenAiOutputTypeValues.JSON.value
    return response_format_type


def _create_inference_invocation(
    handler: TelemetryHandler,
    kwargs: Mapping[str, Any],
    client_instance,
    operation_name: str,
) -> InferenceInvocation:
    address, port = get_server_address_and_port(client_instance)
    invocation = handler.inference(
        GenAIAttributes.GenAiProviderNameValues.OPENAI.value,
        request_model=kwargs.get("model", ""),
        server_address=address if address else None,
        server_port=port if port else None,
        operation_name=operation_name,
        _attach_to_context=False,
    )
    invocation.temperature = _get_float(get_value(kwargs.get("temperature")))
    invocation.top_p = _get_float(
        get_value(kwargs.get("p") or kwargs.get("top_p"))
    )
    max_tokens = get_value(kwargs.get("max_completion_tokens"))
    if max_tokens is None:
        max_tokens = get_value(kwargs.get("max_tokens"))
    # Older SDKs (e.g. 1.26.0) only accept max_completion_tokens via extra_body
    if max_tokens is None:
        extra_body = get_value(kwargs.get("extra_body"))
        if isinstance(extra_body, Mapping):
            max_tokens = get_value(extra_body.get("max_completion_tokens"))
    invocation.max_tokens = max_tokens
    invocation.presence_penalty = _get_float(
        get_value(kwargs.get("presence_penalty"))
    )
    invocation.frequency_penalty = _get_float(
        get_value(kwargs.get("frequency_penalty"))
    )
    invocation.seed = get_value(kwargs.get("seed"))
    if (stop_sequences := get_value(kwargs.get("stop"))) is not None:
        if isinstance(stop_sequences, str):
            stop_sequences = [stop_sequences]
        invocation.stop_sequences = stop_sequences

    if (choice_count := get_value(kwargs.get("n"))) is not None:
        # Only add non default, meaningful values
        if isinstance(choice_count, int) and choice_count != 1:
            invocation.request_choice_count = choice_count

    return invocation


def create_chat_invocation(
    handler: TelemetryHandler,
    kwargs,
    client_instance,
) -> InferenceInvocation:
    # pylint: disable=too-many-branches

    invocation = _create_inference_invocation(
        handler,
        kwargs,
        client_instance,
        GenAIAttributes.GenAiOperationNameValues.CHAT.value,
    )

    if (
        response_format := get_value(kwargs.get("response_format"))
    ) is not None:
        # response_format may be string, object with a string in the `type` key,
        # or a type (e.g. Pydantic model class used with parse())
        if isinstance(response_format, type):
            invocation.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] = (
                GenAIAttributes.GenAiOutputTypeValues.JSON.value
            )
        elif isinstance(response_format, Mapping):
            if (
                response_format_type := get_value(response_format.get("type"))
            ) is not None:
                invocation.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] = (
                    _openai_response_format_to_output_type(
                        response_format_type
                    )
                )
        elif isinstance(response_format, str):
            invocation.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] = (
                _openai_response_format_to_output_type(response_format)
            )

    invocation.request_service_tier = get_request_service_tier(
        kwargs.get("service_tier"), kwargs.get("extra_body")
    )

    return invocation


def create_completion_invocation(
    handler: TelemetryHandler,
    kwargs: Mapping[str, Any],
    client_instance: Completions | AsyncCompletions,
) -> InferenceInvocation:
    invocation = _create_inference_invocation(
        handler,
        kwargs,
        client_instance,
        GenAIAttributes.GenAiOperationNameValues.TEXT_COMPLETION.value,
    )
    invocation.attributes[OpenAIAttributes.OPENAI_API_TYPE] = (
        _COMPLETIONS_API_TYPE
    )
    if invocation.should_capture_content:
        invocation.input_messages = _prompt_to_input_messages(
            kwargs.get("prompt")
        )
    return invocation


def _prompt_to_input_messages(
    prompt: str
    | Sequence[str]
    | Iterable[int]
    | Iterable[Iterable[int]]
    | None,
) -> list[InputMessage]:
    # Token-id prompts carry no text. Only a sequence is walked: the SDK
    # accepts any iterable and consumes it itself, after this runs.
    if isinstance(prompt, str):
        prompts = [prompt]
    elif isinstance(prompt, Sequence):
        prompts = [item for item in prompt if isinstance(item, str)]
    else:
        return []
    return [
        InputMessage(role=Role.USER.value, parts=[TextPart(content=text)])
        for text in prompts
    ]


def set_completion_response(
    invocation: InferenceInvocation,
    *,
    response_id: str | None,
    system_fingerprint: str | None,
    usage: CompletionUsage | None,
    finish_reasons: Sequence[str],
    texts: Sequence[str] | None,
) -> None:
    """Record a legacy completion's response, streamed or not.

    ``texts`` holds the generated text of each choice, or None when content
    is not captured.
    """
    invocation.response_id = response_id
    if finish_reasons:
        invocation.finish_reasons = [
            map_finish_reason(finish_reason)
            for finish_reason in finish_reasons
        ]
    if usage is not None:
        set_chat_usage(invocation=invocation, usage=usage)
    if system_fingerprint is not None:
        set_system_fingerprint(invocation, system_fingerprint)
    if texts is not None:
        invocation.output_messages = [
            OutputMessage(
                role=Role.ASSISTANT.value, parts=[TextPart(content=text)]
            )
            for text in texts
        ]


def set_system_fingerprint(
    invocation: InferenceInvocation, system_fingerprint: str
) -> None:
    invocation.attributes[
        OpenAIAttributes.OPENAI_RESPONSE_SYSTEM_FINGERPRINT
    ] = system_fingerprint
    invocation.metric_attributes[
        OpenAIAttributes.OPENAI_RESPONSE_SYSTEM_FINGERPRINT
    ] = system_fingerprint


def _get_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def get_value(v: Any):
    if value_is_set(v):
        return v
    return None


def get_request_service_tier(
    service_tier: object, extra_body: object
) -> str | None:
    # The SDK merges extra_body over the request body, so it takes precedence.
    extra_body = get_value(extra_body)
    if isinstance(extra_body, Mapping):
        extra_tier = get_value(extra_body.get("service_tier"))
        if isinstance(extra_tier, str):
            return extra_tier
    service_tier = get_value(service_tier)
    return service_tier if isinstance(service_tier, str) else None


# OpenAI accepts "wav" and "mp3" for input_audio. "audio/mp3" is not a
# registered media type - the payload is MPEG audio.
_AUDIO_MIME_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg"}


def _audio_to_part(input_audio: Any) -> MessagePart | None:
    """Build a blob part for an ``input_audio`` descriptor."""
    if input_audio is None:
        return None
    data = get_property_value(input_audio, "data")
    if not isinstance(data, str):
        return None
    decoded = decode_base64(data)
    if decoded is None:
        # Malformed payload: recording garbage bytes would be worse than
        # dropping the part.
        return None
    audio_format = get_property_value(input_audio, "format")
    return BlobPart(
        mime_type=_AUDIO_MIME_TYPES.get(audio_format)
        if isinstance(audio_format, str)
        else None,
        modality=Modality.AUDIO,
        content=decoded,
    )


def _document_part_from_url(
    url: str, mime_type: str | None
) -> BlobPart | UriPart | None:
    part = image_from_url(url, modality=Modality.DOCUMENT)
    if not isinstance(part, (BlobPart, UriPart)):
        return None
    if part.mime_type is None:
        part.mime_type = mime_type
    return part


def _document_to_part(file_obj: Any) -> MessagePart | None:
    """Build a part for a file descriptor: a reference when the file is
    hosted by OpenAI (``file_id``), a blob when it is uploaded inline
    (``file_data``), or a URI/blob part when supplied via ``file_url``."""
    if file_obj is None:
        return None
    # The SDK carries no media type, but `filename` is what it sends for an
    # inline upload, and an uploaded file keeps its name.
    filename = get_property_value(file_obj, "filename")
    mime_type = (
        mimetypes.guess_type(filename)[0]
        if isinstance(filename, str) and filename
        else None
    )
    file_id = get_property_value(file_obj, "file_id")
    if isinstance(file_id, str) and file_id:
        return FilePart(
            mime_type=mime_type, modality=Modality.DOCUMENT, file_id=file_id
        )
    file_url = get_property_value(file_obj, "file_url")
    if isinstance(file_url, str) and file_url:
        return _document_part_from_url(file_url, mime_type)
    file_data = get_property_value(file_obj, "file_data")
    if not isinstance(file_data, str) or not file_data:
        return None
    if file_data.startswith("data:"):
        # Same data: URL shape as an inline image, so the mime type comes
        # from the URL header when present and falls back to the filename.
        return _document_part_from_url(file_data, mime_type)
    # `file_data` is documented as plain base64.
    content = decode_base64(file_data)
    if content is None:
        # Malformed payload: recording garbage bytes would be worse than
        # dropping the part.
        return None
    return BlobPart(
        mime_type=mime_type, modality=Modality.DOCUMENT, content=content
    )


def _tool_response_to_data(value: Any) -> Any:
    """Reduce a tool result payload to data the GenAI attributes can carry.

    A caller hands back whatever its tool produced, which may include SDK
    models. Those are flattened via ``model_dump()``; anything that is neither
    plain data nor a model is dropped rather than guessed at, so recording a
    tool result never raises into the instrumented call.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _tool_response_to_data(model_dump())
    if isinstance(value, Mapping):
        return {
            str(key): _tool_response_to_data(item)
            for key, item in value.items()
        }
    # Bytes are a Sequence, but iterating them into a list of ints is not a
    # useful reading of a tool result.
    if isinstance(value, Sequence) and not isinstance(
        value, (bytes, bytearray)
    ):
        return [_tool_response_to_data(item) for item in value]
    return None


def _content_to_parts(content: Any) -> list[MessagePart]:
    if isinstance(content, str):
        return [TextPart(content=content)]
    # Only a materialized sequence is walked. The SDK accepts any iterable
    # for `content` and consumes it itself, so iterating a generator here -
    # this runs before the wrapped call - would drain the caller's input and
    # leave the request with no content at all.
    if not isinstance(content, Sequence) or isinstance(
        content, (bytes, bytearray)
    ):
        return []

    parts: list[MessagePart] = []
    for item in content:
        if isinstance(item, str):
            parts.append(TextPart(content=item))
            continue

        part_type = get_property_value(item, "type")
        text = get_property_value(item, "text")
        if part_type in ("text", "input_text", "output_text") or (
            part_type is None and isinstance(text, str)
        ):
            if isinstance(text, str):
                parts.append(TextPart(content=text))
            continue

        if part_type == "input_audio":
            audio_part = _audio_to_part(
                get_property_value(item, "input_audio")
            )
            if audio_part is not None:
                parts.append(audio_part)
            continue

        if part_type in ("file", "input_file"):
            # Chat Completions nests the descriptor under "file"; the
            # Responses API carries the same fields on the part itself.
            file_part = _document_to_part(
                get_property_value(item, "file") or item
            )
            if file_part is not None:
                parts.append(file_part)
            continue

        if part_type == "refusal":
            # The refusal string is the message's user-visible text.
            refusal = get_property_value(item, "refusal")
            if isinstance(refusal, str):
                parts.append(TextPart(content=refusal))
            continue

        if part_type not in ("image_url", "input_image"):
            continue

        image_url = get_property_value(item, "image_url")
        if not isinstance(image_url, str):
            image_url = get_property_value(image_url, "url")
        if isinstance(image_url, str) and image_url:
            image_part = image_from_url(image_url)
            if image_part is not None:
                parts.append(image_part)
            continue

        file_id = get_property_value(item, "file_id")
        if part_type == "input_image" and isinstance(file_id, str) and file_id:
            parts.append(
                FilePart(
                    mime_type=None,
                    modality=Modality.IMAGE,
                    file_id=file_id,
                )
            )
    return parts


def _prepare_input_messages(messages) -> list[InputMessage]:
    chat_messages = []
    if not isinstance(messages, Iterable):
        return chat_messages
    for message in messages:
        role = get_property_value(message, "role")
        name = get_property_value(message, "name")
        parts: list[MessagePart] = []

        content = get_property_value(message, "content")

        if role == Role.ASSISTANT.value:
            tool_calls = get_property_value(message, "tool_calls")
            if tool_calls:
                parts += extract_tool_calls_new(tool_calls)
            parts += _content_to_parts(content)
            # A refused turn replayed as history carries content=None and
            # the text in `refusal`, same as a fresh completion does.
            refusal = get_property_value(message, "refusal")
            if isinstance(refusal, str):
                parts.append(TextPart(content=refusal))

        elif role == Role.TOOL.value:
            tool_call_id = get_property_value(message, "tool_call_id")
            parts.append(
                ToolCallResponsePart(
                    id=tool_call_id,
                    response=_tool_response_to_data(content),
                )
            )

        else:
            # system, developer, user, fallback
            parts += _content_to_parts(content)

        if parts:
            chat_messages.append(
                InputMessage(
                    role=str(role),
                    parts=parts,
                    name=str(name) if name is not None else None,
                )
            )
    return chat_messages


def extract_tool_calls_new(tool_calls) -> list[ToolCallRequestPart]:
    parts: list[ToolCallRequestPart] = []
    for tool_call in tool_calls:
        call_id = get_property_value(tool_call, "id")
        is_custom = get_property_value(tool_call, "type") == "custom"
        tool = get_property_value(
            tool_call, "custom" if is_custom else "function"
        )
        name = get_property_value(tool, "name") or ""
        if is_custom:
            arguments = get_property_value(tool, "input")
        else:
            arguments = None
            arguments_str = get_property_value(tool, "arguments")
            if arguments_str:
                try:
                    arguments = json.loads(arguments_str)
                except json.JSONDecodeError:
                    arguments = arguments_str

        parts.append(
            ToolCallRequestPart(id=call_id, name=name, arguments=arguments)
        )
    return parts


def _prepare_tool_definitions(tools) -> list[ToolDefinition] | None:
    if not tools:
        return None

    definitions: list[ToolDefinition] = []
    for tool in tools:
        tool_type = get_property_value(tool, "type")
        if tool_type == "function":
            func = get_property_value(tool, "function")
            if func:
                definitions.append(
                    FunctionToolDefinition(
                        name=get_property_value(func, "name") or "",
                        description=get_property_value(func, "description"),
                        parameters=get_property_value(func, "parameters"),
                    )
                )
    return definitions


def map_finish_reason(finish_reason: str | None) -> FinishReason | str:
    if finish_reason in ("tool_calls", "function_call"):
        return "tool_call"
    return finish_reason or "error"


def _prepare_output_messages(choices) -> list[OutputMessage]:
    output_messages = []
    for choice in choices:
        if choice.message:
            parts = []
            tool_calls = get_property_value(choice.message, "tool_calls")
            if tool_calls:
                parts += extract_tool_calls_new(tool_calls)
            content = get_property_value(choice.message, "content")
            parts += _content_to_parts(content)
            # A refused completion carries content=None and puts the text
            # in its own `refusal` field.
            refusal = get_property_value(choice.message, "refusal")
            if isinstance(refusal, str):
                parts.append(TextPart(content=refusal))

            message = OutputMessage(
                finish_reason=map_finish_reason(choice.finish_reason),
                role=(
                    choice.message.role
                    if choice.message and choice.message.role
                    else ""
                ),
                parts=parts,
            )
            output_messages.append(message)

    return output_messages
