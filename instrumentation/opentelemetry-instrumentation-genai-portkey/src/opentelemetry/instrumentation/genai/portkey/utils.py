# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Utilities for extracting telemetry from Portkey AI requests and responses."""

from __future__ import annotations

import json
import mimetypes
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
    InferenceInvocation,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    FilePart,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    Modality,
    OutputMessage,
    Role,
    Text,
    ToolCallRequest,
    ToolCallResponse,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import decode_base64, image_from_url

if TYPE_CHECKING:
    from portkey_ai.api_resources.apis.embeddings import (
        AsyncEmbeddings,
        Embeddings,
    )
    from portkey_ai.api_resources.base_client import APIClient, AsyncAPIClient
    from portkey_ai.api_resources.types.embeddings_type import (
        CreateEmbeddingResponse,
    )


# Mapping from Portkey ``provider`` values to the well-known
# ``gen_ai.provider.name`` values defined by the GenAI semantic conventions.
_PROVIDER_NAME_OVERRIDES: dict[str, str] = {
    "azure-openai": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "azure_openai": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "azure": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_INFERENCE.value,
    "azure-ai-inference": GenAIAttributes.GenAiProviderNameValues.AZURE_AI_INFERENCE.value,
    "bedrock": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "aws-bedrock": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "amazon-bedrock": GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
    "vertex-ai": GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "vertexai": GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "google-vertex-ai": GenAIAttributes.GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "google": GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value,
    "gemini": GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value,
    "google-generativeai": GenAIAttributes.GenAiProviderNameValues.GCP_GEMINI.value,
    # Renamed from mistral_ai to mistral in semantic-conventions-genai#506.
    "mistral": "mistral",
    "mistral-ai": "mistral",
    "mistral_ai": "mistral",
    "mistralai": "mistral",
    "perplexity": GenAIAttributes.GenAiProviderNameValues.PERPLEXITY.value,
    "perplexity-ai": GenAIAttributes.GenAiProviderNameValues.PERPLEXITY.value,
    "x-ai": GenAIAttributes.GenAiProviderNameValues.X_AI.value,
    "xai": GenAIAttributes.GenAiProviderNameValues.X_AI.value,
    "watsonx": GenAIAttributes.GenAiProviderNameValues.IBM_WATSONX_AI.value,
    "ibm-watsonx": GenAIAttributes.GenAiProviderNameValues.IBM_WATSONX_AI.value,
    "deepseek": GenAIAttributes.GenAiProviderNameValues.DEEPSEEK.value,
    "groq": GenAIAttributes.GenAiProviderNameValues.GROQ.value,
}


def get_property_value(obj: Any, property_name: str) -> Any:
    """Extract a property value from either a dict or an object attribute."""
    if isinstance(obj, dict):
        return cast(dict[str, Any], obj).get(property_name)
    return getattr(obj, property_name, None)


def value_is_set(value: Any) -> bool:
    """Check if a value is meaningful (not None, Omit, or NotGiven)."""
    if value is None:
        return False
    type_name = type(value).__name__
    if type_name in ("Omit", "NotGiven"):
        return False
    return True


def get_value(value: Any) -> Any:
    """Return the value if set, else None."""
    return value if value_is_set(value) else None


def is_streaming(kwargs: dict[str, Any]) -> bool:
    """Check whether the request is configured for streaming."""
    stream = kwargs.get("stream")
    if not value_is_set(stream):
        return False
    return bool(stream)


def get_provider(
    client_instance: APIClient | AsyncAPIClient,
    *,
    default: str = "portkey",
) -> str:
    """Derive the provider name from the Portkey client instance."""
    provider = getattr(client_instance, "provider", None)
    if provider and isinstance(provider, str):
        provider_lower = provider.lower()
        return _PROVIDER_NAME_OVERRIDES.get(provider_lower, provider_lower)
    return default


def get_server_address_and_port(
    client_instance: APIClient | AsyncAPIClient,
) -> tuple[str | None, int | None]:
    """Extract the server host and port from client base_url."""
    base_url = getattr(client_instance, "base_url", None)
    if not base_url:
        return None, None

    url = urlparse(str(base_url))
    address = url.hostname
    port = url.port
    if port == 443:
        port = None
    return address, port


def _extract_tool_calls(tool_calls: Iterable[Any]) -> list[ToolCallRequest]:
    parts: list[ToolCallRequest] = []
    for tool_call in tool_calls:
        call_id = get_property_value(tool_call, "id")
        func_name = ""
        arguments: Any = None
        func = get_property_value(tool_call, "function")
        if func is not None:
            func_name = str(get_property_value(func, "name") or "")
            args_raw = get_property_value(func, "arguments")
            if isinstance(args_raw, str):
                try:
                    arguments = json.loads(args_raw)
                except Exception:
                    arguments = args_raw
            elif args_raw is not None:
                arguments = args_raw
        parts.append(
            ToolCallRequest(
                id=str(call_id) if call_id is not None else None,
                name=func_name,
                arguments=arguments,
            )
        )
    return parts


# "audio/mp3" is not a registered media type - the payload is MPEG audio.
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
        return None
    audio_format = get_property_value(input_audio, "format")
    return BlobPart(
        mime_type=_AUDIO_MIME_TYPES.get(audio_format)
        if isinstance(audio_format, str)
        else None,
        modality=Modality.AUDIO,
        content=decoded,
    )


def _document_to_part(file_obj: Any) -> MessagePart | None:
    """Build a part for a file descriptor: a reference when the file is
    hosted by the provider (``file_id``), a blob when uploaded inline
    (``file_data``)."""
    if file_obj is None:
        return None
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
    file_data = get_property_value(file_obj, "file_data")
    if not isinstance(file_data, str) or not file_data:
        return None
    if file_data.startswith("data:"):
        return image_from_url(file_data, modality=Modality.DOCUMENT)
    content = decode_base64(file_data)
    if content is None:
        return None
    return BlobPart(
        mime_type=mime_type, modality=Modality.DOCUMENT, content=content
    )


def _content_part_to_message_part(item: Any) -> MessagePart | None:
    if isinstance(item, str):
        return Text(content=item)
    part_type = get_property_value(item, "type")
    text = get_property_value(item, "text")
    if part_type in ("text", "input_text", "output_text") or (
        part_type is None and isinstance(text, str)
    ):
        if isinstance(text, str):
            return Text(content=text)
        return None
    if part_type == "image_url":
        image_url = get_property_value(item, "image_url")
        if not isinstance(image_url, str):
            image_url = get_property_value(image_url, "url")
        if isinstance(image_url, str) and image_url:
            return image_from_url(image_url)
        return None
    if part_type == "input_audio":
        return _audio_to_part(get_property_value(item, "input_audio"))
    if part_type in ("file", "input_file"):
        return _document_to_part(get_property_value(item, "file") or item)
    if part_type == "refusal":
        refusal = get_property_value(item, "refusal")
        if isinstance(refusal, str):
            return Text(content=refusal)
        return None
    return None


def prepare_input_messages(
    messages: Iterable[Any] | None,
) -> list[InputMessage]:
    if not messages:
        return []
    chat_messages: list[InputMessage] = []
    for message in messages:
        role = get_property_value(message, "role")
        if role is None:
            continue
        parts: list[MessagePart] = []
        content = get_property_value(message, "content")
        tool_calls = get_property_value(message, "tool_calls")
        tool_call_id = get_property_value(message, "tool_call_id")

        if tool_calls is not None and isinstance(tool_calls, Iterable):
            parts.extend(_extract_tool_calls(cast(Iterable[Any], tool_calls)))
        if tool_call_id is not None:
            parts.append(
                ToolCallResponse(id=str(tool_call_id), response=content)
            )
        elif content:
            if isinstance(content, str):
                parts.append(Text(content=content))
            elif isinstance(content, Mapping):
                part = _content_part_to_message_part(content)
                if part is not None:
                    parts.append(part)
            elif isinstance(content, Sequence) and not isinstance(
                content, (bytes, bytearray)
            ):
                for item in cast(Sequence[Any], content):
                    part = _content_part_to_message_part(item)
                    if part is not None:
                        parts.append(part)
        chat_messages.append(InputMessage(role=str(role), parts=parts))
    return chat_messages


def prepare_tool_definitions(
    tools: Iterable[Any] | None,
) -> list[ToolDefinition] | None:
    if not tools:
        return None
    definitions: list[ToolDefinition] = []
    for tool in tools:
        tool_type = get_property_value(tool, "type")
        if tool_type == "function":
            func = get_property_value(tool, "function")
            if func is not None:
                definitions.append(
                    FunctionToolDefinition(
                        name=str(get_property_value(func, "name") or ""),
                        description=get_property_value(func, "description"),
                        parameters=get_property_value(func, "parameters"),
                    )
                )
    return definitions or None


def _prepare_output_messages(
    choices: Iterable[Any] | None,
) -> list[OutputMessage]:
    if not choices:
        return []
    output_messages: list[OutputMessage] = []
    for choice in choices:
        finish_reason = get_property_value(choice, "finish_reason") or "stop"
        parts: list[MessagePart] = []
        message = get_property_value(choice, "message")
        role = Role.ASSISTANT.value
        if message is not None:
            msg_role = get_property_value(message, "role")
            if msg_role:
                role = str(msg_role)
            content = get_property_value(message, "content")
            if content:
                parts.append(Text(content=str(content)))
            tool_calls = get_property_value(message, "tool_calls")
            if tool_calls is not None and isinstance(tool_calls, Iterable):
                parts.extend(
                    _extract_tool_calls(cast(Iterable[Any], tool_calls))
                )
        else:
            text = get_property_value(choice, "text")
            if text:
                parts.append(Text(content=str(text)))
        output_messages.append(
            OutputMessage(
                role=role,
                parts=parts,
                finish_reason=str(finish_reason),
            )
        )
    return output_messages


def _as_float(value: Any) -> float | None:
    if isinstance(value, float):
        return value
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and abs(value) <= sys.float_info.max
    ):
        return float(value)
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _apply_request_parameters(
    invocation: InferenceInvocation,
    kwargs: dict[str, Any],
) -> None:
    if (temp := get_value(kwargs.get("temperature"))) is not None:
        invocation.temperature = _as_float(temp)
    if (top_p := get_value(kwargs.get("top_p"))) is not None:
        invocation.top_p = _as_float(top_p)
    elif (p := get_value(kwargs.get("p"))) is not None:
        invocation.top_p = _as_float(p)
    if (top_k := get_value(kwargs.get("top_k"))) is not None:
        invocation.top_k = _as_int(top_k)
    if (max_tokens := get_value(kwargs.get("max_tokens"))) is not None:
        invocation.max_tokens = _as_int(max_tokens)
    elif (
        max_completion_tokens := get_value(kwargs.get("max_completion_tokens"))
    ) is not None:
        invocation.max_tokens = _as_int(max_completion_tokens)
    if (stop := get_value(kwargs.get("stop"))) is not None:
        if isinstance(stop, str):
            invocation.stop_sequences = [stop]
        elif isinstance(stop, Iterable):
            invocation.stop_sequences = [
                str(s) for s in cast(Iterable[Any], stop)
            ]
    if (
        presence_penalty := get_value(kwargs.get("presence_penalty"))
    ) is not None:
        invocation.presence_penalty = _as_float(presence_penalty)
    if (
        frequency_penalty := get_value(kwargs.get("frequency_penalty"))
    ) is not None:
        invocation.frequency_penalty = _as_float(frequency_penalty)
    if (seed := get_value(kwargs.get("seed"))) is not None:
        invocation.seed = _as_int(seed)
    if (choice_count := get_value(kwargs.get("n"))) is not None:
        if isinstance(choice_count, int) and choice_count != 1:
            invocation.request_choice_count = choice_count
    if isinstance(service_tier := kwargs.get("service_tier"), str):
        invocation.request_service_tier = service_tier

    if (
        response_format := get_value(kwargs.get("response_format"))
    ) is not None:
        if isinstance(response_format, type):
            invocation.output_type = (
                GenAIAttributes.GenAiOutputTypeValues.JSON.value
            )
        elif isinstance(response_format, Mapping):
            rf_map = cast(Mapping[str, Any], response_format)
            rf_type = get_value(rf_map.get("type"))
            if rf_type in ("json_object", "json_schema"):
                invocation.output_type = (
                    GenAIAttributes.GenAiOutputTypeValues.JSON.value
                )
            elif isinstance(rf_type, str):
                invocation.output_type = rf_type
        elif isinstance(response_format, str):
            if response_format in ("json_object", "json_schema"):
                invocation.output_type = (
                    GenAIAttributes.GenAiOutputTypeValues.JSON.value
                )
            else:
                invocation.output_type = response_format


def create_inference_invocation(
    handler: TelemetryHandler,
    instance: Any,
    kwargs: dict[str, Any],
    *,
    is_prompt: bool = False,
) -> InferenceInvocation:
    """Create an InferenceInvocation for a chat or prompt completions request."""
    client = getattr(instance, "_client", instance)
    provider = get_provider(client)
    address, port = get_server_address_and_port(client)

    model = get_value(kwargs.get("model"))
    if model is None and not is_prompt:
        model = "portkey-default"

    invocation = handler.inference(
        provider=provider,
        request_model=str(model) if model is not None else None,
        server_address=address,
        server_port=port,
        _attach_to_context=False,
    )
    if is_prompt:
        if prompt_id := get_value(kwargs.get("prompt_id")):
            invocation.attributes[GenAIAttributes.GEN_AI_PROMPT_NAME] = str(
                prompt_id
            )

    _apply_request_parameters(invocation, kwargs)
    return invocation


def create_embedding_invocation(
    handler: TelemetryHandler,
    instance: Embeddings | AsyncEmbeddings,
    kwargs: Mapping[str, object],
    *,
    default_model: str | None = None,
) -> EmbeddingInvocation:
    """Create an EmbeddingInvocation for an embeddings request."""
    client = instance._client
    provider = get_provider(client, default="unknown")
    address, port = get_server_address_and_port(client)

    if "model" in kwargs:
        raw_model = get_value(kwargs["model"])
        request_model = (
            raw_model if isinstance(raw_model, str) and raw_model else None
        )
    else:
        request_model = default_model

    invocation = handler.embedding(
        provider=provider,
        request_model=request_model,
        server_address=address,
        server_port=port,
        _attach_to_context=False,
    )

    dimensions = _as_int(get_value(kwargs.get("dimensions")))
    if dimensions is not None and dimensions > 0:
        invocation.dimension_count = dimensions

    encoding_format = get_value(kwargs.get("encoding_format"))
    if isinstance(encoding_format, str) and encoding_format:
        invocation.encoding_formats = [encoding_format]

    return invocation


def set_embedding_response_properties(
    invocation: EmbeddingInvocation,
    result: CreateEmbeddingResponse,
) -> None:
    """Populate invocation attributes from an embeddings response."""
    # portkey-ai 1.x returns GenericResponse without default optional fields,
    # so read response fields via get_property_value.
    model = get_property_value(result, "model")
    if isinstance(model, str) and model:
        invocation.response_model_name = model

    data = get_property_value(result, "data")
    if isinstance(data, Sequence) and not isinstance(
        data, (str, bytes, bytearray)
    ):
        data_seq = cast("Sequence[object]", data)
        if len(data_seq) > 0:
            embedding = get_property_value(data_seq[0], "embedding")
            if isinstance(embedding, str):
                decoded = decode_base64(embedding)
                if (
                    decoded is not None
                    and len(decoded) > 0
                    and len(decoded) % 4 == 0
                ):
                    invocation.dimension_count = len(decoded) // 4
            elif isinstance(embedding, Sequence) and not isinstance(
                embedding, (bytes, bytearray)
            ):
                embedding_seq = cast("Sequence[object]", embedding)
                if len(embedding_seq) > 0:
                    invocation.dimension_count = len(embedding_seq)

    usage = get_property_value(result, "usage")
    if usage is not None:
        prompt_tokens = _get_token_count(usage, "prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = _get_token_count(usage, "total_tokens")
        if prompt_tokens is not None:
            invocation.input_tokens = prompt_tokens


_SERVICE_TIER_HEADER = "x-gemini-service-tier"


def extract_header_service_tier(headers: object) -> str | None:
    if not isinstance(headers, Mapping):
        return None
    headers_map = cast(Mapping[object, object], headers)
    value = headers_map.get(_SERVICE_TIER_HEADER)
    if value is None:
        for key, header_value in headers_map.items():
            if isinstance(key, str) and key.lower() == _SERVICE_TIER_HEADER:
                value = header_value
                break
    return value if isinstance(value, str) and value else None


def set_response_properties(
    invocation: InferenceInvocation,
    result: Any,
    capture_content: bool,
) -> None:
    """Populate invocation with response attributes from a completion object."""
    if result is None:
        return

    if (resp_id := get_property_value(result, "id")) is not None:
        invocation.response_id = str(resp_id)

    if (model := get_property_value(result, "model")) is not None:
        invocation.response_model_name = str(model)

    if service_tier := get_property_value(result, "service_tier"):
        invocation.response_service_tier = str(service_tier)
    else:
        # Portkey's get_headers() strips non-x-portkey-* headers, so fall back
        # to the private _headers attribute for provider response headers.
        header_tier = extract_header_service_tier(
            getattr(result, "_headers", None)
        )
        if header_tier is not None:
            invocation.response_service_tier = header_tier

    choices = get_property_value(result, "choices")
    if choices is not None and isinstance(choices, Iterable):
        invocation.finish_reasons = [
            str(fr)
            for choice in cast(Iterable[Any], choices)
            if (fr := get_property_value(choice, "finish_reason")) is not None
        ]
        if capture_content:
            invocation.output_messages = _prepare_output_messages(
                cast(Iterable[Any], choices)
            )

    set_usage_properties(invocation, get_property_value(result, "usage"))


def _get_token_count(usage: object, name: str) -> int | None:
    value = get_property_value(usage, name)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _modality_tokens(
    details: object, previous: tuple[tuple[Modality, int | None], ...]
) -> Iterator[tuple[Modality, int | None]]:
    for modality, previous_count in previous:
        count = _get_token_count(details, f"{modality.value}_tokens")
        yield modality, previous_count if count is None else count


def set_usage_properties(
    invocation: InferenceInvocation, usage: object
) -> None:
    """Apply a usage snapshot without clearing counts omitted by later chunks."""
    if usage is None:
        return

    prompt_tokens = _get_token_count(usage, "prompt_tokens")
    if prompt_tokens is not None:
        invocation.input_tokens = prompt_tokens
    completion_tokens = _get_token_count(usage, "completion_tokens")
    if completion_tokens is not None:
        invocation.output_tokens = completion_tokens

    input_details = get_property_value(usage, "prompt_tokens_details")
    output_details = get_property_value(usage, "completion_tokens_details")
    reasoning_tokens = _get_token_count(output_details, "reasoning_tokens")
    if reasoning_tokens is not None:
        invocation.thinking_tokens = reasoning_tokens

    cache_write = _get_token_count(input_details, "cache_write_tokens")
    if cache_write is None:
        cache_write = _get_token_count(usage, "cache_creation_input_tokens")
    if cache_write is not None:
        invocation.cache_write_input_tokens = cache_write

    cache_read = _get_token_count(input_details, "cached_tokens")
    if cache_read is None:
        cache_read = _get_token_count(usage, "cache_read_input_tokens")
    if cache_read is not None:
        invocation.cache_read_input_tokens = cache_read

    if input_details is not None:
        invocation.set_input_tokens(
            _modality_tokens(
                input_details,
                (
                    (Modality.TEXT, invocation.text_input_tokens),
                    (Modality.IMAGE, invocation.image_input_tokens),
                    (Modality.AUDIO, invocation.audio_input_tokens),
                ),
            )
        )
    if output_details is not None:
        invocation.set_output_tokens(
            _modality_tokens(
                output_details,
                (
                    (Modality.TEXT, invocation.text_output_tokens),
                    (Modality.IMAGE, invocation.image_output_tokens),
                    (Modality.AUDIO, invocation.audio_output_tokens),
                ),
            )
        )
