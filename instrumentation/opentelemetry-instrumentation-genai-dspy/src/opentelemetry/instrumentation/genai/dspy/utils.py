# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for DSPy instrumentation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeGuard, cast
from urllib.parse import urlsplit

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GenAiProviderNameValues,
)
from opentelemetry.util.genai.types import (
    BlobPart,
    FunctionToolDefinition,
    GenericPart,
    InputMessage,
    MessagePart,
    Modality,
    ModalityTokens,
    OutputMessage,
    ReasoningPart,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
    UriPart,
)
from opentelemetry.util.genai.utils import decode_base64, image_from_url

if TYPE_CHECKING:
    from dspy.adapters.types.tool import Tool
    from dspy.clients.base_lm import BaseLM
    from dspy.lm15 import (
        AudioPart,
        BinaryPart,
        CitationPart,
        DataPart,
        DocumentPart,
        ImagePart,
        Message,
        RefusalPart,
        Request,
        Response,
        ThinkingPart,
        ToolCallPart,
        ToolResultPart,
        VideoPart,
    )
    from dspy.lm15 import TextPart as LM15TextPart
    from dspy.primitives.prediction import Prediction

    from opentelemetry.util.genai.invocation import InferenceInvocation

    _LM15Part = (
        LM15TextPart
        | ThinkingPart
        | RefusalPart
        | CitationPart
        | DataPart
        | ImagePart
        | AudioPart
        | VideoPart
        | DocumentPart
        | BinaryPart
        | ToolCallPart
        | ToolResultPart
    )


SENTINEL_TOOL_NAMES: frozenset[str] = frozenset({"submit"})

_KNOWN_PROVIDERS: dict[str, str] = {
    "openai": GenAiProviderNameValues.OPENAI.value,
    "anthropic": GenAiProviderNameValues.ANTHROPIC.value,
    "cohere": GenAiProviderNameValues.COHERE.value,
    "bedrock": GenAiProviderNameValues.AWS_BEDROCK.value,
    "vertex_ai": GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "vertexai": GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "gemini": GenAiProviderNameValues.GCP_GEMINI.value,
    "google": GenAiProviderNameValues.GCP_GEMINI.value,
    "groq": GenAiProviderNameValues.GROQ.value,
    # Renamed from mistral_ai to mistral in semantic-conventions-genai#506.
    "mistral": "mistral",
    "mistral_ai": "mistral",
    "deepseek": GenAiProviderNameValues.DEEPSEEK.value,
    "azure": GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "watsonx": GenAiProviderNameValues.IBM_WATSONX_AI.value,
    "perplexity": GenAiProviderNameValues.PERPLEXITY.value,
    "xai": GenAiProviderNameValues.X_AI.value,
}


def is_mapping(val: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(val, Mapping)


_is_mapping = is_mapping


def is_sequence(val: object) -> TypeGuard[Sequence[object]]:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


_is_sequence = is_sequence


def is_tuple(val: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(val, tuple)


def safe_int(val: object) -> int | None:
    """Safely convert a value to int or return None."""
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str, bytes)):
        try:
            return int(val)
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def safe_float(val: object) -> float | None:
    """Safely convert a value to float or return None."""
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str, bytes)):
        try:
            return float(val)
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def safe_stop_sequences(val: object) -> list[str] | None:
    """Extract stop sequences as a list of strings."""
    if isinstance(val, str):
        return [val]
    if _is_sequence(val):
        seq = [str(s) for s in val]
        return seq if seq else None
    return None


def parse_provider_and_model(
    model_str: str | None,
) -> tuple[str | None, str | None]:
    """Parse provider and model name from a LiteLLM-style model string."""
    if not isinstance(model_str, str) or not model_str:
        return None, None
    model_str = model_str.strip().rstrip("/")
    if "/" in model_str:
        provider, model_name = model_str.split("/", 1)
        provider = provider.strip().lower()
        model_name = model_name.strip()
        if "-" in provider:
            provider = provider.split("-")[-1]
        return provider, model_name or None
    return None, model_str.strip() or None


_MODEL_PREFIX_TO_PROVIDER: tuple[tuple[str, str], ...] = (
    ("text-embedding-", GenAiProviderNameValues.OPENAI.value),
    ("embed-", GenAiProviderNameValues.COHERE.value),
    ("amazon.titan-embed", GenAiProviderNameValues.AWS_BEDROCK.value),
    ("gemini-embedding", GenAiProviderNameValues.GCP_GEMINI.value),
    ("mistral-embed", "mistral"),
)


def resolve_embedder_provider_and_model(
    model_or_instance: Any,
) -> tuple[str, str | None]:
    """Resolve (gen_ai.provider.name, gen_ai.request.model) from a DSPy Embedder or model."""
    model = model_or_instance
    if isinstance(model, str):
        provider_raw, model_name = parse_provider_and_model(model)
        if provider_raw:
            return (
                _KNOWN_PROVIDERS.get(provider_raw) or provider_raw,
                model_name,
            )
        model_lower = (model_name or "").lower()
        for prefix, provider in _MODEL_PREFIX_TO_PROVIDER:
            if model_lower.startswith(prefix):
                return provider, model_name
        return "unknown", model_name

    if callable(model):
        bound_self = getattr(model, "__self__", None)
        model_name_attr = getattr(model, "model_name", None) or getattr(
            bound_self, "model_name", None
        )
        return "unknown", str(model_name_attr) if model_name_attr else None

    return "unknown", None


def extract_server_address_and_port(
    base_url: object,
) -> tuple[str | None, int | None]:
    """Extract server.address and server.port from an API base URL."""
    if not isinstance(base_url, str) or not base_url.strip():
        return None, None
    try:
        parsed = urlsplit(base_url.strip())
        return parsed.hostname, parsed.port
    except ValueError:
        return None, None


def extract_embedding_dimension(result: object) -> int | None:
    """Extract the embedding vector dimension count from an Embedder output."""
    shape = getattr(result, "shape", None)
    size = getattr(result, "size", None)
    size_int = safe_int(size)
    if (
        is_tuple(shape)
        and len(shape) >= 1
        and size_int is not None
        and size_int > 0
    ):
        dim = safe_int(shape[-1])
        if dim is not None and dim > 0:
            return dim

    if is_sequence(result) and len(result) > 0:
        first = result[0]
        if is_sequence(first):
            return len(first) if len(first) > 0 else None
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            return len(result)
    return None


def resolve_provider(instance: BaseLM, model: str | None = None) -> str:
    """Resolve gen_ai.provider.name from a DSPy LM instance."""
    provider_obj = getattr(instance, "provider", None)
    if provider_obj is not None:
        cls_name = provider_obj.__class__.__name__.lower()
        if "provider" in cls_name and cls_name != "provider":
            p_name = cls_name.removesuffix("provider")
            return _KNOWN_PROVIDERS.get(p_name) or p_name

    if model is None:
        model = getattr(instance, "model", None)
    if model is not None:
        p_name, _ = parse_provider_and_model(str(model))
        if p_name:
            return _KNOWN_PROVIDERS.get(p_name) or p_name
        model_str = str(model).lower()
        if model_str.startswith("gemini"):
            return GenAiProviderNameValues.GCP_GEMINI.value
        if model_str.startswith("claude"):
            return GenAiProviderNameValues.ANTHROPIC.value
        if model_str.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
            return GenAiProviderNameValues.OPENAI.value

    if instance.__class__.__name__ == "DummyLM" or model == "dummy":
        return "dummy"

    return "unknown"


def resolve_request_model(
    instance: BaseLM, model: str | None = None
) -> str | None:
    """Resolve model name from a DSPy LM instance."""
    if model is not None:
        _, m_name = parse_provider_and_model(str(model))
        return m_name or str(model)
    if (model_name := getattr(instance, "model_name", None)) is not None:
        return str(model_name)
    instance_model = getattr(instance, "model", None)
    if instance_model is not None:
        _, m_name = parse_provider_and_model(str(instance_model))
        return m_name or str(instance_model)
    return None


def _extract_tool_call_part(
    tc: Mapping[str, object] | ToolCallPart,
) -> ToolCallRequestPart:
    """Extract a ToolCallRequestPart from a convenience-output dict or ToolCallPart."""
    if isinstance(tc, Mapping):
        call_id = tc.get("id")
        func = tc.get("function")
        name = str(func.get("name", "")) if _is_mapping(func) else ""
        args_raw = func.get("arguments") if _is_mapping(func) else None
        args: object = args_raw
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except (json.JSONDecodeError, TypeError):
                args = args_raw
        return ToolCallRequestPart(
            id=str(call_id) if call_id else None,
            name=name,
            arguments=args,
        )
    return ToolCallRequestPart(
        id=tc.id,
        name=tc.name,
        arguments=tc.input,
    )


def _derive_modality(p_type: str, media_type: str) -> Modality | str:
    if p_type in ("image", "audio", "video", "document"):
        return p_type
    if "/" in media_type:
        prefix = media_type.split("/")[0]
        if prefix in ("image", "video", "audio", "document"):
            return prefix
    return "document"


def _extract_part(p: _LM15Part) -> MessagePart:
    """Extract a MessagePart from a dspy.lm15 message part."""
    if p.type == "text":
        return TextPart(content=p.text)
    if p.type == "thinking":
        return ReasoningPart(content=p.text)
    if p.type == "tool_call":
        return _extract_tool_call_part(p)
    if p.type == "tool_result":
        return ToolCallResponsePart(id=p.id, response=p.content)
    if p.type == "citation":
        if p.url:
            return UriPart(mime_type=None, modality="document", uri=p.url)
    elif (
        p.type == "image"
        or p.type == "audio"
        or p.type == "video"
        or p.type == "document"
        or p.type == "binary"
    ):
        modality = _derive_modality(p.type, p.media_type)
        url = p.url or p.path
        if url:
            if isinstance(url, str) and url.startswith("data:"):
                part = image_from_url(url, modality=modality)
                if part:
                    return part
            return UriPart(
                mime_type=p.media_type,
                modality=modality,
                uri=str(url),
            )
        if p.data is not None:
            if p.type in ("audio", "video"):
                # Inline audio and video payloads are omitted from telemetry spans
                # because their large size causes excessive memory overhead and span bloat.
                return BlobPart(mime_type=p.media_type, modality=modality)
            content_bytes = decode_base64(p.data)
            if content_bytes is not None:
                return BlobPart(
                    mime_type=p.media_type,
                    modality=modality,
                    content=content_bytes,
                )
    return GenericPart(type=p.type)


def _extract_single_message(msg: Message) -> InputMessage:
    return InputMessage(
        role=msg.role,
        parts=[_extract_part(p) for p in msg.parts],
    )


def extract_lm_request_config(request: Request) -> dict[str, object]:
    """Extract configuration dictionary from a DSPy request object."""
    config = request.config
    values: dict[str, object] = {
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_p": config.top_p,
        "frequency_penalty": config.frequency_penalty,
        "presence_penalty": config.presence_penalty,
        "seed": config.seed,
        "stop": config.stop or None,
    }
    return {key: val for key, val in values.items() if val is not None}


def extract_lm_input_messages(
    *,
    request: Request | None = None,
    prompt: str | None = None,
) -> list[InputMessage]:
    """Extract InputMessage list from a DSPy LM Request or prompt string."""
    if request is not None:
        return [_extract_single_message(m) for m in request.messages]

    if prompt is not None:
        return [InputMessage(role="user", parts=[TextPart(content=prompt)])]

    return []


def extract_lm_output_messages(
    result: Response | Sequence[str | Mapping[str, object] | None],
    finish_reasons: Sequence[str] | None = None,
) -> list[OutputMessage]:
    """Extract OutputMessage list from a DSPy LM call result."""
    if not isinstance(result, Sequence):
        extracted_msg = _extract_single_message(result.message)
        return [
            OutputMessage(
                role="assistant",
                parts=extracted_msg.parts,
                finish_reason=result.finish_reason,
            )
        ]

    msgs: list[OutputMessage] = []
    for idx, item in enumerate(result):
        fr = (
            finish_reasons[idx]
            if finish_reasons and idx < len(finish_reasons)
            else None
        )
        if isinstance(item, str):
            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=[TextPart(content=item)],
                    finish_reason=fr or None,
                )
            )
        elif _is_mapping(item):
            parts: list[MessagePart] = []
            text = item.get("text")
            if isinstance(text, str):
                parts.append(TextPart(content=text))

            reasoning = item.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                parts.append(ReasoningPart(content=reasoning))

            tool_calls = item.get("tool_calls")
            if _is_sequence(tool_calls):
                for tc in tool_calls:
                    if _is_mapping(tc):
                        parts.append(_extract_tool_call_part(tc))

            if not parts:
                parts.append(TextPart(content=str(item)))

            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=parts,
                    finish_reason=fr or None,
                )
            )
        else:
            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=[TextPart(content=str(item))],
                    finish_reason=fr or None,
                )
            )
    return msgs


def _get_field(obj: object, key: str) -> Any:
    if isinstance(obj, Mapping):
        return cast(Mapping[str, Any], obj).get(key)
    return getattr(obj, key, None)


def _modality_tokens(
    details: object,
    *,
    audio_fallback: object = None,
) -> ModalityTokens | None:
    audio_tokens = _get_field(details, "audio_tokens")
    if audio_tokens is None:
        audio_tokens = audio_fallback
    if details is None and audio_tokens is None:
        return None
    return (
        (Modality.TEXT, safe_int(_get_field(details, "text_tokens"))),
        (Modality.IMAGE, safe_int(_get_field(details, "image_tokens"))),
        (Modality.AUDIO, safe_int(audio_tokens)),
    )


_MODALITY_KEYS = ("text_tokens", "image_tokens", "audio_tokens")


def _get_prompt_details(usage: object) -> object:
    details = _get_field(usage, "prompt_tokens_details")
    if details is None:
        details = _get_field(usage, "input_tokens_details")
    return details


def _get_completion_details(usage: object) -> object:
    details = _get_field(usage, "completion_tokens_details")
    if details is None:
        details = _get_field(usage, "output_tokens_details")
    return details


def _sum_usage_details(
    items: Sequence[object],
    *,
    include_cached: bool = False,
) -> dict[str, object] | None:
    totals: dict[str, int] = {}
    cached_items: list[object] = []
    for details in items:
        if details is None:
            continue
        for key in _MODALITY_KEYS:
            val = safe_int(_get_field(details, key))
            if val is not None:
                totals[key] = totals.get(key, 0) + val
        if include_cached:
            cached = _get_field(details, "cached_tokens_details")
            if cached is not None:
                cached_items.append(cached)
    result: dict[str, object] = dict(totals)
    if include_cached and cached_items:
        cached_totals = _sum_usage_details(cached_items)
        if cached_totals:
            result["cached_tokens_details"] = cached_totals
    return result or None


def aggregate_provider_usage(
    usages: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    """Aggregate raw provider usage modality breakdowns across candidates."""
    if not usages:
        return None
    if len(usages) == 1:
        return usages[0]
    prompt_details = _sum_usage_details(
        [_get_prompt_details(u) for u in usages],
        include_cached=True,
    )
    completion_details = _sum_usage_details(
        [_get_completion_details(u) for u in usages],
    )
    result: dict[str, object] = {}
    if prompt_details is not None:
        result["prompt_tokens_details"] = prompt_details
    if completion_details is not None:
        result["completion_tokens_details"] = completion_details
    return result or None


def _merge_usage_details(
    primary: object,
    fallback: object,
    *,
    audio_override: object = None,
) -> object:
    merged: object
    if primary is None:
        merged = fallback
    elif fallback is None:
        merged = primary
    elif _is_mapping(primary) and _is_mapping(fallback):
        merged = {**fallback, **primary}
    else:
        merged = primary
    if audio_override is not None and _is_mapping(merged):
        return {**merged, "audio_tokens": audio_override}
    return merged


def apply_usage_to_invocation(
    invocation: InferenceInvocation,
    usage: Mapping[str, object] | object,
    *,
    provider_usage: Mapping[str, object] | None = None,
) -> None:
    """Apply token usage dictionary or object to an InferenceInvocation."""
    in_tokens = _get_field(usage, "prompt_tokens")
    if in_tokens is None:
        in_tokens = _get_field(usage, "input_tokens")
    invocation.input_tokens = safe_int(in_tokens)

    out_tokens = _get_field(usage, "completion_tokens")
    if out_tokens is None:
        out_tokens = _get_field(usage, "output_tokens")
    invocation.output_tokens = safe_int(out_tokens)

    prompt_details = _get_prompt_details(usage)
    completion_details = _get_completion_details(usage)

    thinking = _get_field(usage, "reasoning_tokens")
    if thinking is None and completion_details is not None:
        thinking = _get_field(completion_details, "reasoning_tokens")
        if thinking is None:
            thinking = _get_field(completion_details, "thinking_tokens")
    invocation.thinking_tokens = safe_int(thinking)

    cache_read = _get_field(usage, "cache_read_tokens")
    if cache_read is None and prompt_details is not None:
        cache_read = _get_field(prompt_details, "cached_tokens")
    invocation.cache_read_input_tokens = safe_int(cache_read)

    cache_write = _get_field(usage, "cache_write_tokens")
    if cache_write is None and prompt_details is not None:
        cache_write = _get_field(prompt_details, "cache_write_tokens")
        if cache_write is None:
            cache_write = _get_field(prompt_details, "cache_creation_tokens")
    invocation.cache_write_input_tokens = safe_int(cache_write)

    input_audio = _get_field(usage, "input_audio_tokens")
    output_audio = _get_field(usage, "output_audio_tokens")

    # lm15.Usage omits per-modality breakdowns (text, image, cached modality
    # details), leaving the raw provider usage in Response.provider_data.
    if provider_usage is not None and (
        in_tokens is not None or out_tokens is not None
    ):
        prompt_details = _merge_usage_details(
            prompt_details,
            _get_prompt_details(provider_usage),
            audio_override=input_audio if prompt_details is None else None,
        )
        completion_details = _merge_usage_details(
            completion_details,
            _get_completion_details(provider_usage),
            audio_override=output_audio
            if completion_details is None
            else None,
        )

    invocation.set_input_tokens(
        _modality_tokens(
            prompt_details,
            audio_fallback=input_audio,
        )
    )
    if prompt_details is not None:
        invocation.set_cache_read_input_tokens(
            _modality_tokens(
                _get_field(prompt_details, "cached_tokens_details")
            )
        )
    invocation.set_output_tokens(
        _modality_tokens(
            completion_details,
            audio_fallback=output_audio,
        )
    )


def extract_input_content(input_args: Mapping[str, object]) -> str:
    """Extract input content string from agent invocation arguments."""
    if not input_args:
        return ""
    if len(input_args) == 1:
        val = next(iter(input_args.values()))
        if isinstance(val, str):
            return val
        if isinstance(val, (int, float, bool)):
            return str(val)
        try:
            return json.dumps(val, ensure_ascii=False)
        except Exception:
            return str(val)
    try:
        return json.dumps(input_args, ensure_ascii=False)
    except Exception:
        return str(input_args)


def extract_output_content(
    result: Prediction | None,
    signature: object = None,
) -> str:
    """Extract output content string from a DSPy prediction result."""
    if result is None:
        return ""

    output_dict: dict[str, object] = {}
    if hasattr(result, "items") and callable(getattr(result, "items")):
        try:
            items_func: Callable[[], Iterable[tuple[object, object]]] = (
                getattr(result, "items")
            )
            for k, v in items_func():
                output_dict[str(k)] = v
        except Exception:
            pass

    if output_dict:
        filtered_dict: dict[str, object] = {}
        output_fields_raw = (
            getattr(signature, "output_fields", None) if signature else None
        )
        if _is_mapping(output_fields_raw) or _is_sequence(output_fields_raw):
            for key in output_fields_raw:
                key_str = str(key)
                if key_str in output_dict:
                    filtered_dict[key_str] = output_dict[key_str]
        if not filtered_dict:
            for k_str, v_val in output_dict.items():
                if k_str not in ("history", "termination_reason"):
                    filtered_dict[k_str] = v_val

        if filtered_dict:
            if len(filtered_dict) == 1:
                val = next(iter(filtered_dict.values()))
                if isinstance(val, str):
                    return val
                if isinstance(val, (int, float, bool)):
                    return str(val)
                try:
                    return json.dumps(val, ensure_ascii=False)
                except Exception:
                    return str(val)
            try:
                return json.dumps(filtered_dict, ensure_ascii=False)
            except Exception:
                return str(filtered_dict)

    return str(result)


def prepare_tool_definitions(
    tools: Sequence[Tool | Callable[..., object]]
    | Mapping[str, Tool | Callable[..., object]]
    | None,
) -> list[ToolDefinition] | None:
    """Prepare FunctionToolDefinition instances from a tools collection."""
    if not tools:
        return None

    if isinstance(tools, Mapping):
        tool_items = list(tools.values())
    elif isinstance(tools, (list, tuple, set)):
        tool_items = list(tools)
    else:
        return None

    definitions: list[ToolDefinition] = []
    for tool in tool_items:
        tool_name = getattr(tool, "name", None)
        if not tool_name:
            func = getattr(tool, "func", None)
            tool_name = (
                getattr(func, "__name__", None)
                if func
                else getattr(tool, "__name__", None)
            )
        if not tool_name:
            tool_name = "tool"

        name_str = str(tool_name)
        if name_str in SENTINEL_TOOL_NAMES:
            continue

        desc = (
            getattr(tool, "desc", None)
            or getattr(tool, "description", None)
            or getattr(tool, "__doc__", None)
        )
        args_schema = getattr(tool, "args", None)

        definitions.append(
            FunctionToolDefinition(
                name=name_str,
                description=str(desc).strip() if desc is not None else None,
                parameters=args_schema,
            )
        )

    return definitions or None
