# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for DSPy instrumentation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeGuard,
    cast,
    runtime_checkable,
)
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
    from dspy.primitives.prediction import Prediction

    from opentelemetry.util.genai.invocation import InferenceInvocation


@runtime_checkable
class LMRequestProtocol(Protocol):
    """Structural protocol for DSPy LM request objects across DSPy versions.

    DSPy 3.3 uses ``dspy.clients.base_lm.LMRequest`` and DSPy 3.4+ uses
    ``dspy.lm15.Request``. Both share the same request shape (messages,
    model, and config). Using a runtime-checkable protocol allows clean
    isinstance() checks across versions without brittle version-specific imports.
    """

    @property
    def messages(self) -> Sequence[object]: ...

    @property
    def model(self) -> str | None: ...

    @property
    def config(self) -> object | None: ...


SENTINEL_TOOL_NAMES: frozenset[str] = frozenset({"finish", "submit"})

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
    # LiteLLM has its own prefixes for some routes to the providers above.
    "azure_ai": GenAiProviderNameValues.AZURE_AI_INFERENCE.value,
    "azure_text": GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "codestral": "mistral",
    "cohere_chat": GenAiProviderNameValues.COHERE.value,
    "ollama_chat": "ollama",
    "vertex_ai_beta": GenAiProviderNameValues.GCP_VERTEX_AI.value,
    "watsonx_text": GenAiProviderNameValues.IBM_WATSONX_AI.value,
    "moonshot": "moonshot_ai",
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
    tc: object,
    capture_content: bool = True,
) -> ToolCallRequestPart | None:
    """Extract a ToolCallRequestPart from a tool call dictionary or object."""
    if _is_mapping(tc):
        call_id = tc.get("id")
        func = tc.get("function")
        if _is_mapping(func):
            name = str(func.get("name", ""))
            args_raw = func.get("arguments")
        else:
            name = str(tc.get("name", ""))
            args_raw = tc.get("args")
            if args_raw is None:
                args_raw = tc.get("arguments")
            if args_raw is None:
                args_raw = tc.get("input")

        args = None
        if capture_content:
            args = args_raw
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
    if hasattr(tc, "name"):
        call_id = getattr(tc, "id", None)
        name = str(getattr(tc, "name", ""))
        args = None
        if capture_content:
            args = getattr(tc, "args", None)
            if args is None:
                args = getattr(tc, "arguments", None)
            if args is None:
                args = getattr(tc, "input", None)
        return ToolCallRequestPart(
            id=str(call_id) if call_id else None,
            name=name,
            arguments=args,
        )
    return None


def _derive_modality(
    p_type: str | None, media_type: str | None
) -> Modality | str:
    if p_type in ("image", "image_url"):
        return "image"
    if p_type in ("audio", "input_audio"):
        return "audio"
    if p_type == "video":
        return "video"
    if p_type == "document":
        return "document"
    if media_type and "/" in media_type:
        prefix = media_type.split("/")[0]
        if prefix in ("image", "video", "audio", "document"):
            return prefix
    return "document"


def _to_bytes(data: object) -> bytes | None:
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return decode_base64(data)
    return None


def _extract_part(
    p: object,
    capture_content: bool = True,
) -> MessagePart | None:
    """Extract a MessagePart from a part object or dictionary."""
    if isinstance(p, str):
        return TextPart(content=p)

    if _is_mapping(p):
        p_type = p.get("type")
        p_type_str = str(p_type) if p_type is not None else None

        if p_type_str == "text" or ("text" in p and not p_type):
            content = p.get("text") or p.get("content")
            if isinstance(content, str):
                return TextPart(content=content)
        if p_type_str in ("thinking", "reasoning") or (
            "reasoning" in p and not p_type
        ):
            content = p.get("thinking") or p.get("reasoning") or p.get("text")
            if isinstance(content, str):
                return ReasoningPart(content=content)
        if p_type_str == "refusal":
            return GenericPart(type="refusal")
        if p_type_str == "tool_call" or "function" in p:
            return _extract_tool_call_part(p, capture_content=capture_content)
        if (
            p_type_str == "tool_result"
            or "tool_call_id" in p
            or p.get("role") == "tool"
        ):
            call_id = p.get("tool_call_id") or p.get("call_id") or p.get("id")
            content = p.get("content") or p.get("response")
            return ToolCallResponsePart(
                id=str(call_id) if call_id else None,
                response=content,
            )

        # URL specified -> UriPart
        url = p.get("url") or p.get("path")
        if not url and p_type_str == "image_url":
            img_url = p.get("image_url")
            if _is_mapping(img_url):
                url = img_url.get("url")
            elif isinstance(img_url, str):
                url = img_url

        media_type = p.get("media_type") or p.get("mime_type")
        media_type_str = str(media_type) if media_type else None

        if url:
            modality = _derive_modality(p_type_str, media_type_str)
            if isinstance(url, str) and url.startswith("data:"):
                part = image_from_url(url, modality=modality)
                if part:
                    return part
            return UriPart(
                mime_type=media_type_str,
                modality=modality,
                uri=str(url),
            )

        # Inline data
        data = p.get("data")
        if data is None and p_type_str in ("audio", "input_audio"):
            data = p.get("input_audio")

        if p_type_str in ("audio", "video") and data is not None:
            # Inline audio and video payloads are omitted from telemetry spans
            # because they can be massive.
            return BlobPart(
                mime_type=media_type_str,
                modality=_derive_modality(p_type_str, media_type_str),
            )

        if data is not None:
            content_bytes = _to_bytes(data)
            if content_bytes is not None:
                modality = _derive_modality(p_type_str, media_type_str)
                return BlobPart(
                    mime_type=media_type_str,
                    modality=modality,
                    content=content_bytes,
                )

        # Fallback to GenericPart for any unhandled dictionary part
        return GenericPart(type=p_type_str or "custom")

    # Object handling (DSPy LMBasePart subclasses, etc.)
    p_type = getattr(p, "type", None)
    p_type_str = str(p_type) if p_type is not None else None

    if p_type_str == "text":
        text = getattr(p, "text", None)
        if isinstance(text, str):
            return TextPart(content=text)
    elif p_type_str == "thinking":
        text = getattr(p, "text", None)
        if isinstance(text, str):
            return ReasoningPart(content=text)
    elif p_type_str == "refusal":
        return GenericPart(type="refusal")
    elif p_type_str == "tool_call" or (
        hasattr(p, "args") and hasattr(p, "name")
    ):
        return _extract_tool_call_part(p, capture_content=capture_content)
    elif (
        p_type_str == "tool_result"
        or hasattr(p, "call_id")
        or hasattr(p, "tool_call_id")
    ):
        call_id = (
            getattr(p, "tool_call_id", None)
            or getattr(p, "call_id", None)
            or getattr(p, "id", None)
        )
        content = getattr(p, "content", None)
        return ToolCallResponsePart(
            id=str(call_id) if call_id else None,
            response=content,
        )

    # URL specified -> UriPart
    url = getattr(p, "url", None) or getattr(p, "path", None)
    media_type = getattr(p, "media_type", None)
    media_type_str = str(media_type) if media_type else None

    if url:
        modality = _derive_modality(p_type_str, media_type_str)
        if isinstance(url, str) and url.startswith("data:"):
            part = image_from_url(url, modality=modality)
            if part:
                return part
        return UriPart(
            mime_type=media_type_str,
            modality=modality,
            uri=str(url),
        )

    # Inline data
    data = getattr(p, "data", None)
    if p_type_str in ("audio", "video") and data is not None:
        # Inline audio and video payloads are omitted from telemetry spans
        # because their large size causes excessive memory overhead and span bloat.
        return BlobPart(
            mime_type=media_type_str,
            modality=_derive_modality(p_type_str, media_type_str),
        )

    if data is not None:
        content_bytes = _to_bytes(data)
        if content_bytes is not None:
            modality = _derive_modality(p_type_str, media_type_str)
            return BlobPart(
                mime_type=media_type_str,
                modality=modality,
                content=content_bytes,
            )

    if p_type_str is None:
        text = getattr(p, "text", None)
        if isinstance(text, str):
            return TextPart(content=text)

    # Fallback to GenericPart for any other part that we haven't covered
    fallback_type = p_type_str or type(p).__name__
    return GenericPart(type=fallback_type)


def _extract_single_message(
    msg: object,
    capture_content: bool = True,
) -> InputMessage | None:
    if _is_mapping(msg):
        role = str(msg.get("role", "user"))
        name = msg.get("name")
        parts: list[MessagePart] = []

        if role == "tool" or "tool_call_id" in msg:
            call_id = msg.get("tool_call_id") or msg.get("id")
            content = msg.get("content")
            parts.append(
                ToolCallResponsePart(
                    id=str(call_id) if call_id else None,
                    response=content,
                )
            )
        else:
            tool_calls = msg.get("tool_calls")
            if _is_sequence(tool_calls):
                for tc in tool_calls:
                    tcp = _extract_tool_call_part(
                        tc, capture_content=capture_content
                    )
                    if tcp:
                        parts.append(tcp)

            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                parts.append(ReasoningPart(content=reasoning))

            raw_parts = msg.get("parts")
            if _is_sequence(raw_parts):
                for p in raw_parts:
                    extracted_p = _extract_part(
                        p, capture_content=capture_content
                    )
                    if extracted_p:
                        parts.append(extracted_p)

            content = msg.get("content")
            if _is_sequence(content):
                for p in content:
                    extracted_p = _extract_part(
                        p, capture_content=capture_content
                    )
                    if extracted_p:
                        parts.append(extracted_p)
            elif isinstance(content, str):
                parts.append(TextPart(content=content))
            elif content is not None and not parts:
                parts.append(TextPart(content=str(content)))

        if parts:
            return InputMessage(
                role=role,
                parts=parts,
                name=str(name) if name is not None else None,
            )
        return None

    role = getattr(msg, "role", None)
    if role is None:
        return None
    name = getattr(msg, "name", None)
    parts: list[MessagePart] = []
    raw_msg_parts = getattr(msg, "parts", None)
    if _is_sequence(raw_msg_parts):
        for p in raw_msg_parts:
            extracted = _extract_part(p, capture_content=capture_content)
            if extracted:
                parts.append(extracted)

    msg_text = getattr(msg, "text", None)
    if not parts and isinstance(msg_text, str) and msg_text:
        parts.append(TextPart(content=msg_text))

    if parts:
        return InputMessage(
            role=str(role),
            parts=parts,
            name=str(name) if name is not None else None,
        )

    return None


def extract_lm_request_config(
    request: LMRequestProtocol | None,
) -> dict[str, object]:
    """Extract configuration dictionary from a DSPy request object."""
    if request is None:
        return {}
    config_dict: dict[str, object] = {}
    config = request.config
    sources: list[object] = []
    if config is not None:
        sources.append(config)
        dump_fn = getattr(config, "model_dump", None) or getattr(
            config, "dict", None
        )
        if callable(dump_fn):
            try:
                dumped = dump_fn()
                if _is_mapping(dumped):
                    sources.append(dumped)
            except Exception:
                pass
    else:
        sources.append(request)

    for attr in (
        "temperature",
        "max_tokens",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "stop",
        "n",
    ):
        for src in sources:
            val: object | None = None
            if _is_mapping(src):
                val = src.get(attr)
            else:
                val = getattr(src, attr, None)
            if val is not None and val != () and val != []:
                config_dict[attr] = val

    return config_dict


def extract_lm_input_messages(
    bound: Mapping[str, object],
    capture_content: bool = True,
) -> list[InputMessage]:
    """Extract InputMessage list from bound LM call arguments."""
    items_raw = bound.get("items") or bound.get("args")
    items: Sequence[object] = items_raw if _is_sequence(items_raw) else ()

    request: LMRequestProtocol | None = None
    for candidate in (
        bound.get("request"),
        items[0] if items else None,
        bound.get("prompt"),
    ):
        if isinstance(candidate, LMRequestProtocol):
            request = candidate
            break

    if request is not None:
        raw_req_msgs = request.messages
        if _is_sequence(raw_req_msgs):
            msgs: list[InputMessage] = []
            for m in raw_req_msgs:
                extracted = _extract_single_message(
                    m, capture_content=capture_content
                )
                if extracted:
                    msgs.append(extracted)
            if msgs:
                return msgs

    messages = bound.get("messages")
    if _is_sequence(messages):
        msgs: list[InputMessage] = []
        for m in messages:
            extracted = _extract_single_message(
                m, capture_content=capture_content
            )
            if extracted:
                msgs.append(extracted)
        if msgs:
            return msgs

    prompt = bound.get("prompt")
    if prompt is None and items and isinstance(items[0], str):
        prompt = items[0]

    if prompt is not None:
        return [
            InputMessage(role="user", parts=[TextPart(content=str(prompt))])
        ]

    if items:
        msgs: list[InputMessage] = []
        for a in items:
            extracted = _extract_single_message(
                a, capture_content=capture_content
            )
            if extracted:
                msgs.append(extracted)
        if msgs:
            return msgs

    return []


def extract_lm_output_messages(
    result: object,
    finish_reason: str | None = None,
    finish_reasons: Sequence[str | None] | None = None,
    capture_content: bool = True,
) -> list[OutputMessage]:
    """Extract OutputMessage list from LM call result."""
    if isinstance(result, str):
        fr = finish_reasons[0] if finish_reasons else finish_reason
        return [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content=result)],
                finish_reason=str(fr) if fr else None,
            )
        ]

    if _is_mapping(result) or not isinstance(result, Sequence):
        outputs = getattr(result, "outputs", None)
        if isinstance(outputs, Sequence):
            msgs: list[OutputMessage] = []
            for idx, out in enumerate(cast(Sequence[object], outputs)):
                parts: list[MessagePart] = []
                out_parts = getattr(out, "parts", None)
                if isinstance(out_parts, Sequence):
                    for p in cast(Sequence[object], out_parts):
                        extracted = _extract_part(
                            p, capture_content=capture_content
                        )
                        if extracted:
                            parts.append(extracted)
                if not parts:
                    text = getattr(out, "text", None)
                    if isinstance(text, str):
                        parts.append(TextPart(content=text))
                    rc = getattr(out, "reasoning_content", None)
                    if isinstance(rc, str) and rc:
                        parts.append(ReasoningPart(content=rc))
                    tcs = getattr(out, "tool_calls", None)
                    if isinstance(tcs, Sequence):
                        for tc in cast(Sequence[object], tcs):
                            tcp = _extract_tool_call_part(
                                tc, capture_content=capture_content
                            )
                            if tcp:
                                parts.append(tcp)
                fallback_fr = (
                    finish_reasons[idx]
                    if finish_reasons and idx < len(finish_reasons)
                    else finish_reason
                )
                fr = getattr(out, "finish_reason", None) or fallback_fr
                if parts:
                    msgs.append(
                        OutputMessage(
                            role="assistant",
                            parts=parts,
                            finish_reason=str(fr) if fr else None,
                        )
                    )
            return msgs

        message = getattr(result, "message", None)
        if message is not None:
            extracted_msg = _extract_single_message(
                message, capture_content=capture_content
            )
            if extracted_msg:
                fr = getattr(result, "finish_reason", None) or finish_reason
                return [
                    OutputMessage(
                        role="assistant",
                        parts=extracted_msg.parts,
                        finish_reason=str(fr) if fr else None,
                    )
                ]

        text = getattr(result, "text", None)
        if isinstance(text, str):
            fr = getattr(result, "finish_reason", None) or finish_reason
            return [
                OutputMessage(
                    role="assistant",
                    parts=[TextPart(content=text)],
                    finish_reason=str(fr) if fr else None,
                )
            ]

        return []

    msgs: list[OutputMessage] = []
    seq_result = cast(Sequence[object], result)
    for idx, item in enumerate(seq_result):
        fallback_fr = (
            finish_reasons[idx]
            if finish_reasons and idx < len(finish_reasons)
            else finish_reason
        )
        if isinstance(item, str):
            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=[TextPart(content=item)],
                    finish_reason=str(fallback_fr) if fallback_fr else None,
                )
            )
        elif _is_mapping(item):
            parts: list[MessagePart] = []
            raw_parts = item.get("parts")
            if _is_sequence(raw_parts):
                for p in raw_parts:
                    extracted_p = _extract_part(
                        p, capture_content=capture_content
                    )
                    if extracted_p:
                        parts.append(extracted_p)

            content = item.get("content") or item.get("text")
            if _is_sequence(content):
                for p in content:
                    extracted_p = _extract_part(
                        p, capture_content=capture_content
                    )
                    if extracted_p:
                        parts.append(extracted_p)
            elif isinstance(content, str):
                parts.append(TextPart(content=content))

            reasoning = item.get("reasoning_content") or item.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                parts.append(ReasoningPart(content=reasoning))

            tool_calls = item.get("tool_calls")
            if _is_sequence(tool_calls):
                for tc in tool_calls:
                    tcp = _extract_tool_call_part(
                        tc, capture_content=capture_content
                    )
                    if tcp:
                        parts.append(tcp)

            if not parts:
                parts.append(TextPart(content=str(item)))

            fr = item.get("finish_reason") or fallback_fr
            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=parts,
                    finish_reason=str(fr) if fr else None,
                )
            )
        else:
            msgs.append(
                OutputMessage(
                    role="assistant",
                    parts=[TextPart(content=str(item))],
                    finish_reason=str(fallback_fr) if fallback_fr else None,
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
                if k_str not in (
                    "trajectory",
                    "history",
                    "termination_reason",
                ):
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
