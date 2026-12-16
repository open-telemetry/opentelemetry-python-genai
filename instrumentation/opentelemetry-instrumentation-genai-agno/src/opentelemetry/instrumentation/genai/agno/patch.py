# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Patching functions for Agno instrumentation."""

# pylint: disable=import-outside-toplevel

from __future__ import annotations

import array
import base64
import functools
import logging
import sys
import threading
import urllib.parse
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

if TYPE_CHECKING:
    from agno.knowledge.document.base import Document
    from agno.knowledge.embedder.base import Embedder
    from agno.knowledge.knowledge import Knowledge
    from agno.media import Audio, File, Image, Video
    from agno.models.base import MessageData, Model
    from agno.models.message import Message
    from agno.models.response import ModelResponse, ToolExecution
    from agno.tools.function import FunctionCall, FunctionExecutionResult
    from wrapt import BoundFunctionWrapper, FunctionWrapper

    _BoundFunctionWrapperBase = BoundFunctionWrapper[..., Any]
    _FunctionWrapperBase = FunctionWrapper[..., Any]
else:
    from wrapt import (
        BoundFunctionWrapper as _BoundFunctionWrapperBase,
    )
    from wrapt import (
        FunctionWrapper as _FunctionWrapperBase,
    )

from wrapt import (
    register_post_import_hook,
    wrap_function_wrapper,
    wrap_object,
)

from opentelemetry.context import attach, detach, get_current
from opentelemetry.instrumentation.genai.agno.stream import (
    AgnoAgentStreamWrapper,
    AgnoModelStreamWrapper,
    AgnoOuterSyncStreamWrapper,
    AgnoWorkflowStreamWrapper,
    AsyncAgnoAgentStreamWrapper,
    AsyncAgnoModelStreamWrapper,
    AsyncAgnoOuterStreamWrapper,
    AsyncAgnoWorkflowStreamWrapper,
    get_active_model_stream_invocation,
    record_model_stream_usage,
    register_model_delegate_stream,
)
from opentelemetry.instrumentation.genai.agno.utils import (
    _get_property_value,
    as_agno_message,
    extract_media_parts,
    extract_model_finish_reasons,
    extract_model_id,
    extract_session_id,
    format_content,
    format_model_input_messages,
    format_model_output_message,
    format_retrieval_document,
    has_model_output_content,
    has_model_token_usage,
    is_agno_message,
    is_agno_team,
    is_message_sequence,
    is_workflow_execution_input,
    populate_provider_data,
    prepare_tool_definitions,
    record_model_token_usage,
    resolve_embedder_provider,
    resolve_model_provider,
    safe_float,
    safe_int,
)
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.semconv._incubating.attributes.error_attributes import (
    ErrorTypeValues,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.stream import (
    AsyncToolStreamWrapper,
    SyncToolStreamWrapper,
)
from opentelemetry.util.genai.types import (
    Error,
    InputMessage,
    MessagePart,
    OutputMessage,
    Role,
    SystemInstructionPart,
    TextPart,
    ToolCallResponsePart,
)
from opentelemetry.util.genai.utils import (
    bind_arguments,
    get_argument,
    object_to_any_value,
)

logger = logging.getLogger(__name__)

_AGNO_MODULE = "agno.agent"
_AGENT_CLASS = "Agent"
_AGNO_TEAM_MODULE = "agno.team"
_TEAM_CLASS = "Team"
_AGNO_TOOLS_MODULE = "agno.tools.function"
_FUNCTION_CALL_CLASS = "FunctionCall"
_AGNO_WORKFLOW_MODULE = "agno.workflow.workflow"
_WORKFLOW_CLASS = "Workflow"
_AGNO_KNOWLEDGE_MODULE = "agno.knowledge.knowledge"
_KNOWLEDGE_CLASS = "Knowledge"
_AGNO_MODELS_MODULE = "agno.models.base"
_MODEL_CLASS = "Model"
_AGNO_GEMINI_MODULE = "agno.models.google.gemini"
_GEMINI_CLASS = "Gemini"

_ACTIVE_WORKFLOW_RUN_IDS: set[str] = set()
_PATCHED_MODEL_STREAM_CLASSES: set[type[Any]] = set()
_CHECKED_MODEL_STREAM_CLASSES: set[type[Any]] = set()
_MODEL_STREAM_PATCH_LOCK = threading.Lock()
_KNOWN_EMBEDDERS: tuple[tuple[str, str], ...] = (
    ("agno.knowledge.embedder.base", "Embedder"),
    ("agno.knowledge.embedder.openai", "OpenAIEmbedder"),
    ("agno.knowledge.embedder.azure_openai", "AzureOpenAIEmbedder"),
    ("agno.knowledge.embedder.aws_bedrock", "AwsBedrockEmbedder"),
    ("agno.knowledge.embedder.google", "GoogleEmbedder"),
    ("agno.knowledge.embedder.google", "GeminiEmbedder"),
    ("agno.knowledge.embedder.ollama", "OllamaEmbedder"),
    ("agno.knowledge.embedder.mistral", "MistralEmbedder"),
    ("agno.knowledge.embedder.cohere", "CohereEmbedder"),
    ("agno.knowledge.embedder.fireworks", "FireworksEmbedder"),
    ("agno.knowledge.embedder.jina", "JinaEmbedder"),
    ("agno.knowledge.embedder.together", "TogetherEmbedder"),
    ("agno.knowledge.embedder.voyageai", "VoyageAIEmbedder"),
    ("agno.knowledge.embedder.fastembed", "FastEmbedEmbedder"),
    (
        "agno.knowledge.embedder.sentence_transformer",
        "SentenceTransformerEmbedder",
    ),
    ("agno.knowledge.embedder.huggingface", "HuggingfaceCustomEmbedder"),
    ("agno.knowledge.embedder.langdb", "LangDBEmbedder"),
    ("agno.knowledge.embedder.nebius", "NebiusEmbedder"),
    ("agno.knowledge.embedder.openai_like", "OpenAILikeEmbedder"),
    ("agno.knowledge.embedder.vllm", "VLLMEmbedder"),
)


def _release_run_id(run_id: str | None) -> None:
    if run_id:
        _ACTIVE_WORKFLOW_RUN_IDS.discard(run_id)


# wrapt has no unregister API for post-import hooks; monotonic generations
# invalidate deferred hooks registered during prior instrumentation cycles.
_instrumentation_generation: int = 0
_is_instrumented: bool = False
_in_async_embedding: ContextVar[bool] = ContextVar(
    "_in_async_embedding", default=False
)
_CURRENT_MODEL_INVOCATION: ContextVar[
    tuple[Model, InferenceInvocation] | None
] = ContextVar("_CURRENT_MODEL_INVOCATION", default=None)


class _ContextPreservingBoundWrapper(_BoundFunctionWrapperBase):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._self_bind_context = (
            get_current() if _in_async_embedding.get() else None
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Local embedders (e.g. FastEmbedEmbedder, SentenceTransformerEmbedder,
        # VLLMEmbedder) implement async_get_embedding by passing
        # self.get_embedding to loop.run_in_executor, which binds the method on
        # the event-loop thread and invokes it on a worker thread without
        # propagating contextvars. Only attach when bound inside an async
        # embedder call and the worker thread has no active context of its own.
        if self._self_bind_context is not None and not get_current():
            token = attach(self._self_bind_context)
            try:
                return super().__call__(*args, **kwargs)
            finally:
                detach(token)
        return super().__call__(*args, **kwargs)


class _ContextPreservingFunctionWrapper(_FunctionWrapperBase):
    __bound_function_wrapper__ = _ContextPreservingBoundWrapper


def _safe_wrap_function(
    target_module: str,
    target_name: str,
    wrapper: Callable[..., Any],
    generation: int,
    *,
    preserve_bind_context: bool = False,
) -> None:
    """Safely wrap a method if it exists, deferring if module is not yet imported."""

    def _apply(mod: Any) -> None:
        if not _is_instrumented or _instrumentation_generation != generation:
            return
        try:
            parts = target_name.split(".")
            curr = mod
            for part in parts:
                curr = getattr(curr, part)
        except AttributeError:
            # Target class or method may not exist across all supported Agno versions.
            return
        if hasattr(curr, "__wrapped__"):
            return
        if preserve_bind_context:
            wrap_object(
                mod,
                target_name,
                _ContextPreservingFunctionWrapper,
                (wrapper,),
            )
        else:
            wrap_function_wrapper(mod, target_name, wrapper)

    if target_module in sys.modules:
        _apply(sys.modules[target_module])
        return

    # Defer wrapping to avoid eagerly importing submodules with heavy or optional dependencies.
    register_post_import_hook(_apply, target_module)


def patch_agent(handler: TelemetryHandler) -> None:
    """Apply patches to Agno class methods."""
    global _instrumentation_generation, _is_instrumented
    with _MODEL_STREAM_PATCH_LOCK:
        _instrumentation_generation += 1
        _is_instrumented = True
        current_generation = _instrumentation_generation

    _safe_wrap_function(
        _AGNO_MODULE,
        f"{_AGENT_CLASS}.run",
        _agent_run(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODULE,
        f"{_AGENT_CLASS}.arun",
        _agent_arun(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODULE,
        f"{_AGENT_CLASS}.continue_run",
        _agent_run(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODULE,
        f"{_AGENT_CLASS}.acontinue_run",
        _agent_arun(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TEAM_MODULE,
        f"{_TEAM_CLASS}.run",
        _agent_run(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TEAM_MODULE,
        f"{_TEAM_CLASS}.arun",
        _agent_arun(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TEAM_MODULE,
        f"{_TEAM_CLASS}.continue_run",
        _agent_run(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TEAM_MODULE,
        f"{_TEAM_CLASS}.acontinue_run",
        _agent_arun(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TOOLS_MODULE,
        f"{_FUNCTION_CALL_CLASS}.execute",
        _tool_call_execute(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_TOOLS_MODULE,
        f"{_FUNCTION_CALL_CLASS}.aexecute",
        _tool_call_aexecute(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}.run",
        _workflow_run(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}.arun",
        _workflow_arun(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}.continue_run",
        _workflow_run(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}.acontinue_run",
        _workflow_arun(handler, is_continue=True),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}._aexecute",
        _workflow_aexecute(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}._aexecute_stream",
        _workflow_aexecute_stream(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_WORKFLOW_MODULE,
        f"{_WORKFLOW_CLASS}._aexecute_workflow_agent",
        _workflow_aexecute_workflow_agent(handler),
        current_generation,
    )
    # Knowledge.retrieve and aretrieve delegate to search and asearch, so wrapping
    # search/asearch avoids duplicate spans.
    _safe_wrap_function(
        _AGNO_KNOWLEDGE_MODULE,
        f"{_KNOWLEDGE_CLASS}.search",
        _knowledge_search(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_KNOWLEDGE_MODULE,
        f"{_KNOWLEDGE_CLASS}.asearch",
        _knowledge_asearch(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}._process_model_response",
        _model_process_response(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}._aprocess_model_response",
        _model_aprocess_response(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}.process_response_stream",
        _model_process_response_stream(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}.aprocess_response_stream",
        _model_aprocess_response_stream(handler),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}.response_stream",
        _model_response_stream(),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}.aresponse_stream",
        _model_aresponse_stream(),
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}._ainvoke_stream_with_retry",
        _model_delegate_stream_hook,
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_MODELS_MODULE,
        f"{_MODEL_CLASS}._populate_stream_data",
        _model_populate_stream_data,
        current_generation,
    )
    _safe_wrap_function(
        _AGNO_GEMINI_MODULE,
        f"{_GEMINI_CLASS}.get_request_params",
        _gemini_get_request_params,
        current_generation,
    )

    embedder_wrappers = [
        (method_name, factory(handler))
        for method_name, factory in _EMBEDDER_METHOD_FACTORIES
    ]
    for mod_name, cls_name in _KNOWN_EMBEDDERS:
        for method_name, wrapper_fn in embedder_wrappers:
            _safe_wrap_function(
                mod_name,
                f"{cls_name}.{method_name}",
                wrapper_fn,
                current_generation,
                preserve_bind_context=not method_name.startswith("async_"),
            )


def unpatch_agent() -> None:
    """Remove patches from Agno class methods."""
    global _instrumentation_generation, _is_instrumented

    def _safe_unwrap(target: Any, attr: str) -> None:
        try:
            unwrap(target, attr)
        except (AttributeError, ValueError):
            pass

    with _MODEL_STREAM_PATCH_LOCK:
        _instrumentation_generation += 1
        _is_instrumented = False
        for cls in list(_PATCHED_MODEL_STREAM_CLASSES):
            _safe_unwrap(cls, "ainvoke_stream")
        _PATCHED_MODEL_STREAM_CLASSES.clear()
        _CHECKED_MODEL_STREAM_CLASSES.clear()
    _ACTIVE_WORKFLOW_RUN_IDS.clear()

    for mod_name, cls_name in _KNOWN_EMBEDDERS:
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                for method_name, _ in _EMBEDDER_METHOD_FACTORIES:
                    _safe_unwrap(cls, method_name)

    if _AGNO_MODULE in sys.modules:
        try:
            import agno.agent

            for attr in ("run", "arun", "continue_run", "acontinue_run"):
                _safe_unwrap(agno.agent.Agent, attr)
        except ImportError:
            pass
    if _AGNO_TEAM_MODULE in sys.modules:
        try:
            import agno.team

            for attr in ("run", "arun", "continue_run", "acontinue_run"):
                _safe_unwrap(agno.team.Team, attr)
        except ImportError:
            pass
    if _AGNO_TOOLS_MODULE in sys.modules:
        try:
            import agno.tools.function

            for attr in ("execute", "aexecute"):
                _safe_unwrap(agno.tools.function.FunctionCall, attr)
        except ImportError:
            pass
    if _AGNO_WORKFLOW_MODULE in sys.modules:
        try:
            import agno.workflow.workflow

            for attr in (
                "run",
                "arun",
                "continue_run",
                "acontinue_run",
                "_aexecute",
                "_aexecute_stream",
                "_aexecute_workflow_agent",
            ):
                _safe_unwrap(agno.workflow.workflow.Workflow, attr)
        except ImportError:
            pass
    if _AGNO_KNOWLEDGE_MODULE in sys.modules:
        try:
            import agno.knowledge.knowledge

            for attr in ("search", "asearch"):
                _safe_unwrap(agno.knowledge.knowledge.Knowledge, attr)
        except ImportError:
            pass
    if _AGNO_MODELS_MODULE in sys.modules:
        try:
            import agno.models.base

            for attr in (
                "_process_model_response",
                "_aprocess_model_response",
                "process_response_stream",
                "aprocess_response_stream",
                "response_stream",
                "aresponse_stream",
                "_ainvoke_stream_with_retry",
                "_populate_stream_data",
            ):
                _safe_unwrap(agno.models.base.Model, attr)
        except ImportError:
            pass
    if _AGNO_GEMINI_MODULE in sys.modules:
        try:
            import agno.models.google.gemini

            _safe_unwrap(
                agno.models.google.gemini.Gemini, "get_request_params"
            )
        except ImportError:
            pass


def _extract_embedder_input_tokens(usage: Mapping[str, Any]) -> int | None:
    for key in ("prompt_tokens", "input_tokens", "total_tokens"):
        if (tok := safe_int(usage.get(key))) is not None:
            return tok
    return None


def _start_embedding(
    handler: TelemetryHandler,
    instance: Embedder,
) -> EmbeddingInvocation:
    provider = resolve_embedder_provider(instance)
    request_model = extract_model_id(instance)
    invocation = handler.embedding(
        provider=provider,
        request_model=request_model,
        _attach_to_context=False,
    )
    if encoding_format := getattr(instance, "encoding_format", None):
        invocation.encoding_formats = [str(encoding_format)]
    return invocation


def _set_embedding_attributes(
    invocation: EmbeddingInvocation,
    instance: Embedder,
    embedding: Sequence[float] | str | None,
    usage: Mapping[str, Any] | None = None,
) -> None:
    if isinstance(embedding, str) and embedding:
        try:
            embedding = array.array("f", base64.b64decode(embedding))
        except ValueError:
            logger.debug(
                "Failed to decode base64 embedding dimensions",
                exc_info=True,
            )
            embedding = None

    if embedding:
        invocation.dimension_count = len(embedding)
    else:
        invocation.dimension_count = safe_int(instance.dimensions)

    if isinstance(usage, Mapping):
        invocation.input_tokens = _extract_embedder_input_tokens(usage)


def _embedder_get_embedding(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Sequence[float] | str],
        instance: Embedder,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Sequence[float] | str:
        with _start_embedding(handler, instance) as invocation:
            result = wrapped(*args, **kwargs)
            _set_embedding_attributes(invocation, instance, result)
            return result

    return traced_method


def _embedder_get_embedding_and_usage(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[
            ..., tuple[Sequence[float] | str, dict[str, Any] | None]
        ],
        instance: Embedder,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[Sequence[float] | str, dict[str, Any] | None]:
        with _start_embedding(handler, instance) as invocation:
            result = wrapped(*args, **kwargs)
            embedding, usage = result
            _set_embedding_attributes(invocation, instance, embedding, usage)
            return result

    return traced_method


def _embedder_async_get_embedding(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Sequence[float] | str]],
        instance: Embedder,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Sequence[float] | str:
        with _start_embedding(handler, instance) as invocation:
            token = _in_async_embedding.set(True)
            try:
                result = await wrapped(*args, **kwargs)
            finally:
                _in_async_embedding.reset(token)
            _set_embedding_attributes(invocation, instance, result)
            return result

    return cast(Callable[..., Any], traced_method)


def _embedder_async_get_embedding_and_usage(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[
            ..., Awaitable[tuple[Sequence[float] | str, dict[str, Any] | None]]
        ],
        instance: Embedder,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[Sequence[float] | str, dict[str, Any] | None]:
        with _start_embedding(handler, instance) as invocation:
            token = _in_async_embedding.set(True)
            try:
                result = await wrapped(*args, **kwargs)
            finally:
                _in_async_embedding.reset(token)
            embedding, usage = result
            _set_embedding_attributes(invocation, instance, embedding, usage)
            return result

    return cast(Callable[..., Any], traced_method)


_EMBEDDER_METHOD_FACTORIES: tuple[
    tuple[str, Callable[[TelemetryHandler], Callable[..., Any]]], ...
] = (
    ("get_embedding", _embedder_get_embedding),
    ("get_embedding_and_usage", _embedder_get_embedding_and_usage),
    ("async_get_embedding", _embedder_async_get_embedding),
    ("async_get_embedding_and_usage", _embedder_async_get_embedding_and_usage),
)


def _extract_input_content(
    input_val: Any,
    *,
    treat_message_dict: bool = True,
) -> str:
    if input_val is None:
        return ""
    if isinstance(input_val, Mapping):
        typed_mapping = cast(Mapping[str, Any], input_val)
        if treat_message_dict:
            message = as_agno_message(typed_mapping)
            if message is not None and message.content is not None:
                return format_content(message.content)
        return format_content(typed_mapping)
    content = _get_property_value(input_val, "content")
    if content is not None:
        return format_content(content)
    return format_content(input_val)


def _extract_output_content(result: Any) -> str:
    if result is None:
        return ""
    return format_content(_extract_output_value(result))


def _extract_output_value(result: Any) -> Any:
    content = _get_property_value(result, "content")
    if content is not None:
        return content
    val = _get_property_value(result, "result")
    if val is not None:
        return val
    return result


def _set_tool_invocation_input(
    invocation: ToolInvocation,
    instance: FunctionCall,
) -> None:
    if invocation.should_capture_content:
        invocation.arguments = object_to_any_value(instance.arguments)


def _fail_tool_invocation(
    invocation: ToolInvocation,
    result: FunctionExecutionResult,
) -> None:
    error = result.error
    invocation.fail(
        Error(
            type=ErrorTypeValues.OTHER.value,
            message=str(error) if error else None,
        )
    )


def _set_tool_invocation_output(
    invocation: ToolInvocation,
    result: FunctionExecutionResult,
) -> None:
    if result.status == "failure":
        return
    if invocation.should_capture_content:
        invocation.tool_result = object_to_any_value(
            _extract_output_value(result)
        )


def _combine_media(msg_media: Any, extra_media: Any) -> list[Any] | None:
    combined: list[Any] = []
    for media_val in (msg_media, extra_media):
        if media_val is None:
            continue
        if isinstance(media_val, Sequence) and not isinstance(
            media_val, (str, bytes, bytearray, Mapping)
        ):
            combined.extend(cast("Sequence[object]", media_val))
        else:
            combined.append(media_val)
    return combined or None


def _build_single_input_message(
    msg: object,
    *,
    extra_images: Any = None,
    extra_audio: Any = None,
    extra_videos: Any = None,
    extra_files: Any = None,
) -> InputMessage | None:
    role = Role.USER.value
    name: str | None = None

    message = as_agno_message(msg)
    if message is not None:
        role = message.role
        name = message.name
        text = (
            format_content(message.content)
            if message.content is not None
            else ""
        )
        msg_images = message.images
        msg_audio = message.audio
        msg_videos = message.videos
        msg_files = message.files
    else:
        text = _extract_input_content(msg) if msg is not None else ""
        msg_images, msg_audio, msg_videos, msg_files = None, None, None, None

    parts: list[MessagePart] = [TextPart(content=text)] if text else []
    parts.extend(
        extract_media_parts(
            images=_combine_media(msg_images, extra_images),
            audio=_combine_media(msg_audio, extra_audio),
            videos=_combine_media(msg_videos, extra_videos),
            files=_combine_media(msg_files, extra_files),
        )
    )
    if parts:
        kwargs: dict[str, Any] = {"role": role, "parts": parts}
        if name is not None:
            kwargs["name"] = name
        return InputMessage(**kwargs)
    return None


def _builds_user_message(input_val: object) -> bool:
    """Whether Agno builds the user message itself, adding the run's media.

    Agno sends a ``Message``, a dict or any other object as given, so the
    run's ``images``/``audio``/``videos``/``files`` never reach the model.
    """
    if input_val is None or isinstance(input_val, str):
        return True
    if is_message_sequence(input_val) or isinstance(
        input_val, (bytes, bytearray)
    ):
        return False
    return isinstance(input_val, Sequence)


def _build_user_input_messages(
    input_val: object,
    *,
    attach_to_last_user_message: bool,
    images: Sequence[Image] | None = None,
    audio: Sequence[Audio] | None = None,
    videos: Sequence[Video] | None = None,
    files: Sequence[File] | None = None,
) -> list[InputMessage]:
    if is_message_sequence(input_val):
        input_seq = cast("Sequence[object]", input_val)
        messages: list[InputMessage] = []
        # A Team sends the run's media with the last user message of a list;
        # an Agent sends the list as given.
        extra_idx = -1
        if attach_to_last_user_message:
            for idx in reversed(range(len(input_seq))):
                if (
                    _get_property_value(input_seq[idx], "role")
                    == Role.USER.value
                ):
                    extra_idx = idx
                    break

        for idx, item in enumerate(input_seq):
            is_extra_target = idx == extra_idx
            item_images = images if is_extra_target else None
            item_audio = audio if is_extra_target else None
            item_videos = videos if is_extra_target else None
            item_files = files if is_extra_target else None

            msg = _build_single_input_message(
                item,
                extra_images=item_images,
                extra_audio=item_audio,
                extra_videos=item_videos,
                extra_files=item_files,
            )
            if msg is not None:
                messages.append(msg)
        return messages

    if not _builds_user_message(input_val):
        images, audio, videos, files = None, None, None, None
    single_msg = _build_single_input_message(
        input_val,
        extra_images=images,
        extra_audio=audio,
        extra_videos=videos,
        extra_files=files,
    )
    return [single_msg] if single_msg is not None else []


def _set_invocation_input(
    invocation: LocalAgentInvocation,
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
    wrapped: Callable[..., Any],
) -> None:
    if not capture_content:
        return
    bound = bind_arguments(wrapped, args, kwargs)
    messages = _build_user_input_messages(
        bound.get("input"),
        attach_to_last_user_message=is_agno_team(instance),
        images=cast("Sequence[Image] | None", bound.get("images")),
        audio=cast("Sequence[Audio] | None", bound.get("audio")),
        videos=cast("Sequence[Video] | None", bound.get("videos")),
        files=cast("Sequence[File] | None", bound.get("files")),
    )
    if messages:
        invocation.input_messages = messages


def _build_workflow_input_messages(
    input_val: object,
    *,
    images: Sequence[Any] | None = None,
    audio: Sequence[Any] | None = None,
    videos: Sequence[Any] | None = None,
    files: Sequence[Any] | None = None,
) -> list[InputMessage]:
    # A workflow treats a dict input as data, not as a message.
    text = _extract_input_content(input_val, treat_message_dict=False)
    parts: list[MessagePart] = [TextPart(content=text)] if text else []
    # The workflow hands a Message input to its steps as given, with its own
    # media, alongside the run's media.
    if is_agno_message(input_val):
        images = _combine_media(
            _get_property_value(input_val, "images"), images
        )
        audio = _combine_media(_get_property_value(input_val, "audio"), audio)
        videos = _combine_media(
            _get_property_value(input_val, "videos"), videos
        )
        files = _combine_media(_get_property_value(input_val, "files"), files)
    parts.extend(
        extract_media_parts(
            images=images,
            audio=audio,
            videos=videos,
            files=files,
        )
    )
    if parts:
        return [InputMessage(role=Role.USER.value, parts=parts)]
    return []


def _set_workflow_invocation_input(
    invocation: WorkflowInvocation,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
    wrapped: Callable[..., Any],
) -> None:
    if not capture_content:
        return
    bound = bind_arguments(wrapped, args, kwargs)
    messages = _build_workflow_input_messages(
        bound.get("input"),
        images=cast("Sequence[Any] | None", bound.get("images")),
        audio=cast("Sequence[Any] | None", bound.get("audio")),
        videos=cast("Sequence[Any] | None", bound.get("videos")),
        files=cast("Sequence[Any] | None", bound.get("files")),
    )
    if messages:
        invocation.input_messages = messages


def _set_workflow_execution_input_messages(
    invocation: WorkflowInvocation,
    input_val: object,
    exec_input: object,
) -> None:
    images: Sequence[Any] | None = None
    audio: Sequence[Any] | None = None
    videos: Sequence[Any] | None = None
    files: Sequence[Any] | None = None

    if is_workflow_execution_input(exec_input):
        images = exec_input.images
        audio = exec_input.audio
        videos = exec_input.videos
        files = exec_input.files

    messages = _build_workflow_input_messages(
        input_val,
        images=images,
        audio=audio,
        videos=videos,
        files=files,
    )
    if messages:
        invocation.input_messages = messages


def _to_tool_executions(raw_tools: object) -> list[ToolExecution]:
    """Normalize raw tools/requirements into a list of Agno ToolExecution instances."""
    if not raw_tools:
        return []

    from agno.models.response import ToolExecution

    items: Iterable[object]
    if isinstance(raw_tools, Iterable) and not isinstance(
        raw_tools, (str, bytes, Mapping)
    ):
        items = cast(Iterable[object], raw_tools)
    else:
        items = cast(Iterable[object], [raw_tools])

    tool_executions: list[ToolExecution] = []
    for item in items:
        if (tool_exec := getattr(item, "tool_execution", None)) is not None:
            item = tool_exec

        if isinstance(item, Mapping):
            try:
                from agno.run.requirement import RunRequirement

                item = RunRequirement.from_dict(
                    cast(dict[str, Any], item)
                ).tool_execution
            except Exception:
                pass

        # Agno populates tool_call_id on paused tools; without an ID the result
        # cannot be correlated to a prior tool call.
        if isinstance(item, ToolExecution) and item.tool_call_id:
            tool_executions.append(item)

    return tool_executions


_RESUME_FLAGS = (
    "external_execution_required",
    "requires_confirmation",
    "requires_user_input",
    "is_paused",
)


def _has_result(item: object) -> bool:
    return (
        _get_property_value(item, "result") is not None
        or _get_property_value(item, "confirmed") is not None
        or _get_property_value(item, "user_input") is not None
    )


def _extract_resumed_tools(run_response: object) -> list[object]:
    """Extract resumed tool executions or requirements from run_response."""
    if isinstance(run_response, str) or run_response is None:
        return []

    tools: object = _get_property_value(run_response, "tools")
    if isinstance(tools, Iterable) and not isinstance(
        tools, (str, bytes, Mapping)
    ):
        tool_items: list[object] = [
            t
            for t in cast(Iterable[object], tools)
            if _has_result(t)
            and any(_get_property_value(t, flag) for flag in _RESUME_FLAGS)
        ]
        if tool_items:
            return tool_items

    requirements: object = _get_property_value(run_response, "requirements")
    if requirements is not None:
        if isinstance(requirements, Iterable) and not isinstance(
            requirements, (str, bytes, Mapping)
        ):
            result: list[object] = []
            for req in cast(Iterable[object], requirements):
                target: object = getattr(req, "tool_execution", req)
                is_resolved = getattr(req, "is_resolved", None)
                if _has_result(target) or (
                    callable(is_resolved) and bool(is_resolved())
                ):
                    result.append(req)
            if result:
                return result

    return []


def _set_continue_invocation_input(
    invocation: LocalAgentInvocation | WorkflowInvocation,
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
) -> None:
    if not capture_content:
        return
    messages: list[InputMessage] = []

    if isinstance(invocation, LocalAgentInvocation):
        # In Agno agents, tool results can be passed as:
        # - updated_tools: list of ToolExecution objects or dicts
        # - requirements: list of RunRequirement objects containing tool_execution
        # - run_response: RunOutput containing resumed tool executions or requirements
        updated_tools: object = get_argument(
            "updated_tools", wrapped, args, kwargs
        )
        requirements_arg: object = get_argument(
            "requirements", wrapped, args, kwargs
        )
        raw_tools: object = updated_tools or requirements_arg
        # Explicit tool arguments take precedence as incoming updates; when omitted,
        # callers resume by modifying tool executions on run_response in-place.
        if not raw_tools:
            run_response = get_argument("run_response", wrapped, args, kwargs)
            if run_response is not None:
                raw_tools = _extract_resumed_tools(run_response)
        for tool_exec in _to_tool_executions(raw_tools):
            resp: Any = tool_exec.result
            # In Agno HITL confirmation, the user approves/denies the tool call.
            # When confirmed=True without a result, Agno executes the tool during
            # this continued run (emitting an execute_tool child span).
            if resp is None and tool_exec.confirmed is not None:
                resp = {"confirmed": tool_exec.confirmed}
                if getattr(tool_exec, "confirmation_note", None):
                    resp["confirmation_note"] = tool_exec.confirmation_note
            elif resp is None:
                input_schema = getattr(tool_exec, "user_input_schema", None)
                feedback_schema = getattr(
                    tool_exec, "user_feedback_schema", None
                )
                if input_schema:
                    resp = {
                        field.name: field.value
                        for field in input_schema
                        if getattr(field, "value", None) is not None
                    }
                elif feedback_schema:
                    resp = {
                        q.question: q.selected_options
                        for q in feedback_schema
                        if getattr(q, "selected_options", None) is not None
                    }

            messages.append(
                InputMessage(
                    role=Role.TOOL.value,
                    parts=[
                        ToolCallResponsePart(
                            id=tool_exec.tool_call_id,
                            response=resp,
                        )
                    ],
                )
            )

    input_val = (
        get_argument("input", wrapped, args, kwargs)
        if isinstance(invocation, LocalAgentInvocation)
        else None
    )
    if input_val is not None:
        content_str = _extract_input_content(input_val)
        if content_str:
            messages.append(
                InputMessage(
                    role=Role.USER.value,
                    parts=[TextPart(content=content_str)],
                )
            )

    invocation.input_messages = messages

    if isinstance(invocation, LocalAgentInvocation):
        instructions_val = get_argument(
            "additional_instructions", wrapped, args, kwargs
        )
        if instructions_val is not None:
            instr_str = _extract_input_content(instructions_val)
            if instr_str:
                instructions: list[SystemInstructionPart] = [
                    TextPart(content=instr_str)
                ]
                invocation.system_instruction = instructions


def _extract_finish_reason(result: object) -> str:
    if "error" in str(getattr(result, "status", "")).lower():
        return "error"
    return "stop"


def _set_invocation_output(
    invocation: LocalAgentInvocation | WorkflowInvocation,
    result: object | None,
    capture_content: bool,
) -> None:
    if capture_content and result is not None:
        output_str = _extract_output_content(result)
        invocation.output_messages = [
            OutputMessage(
                role=Role.ASSISTANT.value,
                parts=[TextPart(content=output_str)],
                finish_reason=_extract_finish_reason(result),
            )
        ]
    session_id = getattr(result, "session_id", None)
    if session_id:
        invocation.conversation_id = str(session_id)


def _start_agent_invocation(
    handler: TelemetryHandler,
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
    wrapped: Callable[..., Any],
    *,
    is_continue: bool = False,
) -> LocalAgentInvocation:
    agent_name = getattr(instance, "name", None)
    conversation_id = extract_session_id(
        instance, args, kwargs, wrapped=wrapped, is_continue=is_continue
    )
    model_obj = get_argument("model", wrapped, args, kwargs) or getattr(
        instance, "model", None
    )
    request_model = None
    if model_obj is not None:
        request_model = (
            getattr(model_obj, "id", None)
            or getattr(model_obj, "name", None)
            or (model_obj if isinstance(model_obj, str) else None)
        )

    invocation = handler.invoke_local_agent(
        agent_name=str(agent_name) if agent_name else None,
        request_model=str(request_model) if request_model else None,
        conversation_id=conversation_id,
        _attach_to_context=False,
    )
    description = getattr(instance, "description", None)
    if description:
        invocation.agent_description = str(description)

    if is_continue:
        _set_continue_invocation_input(
            invocation, wrapped, args, kwargs, capture_content
        )
    else:
        _set_invocation_input(
            invocation, instance, args, kwargs, capture_content, wrapped
        )

    tool_defs = prepare_tool_definitions(getattr(instance, "tools", None))
    invocation.tool_definitions = tool_defs
    return invocation


def _start_tool_invocation(
    handler: TelemetryHandler,
    instance: FunctionCall,
) -> ToolInvocation:
    function_obj = instance.function
    tool_name = getattr(function_obj, "name", None) or "tool"
    tool_desc = getattr(function_obj, "description", None)
    tool_call_id = instance.call_id

    invocation = handler.tool(
        name=str(tool_name),
        tool_type="function",
        _attach_to_context=False,
    )
    if tool_call_id:
        invocation.tool_call_id = str(tool_call_id)
    if tool_desc:
        invocation.tool_description = str(tool_desc)
    _set_tool_invocation_input(invocation, instance)
    return invocation


def _agent_run(
    handler: TelemetryHandler,
    *,
    is_continue: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation = _start_agent_invocation(
            handler,
            instance,
            args,
            kwargs,
            capture_content,
            wrapped=wrapped,
            is_continue=is_continue,
        )
        with invocation.activate():
            result = wrapped(*args, **kwargs)
            if isinstance(result, Iterator):
                return AgnoAgentStreamWrapper(
                    result,
                    invocation,
                    capture_content,
                )

            _set_invocation_output(invocation, result, capture_content)
        invocation.stop()
        return result

    return traced_method


def _agent_arun(
    handler: TelemetryHandler,
    *,
    is_continue: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        try:
            result = wrapped(*args, **kwargs)
        except BaseException as error:
            invocation = _start_agent_invocation(
                handler,
                instance,
                args,
                kwargs,
                capture_content,
                wrapped=wrapped,
                is_continue=is_continue,
            )
            invocation.fail(error)
            raise

        if isinstance(result, AsyncIterator):
            invocation = _start_agent_invocation(
                handler,
                instance,
                args,
                kwargs,
                capture_content,
                wrapped=wrapped,
                is_continue=is_continue,
            )
            return AsyncAgnoAgentStreamWrapper(
                result,
                invocation,
                capture_content,
            )

        if isinstance(result, Awaitable):

            @functools.wraps(wrapped)
            async def _await_result() -> object:
                invocation = _start_agent_invocation(
                    handler,
                    instance,
                    args,
                    kwargs,
                    capture_content,
                    wrapped=wrapped,
                    is_continue=is_continue,
                )
                with invocation.activate():
                    awaitable = cast(Awaitable[object], result)
                    response: object = await awaitable
                    if isinstance(response, AsyncIterator):
                        return AsyncAgnoAgentStreamWrapper(
                            response,
                            invocation,
                            capture_content,
                        )
                    _set_invocation_output(
                        invocation, response, capture_content
                    )
                invocation.stop()
                return response

            return _await_result()

        invocation = _start_agent_invocation(
            handler,
            instance,
            args,
            kwargs,
            capture_content,
            wrapped=wrapped,
            is_continue=is_continue,
        )
        _set_invocation_output(invocation, result, capture_content)
        invocation.stop()
        return result

    return traced_method


def _handle_tool_result(
    invocation: ToolInvocation,
    instance: FunctionCall,
    result: FunctionExecutionResult,
) -> FunctionExecutionResult:
    if result.status == "failure":
        _fail_tool_invocation(invocation, result)
        return result

    tool_res = result.result
    wrapped_stream: Any = None
    if isinstance(tool_res, AsyncIterator):
        wrapped_stream = AsyncToolStreamWrapper(
            cast(Any, tool_res), invocation
        )
    elif isinstance(tool_res, Iterator):
        wrapped_stream = SyncToolStreamWrapper(cast(Any, tool_res), invocation)

    if wrapped_stream is not None:
        result.result = wrapped_stream
        instance.result = wrapped_stream
        return result

    _set_tool_invocation_output(invocation, result)
    invocation.stop()
    return result


def _tool_call_execute(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., FunctionExecutionResult],
        instance: FunctionCall,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> FunctionExecutionResult:
        invocation = _start_tool_invocation(handler, instance)
        with invocation.activate():
            result = wrapped(*args, **kwargs)
        return _handle_tool_result(invocation, instance, result)

    return traced_method


def _tool_call_aexecute(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[FunctionExecutionResult]],
        instance: FunctionCall,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> FunctionExecutionResult:
        invocation = _start_tool_invocation(handler, instance)
        with invocation.activate():
            result = await wrapped(*args, **kwargs)
        return _handle_tool_result(invocation, instance, result)

    return traced_method


def _start_workflow_invocation(
    handler: TelemetryHandler,
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
    wrapped: Callable[..., Any],
    *,
    is_continue: bool = False,
) -> WorkflowInvocation:
    workflow_name = getattr(instance, "name", None)
    conversation_id = extract_session_id(
        instance, args, kwargs, wrapped=wrapped, is_continue=is_continue
    )
    invocation = handler.workflow(
        name=workflow_name,
        conversation_id=conversation_id,
        _attach_to_context=False,
    )
    if is_continue:
        _set_continue_invocation_input(
            invocation, wrapped, args, kwargs, capture_content
        )
    else:
        _set_workflow_invocation_input(
            invocation, args, kwargs, capture_content, wrapped
        )
    return invocation


def _workflow_run(
    handler: TelemetryHandler,
    *,
    is_continue: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation = _start_workflow_invocation(
            handler,
            instance,
            args,
            kwargs,
            capture_content,
            wrapped=wrapped,
            is_continue=is_continue,
        )
        with invocation.activate():
            result = wrapped(*args, **kwargs)
            if isinstance(result, Iterator):
                return AgnoWorkflowStreamWrapper(
                    result,
                    invocation,
                    capture_content,
                )

            _set_invocation_output(invocation, result, capture_content)
        invocation.stop()
        return result

    return traced_method


def _is_background_requested(
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    return bool(get_argument("background", wrapped, args, kwargs))


def _extract_workflow_run_id(
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str | None:
    try:
        bound = bind_arguments(wrapped, args, kwargs)
    except Exception:
        bound = kwargs
    if run_id := bound.get("run_id"):
        return str(run_id)
    if run_context := bound.get("run_context"):
        if run_id := getattr(run_context, "run_id", None):
            return str(run_id)
    if run_resp := bound.get("workflow_run_response"):
        if run_id := getattr(run_resp, "run_id", None):
            return str(run_id)
    if run_resp := bound.get("run_response"):
        if run_id := getattr(run_resp, "run_id", None):
            return str(run_id)
    return None


def _workflow_arun(
    handler: TelemetryHandler,
    *,
    is_continue: bool = False,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        # If background execution is requested, skip wrapping here.
        # Agno returns a pending placeholder immediately and runs execution
        # in a background task via _aexecute / _aexecute_stream.
        if not is_continue and _is_background_requested(wrapped, args, kwargs):
            return wrapped(*args, **kwargs)

        run_id = _extract_workflow_run_id(wrapped, args, kwargs)
        if not run_id:
            # Matches what agno does internally when no run id is set.
            run_id = str(uuid4())
            # Do not inject run_id on continue runs; Agno requires the caller
            # to supply run_response or run_id and fails validation otherwise.
            if not is_continue:
                kwargs["run_id"] = run_id

        _ACTIVE_WORKFLOW_RUN_IDS.add(run_id)

        try:
            result = wrapped(*args, **kwargs)
        except BaseException as error:
            _release_run_id(run_id)
            invocation = _start_workflow_invocation(
                handler,
                instance,
                args,
                kwargs,
                capture_content,
                wrapped=wrapped,
                is_continue=is_continue,
            )
            invocation.fail(error)
            raise

        if isinstance(result, AsyncIterator):
            invocation = _start_workflow_invocation(
                handler,
                instance,
                args,
                kwargs,
                capture_content,
                wrapped=wrapped,
                is_continue=is_continue,
            )
            return AsyncAgnoWorkflowStreamWrapper(
                result,
                invocation,
                capture_content,
                on_close=functools.partial(_release_run_id, run_id),
            )

        if isinstance(result, Awaitable):

            @functools.wraps(wrapped)
            async def _await_result() -> object:
                invocation = _start_workflow_invocation(
                    handler,
                    instance,
                    args,
                    kwargs,
                    capture_content,
                    wrapped=wrapped,
                    is_continue=is_continue,
                )
                discard_on_exit = True
                try:
                    with invocation.activate():
                        awaitable = cast(Awaitable[object], result)
                        response: object = await awaitable
                        if isinstance(response, AsyncIterator):
                            discard_on_exit = False
                            return AsyncAgnoWorkflowStreamWrapper(
                                response,
                                invocation,
                                capture_content,
                                on_close=functools.partial(
                                    _release_run_id, run_id
                                ),
                            )
                        _set_invocation_output(
                            invocation, response, capture_content
                        )
                    invocation.stop()
                    return response
                finally:
                    if discard_on_exit:
                        _release_run_id(run_id)

            return _await_result()

        try:
            invocation = _start_workflow_invocation(
                handler,
                instance,
                args,
                kwargs,
                capture_content,
                wrapped=wrapped,
                is_continue=is_continue,
            )
            _set_invocation_output(invocation, result, capture_content)
            invocation.stop()
            return result
        finally:
            _release_run_id(run_id)

    return traced_method


def _start_background_workflow_invocation(
    handler: TelemetryHandler,
    instance: Any,
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    capture_content: bool,
) -> WorkflowInvocation:
    bound_args = bind_arguments(wrapped, args, kwargs)
    run_resp = bound_args.get("workflow_run_response")
    session_obj = bound_args.get("session")
    session_id_val = (
        bound_args.get("session_id")
        or getattr(run_resp, "session_id", None)
        or getattr(session_obj, "session_id", None)
    )
    session_id = (
        str(session_id_val)
        if session_id_val is not None
        else extract_session_id(instance, args, kwargs, wrapped=wrapped)
    )
    exec_input = bound_args.get("execution_input")
    input_val = getattr(exec_input, "input", None) or getattr(
        run_resp, "input", None
    )

    workflow_name = getattr(instance, "name", None)
    invocation = handler.workflow(
        name=workflow_name,
        conversation_id=session_id,
        _attach_to_context=False,
    )

    if capture_content:
        _set_workflow_execution_input_messages(
            invocation, input_val, exec_input
        )

    return invocation


def _workflow_aexecute(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    async def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        run_id = _extract_workflow_run_id(wrapped, args, kwargs)
        if run_id and run_id in _ACTIVE_WORKFLOW_RUN_IDS:
            return await wrapped(*args, **kwargs)

        if run_id:
            _ACTIVE_WORKFLOW_RUN_IDS.add(run_id)
        invocation = _start_background_workflow_invocation(
            handler, instance, wrapped, args, kwargs, capture_content
        )
        try:
            with invocation:
                result = await wrapped(*args, **kwargs)
                _set_invocation_output(invocation, result, capture_content)
            return result
        finally:
            _release_run_id(run_id)

    return traced_method


def _workflow_aexecute_stream(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        run_id = _extract_workflow_run_id(wrapped, args, kwargs)
        if run_id and run_id in _ACTIVE_WORKFLOW_RUN_IDS:
            return wrapped(*args, **kwargs)

        if run_id:
            _ACTIVE_WORKFLOW_RUN_IDS.add(run_id)
        invocation = _start_background_workflow_invocation(
            handler, instance, wrapped, args, kwargs, capture_content
        )
        try:
            with invocation.activate():
                result = wrapped(*args, **kwargs)
                if isinstance(result, AsyncIterator):
                    return AsyncAgnoWorkflowStreamWrapper(
                        result,
                        invocation,
                        capture_content,
                        on_close=functools.partial(_release_run_id, run_id),
                    )
                _release_run_id(run_id)
                _set_invocation_output(invocation, result, capture_content)
            invocation.stop()
            return result
        except BaseException:
            _release_run_id(run_id)
            raise

    return traced_method


def _workflow_aexecute_workflow_agent(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    capture_content = handler.should_capture_content()

    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        run_id = _extract_workflow_run_id(wrapped, args, kwargs)
        if run_id and run_id in _ACTIVE_WORKFLOW_RUN_IDS:
            return wrapped(*args, **kwargs)

        bound_args = bind_arguments(wrapped, args, kwargs)
        user_input = bound_args.get("user_input")
        run_context = bound_args.get("run_context")
        session_id = (
            str(sid)
            if (sid := getattr(run_context, "session_id", None)) is not None
            else extract_session_id(instance, args, kwargs, wrapped=wrapped)
        )

        workflow_name = getattr(instance, "name", None)
        invocation = handler.workflow(
            name=workflow_name,
            conversation_id=session_id,
            _attach_to_context=False,
        )

        if capture_content:
            _set_workflow_execution_input_messages(
                invocation, user_input, bound_args.get("execution_input")
            )

        if run_id:
            _ACTIVE_WORKFLOW_RUN_IDS.add(run_id)

        try:
            with invocation.activate():
                result = wrapped(*args, **kwargs)
        except BaseException:
            _release_run_id(run_id)
            raise

        if isinstance(result, AsyncIterator):
            return AsyncAgnoWorkflowStreamWrapper(
                result,
                invocation,
                capture_content,
                on_close=functools.partial(_release_run_id, run_id),
            )

        if isinstance(result, Awaitable):

            @functools.wraps(wrapped)
            async def _await_result() -> object:
                discard_on_exit = True
                try:
                    with invocation.activate():
                        awaitable = cast(Awaitable[object], result)
                        response: object = await awaitable
                        if isinstance(response, AsyncIterator):
                            discard_on_exit = False
                            return AsyncAgnoWorkflowStreamWrapper(
                                response,
                                invocation,
                                capture_content,
                                on_close=functools.partial(
                                    _release_run_id, run_id
                                ),
                            )
                        _set_invocation_output(
                            invocation, response, capture_content
                        )
                    invocation.stop()
                    return response
                finally:
                    if discard_on_exit:
                        _release_run_id(run_id)

            return _await_result()

        try:
            _set_invocation_output(invocation, result, capture_content)
            invocation.stop()
            return result
        except BaseException as error:
            invocation.fail(error)
            raise
        finally:
            _release_run_id(run_id)

    return traced_method


def _start_retrieval_invocation(
    handler: TelemetryHandler,
    instance: Knowledge,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    wrapped: Callable[..., Any],
) -> RetrievalInvocation:
    vector_db = instance.vector_db
    data_source_id = (
        instance.name
        or (
            getattr(vector_db, "name", None) if vector_db is not None else None
        )
        or (
            getattr(vector_db, "collection", None)
            if vector_db is not None
            else None
        )
        or (
            getattr(vector_db, "table_name", None)
            if vector_db is not None
            else None
        )
    )
    provider = None
    if vector_db is not None:
        provider = (
            getattr(vector_db, "provider", None)
            or vector_db.__class__.__name__.lower()
        )

    embedder = (
        getattr(vector_db, "embedder", None) if vector_db is not None else None
    )
    request_model = None
    if embedder is not None:
        request_model = getattr(embedder, "id", None) or getattr(
            embedder, "model", None
        )

    invocation = handler.retrieval(
        data_source_id=str(data_source_id)
        if data_source_id is not None
        else None,
        provider=str(provider).lower() if provider is not None else None,
        request_model=str(request_model)
        if request_model is not None
        else None,
        _attach_to_context=False,
    )

    if invocation.should_capture_content:
        query = get_argument("query", wrapped, args, kwargs)
        if query is not None:
            invocation.query_text = str(query)

    max_results = get_argument("max_results", wrapped, args, kwargs)
    if max_results is None:
        max_results = instance.max_results

    invocation.top_k = safe_int(max_results)
    return invocation


def _knowledge_search(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Sequence[Document] | None],
        instance: Knowledge,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _start_retrieval_invocation(
            handler, instance, args, kwargs, wrapped=wrapped
        ) as invocation:
            result = wrapped(*args, **kwargs)
            if invocation.should_capture_content and result is not None:
                invocation.documents = [
                    format_retrieval_document(doc) for doc in result
                ]
        return result

    return traced_method


def _knowledge_asearch(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Sequence[Document] | None]],
        instance: Knowledge,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _start_retrieval_invocation(
            handler, instance, args, kwargs, wrapped=wrapped
        ) as invocation:
            result = await wrapped(*args, **kwargs)
            if invocation.should_capture_content and result is not None:
                invocation.documents = [
                    format_retrieval_document(doc) for doc in result
                ]
        return result

    return traced_method


def _lookup_request_setting(
    source: Any,
    names: tuple[str, ...],
    excluded: set[str],
) -> tuple[Any, bool]:
    """Look up the first matching setting in a mapping or object.

    Any key explicitly present with a ``None`` value in a mapping is added to
    ``excluded`` so lower-precedence sources do not resurrect a cleared setting.
    """
    if isinstance(source, Mapping):
        typed = cast(Mapping[str, Any], source)
        for name in names:
            if name in excluded or name not in typed:
                continue
            val = typed[name]
            if val is not None:
                return val, True
            excluded.add(name)
        return None, False
    if source is not None:
        for name in names:
            if name in excluded:
                continue
            if (val := getattr(source, name, None)) is not None:
                return val, True
    return None, False


def _get_request_setting(instance: Model, names: tuple[str, ...]) -> Any:
    excluded: set[str] = set()
    req_params = getattr(instance, "request_params", None)
    if isinstance(req_params, Mapping):
        typed_params = cast(Mapping[str, Any], req_params)
        val, found = _lookup_request_setting(typed_params, names, excluded)
        if found:
            return val
        if "config" in typed_params:
            cfg_val, _ = _lookup_request_setting(
                typed_params["config"], names, set()
            )
            return cfg_val

    for name in names:
        if name in excluded:
            continue
        if (val := getattr(instance, name, None)) is not None:
            return val
    return None


def _get_active_model_invocation(
    instance: Model,
) -> InferenceInvocation | None:
    active = _CURRENT_MODEL_INVOCATION.get()
    if active is not None and active[0] is instance:
        return active[1]
    return get_active_model_stream_invocation(instance)


def _apply_request_settings(
    invocation: InferenceInvocation,
    resolve_setting: Callable[[tuple[str, ...]], Any],
) -> None:
    """Populate or sync request settings on ``invocation`` via ``resolve_setting``."""
    invocation.temperature = safe_float(resolve_setting(("temperature",)))
    invocation.top_p = safe_float(resolve_setting(("top_p",)))
    invocation.top_k = safe_int(resolve_setting(("top_k",)))
    invocation.max_tokens = safe_int(
        resolve_setting(
            ("max_tokens", "max_completion_tokens", "max_output_tokens")
        )
    )
    invocation.frequency_penalty = safe_float(
        resolve_setting(("frequency_penalty",))
    )
    invocation.presence_penalty = safe_float(
        resolve_setting(("presence_penalty",))
    )
    stop = resolve_setting(("stop_sequences", "stop"))
    if isinstance(stop, str):
        invocation.stop_sequences = [stop]
    elif isinstance(stop, (list, tuple)):
        stop_seqs = cast(Sequence[object], stop)
        invocation.stop_sequences = [str(s) for s in stop_seqs]
    else:
        invocation.stop_sequences = None
    invocation.seed = safe_int(resolve_setting(("seed",)))


def _gemini_get_request_params(
    wrapped: Callable[..., Any],
    instance: Model,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    result: Any = wrapped(*args, **kwargs)
    invocation = _get_active_model_invocation(instance)
    if invocation is not None and isinstance(result, Mapping):
        typed_result = cast(Mapping[str, Any], result)
        cfg = typed_result.get("config")
        _apply_request_settings(
            invocation,
            lambda names: _lookup_request_setting(cfg, names, set())[0],
        )
        return typed_result
    return result


def _extract_client_base_url(client: Any) -> Any:
    if client is None:
        return None
    base_url = getattr(client, "base_url", None)
    if base_url is not None:
        return base_url
    api_client = getattr(client, "_api_client", None)
    if api_client is not None:
        http_opts = getattr(api_client, "_http_options", None)
        if http_opts is not None:
            opt_url = getattr(http_opts, "base_url", None)
            if opt_url is not None:
                return opt_url
    return getattr(client, "host", None)


_DEFAULT_SCHEME_PORTS: dict[str, int] = {
    "http": 80,
    "https": 443,
    "ws": 80,
    "wss": 443,
}


def _parse_endpoint_url(raw_url: Any) -> tuple[str | None, int | None]:
    if raw_url is None or not (
        isinstance(raw_url, str) or hasattr(raw_url, "host")
    ):
        return None, None
    try:
        parsed = urllib.parse.urlparse(str(raw_url))
        if parsed.scheme in _DEFAULT_SCHEME_PORTS and parsed.hostname:
            port = safe_int(parsed.port)
            if port == _DEFAULT_SCHEME_PORTS[parsed.scheme]:
                port = None
            return parsed.hostname, port
    except Exception:
        pass
    return None, None


def _extract_mapping_or_attr(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return cast(Mapping[str, Any], obj).get(key)
    return getattr(obj, key, None)


def _resolve_model_endpoint(
    instance: Model,
    *,
    is_async: bool = False,
) -> tuple[str | None, int | None]:
    if is_async:
        effective_client = _get_property_value(instance, "async_client")
        if (
            effective_client is None
            and not hasattr(type(instance), "async_client")
            and "async_client" not in getattr(instance, "__dict__", {})
        ):
            effective_client = _get_property_value(instance, "client")
    else:
        effective_client = _get_property_value(instance, "client")

    if effective_client is not None:
        addr, port = _parse_endpoint_url(
            _extract_client_base_url(effective_client)
        )
        if addr is not None:
            return addr, port

    client_params = _get_property_value(instance, "client_params")
    typed_client_params = (
        cast(Mapping[str, Any], client_params)
        if isinstance(client_params, Mapping)
        else None
    )
    if typed_client_params is not None:
        for key in ("base_url", "azure_endpoint", "host"):
            if key in typed_client_params:
                addr, port = _parse_endpoint_url(typed_client_params[key])
                if addr is not None:
                    return addr, port
        http_options = typed_client_params.get("http_options")
        if http_options is not None:
            addr, port = _parse_endpoint_url(
                _extract_mapping_or_attr(http_options, "base_url")
            )
            if addr is not None:
                return addr, port

    for key in ("base_url", "azure_endpoint", "host"):
        if typed_client_params is not None and key in typed_client_params:
            continue
        raw_url = _get_property_value(instance, key)
        if raw_url:
            addr, port = _parse_endpoint_url(raw_url)
            if addr is not None:
                return addr, port

    http_client = _get_property_value(instance, "http_client")
    if http_client is None and typed_client_params is not None:
        http_client = typed_client_params.get("http_client")
    if http_client is not None:
        return _parse_endpoint_url(_extract_client_base_url(http_client))

    return None, None


def _start_model_inference(
    handler: TelemetryHandler,
    instance: Model,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    wrapped: Callable[..., Any],
    *,
    is_async: bool = False,
) -> tuple[
    InferenceInvocation,
    Message | None,
    MessageData | None,
]:
    """Start an InferenceInvocation for an Agno model response call."""
    messages = cast(
        "Sequence[Message] | None",
        get_argument("messages", wrapped, args, kwargs),
    )
    assistant_message = cast(
        "Message | None",
        get_argument("assistant_message", wrapped, args, kwargs),
    )
    stream_data = cast(
        "MessageData | None",
        get_argument("stream_data", wrapped, args, kwargs),
    )
    tools = cast(
        "Iterable[Any] | str | None",
        get_argument("tools", wrapped, args, kwargs),
    )
    run_response = get_argument("run_response", wrapped, args, kwargs)

    provider = resolve_model_provider(instance)
    request_model = extract_model_id(instance)
    server_address, server_port = _resolve_model_endpoint(
        instance, is_async=is_async
    )

    session_id = extract_session_id(
        instance=instance,
        args=args,
        kwargs=kwargs,
        run_response=run_response,
        wrapped=wrapped,
    )
    invocation = handler.inference(
        provider,
        request_model=request_model,
        server_address=server_address,
        server_port=server_port,
        conversation_id=str(session_id) if session_id is not None else None,
        _attach_to_context=False,
    )

    _apply_request_settings(
        invocation, functools.partial(_get_request_setting, instance)
    )

    if invocation.should_capture_content:
        if tools:
            invocation.tool_definitions = prepare_tool_definitions(tools)
        if messages:
            invocation.input_messages = format_model_input_messages(messages)

    return invocation, assistant_message, stream_data


def _populate_model_response_telemetry(
    invocation: InferenceInvocation,
    assistant_message: Message | None,
    model: Model | None = None,
) -> None:
    """Populate final response telemetry on an InferenceInvocation."""
    provider_data = (
        getattr(assistant_message, "provider_data", None)
        if assistant_message is not None
        else None
    )
    populate_provider_data(invocation, provider_data)

    if assistant_message is not None:
        metrics = assistant_message.metrics
        if has_model_token_usage(metrics):
            record_model_token_usage(invocation, metrics, model=model)

    finish_reasons = extract_model_finish_reasons(assistant_message)
    if finish_reasons:
        invocation.finish_reasons = finish_reasons

    if (
        invocation.should_capture_content
        and assistant_message is not None
        and has_model_output_content(assistant_message)
    ):
        invocation.output_messages = [
            format_model_output_message(
                assistant_message,
                model=model,
            )
        ]


def _model_process_response(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation, assistant_message, _ = _start_model_inference(
            handler, instance, args, kwargs, wrapped=wrapped
        )
        with invocation:
            token = _CURRENT_MODEL_INVOCATION.set((instance, invocation))
            try:
                result = wrapped(*args, **kwargs)
            finally:
                _CURRENT_MODEL_INVOCATION.reset(token)
            _populate_model_response_telemetry(
                invocation,
                assistant_message=assistant_message,
                model=instance,
            )
            return result

    return traced_method


def _model_aprocess_response(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation, assistant_message, _ = _start_model_inference(
            handler, instance, args, kwargs, wrapped=wrapped, is_async=True
        )
        with invocation:
            token = _CURRENT_MODEL_INVOCATION.set((instance, invocation))
            try:
                result = await wrapped(*args, **kwargs)
            finally:
                _CURRENT_MODEL_INVOCATION.reset(token)
            _populate_model_response_telemetry(
                invocation,
                assistant_message=assistant_message,
                model=instance,
            )
            return result

    return cast(Callable[..., Any], traced_method)


def _wrap_model_response_stream(
    handler: TelemetryHandler,
    wrapped: Callable[..., Any],
    instance: Model,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_async: bool,
    wrapper_cls: type[AgnoModelStreamWrapper | AsyncAgnoModelStreamWrapper],
) -> Any:
    assistant_message = cast(
        "Message | None",
        get_argument("assistant_message", wrapped, args, kwargs),
    )
    stream_data = cast(
        "MessageData | None",
        get_argument("stream_data", wrapped, args, kwargs),
    )

    def _start() -> InferenceInvocation:
        invocation, _, _ = _start_model_inference(
            handler,
            instance,
            args,
            kwargs,
            wrapped=wrapped,
            is_async=is_async,
        )
        return invocation

    try:
        stream = wrapped(*args, **kwargs)
    except BaseException as error:
        invocation = _start()
        invocation.fail(error)
        raise

    return wrapper_cls(
        stream,
        start_invocation=_start,
        assistant_message=assistant_message,
        stream_data=stream_data,
        model=instance,
    )


def _model_process_response_stream(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        return _wrap_model_response_stream(
            handler,
            wrapped,
            instance,
            args,
            kwargs,
            is_async=False,
            wrapper_cls=AgnoModelStreamWrapper,
        )

    return traced_method


def _model_populate_stream_data(
    wrapped: Callable[..., Any],
    instance: Model,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    delta = cast(
        "ModelResponse | None",
        args[1] if len(args) > 1 else kwargs.get("model_response_delta"),
    )
    if delta is not None and delta.response_usage is not None:
        record_model_stream_usage(instance, delta.response_usage)
    return wrapped(*args, **kwargs)


def _model_delegate_stream_hook(
    wrapped: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    stream = wrapped(*args, **kwargs)
    register_model_delegate_stream(instance, stream)
    return stream


def _ensure_model_ainvoke_stream_wrapped(model_cls: type[Any]) -> None:
    if model_cls in _CHECKED_MODEL_STREAM_CLASSES:
        return
    with _MODEL_STREAM_PATCH_LOCK:
        if not _is_instrumented or model_cls in _CHECKED_MODEL_STREAM_CLASSES:
            return
        for cls in model_cls.__mro__:
            if cls in _PATCHED_MODEL_STREAM_CLASSES:
                continue
            fn = cls.__dict__.get("ainvoke_stream")
            if fn is None or getattr(fn, "__isabstractmethod__", False):
                continue
            if not hasattr(fn, "__wrapped__"):
                wrap_function_wrapper(
                    cls, "ainvoke_stream", _model_delegate_stream_hook
                )
                _PATCHED_MODEL_STREAM_CLASSES.add(cls)
        _CHECKED_MODEL_STREAM_CLASSES.add(model_cls)


def _model_aprocess_response_stream(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        _ensure_model_ainvoke_stream_wrapped(type(instance))
        return _wrap_model_response_stream(
            handler,
            wrapped,
            instance,
            args,
            kwargs,
            is_async=True,
            wrapper_cls=AsyncAgnoModelStreamWrapper,
        )

    return traced_method


def _model_response_stream() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        _instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        stream = wrapped(*args, **kwargs)
        return AgnoOuterSyncStreamWrapper(stream)

    return traced_method


def _model_aresponse_stream() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        _instance: Model,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        stream = wrapped(*args, **kwargs)
        return AsyncAgnoOuterStreamWrapper(stream)

    return traced_method
