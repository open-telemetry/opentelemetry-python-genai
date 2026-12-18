# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Patching functions for DSPy instrumentation."""

from __future__ import annotations

import inspect
import sys
import urllib.parse
from collections.abc import (
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from wrapt import (
    BoundFunctionWrapper,
    FunctionWrapper,
    ObjectProxy,
    apply_patch,
    resolve_path,
)

from opentelemetry.instrumentation.genai.dspy.utils import (
    SENTINEL_TOOL_NAMES,
    LMRequestProtocol,
    _get_field,
    aggregate_provider_usage,
    apply_usage_to_invocation,
    extract_embedding_dimension,
    extract_input_content,
    extract_lm_input_messages,
    extract_lm_output_messages,
    extract_lm_request_config,
    extract_output_content,
    extract_server_address_and_port,
    is_mapping,
    is_sequence,
    prepare_tool_definitions,
    resolve_embedder_provider_and_model,
    resolve_provider,
    resolve_request_model,
    safe_float,
    safe_int,
    safe_stop_sequences,
)
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    EmbeddingInvocation,
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
)
from opentelemetry.util.genai.types import (
    InputMessage,
    OutputMessage,
    RetrievalDocument,
    TextPart,
)
from opentelemetry.util.genai.utils import (
    bind_arguments,
    get_argument,
    object_to_any_value,
)

_REACT_MODULE = "dspy.predict.react"
_REACT_CLASS = "ReAct"

_REACT_V2_MODULE = "dspy.predict.react_v2"
_REACT_V2_CLASS = "ReActV2"

_EMBEDDINGS_MODULE = "dspy.retrievers.embeddings"
_EMBEDDINGS_WITH_SCORES_CLASS = "EmbeddingsWithScores"

_EMBEDDING_MODULE = "dspy.clients.embedding"
_COMPUTE_EMBEDDINGS = "_compute_embeddings"
_ACOMPUTE_EMBEDDINGS = "_acompute_embeddings"
_CACHED_COMPUTE_EMBEDDINGS = "_cached_compute_embeddings"
_CACHED_ACOMPUTE_EMBEDDINGS = "_cached_acompute_embeddings"
_RESPONSE_EMBEDDINGS = "_response_embeddings"
_GET_LITELLM = "_get_litellm"
_ORIG_EMBEDDING_ATTR = "_otel_orig_cached_embedding_fn"

_LM_EXECUTION_MODULE = "dspy.clients.execution"
_LM_LEGACY_SYNC_COMPLETIONS: tuple[str, ...] = (
    "litellm_completion",
    "litellm_text_completion",
    "litellm_responses_completion",
)
_LM_LEGACY_ASYNC_COMPLETIONS: tuple[str, ...] = (
    "alitellm_completion",
    "alitellm_text_completion",
    "alitellm_responses_completion",
)


@dataclass(slots=True)
class _LMHistoryMetadata:
    response: Any = None
    usage: Any = None
    model: str | None = None
    response_model: str | None = None


@dataclass(slots=True)
class _DeferredLMInvocation:
    handler: TelemetryHandler
    instance: LM
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    wrapped: Callable[..., Any]
    stack: ExitStack
    request_inherits_defaults: bool = True
    invocation: InferenceInvocation | None = None

    def ensure_started(self) -> InferenceInvocation:
        if self.invocation is None:
            invocation = _start_lm_invocation(
                self.handler,
                self.instance,
                self.args,
                self.kwargs,
                self.wrapped,
                request_inherits_defaults=self.request_inherits_defaults,
            )
            self.stack.enter_context(invocation)
            self.invocation = invocation
        return self.invocation


_lm_execution_finalize_patched: bool = False
_lm_execution_engine_patched: bool = False
_lm_legacy_patched_completions: tuple[str, ...] = ()

_in_retrieval_invocation: ContextVar[bool] = ContextVar(
    "_in_retrieval_invocation", default=False
)
_active_embedding_invocation: ContextVar[EmbeddingInvocation | None] = (
    ContextVar("_active_embedding_invocation", default=None)
)
_async_embedder_fallback_pending: ContextVar[bool] = ContextVar(
    "_async_embedder_fallback_pending", default=False
)
_current_lm_history_entry: ContextVar[_LMHistoryMetadata | None] = ContextVar(
    "_current_lm_history_entry", default=None
)
_pending_lm_invocation: ContextVar[_DeferredLMInvocation | None] = ContextVar(
    "_pending_lm_invocation", default=None
)

if TYPE_CHECKING:
    from dspy.adapters.types.tool import Tool
    from dspy.clients.lm import LM
    from dspy.dsp.colbertv2 import ColBERTv2
    from dspy.primitives.module import Module
    from dspy.primitives.prediction import Prediction
    from dspy.retrievers.embeddings import Embeddings
    from dspy.retrievers.retrieve import Retrieve

    _RetrieverInstance = Retrieve | ColBERTv2 | Embeddings
    _AgentNameFn = Callable[[Module], str]
    _FinishReasonFn = Callable[[Prediction], str | None]
    _BoundFunctionWrapper = BoundFunctionWrapper[Any, Any]
    _FunctionWrapper = FunctionWrapper[Any, Any]
    _ObjectProxy = ObjectProxy[Any]
else:
    _BoundFunctionWrapper = BoundFunctionWrapper
    _FunctionWrapper = FunctionWrapper
    _ObjectProxy = ObjectProxy


class _CopyableBoundFunctionWrapper(_BoundFunctionWrapper):
    """BoundFunctionWrapper that supports copy and deepcopy."""

    def __init__(
        self,
        wrapped: Any,
        instance: Any = None,
        wrapper: Any = None,
        enabled: Any = None,
        binding: str = "callable",
        parent: Any = None,
        owner: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        init_args: tuple[Any, ...] = (
            wrapped,
            instance,
            wrapper,
            enabled,
            binding,
            parent,
            owner,
            *args,
        )
        super().__init__(*init_args, **kwargs)

    def __copy__(self) -> _CopyableBoundFunctionWrapper:
        return _CopyableBoundFunctionWrapper(
            self.__wrapped__,
            self._self_instance,
            self._self_wrapper,
            self._self_enabled,
            self._self_binding,
            self._self_parent,
            self._self_owner,
        )

    def __deepcopy__(self, memo: dict[Any, Any]) -> Any:
        if self._self_instance is not None:
            copied_instance: Any = deepcopy(self._self_instance, memo)
            attr_name: str | None = getattr(self, "__name__", None)
            if attr_name and hasattr(copied_instance, attr_name):
                return getattr(copied_instance, attr_name)
            return _CopyableBoundFunctionWrapper(
                deepcopy(self.__wrapped__, memo),
                copied_instance,
                self._self_wrapper,
                self._self_enabled,
                self._self_binding,
                self._self_parent,
                self._self_owner,
            )
        return _CopyableBoundFunctionWrapper(
            deepcopy(self.__wrapped__, memo),
            None,
            self._self_wrapper,
            self._self_enabled,
            self._self_binding,
            self._self_parent,
            self._self_owner,
        )


class _CopyableFunctionWrapper(_FunctionWrapper):
    """FunctionWrapper that supports copy and deepcopy."""

    __bound_function_wrapper__ = _CopyableBoundFunctionWrapper

    def __copy__(self) -> _CopyableFunctionWrapper:
        wrapped: Any = self.__wrapped__
        wrapper: Any = self._self_wrapper
        return _CopyableFunctionWrapper(
            copy(wrapped),
            wrapper,
            self._self_enabled,
        )

    def __deepcopy__(self, memo: dict[Any, Any]) -> _CopyableFunctionWrapper:
        wrapped: Any = self.__wrapped__
        wrapper: Any = self._self_wrapper
        return _CopyableFunctionWrapper(
            deepcopy(wrapped, memo),
            wrapper,
            self._self_enabled,
        )


def _wrap_function(
    target: Any,
    name: str,
    wrapper: Callable[..., Any],
) -> None:
    """Wrap a target attribute with _CopyableFunctionWrapper.

    Resolves target if given as a module name string, traverses dotted attribute
    paths to find the owning object, and applies the wrapper.
    """
    if isinstance(target, str):
        target = import_module(target)

    parent, attribute, original = resolve_path(target, name)
    wrapped = _CopyableFunctionWrapper(original, wrapper)
    apply_patch(parent, attribute, wrapped)


def patch_dspy(handler: TelemetryHandler) -> None:
    """Apply patches to DSPy Tool, ReAct, and Retrieve classes."""
    import dspy

    tool_module = dspy.Tool.__module__
    tool_name = dspy.Tool.__name__
    _wrap_function(
        tool_module,
        f"{tool_name}.__call__",
        _tool_call(handler),
    )
    _wrap_function(
        tool_module,
        f"{tool_name}.acall",
        _tool_acall(handler),
    )

    retrieve_module = dspy.Retrieve.__module__
    retrieve_name = dspy.Retrieve.__name__
    _wrap_function(
        retrieve_module,
        f"{retrieve_name}.__call__",
        _retrieve_forward(handler),
    )
    _wrap_function(
        retrieve_module,
        f"{retrieve_name}.forward",
        _retrieve_forward(handler),
    )

    if hasattr(dspy, "ColBERTv2"):
        colbert_module = dspy.ColBERTv2.__module__
        colbert_name = dspy.ColBERTv2.__name__
        _wrap_function(
            colbert_module,
            f"{colbert_name}.__call__",
            _retrieve_forward(handler),
        )

    if hasattr(dspy, "Embeddings"):
        emb_module = dspy.Embeddings.__module__
        emb_name = dspy.Embeddings.__name__
        _wrap_function(
            emb_module,
            f"{emb_name}.__call__",
            _retrieve_forward(handler),
        )
        _wrap_function(
            emb_module,
            f"{emb_name}.forward",
            _retrieve_forward(handler),
        )

    try:
        import_module(_EMBEDDINGS_MODULE)
        _wrap_function(
            _EMBEDDINGS_MODULE,
            f"{_EMBEDDINGS_WITH_SCORES_CLASS}.forward",
            _retrieve_forward(handler),
        )
    except (ImportError, AttributeError):
        pass

    react_cls = getattr(import_module(_REACT_MODULE), _REACT_CLASS, None)
    react_finish_reason: _FinishReasonFn = (
        _react_v2_finish_reason
        if isinstance(react_cls, type)
        and hasattr(react_cls, "_make_submit_tool")
        else _react_finish_reason
    )
    react_v2_cls = getattr(
        sys.modules.get(_REACT_V2_MODULE), _REACT_V2_CLASS, None
    )
    react_v2_type = react_v2_cls if isinstance(react_v2_cls, type) else None

    _wrap_function(
        _REACT_MODULE,
        f"{_REACT_CLASS}.forward",
        _react_forward(
            handler,
            _react_agent_name(react_v2_type),
            react_finish_reason,
        ),
    )
    _wrap_function(
        _REACT_MODULE,
        f"{_REACT_CLASS}.aforward",
        _react_aforward(
            handler,
            _react_agent_name(react_v2_type),
            react_finish_reason,
        ),
    )

    # DSPy 3.5 makes ReActV2 a thin subclass of ReAct without its own forward;
    # only patch ReActV2 directly when it defines its own methods to avoid double spans.
    if react_v2_type is not None:
        if "forward" in react_v2_type.__dict__:
            _wrap_function(
                _REACT_V2_MODULE,
                f"{_REACT_V2_CLASS}.forward",
                _react_forward(
                    handler,
                    lambda _instance: "dspy.ReActV2",
                    _react_v2_finish_reason,
                ),
            )
        if "aforward" in react_v2_type.__dict__:
            _wrap_function(
                _REACT_V2_MODULE,
                f"{_REACT_V2_CLASS}.aforward",
                _react_aforward(
                    handler,
                    lambda _instance: "dspy.ReActV2",
                    _react_v2_finish_reason,
                ),
            )

    try:
        embedding_mod = import_module(_EMBEDDING_MODULE)
        if hasattr(embedding_mod, _COMPUTE_EMBEDDINGS):
            _wrap_function(
                _EMBEDDING_MODULE,
                _COMPUTE_EMBEDDINGS,
                _embedder_compute_embeddings(handler),
            )
            _wrap_function(
                _EMBEDDING_MODULE,
                _ACOMPUTE_EMBEDDINGS,
                _embedder_acompute_embeddings(handler),
            )
            if hasattr(embedding_mod, _GET_LITELLM):
                _wrap_function(
                    _EMBEDDING_MODULE,
                    _GET_LITELLM,
                    _wrap_get_litellm(),
                )
        elif hasattr(embedding_mod, _CACHED_COMPUTE_EMBEDDINGS):
            _wrap_cached_embedding_fn(
                embedding_mod,
                _CACHED_COMPUTE_EMBEDDINGS,
                _embedder_compute_embeddings(handler),
            )
            _wrap_cached_embedding_fn(
                embedding_mod,
                _CACHED_ACOMPUTE_EMBEDDINGS,
                _embedder_acompute_embeddings(
                    handler, delegates_non_str_to_sync=True
                ),
            )
            if hasattr(embedding_mod, _RESPONSE_EMBEDDINGS):
                _wrap_function(
                    _EMBEDDING_MODULE,
                    _RESPONSE_EMBEDDINGS,
                    _wrap_response_embeddings(),
                )
    except (ImportError, AttributeError):
        pass

    if hasattr(dspy, "LM"):
        global _lm_execution_finalize_patched
        global _lm_execution_engine_patched, _lm_legacy_patched_completions
        _lm_execution_finalize_patched = False
        _lm_execution_engine_patched = False
        _lm_legacy_patched_completions = ()

        lm_module = dspy.LM.__module__
        lm_name = dspy.LM.__name__
        request_inherits_defaults = hasattr(dspy.LM, "forward")
        _wrap_function(
            lm_module,
            f"{lm_name}.__call__",
            _lm_call(
                handler, request_inherits_defaults=request_inherits_defaults
            ),
        )
        _wrap_function(
            lm_module,
            f"{lm_name}.acall",
            _lm_acall(
                handler, request_inherits_defaults=request_inherits_defaults
            ),
        )
        if hasattr(dspy.LM, "update_history"):
            _wrap_function(
                lm_module,
                f"{lm_name}.update_history",
                _lm_update_history(),
            )
        if hasattr(dspy.LM, "_process_lm_response"):
            _wrap_function(
                lm_module,
                f"{lm_name}._process_lm_response",
                _lm_process_response(),
            )
        try:
            execution_mod = import_module(_LM_EXECUTION_MODULE)
            if hasattr(execution_mod, "finalize"):
                _wrap_function(
                    _LM_EXECUTION_MODULE,
                    "finalize",
                    _lm_finalize(),
                )
                _lm_execution_finalize_patched = True
            if hasattr(execution_mod, "_engine"):
                _wrap_function(
                    _LM_EXECUTION_MODULE,
                    "_engine",
                    _lm_start_deferred(),
                )
                _lm_execution_engine_patched = True
        except (ImportError, AttributeError):
            pass

        if not _lm_execution_engine_patched:
            lm_mod = import_module(lm_module)
            patched_names: list[str] = []
            for fn_name in _LM_LEGACY_SYNC_COMPLETIONS:
                if hasattr(lm_mod, fn_name):
                    _wrap_function(lm_module, fn_name, _lm_start_deferred())
                    patched_names.append(fn_name)
            for fn_name in _LM_LEGACY_ASYNC_COMPLETIONS:
                if hasattr(lm_mod, fn_name):
                    _wrap_function(lm_module, fn_name, _lm_astart_deferred())
                    patched_names.append(fn_name)
            _lm_legacy_patched_completions = tuple(patched_names)


def unpatch_dspy() -> None:
    """Remove patches from DSPy classes."""
    global _lm_execution_finalize_patched
    global _lm_execution_engine_patched, _lm_legacy_patched_completions
    import dspy
    import dspy.predict.react

    unwrap(dspy.Tool, "__call__")
    unwrap(dspy.Tool, "acall")

    unwrap(dspy.Retrieve, "__call__")
    unwrap(dspy.Retrieve, "forward")

    if hasattr(dspy, "ColBERTv2"):
        unwrap(dspy.ColBERTv2, "__call__")

    if hasattr(dspy, "Embeddings"):
        unwrap(dspy.Embeddings, "__call__")
        unwrap(dspy.Embeddings, "forward")

    embeddings_with_scores_cls = getattr(
        sys.modules.get(_EMBEDDINGS_MODULE),
        _EMBEDDINGS_WITH_SCORES_CLASS,
        None,
    )
    if embeddings_with_scores_cls is not None:
        unwrap(embeddings_with_scores_cls, "forward")

    unwrap(dspy.predict.react.ReAct, "forward")
    unwrap(dspy.predict.react.ReAct, "aforward")

    react_v2_cls = getattr(
        sys.modules.get(_REACT_V2_MODULE), _REACT_V2_CLASS, None
    )
    if isinstance(react_v2_cls, type):
        if "forward" in react_v2_cls.__dict__:
            unwrap(react_v2_cls, "forward")
        if "aforward" in react_v2_cls.__dict__:
            unwrap(react_v2_cls, "aforward")

    embedding_mod = sys.modules.get(_EMBEDDING_MODULE)
    if embedding_mod is not None:
        if hasattr(embedding_mod, _COMPUTE_EMBEDDINGS):
            unwrap(embedding_mod, _COMPUTE_EMBEDDINGS)
            unwrap(embedding_mod, _ACOMPUTE_EMBEDDINGS)
            if hasattr(embedding_mod, _GET_LITELLM):
                unwrap(embedding_mod, _GET_LITELLM)
        else:
            _unwrap_cached_embedding_fn(
                embedding_mod, _CACHED_COMPUTE_EMBEDDINGS
            )
            _unwrap_cached_embedding_fn(
                embedding_mod, _CACHED_ACOMPUTE_EMBEDDINGS
            )
            if hasattr(embedding_mod, _RESPONSE_EMBEDDINGS):
                unwrap(embedding_mod, _RESPONSE_EMBEDDINGS)
    if hasattr(dspy, "LM"):
        unwrap(dspy.LM, "__call__")
        unwrap(dspy.LM, "acall")
        if hasattr(dspy.LM, "update_history"):
            unwrap(dspy.LM, "update_history")
        if hasattr(dspy.LM, "_process_lm_response"):
            unwrap(dspy.LM, "_process_lm_response")
        dspy_execution = sys.modules.get(_LM_EXECUTION_MODULE)
        if dspy_execution is not None:
            if _lm_execution_finalize_patched and hasattr(
                dspy_execution, "finalize"
            ):
                unwrap(dspy_execution, "finalize")
            if _lm_execution_engine_patched and hasattr(
                dspy_execution, "_engine"
            ):
                unwrap(dspy_execution, "_engine")
        lm_mod = sys.modules.get(dspy.LM.__module__)
        if lm_mod is not None and _lm_legacy_patched_completions:
            for fn_name in _lm_legacy_patched_completions:
                if hasattr(lm_mod, fn_name):
                    unwrap(lm_mod, fn_name)
    _lm_execution_finalize_patched = False
    _lm_execution_engine_patched = False
    _lm_legacy_patched_completions = ()


def _find_lm_request(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> LMRequestProtocol | None:
    for candidate in (
        kwargs.get("request"),
        args[0] if args else None,
        kwargs.get("prompt"),
    ):
        if isinstance(candidate, LMRequestProtocol):
            return candidate
    return None


def _start_lm_invocation(
    handler: TelemetryHandler,
    instance: LM,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    wrapped: Callable[..., Any],
    *,
    request_inherits_defaults: bool = True,
) -> InferenceInvocation:
    req_obj = _find_lm_request(args, kwargs)

    req_model = req_obj.model if req_obj is not None else None
    provider = resolve_provider(instance, model=req_model)
    request_model = resolve_request_model(instance, model=req_model)

    invocation = handler.inference(
        provider=provider,
        request_model=request_model,
        _attach_to_context=False,
    )

    req_config = extract_lm_request_config(req_obj)
    if req_obj is not None and not request_inherits_defaults:
        merged_kwargs: dict[str, Any] = {**req_config, **kwargs}
    else:
        merged_kwargs = {
            **getattr(instance, "kwargs", {}),
            **req_config,
            **kwargs,
        }

    invocation.temperature = safe_float(merged_kwargs.get("temperature"))
    invocation.max_tokens = safe_int(merged_kwargs.get("max_tokens"))
    invocation.top_p = safe_float(
        merged_kwargs.get("top_p")
        if merged_kwargs.get("top_p") is not None
        else merged_kwargs.get("p")
    )
    invocation.frequency_penalty = safe_float(
        merged_kwargs.get("frequency_penalty")
    )
    invocation.presence_penalty = safe_float(
        merged_kwargs.get("presence_penalty")
    )
    invocation.seed = safe_int(merged_kwargs.get("seed"))

    invocation.stop_sequences = safe_stop_sequences(merged_kwargs.get("stop"))

    choice_count = safe_int(merged_kwargs.get("n"))
    if choice_count is not None and choice_count != 1:
        invocation.request_choice_count = choice_count

    if handler.should_capture_content():
        bound = bind_arguments(wrapped, args, kwargs)
        if req_obj is not None:
            bound["request"] = req_obj
        invocation.input_messages = extract_lm_input_messages(bound)

    return invocation


def _lm_update_history() -> Callable[..., Any]:
    """Capture the history entry in context to isolate concurrent calls from shared instance.history."""

    def traced_method(
        wrapped: Callable[..., Any],
        instance: LM,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        entry = get_argument("entry", wrapped, args, kwargs)
        if entry is not None:
            _current_lm_history_entry.set(
                _LMHistoryMetadata(
                    response=_get_field(entry, "response"),
                    usage=_get_field(entry, "usage"),
                    model=_get_field(entry, "model"),
                    response_model=_get_field(entry, "response_model"),
                )
            )
        return wrapped(*args, **kwargs)

    return traced_method


def _lm_process_response() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: LM,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        response = get_argument("response", wrapped, args, kwargs)
        if response is not None:
            _current_lm_history_entry.set(
                _LMHistoryMetadata(
                    response=response,
                    usage=getattr(response, "usage", None),
                    model=getattr(instance, "model", None),
                    response_model=getattr(response, "model", None),
                )
            )
        return wrapped(*args, **kwargs)

    return traced_method


def _lm_finalize() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        lm = get_argument("lm", wrapped, args, kwargs)
        result = get_argument("result", wrapped, args, kwargs)
        if result is not None:
            raw = getattr(result, "raw", None)
            responses = getattr(result, "responses", None)
            _current_lm_history_entry.set(
                _LMHistoryMetadata(
                    response=raw if raw is not None else responses,
                    usage=getattr(result, "usage", None),
                    model=getattr(lm, "model", None),
                    response_model=getattr(result, "response_model", None),
                )
            )
        return wrapped(*args, **kwargs)

    return traced_method


@runtime_checkable
class _ProviderDataResponse(Protocol):
    """Structural protocol for DSPy 3.4+ responses carrying raw provider metadata."""

    @property
    def provider_data(self) -> object: ...


def _extract_provider_usage(
    response: _ProviderDataResponse,
) -> Mapping[str, object] | None:
    provider_data = response.provider_data
    if not is_mapping(provider_data):
        return None
    raw_usage = provider_data.get("usage")
    return raw_usage if is_mapping(raw_usage) else None


def _extract_response_id(response: object) -> str | None:
    resp_id = _get_field(response, "response_id") or _get_field(response, "id")
    if resp_id:
        return str(resp_id)
    provider_data = _get_field(response, "provider_data")
    if is_mapping(provider_data):
        raw_id = provider_data.get("id")
        if raw_id:
            return str(raw_id)
    return None


def _has_usage_tokens(usage: object) -> bool:
    return (
        _get_field(usage, "input_tokens") is not None
        or _get_field(usage, "prompt_tokens") is not None
        or _get_field(usage, "output_tokens") is not None
        or _get_field(usage, "completion_tokens") is not None
    )


def _extract_provider_usages(
    responses: Sequence[object],
) -> Mapping[str, object] | None:
    raw_usages: list[Mapping[str, object]] = []
    for response in responses:
        usage = getattr(response, "usage", None)
        if not _has_usage_tokens(usage) or not isinstance(
            response, _ProviderDataResponse
        ):
            continue
        raw_usage = _extract_provider_usage(response)
        if raw_usage is not None:
            raw_usages.append(raw_usage)
    return aggregate_provider_usage(raw_usages)


def _set_lm_invocation_response(
    handler: TelemetryHandler,
    invocation: InferenceInvocation,
    result: object,
    history_entry: _LMHistoryMetadata | None = None,
) -> None:
    invocation.finish_reasons = []
    finish_reasons = invocation.finish_reasons
    assert finish_reasons is not None

    if not isinstance(result, list):
        model = getattr(result, "model", None)
        if model:
            invocation.response_model_name = str(model)
        resp_id = _extract_response_id(result)
        if resp_id:
            invocation.response_id = resp_id

        provider_usage = (
            _extract_provider_usage(result)
            if isinstance(result, _ProviderDataResponse)
            else None
        )
        if history_entry is not None and history_entry.usage is not None:
            apply_usage_to_invocation(
                invocation,
                history_entry.usage,
                provider_usage=provider_usage,
            )
        else:
            usage_as_dict = getattr(result, "usage_as_dict", None)
            if callable(usage_as_dict):
                usage_dict = usage_as_dict()
                if isinstance(usage_dict, Mapping):
                    apply_usage_to_invocation(
                        invocation,
                        cast(Mapping[str, Any], usage_dict),
                        provider_usage=provider_usage,
                    )
            elif hasattr(result, "usage"):
                apply_usage_to_invocation(
                    invocation,
                    getattr(result, "usage"),
                    provider_usage=provider_usage,
                )

        outputs = getattr(result, "outputs", None)
        if isinstance(outputs, Sequence):
            for out in cast(Sequence[object], outputs):
                if (fr := getattr(out, "finish_reason", None)) is not None:
                    finish_reasons.append(str(fr))
        elif (fr := getattr(result, "finish_reason", None)) is not None:
            finish_reasons.append(str(fr))

        if handler.should_capture_content():
            invocation.output_messages = extract_lm_output_messages(
                result, finish_reasons=invocation.finish_reasons
            )
        return

    # DSPy 3.x LM calls return a legacy list by default unless experimental=True
    # or an LMRequest is used. Only use the history_entry captured for this
    # invocation; never fall back to shared instance.history.
    entry = history_entry
    if entry is not None:
        resp_model = entry.response_model or entry.model
        if resp_model:
            invocation.response_model_name = str(resp_model)

        resp_obj: object = entry.response
        resp_seq: Sequence[object] | None = (
            resp_obj
            if is_sequence(resp_obj) and not is_mapping(resp_obj)
            else None
        )
        provider_usage = None
        if resp_seq is not None:
            provider_usage = _extract_provider_usages(resp_seq)
        elif isinstance(resp_obj, _ProviderDataResponse):
            provider_usage = _extract_provider_usage(resp_obj)

        if entry.usage is not None:
            apply_usage_to_invocation(
                invocation, entry.usage, provider_usage=provider_usage
            )

        if resp_seq is not None:
            if resp_seq:
                resp_id = _extract_response_id(resp_seq[0])
                if resp_id:
                    invocation.response_id = resp_id
            for r in resp_seq:
                fr = _get_field(r, "finish_reason")
                if fr is None:
                    choices = _get_field(r, "choices")
                    if isinstance(choices, Sequence) and choices:
                        fr = _get_field(
                            cast(Sequence[object], choices)[0],
                            "finish_reason",
                        )
                if fr is not None:
                    finish_reasons.append(str(fr))
        elif resp_obj is not None:
            resp_id = _extract_response_id(resp_obj)
            if resp_id:
                invocation.response_id = resp_id

            choices = _get_field(resp_obj, "choices")
            if isinstance(choices, Sequence) and choices:
                for choice in cast(Sequence[object], choices):
                    fr = _get_field(choice, "finish_reason")
                    if fr is not None:
                        finish_reasons.append(str(fr))
            elif (fr := _get_field(resp_obj, "finish_reason")) is not None:
                finish_reasons.append(str(fr))
            else:
                outputs = _get_field(resp_obj, "outputs")
                if isinstance(outputs, Sequence) and outputs:
                    for out in cast(Sequence[object], outputs):
                        fr = _get_field(out, "finish_reason")
                        if fr is not None:
                            finish_reasons.append(str(fr))

    if handler.should_capture_content():
        invocation.output_messages = extract_lm_output_messages(
            cast(Sequence[object], result),
            finish_reasons=invocation.finish_reasons,
        )


def _lm_start_deferred() -> Callable[..., Any]:
    # Wraps post-cache hooks (_engine on DSPy 3.4+, litellm_*completion on 3.3)
    # so cache hits return without starting a span.
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        pending = _pending_lm_invocation.get()
        if pending is not None:
            pending.ensure_started()
        return wrapped(*args, **kwargs)

    return traced_method


def _lm_astart_deferred() -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        pending = _pending_lm_invocation.get()
        if pending is not None:
            pending.ensure_started()
        return await wrapped(*args, **kwargs)

    return traced_method


def _extract_cache_enabled(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        enabled = cast(Mapping[str, object], value).get("enabled")
        return bool(enabled) if enabled is not None else None
    enabled = getattr(value, "enabled", None)
    if enabled is not None:
        return bool(enabled)
    return None


def _resolve_lm_cache_enabled(
    instance: LM,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> bool:
    if _lm_execution_engine_patched:
        if not getattr(instance, "_cache_responses", True):
            return False
        if "cache" in kwargs:
            return bool(kwargs["cache"])
        return bool(instance.cache)

    req_obj = _find_lm_request(args, kwargs)
    if "cache" in kwargs:
        cache_arg = kwargs["cache"]
        override = _extract_cache_enabled(cache_arg)
        if req_obj is not None:
            return override if override is not None else bool(instance.cache)
        return override if override is not None else bool(cache_arg)

    if req_obj is not None:
        req_config = getattr(req_obj, "config", None)
        req_cache = getattr(req_config, "cache", None)
        req_cache_enabled = _extract_cache_enabled(req_cache)
        if req_cache_enabled is not None:
            return req_cache_enabled

    return bool(instance.cache)


def _is_dspy_cache_active() -> bool:
    import dspy
    from dspy.clients.cache import Cache

    cache: object = getattr(dspy, "cache", None)
    if cache is None:
        return False
    cache_dict: object = getattr(cache, "__dict__", None)
    has_instance_get = isinstance(cache_dict, dict) and "get" in cache_dict
    if not has_instance_get and getattr(type(cache), "get", None) is Cache.get:
        return bool(
            getattr(cache, "enable_memory_cache", False)
            or getattr(cache, "enable_disk_cache", False)
        )
    return callable(getattr(cache, "get", None))


def _can_defer_lm_invocation(
    instance: LM,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    wrapped: Callable[..., Any],
    *,
    asynchronous: bool,
) -> bool:
    if not _lm_execution_engine_patched and not _lm_legacy_patched_completions:
        return False
    if not str(getattr(wrapped, "__module__", "")).startswith("dspy."):
        return False
    if not _resolve_lm_cache_enabled(instance, args, kwargs):
        return False
    if not _is_dspy_cache_active():
        return False
    import dspy

    method_name = "aforward" if asynchronous else "forward"
    return method_name not in vars(instance) and getattr(
        type(instance), method_name, None
    ) is getattr(dspy.LM, method_name, None)


def _finalize_lm_invocation(
    handler: TelemetryHandler,
    pending: _DeferredLMInvocation,
    result: object,
) -> None:
    if pending.invocation is not None:
        _set_lm_invocation_response(
            handler,
            pending.invocation,
            result,
            history_entry=_current_lm_history_entry.get(),
        )


@contextmanager
def _lm_invocation_scope(
    handler: TelemetryHandler,
    instance: LM,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    wrapped: Callable[..., Any],
    *,
    asynchronous: bool,
    request_inherits_defaults: bool = True,
) -> Iterator[_DeferredLMInvocation]:
    with ExitStack() as stack:
        pending = _DeferredLMInvocation(
            handler=handler,
            instance=instance,
            args=args,
            kwargs=kwargs,
            wrapped=wrapped,
            stack=stack,
            request_inherits_defaults=request_inherits_defaults,
        )
        pending_token = _pending_lm_invocation.set(pending)
        # Isolate per-call history metadata from concurrent calls on the shared LM instance.
        history_token = _current_lm_history_entry.set(None)
        try:
            if not _can_defer_lm_invocation(
                instance, args, kwargs, wrapped, asynchronous=asynchronous
            ):
                pending.ensure_started()
            yield pending
        finally:
            _current_lm_history_entry.reset(history_token)
            _pending_lm_invocation.reset(pending_token)


def _lm_call(
    handler: TelemetryHandler,
    *,
    request_inherits_defaults: bool = True,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: LM,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _lm_invocation_scope(
            handler,
            instance,
            args,
            kwargs,
            wrapped,
            asynchronous=False,
            request_inherits_defaults=request_inherits_defaults,
        ) as pending:
            result = wrapped(*args, **kwargs)
            _finalize_lm_invocation(handler, pending, result)
            return result

    return traced_method


def _lm_acall(
    handler: TelemetryHandler,
    *,
    request_inherits_defaults: bool = True,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: LM,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        with _lm_invocation_scope(
            handler,
            instance,
            args,
            kwargs,
            wrapped,
            asynchronous=True,
            request_inherits_defaults=request_inherits_defaults,
        ) as pending:
            result = await wrapped(*args, **kwargs)
            _finalize_lm_invocation(handler, pending, result)
            return result

    return traced_method


def _extract_tool_arguments(
    instance: Tool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    func: Any = getattr(instance, "func", None)
    if func is not None and callable(func):
        bound = bind_arguments(func, args, kwargs, apply_defaults=True)
        if args and bound == kwargs:
            return None
        return bound

    if kwargs and not args:
        return dict(kwargs)
    return None


def _get_tool_name(instance: Tool) -> str:
    tool_name: Any = getattr(instance, "name", None)
    if not tool_name:
        func: Any = getattr(instance, "func", None)
        tool_name = getattr(func, "__name__", None)
    return str(tool_name) if tool_name else "tool"


def _start_tool_invocation(
    handler: TelemetryHandler,
    instance: Tool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> ToolInvocation:
    tool_name = _get_tool_name(instance)

    tool_desc: Any = getattr(instance, "desc", None) or getattr(
        instance, "description", None
    )

    invocation = handler.tool(
        name=tool_name,
        tool_type="function",
        _attach_to_context=False,
    )
    if tool_desc is not None:
        invocation.tool_description = str(tool_desc)
    if handler.should_capture_content():
        invocation.arguments = object_to_any_value(
            _extract_tool_arguments(instance, args, kwargs)
        )
    return invocation


def _tool_call(handler: TelemetryHandler) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Tool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _get_tool_name(instance) in SENTINEL_TOOL_NAMES:
            return wrapped(*args, **kwargs)

        invocation = _start_tool_invocation(handler, instance, args, kwargs)
        with invocation:
            result = wrapped(*args, **kwargs)
            if handler.should_capture_content():
                invocation.tool_result = object_to_any_value(result)
            return result

    return traced_method


def _tool_acall(handler: TelemetryHandler) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Tool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _get_tool_name(instance) in SENTINEL_TOOL_NAMES:
            return await wrapped(*args, **kwargs)

        invocation = _start_tool_invocation(handler, instance, args, kwargs)
        with invocation:
            result = await wrapped(*args, **kwargs)
            if handler.should_capture_content():
                invocation.tool_result = object_to_any_value(result)
            return result

    return traced_method


def _extract_agent_inputs(
    wrapped: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Mapping[str, object]:
    bound = bind_arguments(wrapped, args, kwargs)
    input_args = bound.get("input_args")
    if isinstance(input_args, Mapping):
        return {
            **{k: v for k, v in bound.items() if k != "input_args"},
            **cast(Mapping[str, object], input_args),
        }
    return bound


def _start_agent_invocation(
    handler: TelemetryHandler,
    instance: Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    agent_name: str,
    wrapped: Callable[..., Any],
) -> LocalAgentInvocation:
    invocation = handler.invoke_local_agent(
        agent_name=agent_name, _attach_to_context=False
    )
    if handler.should_capture_content():
        agent_inputs = _extract_agent_inputs(wrapped, args, kwargs)
        if agent_inputs:
            content_str = extract_input_content(agent_inputs)
            invocation.input_messages = [
                InputMessage(
                    role="user", parts=[TextPart(content=content_str)]
                )
            ]

    tools: Any = getattr(instance, "tools", None)
    invocation.tool_definitions = prepare_tool_definitions(tools)
    return invocation


def _react_agent_name(react_v2_cls: type | None) -> _AgentNameFn:
    def resolve(instance: Module) -> str:
        if react_v2_cls is not None and isinstance(instance, react_v2_cls):
            return "dspy.ReActV2"
        return "dspy.ReAct"

    return resolve


def _react_finish_reason(result: Prediction) -> str:
    trajectory: Mapping[str, object] | None = getattr(
        result, "trajectory", None
    )
    if isinstance(trajectory, Mapping):
        tool_names = [
            value
            for key, value in trajectory.items()
            if key.startswith("tool_name_")
        ]
        if tool_names and tool_names[-1] == "finish":
            return "stop"
    return "error"


def _react_v2_finish_reason(result: Prediction) -> str | None:
    termination_reason: object = getattr(result, "termination_reason", None)
    if termination_reason == "submit":
        return "stop"
    if termination_reason in ("forced_submit", "parse_error"):
        return "error"
    return termination_reason if isinstance(termination_reason, str) else None


def _set_agent_invocation_output(
    handler: TelemetryHandler,
    invocation: LocalAgentInvocation,
    instance: Module,
    result: Prediction | None,
    finish_reason: str | None,
) -> None:
    if finish_reason is not None:
        invocation.finish_reasons = [finish_reason]
    if not handler.should_capture_content():
        return
    signature: Any = getattr(instance, "signature", None)
    output_str = extract_output_content(result, signature)
    invocation.output_messages = [
        OutputMessage(
            role="assistant",
            parts=[TextPart(content=output_str)],
        )
    ]


def _react_forward(
    handler: TelemetryHandler,
    agent_name: _AgentNameFn,
    finish_reason: _FinishReasonFn,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation = _start_agent_invocation(
            handler, instance, args, kwargs, agent_name(instance), wrapped
        )
        with invocation:
            result = wrapped(*args, **kwargs)
            _set_agent_invocation_output(
                handler, invocation, instance, result, finish_reason(result)
            )
            return result

    return traced_method


def _react_aforward(
    handler: TelemetryHandler,
    agent_name: _AgentNameFn,
    finish_reason: _FinishReasonFn,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        invocation = _start_agent_invocation(
            handler, instance, args, kwargs, agent_name(instance), wrapped
        )
        with invocation:
            result = await wrapped(*args, **kwargs)
            _set_agent_invocation_output(
                handler, invocation, instance, result, finish_reason(result)
            )
            return result

    return traced_method


def _extract_retrieval_query(
    bound: Mapping[str, object],
) -> str | None:
    val = bound.get("query")
    if val is None:
        val = bound.get("query_or_queries")
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, Sequence) and not isinstance(val, bytes):
        str_items = [
            item
            for item in cast(Sequence[object], val)
            if isinstance(item, str)
        ]
        if str_items:
            # TODO: https://github.com/open-telemetry/semantic-conventions-genai/issues/539
            return ", ".join(str_items)
        return None
    return str(val)


def _extract_retrieval_k(
    instance: _RetrieverInstance,
    bound: Mapping[str, object],
) -> int | None:
    k = bound.get("k")
    if k is None:
        k = getattr(instance, "k", None)
    if isinstance(k, (int, str)) and not isinstance(k, bool):
        try:
            return int(k)
        except (ValueError, TypeError):
            return None
    return None


def _extract_server_address_and_port(
    instance: _RetrieverInstance,
    rm: _RetrieverInstance | Callable[..., Any] | None,
) -> tuple[str | None, int | None]:
    url: object = getattr(instance, "url", None) or (
        getattr(rm, "url", None) if rm is not None else None
    )
    hostname: str | None = None
    port: int | None = None
    if isinstance(url, str) and url:
        try:
            parsed = urllib.parse.urlparse(
                url if "://" in url else f"http://{url}"
            )
            hostname = parsed.hostname
            port = parsed.port
        except ValueError:
            pass

    if port is None:
        raw_port: object = getattr(instance, "port", None)
        if raw_port is None and rm is not None:
            raw_port = getattr(rm, "port", None)
        if isinstance(raw_port, (int, str)) and not isinstance(raw_port, bool):
            try:
                port = int(raw_port)
            except (ValueError, TypeError):
                port = None

    return hostname, port


def _start_retrieval_invocation(
    handler: TelemetryHandler,
    instance: _RetrieverInstance,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    wrapped: Callable[..., Any],
) -> RetrievalInvocation:
    import dspy

    rm: _RetrieverInstance | Callable[..., Any] | None = getattr(
        instance, "rm", None
    )
    if rm is None and isinstance(instance, dspy.Retrieve):
        rm = getattr(dspy.settings, "rm", None)

    # DSPy retrieval models lack a uniform identifier schema, so inspect common index
    # attributes across the retriever instance and configured RM.
    data_source_id: str | None = (
        getattr(instance, "data_source_id", None)
        or getattr(instance, "index_name", None)
        or getattr(instance, "collection_name", None)
        or getattr(instance, "_weaviate_collection_name", None)
        or getattr(instance, "databricks_index_name", None)
    )
    if data_source_id is None and rm is not None:
        data_source_id = (
            getattr(rm, "data_source_id", None)
            or getattr(rm, "index_name", None)
            or getattr(rm, "collection_name", None)
            or getattr(rm, "_weaviate_collection_name", None)
            or getattr(rm, "databricks_index_name", None)
        )

    server_address, server_port = _extract_server_address_and_port(
        instance, rm
    )

    invocation = handler.retrieval(
        data_source_id=str(data_source_id)
        if data_source_id is not None
        else None,
        server_address=server_address,
        server_port=server_port,
        _attach_to_context=False,
    )

    target_callable: Callable[..., Any] = wrapped
    # Retrieve.__call__ delegates *args, **kwargs without named parameters; bind
    # against forward() when available to extract query and k.
    if getattr(wrapped, "__name__", None) == "__call__":
        forward_attr = getattr(instance, "forward", None)
        if callable(forward_attr):
            target_callable = forward_attr

    bound = bind_arguments(target_callable, args, kwargs, apply_defaults=True)
    invocation.query_text = _extract_retrieval_query(bound)
    invocation.top_k = _extract_retrieval_k(instance, bound)
    return invocation


def _extract_doc_score(val: object) -> float | None:
    if isinstance(val, (int, float, str)) and not isinstance(val, bool):
        try:
            return float(val)
        except (ValueError, TypeError):
            return None
    return None


def _set_retrieval_invocation_documents(
    handler: TelemetryHandler,
    invocation: RetrievalInvocation,
    result: object,
) -> None:
    if not handler.should_capture_content():
        return

    ids_seq: Sequence[object] | None = None
    for id_attr in ("doc_ids", "indices"):
        raw_ids = getattr(result, id_attr, None)
        if isinstance(raw_ids, Sequence) and not isinstance(
            raw_ids, (str, bytes)
        ):
            ids_seq = cast(Sequence[object], raw_ids)
            break

    scores_seq: Sequence[object] | None = None
    raw_scores = getattr(result, "scores", None)
    if isinstance(raw_scores, Sequence) and not isinstance(
        raw_scores, (str, bytes)
    ):
        scores_seq = cast(Sequence[object], raw_scores)

    passages: Sequence[object] | None = None
    for attr_name in ("passages", "docs"):
        attr_val = getattr(result, attr_name, None)
        if isinstance(attr_val, Sequence) and not isinstance(
            attr_val, (str, bytes)
        ):
            passages = cast(Sequence[object], attr_val)
            break
    if passages is None:
        if isinstance(result, Sequence) and not isinstance(
            result, (str, bytes)
        ):
            passages = cast(Sequence[object], result)
        elif isinstance(result, str):
            passages = [result]

    if passages is None:
        return

    docs: list[RetrievalDocument] = []
    for idx, psg in enumerate(passages):
        doc_id: str | None = None
        if ids_seq is not None and idx < len(ids_seq):
            if ids_seq[idx] is not None:
                doc_id = str(ids_seq[idx])
        elif isinstance(psg, Mapping):
            psg_map = cast(Mapping[str, object], psg)
            for key in ("id", "pid", "doc_id"):
                val = psg_map.get(key)
                if val is not None:
                    doc_id = str(val)
                    break
        elif not isinstance(psg, (str, bytes)):
            for key in ("id", "pid", "doc_id"):
                val = getattr(psg, key, None)
                if val is not None:
                    doc_id = str(val)
                    break

        score: float | None = None
        if scores_seq is not None and idx < len(scores_seq):
            score = _extract_doc_score(scores_seq[idx])
        elif isinstance(psg, Mapping):
            score = _extract_doc_score(
                cast(Mapping[str, object], psg).get("score")
            )
        elif not isinstance(psg, (str, bytes)):
            score = _extract_doc_score(getattr(psg, "score", None))

        docs.append(RetrievalDocument(id=doc_id, score=score))

    invocation.documents = docs


def _retrieve_forward(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: _RetrieverInstance,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _in_retrieval_invocation.get():
            return wrapped(*args, **kwargs)

        invocation = _start_retrieval_invocation(
            handler, instance, args, kwargs, wrapped
        )
        token = _in_retrieval_invocation.set(True)
        try:
            with invocation:
                result = wrapped(*args, **kwargs)
                _set_retrieval_invocation_documents(
                    handler, invocation, result
                )
                return result
        finally:
            _in_retrieval_invocation.reset(token)

    return traced_method


def _extract_encoding_formats(
    merged_kwargs: Mapping[str, object],
) -> list[str] | None:
    encoding_format = merged_kwargs.get("encoding_format")
    if encoding_format is None:
        encoding_format = merged_kwargs.get("encoding_formats")
    if isinstance(encoding_format, str) and encoding_format:
        return [encoding_format]
    if is_sequence(encoding_format):
        formats = [str(fmt) for fmt in encoding_format if fmt is not None]
        return formats or None
    return None


def _record_embedding_response(
    invocation: EmbeddingInvocation, response: Any
) -> None:
    if response is None:
        return

    model: object = getattr(response, "model", None)
    if model is None and is_mapping(response):
        model = response.get("model")
    if isinstance(model, str) and model:
        invocation.response_model_name = model

    usage: object = getattr(response, "usage", None)
    if usage is None and is_mapping(response):
        usage = response.get("usage")

    if usage is not None:
        prompt_tokens: object = getattr(usage, "prompt_tokens", None)
        if prompt_tokens is None and is_mapping(usage):
            prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = getattr(usage, "input_tokens", None)
            if prompt_tokens is None and is_mapping(usage):
                prompt_tokens = usage.get("input_tokens")

        tokens_int = safe_int(prompt_tokens)
        if tokens_int is not None:
            invocation.input_tokens = tokens_int


class _LiteLLMProxy(_ObjectProxy):
    """Proxy around LiteLLM module to capture embedding responses."""

    def __init__(
        self,
        wrapped: Any,
        invocation: EmbeddingInvocation,
    ) -> None:
        super().__init__(wrapped)
        self._self_invocation = invocation

    def embedding(self, *args: Any, **kwargs: Any) -> Any:
        response = self.__wrapped__.embedding(*args, **kwargs)
        _record_embedding_response(self._self_invocation, response)
        return response

    async def aembedding(self, *args: Any, **kwargs: Any) -> Any:
        response = await self.__wrapped__.aembedding(*args, **kwargs)
        _record_embedding_response(self._self_invocation, response)
        return response


def _wrap_get_litellm() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        litellm_module = wrapped(*args, **kwargs)
        inv = _active_embedding_invocation.get()
        if inv is not None:
            return _LiteLLMProxy(litellm_module, inv)
        return litellm_module

    return traced_method


def _wrap_response_embeddings() -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        inv = _active_embedding_invocation.get()
        if inv is not None:
            response = get_argument("response", wrapped, args, kwargs)
            _record_embedding_response(inv, response)
        return wrapped(*args, **kwargs)

    return traced_method


def _wrap_cached_embedding_fn(
    embedding_mod: ModuleType,
    attr_name: str,
    wrapper: Callable[..., Any],
) -> None:
    """Wrap the uncached embedding function inside DSPy 3.5's @request_cache decorator."""
    from dspy.clients.cache import request_cache

    orig_cached = getattr(embedding_mod, attr_name, None)
    if orig_cached is None or hasattr(orig_cached, _ORIG_EMBEDDING_ATTR):
        return
    orig_fn = getattr(orig_cached, "__wrapped__", None)
    if orig_fn is None:
        return
    nonlocals = inspect.getclosurevars(orig_cached).nonlocals
    ignored_args = nonlocals.get("ignored_args_for_cache_key")
    enable_memory_cache = nonlocals.get("enable_memory_cache", True)
    wrapped_fn = _CopyableFunctionWrapper(orig_fn, wrapper)
    request_cache_fn = cast(
        Callable[..., Callable[[object], object]], request_cache
    )
    new_cached = request_cache_fn(
        ignored_args_for_cache_key=list(ignored_args)
        if ignored_args is not None
        else None,
        enable_memory_cache=bool(enable_memory_cache),
    )(wrapped_fn)
    setattr(new_cached, _ORIG_EMBEDDING_ATTR, orig_cached)
    setattr(embedding_mod, attr_name, new_cached)


def _unwrap_cached_embedding_fn(
    embedding_mod: ModuleType,
    attr_name: str,
) -> None:
    current = getattr(embedding_mod, attr_name, None)
    orig = getattr(current, _ORIG_EMBEDDING_ATTR, None)
    if orig is not None:
        setattr(embedding_mod, attr_name, orig)


def _extract_model(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    return args[0] if len(args) > 0 else kwargs.get("model")


def _start_embedding_invocation(
    handler: TelemetryHandler,
    model: Any,
    kwargs: Mapping[str, Any],
) -> EmbeddingInvocation:
    provider, request_model = resolve_embedder_provider_and_model(model)

    api_base = next(
        (
            val
            for key in ("api_base", "base_url", "azure_endpoint")
            if isinstance(val := kwargs.get(key), str) and val.strip()
        ),
        None,
    )
    server_address, server_port = extract_server_address_and_port(api_base)

    invocation = handler.embedding(
        provider=provider,
        request_model=request_model,
        server_address=server_address,
        server_port=server_port,
        _attach_to_context=False,
    )

    invocation.dimension_count = safe_int(kwargs.get("dimensions"))
    invocation.encoding_formats = _extract_encoding_formats(kwargs)

    return invocation


def _embedder_compute_embeddings(
    handler: TelemetryHandler,
) -> Callable[..., Any]:
    def traced_method(
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if _async_embedder_fallback_pending.get():
            fallback_token = _async_embedder_fallback_pending.set(False)
            try:
                return wrapped(*args, **kwargs)
            finally:
                _async_embedder_fallback_pending.reset(fallback_token)
        model = _extract_model(args, kwargs)
        invocation = _start_embedding_invocation(handler, model, kwargs)
        token = _active_embedding_invocation.set(invocation)
        try:
            with invocation:
                result = wrapped(*args, **kwargs)
                dimension_count = extract_embedding_dimension(result)
                if dimension_count is not None:
                    invocation.dimension_count = dimension_count
                return result
        finally:
            _active_embedding_invocation.reset(token)

    return traced_method


def _embedder_acompute_embeddings(
    handler: TelemetryHandler,
    *,
    delegates_non_str_to_sync: bool = False,
) -> Callable[..., Any]:
    async def traced_method(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        model = _extract_model(args, kwargs)
        invocation = _start_embedding_invocation(handler, model, kwargs)
        token = _active_embedding_invocation.set(invocation)
        fallback_token = (
            _async_embedder_fallback_pending.set(True)
            if delegates_non_str_to_sync and not isinstance(model, str)
            else None
        )
        try:
            with invocation:
                result = await wrapped(*args, **kwargs)
                dimension_count = extract_embedding_dimension(result)
                if dimension_count is not None:
                    invocation.dimension_count = dimension_count
                return result
        finally:
            if fallback_token is not None:
                _async_embedder_fallback_pending.reset(fallback_token)
            _active_embedding_invocation.reset(token)

    return traced_method
