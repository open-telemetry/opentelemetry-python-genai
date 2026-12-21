# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Callback registration and telemetry hooks for DSPy instrumentation."""

from __future__ import annotations

import inspect
import sys
import threading
import urllib.parse
from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import ExitStack
from contextvars import ContextVar, Token
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeVar,
    cast,
    runtime_checkable,
)

from wrapt import FunctionWrapper, wrap_function_wrapper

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
    GenAIInvocation,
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

_EMBEDDING_MODULE = "dspy.clients.embedding"
_CACHED_COMPUTE_EMBEDDINGS = "_cached_compute_embeddings"
_CACHED_ACOMPUTE_EMBEDDINGS = "_cached_acompute_embeddings"
_RESPONSE_EMBEDDINGS = "_response_embeddings"
_ORIG_EMBEDDING_ATTR = "_otel_orig_cached_embedding_fn"

_EXECUTION_MODULE = "dspy.clients.execution"
_FINALIZE = "finalize"


@dataclass(slots=True)
class _LMHistoryMetadata:
    response: Any = None
    usage: Any = None
    model: str | None = None
    response_model: str | None = None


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

_callback_lock = threading.Lock()
_active_callback: BaseCallback | None = None

if TYPE_CHECKING:
    from dspy.adapters.types.tool import Tool
    from dspy.clients.base_lm import BaseLM
    from dspy.clients.lm import LM
    from dspy.dsp.colbertv2 import ColBERTv2
    from dspy.lm15 import Request
    from dspy.predict.react import ReAct
    from dspy.primitives.prediction import Prediction
    from dspy.retrievers.embeddings import Embeddings
    from dspy.retrievers.retrieve import Retrieve
    from dspy.utils.callback import BaseCallback

    _RetrieverInstance = Retrieve | ColBERTv2 | Embeddings


@dataclass(slots=True)
class _LMEntry:
    invocation: InferenceInvocation
    history_token: Token[_LMHistoryMetadata | None]


@dataclass(slots=True)
class _AgentEntry:
    invocation: LocalAgentInvocation
    instance: ReAct


@dataclass(slots=True)
class _RetrievalEntry:
    invocation: RetrievalInvocation
    retrieval_token: Token[bool]


class _ForwardCallable(Protocol):
    """Typed view of forward() (DSPy leaves **kwargs untyped)."""

    def forward(self, *args: Any, **kwargs: Any) -> object: ...


class _SettingsWithRM(Protocol):
    """Typed view of dspy.settings.rm (DSPy's Settings.__getattr__ is untyped)."""

    @property
    def rm(self) -> _RetrieverInstance | Callable[..., Any] | None: ...


_EntryT = TypeVar("_EntryT")


def _finish_invocation(
    invocation: GenAIInvocation,
    exception: BaseException | None,
    on_success: Callable[[], None],
) -> None:
    try:
        if exception is None:
            on_success()
    finally:
        if exception is not None:
            invocation.__exit__(
                type(exception), exception, exception.__traceback__
            )
        else:
            invocation.__exit__(None, None, None)


def _create_callback(handler: TelemetryHandler) -> BaseCallback:
    """Build the DSPy callback lazily so importing this module does not require dspy."""
    from dspy.clients.lm import LM
    from dspy.dsp.colbertv2 import ColBERTv2
    from dspy.dsp.utils.settings import settings as dspy_settings
    from dspy.predict.react import ReAct
    from dspy.retrievers.embeddings import Embeddings
    from dspy.retrievers.retrieve import Retrieve
    from dspy.utils.callback import BaseCallback

    # DSPy 3.5.1 exports ReActV2 lazily, and DSPy 3.6 removes it.
    react_v2_cls: type[ReAct] | None
    try:
        from dspy.predict.react_v2 import ReActV2

        react_v2_cls = ReActV2
    except ImportError:
        react_v2_cls = None

    typed_settings = cast(_SettingsWithRM, dspy_settings)

    class _DSPyCallback(BaseCallback):
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._lm_entries: dict[str, _LMEntry] = {}
            self._tool_entries: dict[str, ToolInvocation] = {}
            self._module_entries: dict[str, _AgentEntry | _RetrievalEntry] = {}

        def _enter_entry(
            self,
            entries: dict[str, _EntryT],
            call_id: str,
            invocation: GenAIInvocation,
            entry: _EntryT,
            reset: Callable[[], None] | None = None,
        ) -> None:
            try:
                invocation.__enter__()
                with self._lock:
                    entries[call_id] = entry
            except BaseException as exc:
                try:
                    invocation.__exit__(type(exc), exc, exc.__traceback__)
                finally:
                    if reset is not None:
                        reset()
                raise

        def on_lm_start(
            self, call_id: str, instance: BaseLM, inputs: dict[str, Any]
        ) -> None:
            if not isinstance(instance, LM):
                return
            prompt: Request | str | None = inputs["prompt"]
            options: dict[str, Any] = inputs["options"]
            invocation = _start_lm_invocation(
                handler, instance, prompt, options
            )
            # Isolate per-call response metadata from concurrent calls on a shared LM.
            history_token = _current_lm_history_entry.set(None)
            self._enter_entry(
                self._lm_entries,
                call_id,
                invocation,
                _LMEntry(invocation, history_token),
                lambda: _current_lm_history_entry.reset(history_token),
            )

        def on_lm_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            with self._lock:
                entry = self._lm_entries.pop(call_id, None)
            if entry is None:
                return
            history_entry = _current_lm_history_entry.get()
            try:
                _finish_invocation(
                    entry.invocation,
                    exception,
                    lambda: _set_lm_invocation_response(
                        handler,
                        entry.invocation,
                        outputs,
                        history_entry=history_entry,
                    ),
                )
            finally:
                _current_lm_history_entry.reset(entry.history_token)

        def on_tool_start(
            self, call_id: str, instance: Tool, inputs: dict[str, Any]
        ) -> None:
            if _get_tool_name(instance) in SENTINEL_TOOL_NAMES:
                return
            raw_kwargs: dict[str, Any] = inputs["kwargs"]
            invocation = _start_tool_invocation(handler, instance, raw_kwargs)
            self._enter_entry(
                self._tool_entries, call_id, invocation, invocation
            )

        def on_tool_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            with self._lock:
                invocation = self._tool_entries.pop(call_id, None)
            if invocation is None:
                return

            def record_result() -> None:
                if invocation.should_capture_content:
                    invocation.tool_result = object_to_any_value(outputs)

            _finish_invocation(invocation, exception, record_result)

        def on_module_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            if isinstance(instance, ReAct):
                agent_name = (
                    "dspy.ReActV2"
                    if react_v2_cls is not None
                    and isinstance(instance, react_v2_cls)
                    else "dspy.ReAct"
                )
                raw_args: tuple[Any, ...] = inputs["args"]
                raw_kwargs: dict[str, Any] = inputs["kwargs"]
                if raw_args:
                    # Read forward on the class; Module.__getattribute__ warns
                    # when accessing instance.forward outside __call__.
                    bound_inputs = bind_arguments(
                        cast(_ForwardCallable, type(instance)).forward,
                        (instance, *raw_args),
                        raw_kwargs,
                    )
                    if bound_inputs.get("self") is instance:
                        del bound_inputs["self"]
                    if "input_args" not in raw_kwargs and is_mapping(
                        extra := bound_inputs.get("input_args")
                    ):
                        del bound_inputs["input_args"]
                        bound_inputs.update(extra)
                    agent_inputs: Mapping[str, object] = bound_inputs
                else:
                    agent_inputs = raw_kwargs
                agent_invocation = _start_agent_invocation(
                    handler, instance, agent_inputs, agent_name
                )
                self._enter_entry(
                    self._module_entries,
                    call_id,
                    agent_invocation,
                    _AgentEntry(agent_invocation, instance),
                )
                return

            if isinstance(instance, (Retrieve, ColBERTv2, Embeddings)):
                if _in_retrieval_invocation.get():
                    return
                if isinstance(instance, Retrieve):
                    # Retrieve.__call__ forwards *args, **kwargs; bind against forward()
                    # (including subclass overrides) to extract query and k.
                    bound = bind_arguments(
                        cast(_ForwardCallable, instance).forward,
                        inputs["args"],
                        inputs["kwargs"],
                        apply_defaults=True,
                    )
                    default_rm = typed_settings.rm
                else:
                    bound = inputs
                    default_rm = None
                retrieval_invocation = _start_retrieval_invocation(
                    handler, instance, bound, default_rm=default_rm
                )
                retrieval_token = _in_retrieval_invocation.set(True)
                self._enter_entry(
                    self._module_entries,
                    call_id,
                    retrieval_invocation,
                    _RetrievalEntry(retrieval_invocation, retrieval_token),
                    lambda: _in_retrieval_invocation.reset(retrieval_token),
                )

        def on_module_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            with self._lock:
                entry = self._module_entries.pop(call_id, None)
            if entry is None:
                return
            if isinstance(entry, _AgentEntry):
                _finish_invocation(
                    entry.invocation,
                    exception,
                    lambda: _set_agent_invocation_output(
                        handler,
                        entry.invocation,
                        entry.instance,
                        outputs,
                        _react_v2_finish_reason(outputs)
                        if outputs is not None
                        else None,
                    ),
                )
                return
            try:
                _finish_invocation(
                    entry.invocation,
                    exception,
                    lambda: _set_retrieval_invocation_documents(
                        handler, entry.invocation, outputs
                    ),
                )
            finally:
                _in_retrieval_invocation.reset(entry.retrieval_token)

    return _DSPyCallback()


def patch_dspy(handler: TelemetryHandler) -> None:
    """Register the DSPy callback and wrap remaining module-level hooks."""
    global _active_callback

    with _callback_lock:
        if _active_callback is not None:
            return

        from dspy.utils import register_callback

        embedding_mod = import_module(_EMBEDDING_MODULE)
        execution_mod = import_module(_EXECUTION_MODULE)
        callback = _create_callback(handler)

        # Wrap metadata hooks before entry hooks and callback registration so
        # concurrent calls cannot miss response metadata. These hooks remain
        # until DSPy callbacks expose LM response metadata and per-batch
        # Embedder events (https://github.com/stanfordnlp/dspy/issues/11068#issuecomment-7920328548).
        with ExitStack() as rollback:
            wrap_function_wrapper(
                embedding_mod,
                _RESPONSE_EMBEDDINGS,
                _wrap_response_embeddings(),
            )
            rollback.callback(unwrap, embedding_mod, _RESPONSE_EMBEDDINGS)

            if _wrap_cached_embedding_fn(
                embedding_mod,
                _CACHED_COMPUTE_EMBEDDINGS,
                _embedder_compute_embeddings(handler),
            ):
                rollback.callback(
                    _unwrap_cached_embedding_fn,
                    embedding_mod,
                    _CACHED_COMPUTE_EMBEDDINGS,
                )

            if _wrap_cached_embedding_fn(
                embedding_mod,
                _CACHED_ACOMPUTE_EMBEDDINGS,
                _embedder_acompute_embeddings(handler),
            ):
                rollback.callback(
                    _unwrap_cached_embedding_fn,
                    embedding_mod,
                    _CACHED_ACOMPUTE_EMBEDDINGS,
                )

            wrap_function_wrapper(
                execution_mod,
                _FINALIZE,
                _lm_finalize(),
            )
            rollback.callback(unwrap, execution_mod, _FINALIZE)

            register_callback(callback)
            _active_callback = callback
            rollback.pop_all()


def unpatch_dspy() -> None:
    """Unregister the DSPy callback and remove module-level hooks."""
    global _active_callback

    with _callback_lock:
        callback, _active_callback = _active_callback, None
        if callback is None:
            return

        # Push in reverse order so ExitStack unwraps entry hooks before metadata
        # hooks after unregistering the callback. Leave in-flight entries on the
        # callback; DSPy snapshots active callbacks at call start so running
        # calls still finish and detach in place.
        with ExitStack() as cleanup:
            execution_mod = sys.modules.get(_EXECUTION_MODULE)
            if execution_mod is not None:
                cleanup.callback(unwrap, execution_mod, _FINALIZE)

            embedding_mod = sys.modules.get(_EMBEDDING_MODULE)
            if embedding_mod is not None:
                cleanup.callback(unwrap, embedding_mod, _RESPONSE_EMBEDDINGS)
                cleanup.callback(
                    _unwrap_cached_embedding_fn,
                    embedding_mod,
                    _CACHED_ACOMPUTE_EMBEDDINGS,
                )
                cleanup.callback(
                    _unwrap_cached_embedding_fn,
                    embedding_mod,
                    _CACHED_COMPUTE_EMBEDDINGS,
                )

            from dspy.utils import unregister_callback

            unregister_callback(callback)


def _start_lm_invocation(
    handler: TelemetryHandler,
    instance: LM,
    prompt: Request | str | None,
    options: Mapping[str, Any],
) -> InferenceInvocation:
    req_obj: LMRequestProtocol | None = None
    for candidate in (options.get("request"), prompt):
        if isinstance(candidate, LMRequestProtocol):
            req_obj = candidate
            break

    req_model = req_obj.model if req_obj is not None else None
    provider = resolve_provider(instance, model=req_model)
    request_model = resolve_request_model(instance, model=req_model)

    invocation = handler.inference(
        provider=provider,
        request_model=request_model,
        _attach_to_context=False,
    )

    if req_obj is not None:
        merged_kwargs: dict[str, object] = extract_lm_request_config(req_obj)
    else:
        merged_kwargs = {**instance.kwargs, **options}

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
        bound: dict[str, object] = (
            {"request": req_obj} if req_obj is not None else {"prompt": prompt}
        )
        invocation.input_messages = extract_lm_input_messages(bound)

    return invocation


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
            _current_lm_history_entry.set(
                _LMHistoryMetadata(
                    response=getattr(result, "responses", None),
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

    # String-prompt LM calls return a list of outputs rather than a Response.
    # Only use the history_entry captured for this invocation; never fall back
    # to shared instance.history.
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
        provider_usage = (
            _extract_provider_usages(resp_seq)
            if resp_seq is not None
            else None
        )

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

    if handler.should_capture_content():
        invocation.output_messages = extract_lm_output_messages(
            cast(Sequence[object], result),
            finish_reasons=invocation.finish_reasons,
        )


def _extract_tool_arguments(
    instance: Tool,
    kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    func: Any = getattr(instance, "func", None)
    if func is not None and callable(func):
        return bind_arguments(func, (), kwargs, apply_defaults=True)

    if kwargs:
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
    if invocation.should_capture_content:
        invocation.arguments = object_to_any_value(
            _extract_tool_arguments(instance, kwargs)
        )
    return invocation


def _start_agent_invocation(
    handler: TelemetryHandler,
    instance: ReAct,
    agent_inputs: Mapping[str, object],
    agent_name: str,
) -> LocalAgentInvocation:
    invocation = handler.invoke_local_agent(
        agent_name=agent_name, _attach_to_context=False
    )
    if invocation.should_capture_content and agent_inputs:
        content_str = extract_input_content(agent_inputs)
        invocation.input_messages = [
            InputMessage(role="user", parts=[TextPart(content=content_str)])
        ]

    tools: Any = getattr(instance, "tools", None)
    invocation.tool_definitions = prepare_tool_definitions(tools)
    return invocation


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
    instance: ReAct,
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
    bound: Mapping[str, object],
    *,
    default_rm: _RetrieverInstance | Callable[..., Any] | None = None,
) -> RetrievalInvocation:
    rm: _RetrieverInstance | Callable[..., Any] | None = getattr(
        instance, "rm", None
    )
    if rm is None:
        rm = default_rm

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
) -> bool:
    """Wrap the uncached embedding function inside DSPy 3.5's @request_cache decorator."""
    from dspy.clients.cache import request_cache

    orig_cached = getattr(embedding_mod, attr_name, None)
    if orig_cached is None or hasattr(orig_cached, _ORIG_EMBEDDING_ATTR):
        return False
    orig_fn = getattr(orig_cached, "__wrapped__", None)
    if orig_fn is None:
        return False
    nonlocals = inspect.getclosurevars(orig_cached).nonlocals
    ignored_args = nonlocals.get("ignored_args_for_cache_key")
    enable_memory_cache = nonlocals.get("enable_memory_cache", True)
    wrapped_fn = FunctionWrapper(orig_fn, wrapper)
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
    return True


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
            if not isinstance(model, str)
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
