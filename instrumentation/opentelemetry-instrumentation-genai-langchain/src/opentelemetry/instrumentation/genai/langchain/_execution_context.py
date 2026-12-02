# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import Context as PythonContext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from inspect import iscoroutinefunction, signature
from threading import Lock
from typing import Any, cast
from uuid import UUID

from langchain_core.caches import BaseCache
from langchain_core.callbacks import BaseCallbackManager
from langchain_core.globals import get_llm_cache
from langchain_core.language_models.chat_models import BaseChatModel
from wrapt import wrap_function_wrapper

from opentelemetry.context import attach, detach, get_current
from opentelemetry.instrumentation.genai.langchain._run_context import (
    _astart_run,
    _RunScope,
    _start_run,
    _wrap_call,
    _wrap_run,
    _wrap_stream,
)
from opentelemetry.instrumentation.genai.langchain.invocation_manager import (
    _defer_chat_model_start,
    _DeferredChatModelStart,
    _InvocationManager,
)
from opentelemetry.instrumentation.utils import unwrap

__all__ = ["_ExecutionContext"]

_logger = logging.getLogger(__name__)

_CHAT_MODEL_MODULE = "langchain_core.language_models.chat_models"
_CHAT_MODEL_CLASS = "BaseChatModel"

_METHODS = (
    (
        _CHAT_MODEL_MODULE,
        _CHAT_MODEL_CLASS,
        "_generate_with_cache",
    ),
    (
        _CHAT_MODEL_MODULE,
        _CHAT_MODEL_CLASS,
        "_agenerate_with_cache",
    ),
)


@dataclass(slots=True)
class _PendingCacheLookup:
    run_id: UUID
    invocations: _InvocationManager
    stack: ExitStack


_pending_cache_lookup: ContextVar[_PendingCacheLookup | None] = ContextVar(
    "otel_langchain_pending_cache_lookup", default=None
)

_generate_defer_target: ContextVar[_DeferredChatModelStart | None] = (
    ContextVar("otel_langchain_generate_defer_target", default=None)
)


def _resolve_llm_cache(instance: BaseChatModel) -> BaseCache | None:
    cache = instance.cache
    if cache is False:
        return None
    if isinstance(cache, BaseCache):
        return cache
    return get_llm_cache()


def _defining_class(cls: type[Any], method_name: str) -> type[Any]:
    for base in cls.__mro__:
        if method_name in base.__dict__:
            return base
    return cls


def _complete_cache_lookup(
    pending: _PendingCacheLookup,
    cache_val: Any,
) -> None:
    if isinstance(cache_val, list):
        pending.invocations.discard_pending_invocation(pending.run_id)
        return
    invocation = pending.invocations.start_pending_invocation(pending.run_id)
    if invocation is None:
        return
    context = invocation.context
    if get_current() is not context:
        token = attach(context)
        pending.stack.callback(detach, token)


def _wrap_cache_lookup(original: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(original)
    def sync(
        wrapped: Callable[..., Any],
        instance: BaseCache,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        pending = _pending_cache_lookup.get()
        if pending is None:
            return wrapped(*args, **kwargs)
        token = _pending_cache_lookup.set(None)
        try:
            result = wrapped(*args, **kwargs)
        except BaseException:
            _pending_cache_lookup.reset(token)
            raise
        _complete_cache_lookup(pending, result)
        return result

    @wraps(original)
    async def asynchronous(
        wrapped: Callable[..., Any],
        instance: BaseCache,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        pending = _pending_cache_lookup.get()
        if pending is None:
            return await wrapped(*args, **kwargs)
        # Clear before awaiting so BaseCache.alookup's run_in_executor fallback
        # to self.lookup does not handle the lookup on a worker thread.
        token = _pending_cache_lookup.set(None)
        try:
            result = await wrapped(*args, **kwargs)
        except BaseException:
            _pending_cache_lookup.reset(token)
            raise
        _complete_cache_lookup(pending, result)
        return result

    return asynchronous if iscoroutinefunction(original) else sync


class _ExecutionContext:
    def __init__(
        self,
        invocations: _InvocationManager,
        on_tool_error: Callable[..., None],
        on_retriever_error: Callable[..., None],
        refresh_handlers: Callable[[BaseCallbackManager], None],
    ) -> None:
        self._invocations = invocations
        self._on_tool_error = on_tool_error
        self._on_retriever_error = on_retriever_error
        self._refresh_handlers = refresh_handlers
        self._patched: list[tuple[Any, str]] = []
        self._cache_patch_lock = Lock()
        self._wrapped_cache_methods: set[tuple[type[Any], str]] = set()
        self._uninstrumented = False

    def _ensure_cache_wrapped(
        self, cache_cls: type[BaseCache], *, asynchronous: bool
    ) -> bool:
        method_name = "alookup" if asynchronous else "lookup"
        owner = _defining_class(cache_cls, method_name)
        key = (owner, method_name)
        if not self._uninstrumented and key in self._wrapped_cache_methods:
            return True
        with self._cache_patch_lock:
            if self._uninstrumented:
                return False
            if key in self._wrapped_cache_methods:
                return True
            original = getattr(owner, method_name)
            wrap_function_wrapper(
                owner, method_name, _wrap_cache_lookup(original)
            )
            self._patched.append((owner, method_name))
            self._wrapped_cache_methods.add(key)
            return True

    @contextmanager
    def _generate_defer_scope(self, instance: BaseChatModel) -> Iterator[None]:
        deferred = (
            _DeferredChatModelStart(self._invocations)
            if _resolve_llm_cache(instance) is not None
            else None
        )
        token = _generate_defer_target.set(deferred)
        try:
            yield
        finally:
            _generate_defer_target.reset(token)
            if deferred is not None:
                for run_id in deferred.run_ids:
                    self._invocations.discard_pending_invocation(run_id)

    def _wrap_generate(
        self, original: Callable[..., Any]
    ) -> Callable[..., Any]:
        @wraps(original)
        def sync(
            wrapped: Callable[..., Any],
            instance: BaseChatModel,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._generate_defer_scope(instance):
                return wrapped(*args, **kwargs)

        @wraps(original)
        async def asynchronous(
            wrapped: Callable[..., Any],
            instance: BaseChatModel,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._generate_defer_scope(instance):
                return await wrapped(*args, **kwargs)

        return asynchronous if iscoroutinefunction(original) else sync

    @contextmanager
    def _chat_model_start_defer_scope(self) -> Iterator[None]:
        deferred = _generate_defer_target.get()
        if deferred is not None:
            _generate_defer_target.set(None)
        token = _defer_chat_model_start.set(deferred)
        try:
            yield
        finally:
            _defer_chat_model_start.reset(token)

    def _wrap_chat_model_start(
        self, original: Callable[..., Any]
    ) -> Callable[..., Any]:
        @wraps(original)
        def sync(
            wrapped: Callable[..., Any],
            instance: BaseCallbackManager,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._chat_model_start_defer_scope():
                return _start_run(
                    wrapped,
                    instance,
                    args,
                    kwargs,
                    refresh_handlers=self._refresh_handlers,
                )

        @wraps(original)
        async def asynchronous(
            wrapped: Callable[..., Any],
            instance: BaseCallbackManager,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._chat_model_start_defer_scope():
                return await _astart_run(
                    wrapped,
                    instance,
                    args,
                    kwargs,
                    refresh_handlers=self._refresh_handlers,
                )

        return asynchronous if iscoroutinefunction(original) else sync

    @contextmanager
    def _cache_lookup_scope(
        self,
        instance: BaseChatModel,
        run_id: UUID,
        *,
        asynchronous: bool,
    ) -> Iterator[None]:
        llm_cache = _resolve_llm_cache(instance)
        defer_token = _defer_chat_model_start.set(None)
        try:
            if llm_cache is None:
                self._invocations.start_pending_invocation(run_id)
                with self._activate(run_id):
                    yield
                return

            if not self._ensure_cache_wrapped(
                type(llm_cache), asynchronous=asynchronous
            ):
                with self._activate(run_id):
                    self._invocations.discard_pending_invocation(run_id)
                    yield
                return

            with ExitStack() as stack:
                lookup_token = _pending_cache_lookup.set(
                    _PendingCacheLookup(run_id, self._invocations, stack)
                )
                try:
                    yield
                finally:
                    _pending_cache_lookup.reset(lookup_token)
                    if self._invocations.has_pending_invocation(run_id):
                        self._invocations.discard_pending_invocation(run_id)
        finally:
            _defer_chat_model_start.reset(defer_token)

    @contextmanager
    def _activate(self, run_id: UUID | None) -> Iterator[None]:
        context = self._invocations.get_parent_context(run_id)
        if context is None or get_current() is context:
            yield
            return
        token = attach(context)
        try:
            yield
        finally:
            detach(token)

    def _wrap_batch(self, original: Callable[..., Any]) -> Callable[..., Any]:
        parameters = signature(original)

        def parent_run_id_for(
            instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> UUID | None:
            # One input runs in this frame; several run in the executor or
            # as tasks, each in a copied context that this frame never sees.
            bound = parameters.bind(instance, *args, **kwargs).arguments
            if len(bound["inputs"]) != 1:
                return None
            config = bound.get("config")
            if isinstance(config, Sequence):
                config = cast(Any, config[0]) if config else None
            callbacks = cast(Any, config or {}).get("callbacks")
            return getattr(callbacks, "parent_run_id", None)

        @wraps(original)
        def sync(
            wrapped: Callable[..., Any],
            instance: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._activate(parent_run_id_for(instance, args, kwargs)):
                return wrapped(*args, **kwargs)

        @wraps(original)
        async def asynchronous(
            wrapped: Callable[..., Any],
            instance: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            with self._activate(parent_run_id_for(instance, args, kwargs)):
                return await wrapped(*args, **kwargs)

        return asynchronous if iscoroutinefunction(original) else sync

    def _wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        parameters = signature(original)

        def run_id_for(
            instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> UUID | None:
            run_manager = parameters.bind(
                instance, *args, **kwargs
            ).arguments.get("run_manager")
            return run_manager.run_id if run_manager is not None else None

        @wraps(original)
        def sync(
            wrapped: Callable[..., Any],
            instance: BaseChatModel,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            run_id = run_id_for(instance, args, kwargs)
            cm = (
                self._cache_lookup_scope(instance, run_id, asynchronous=False)
                if run_id is not None
                and self._invocations.has_pending_invocation(run_id)
                else self._activate(run_id)
            )
            with cm:
                return wrapped(*args, **kwargs)

        @wraps(original)
        async def asynchronous(
            wrapped: Callable[..., Any],
            instance: BaseChatModel,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            run_id = run_id_for(instance, args, kwargs)
            cm = (
                self._cache_lookup_scope(instance, run_id, asynchronous=True)
                if run_id is not None
                and self._invocations.has_pending_invocation(run_id)
                else self._activate(run_id)
            )
            with cm:
                try:
                    return await wrapped(*args, **kwargs)
                except BaseException as error:
                    # agenerate reports an Exception from its gather results
                    # and reaches on_llm_error; a cancellation or interrupt
                    # leaves the gather before that, with no handler around
                    # the await.
                    if not isinstance(error, Exception):
                        _RunScope(run_id, self._invocations).finish(error)
                    raise

        return asynchronous if iscoroutinefunction(original) else sync

    @contextmanager
    def _config_context(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Iterator[PythonContext]:
        config = args[0] if args else kwargs["config"]
        callbacks = config.get("callbacks")
        parent = self._invocations.get_parent_context(
            getattr(callbacks, "parent_run_id", None)
        )
        with wrapped(*args, **kwargs) as context:
            # LangChain runs each child (a sequence step, a parallel branch, a
            # graph node) in this copied context. Restore the token in that
            # same context, never in a callback or the consuming task. A child
            # whose own boundary already attached the parent needs no second
            # token.
            token = (
                context.run(attach, parent)
                if parent is not None
                and context.run(get_current) is not parent
                else None
            )
            try:
                yield context
            finally:
                if token is not None:
                    context.run(detach, token)

    def _patch(
        self,
        module_name: str,
        class_name: str | None,
        method: str,
        wrapper_for: Callable[[Callable[..., Any]], Callable[..., Any]],
        *,
        fallback_modules: tuple[str, ...] = (),
    ) -> bool:
        for name in (module_name, *fallback_modules):
            try:
                owner: Any = import_module(name)
                if class_name is not None:
                    owner = getattr(owner, class_name)
                original = getattr(owner, method)
            except (ImportError, AttributeError):
                continue
            wrap_function_wrapper(owner, method, wrapper_for(original))
            self._patched.append((owner, method))
            return True
        target = ".".join(filter(None, (module_name, class_name, method)))
        library = module_name.partition(".")[0]
        try:
            # The namespace alone proves nothing: langgraph-checkpoint fills
            # it without the runtime. Look for the distribution instead.
            distribution(library)
        except PackageNotFoundError:
            _logger.debug(
                "Skipping execution boundary %s: %s is not installed",
                target,
                library,
            )
        else:
            # Installed but changed: spans under it will not correlate.
            _logger.warning(
                "Skipping execution boundary %s: not found in the "
                "installed %s, so context is not propagated across it",
                target,
                library,
            )
        return False

    def instrument(self) -> None:
        with self._cache_patch_lock:
            self._uninstrumented = False
        patched_generate_with_cache: dict[str, bool] = {}
        for module_name, class_name, method in _METHODS:
            patched_generate_with_cache[method] = self._patch(
                module_name, class_name, method, self._wrap
            )

        patched_cb_start: dict[str, bool] = {}
        for class_name, wrapper in (
            ("CallbackManager", _start_run),
            ("AsyncCallbackManager", _astart_run),
        ):
            for method in (
                "on_chat_model_start",
                "on_chain_start",
                "on_tool_start",
                "on_retriever_start",
            ):
                patched = self._patch(
                    "langchain_core.callbacks.manager",
                    class_name,
                    method,
                    self._wrap_chat_model_start
                    if method == "on_chat_model_start"
                    else lambda _original, wrapper=wrapper: partial(
                        wrapper, refresh_handlers=self._refresh_handlers
                    ),
                )
                if method == "on_chat_model_start":
                    patched_cb_start[class_name] = patched

        if patched_generate_with_cache.get(
            "_generate_with_cache"
        ) and patched_cb_start.get("CallbackManager"):
            self._patch(
                _CHAT_MODEL_MODULE,
                _CHAT_MODEL_CLASS,
                "generate",
                self._wrap_generate,
            )
        if patched_generate_with_cache.get(
            "_agenerate_with_cache"
        ) and patched_cb_start.get("AsyncCallbackManager"):
            self._patch(
                _CHAT_MODEL_MODULE,
                _CHAT_MODEL_CLASS,
                "agenerate",
                self._wrap_generate,
            )

        for module_name, class_name, methods, on_error in (
            (
                "langchain_core.tools.base",
                "BaseTool",
                ("run", "arun"),
                self._on_tool_error,
            ),
            (
                "langchain_core.retrievers",
                "BaseRetriever",
                ("invoke", "ainvoke"),
                self._on_retriever_error,
            ),
        ):
            for method, asynchronous in zip(methods, (False, True)):
                self._patch(
                    module_name,
                    class_name,
                    method,
                    partial(
                        _wrap_run,
                        invocations=self._invocations,
                        on_error=on_error,
                        asynchronous=asynchronous,
                    ),
                )

        # These start the chain run themselves, so the run id is chosen up
        # front for _started to match.
        for module_name, class_name, methods in (
            (
                "langchain_core.runnables.base",
                "Runnable",
                ("_call_with_config", "_acall_with_config"),
            ),
            # RunnableBranch dispatches the chosen branch straight from its
            # own run, so a branch without a boundary inherits it from here.
            (
                "langchain_core.runnables.branch",
                "RunnableBranch",
                ("invoke", "ainvoke"),
            ),
        ):
            for method, asynchronous in zip(methods, (False, True)):
                self._patch(
                    module_name,
                    class_name,
                    method,
                    partial(
                        _wrap_call,
                        invocations=self._invocations,
                        asynchronous=asynchronous,
                    ),
                )

        for module_name in (
            "langchain.chains.base",
            "langchain_classic.chains.base",
        ):
            try:
                import_module(module_name)
            except ImportError:
                continue
            self._patch(
                module_name,
                "Chain",
                "invoke",
                partial(
                    _wrap_call,
                    invocations=self._invocations,
                    asynchronous=False,
                ),
            )

        # The default batch runs a single input in the caller's frame.
        for method in ("batch", "abatch"):
            self._patch(
                "langchain_core.runnables.base",
                "Runnable",
                method,
                self._wrap_batch,
            )

        for module_name, class_name, methods in (
            (
                "langchain_core.language_models.chat_models",
                "BaseChatModel",
                ("stream", "astream"),
            ),
            (
                "langchain_core.runnables.base",
                "Runnable",
                (
                    "_transform_stream_with_config",
                    "_atransform_stream_with_config",
                ),
            ),
            # RunnableLambda.astream does not forward aclose to its inner
            # transform iterator, so its own boundary needs finalization too.
            (
                "langchain_core.runnables.base",
                "RunnableLambda",
                ("stream", "astream"),
            ),
            (
                "langchain_core.runnables.branch",
                "RunnableBranch",
                ("stream", "astream"),
            ),
            ("langgraph.pregel", "Pregel", ("stream", "astream")),
        ):
            for method, asynchronous in zip(methods, (False, True)):
                self._patch(
                    module_name,
                    class_name,
                    method,
                    partial(
                        _wrap_stream,
                        invocations=self._invocations,
                        asynchronous=asynchronous,
                    ),
                )

        # Composite runnables drive steps that may start no run of their own
        # (a plain ``invoke`` override), so the child context is attached where
        # LangChain and LangGraph enter the step's copied context. Each caller
        # binds ``set_config_context`` by name at import, so the replacement
        # goes into the calling modules rather than ``runnables.config``; tools
        # bind it too, but ``BaseTool.run`` above already covers them.
        for module_name, fallback_modules in (
            ("langchain_core.runnables.base", ()),
            ("langchain_core.runnables.fallbacks", ()),
            # LangGraph moved the helper into _internal in 0.6.
            ("langgraph._internal._runnable", ("langgraph.utils.runnable",)),
        ):
            self._patch(
                module_name,
                None,
                "set_config_context",
                lambda _original: self._config_context,
                fallback_modules=fallback_modules,
            )

    def uninstrument(self) -> None:
        with self._cache_patch_lock:
            self._uninstrumented = True
            for owner, name in reversed(self._patched):
                unwrap(owner, name)
            self._patched.clear()
            self._wrapped_cache_methods.clear()
