# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the DSPy instrumentor lifecycle."""

import asyncio
import copy
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from contextvars import Token
from types import ModuleType, SimpleNamespace
from typing import Any

import cloudpickle
import dspy
import dspy.clients.embedding
import dspy.clients.execution
import dspy.utils
import numpy as np
import pytest
import wrapt
from dspy.retrievers.embeddings import EmbeddingsWithScores
from dspy.utils.callback import BaseCallback
from tests.test_react import MockSyncPredict, add
from tests.test_react_v2 import MockSyncPredictV2

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.instrumentation.genai.dspy import patch as dspy_patch
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.invocation import RetrievalInvocation


def test_instrumentation_dependencies() -> None:
    assert DSPyInstrumentor().instrumentation_dependencies() == (
        "dspy >= 3.5.1, < 4",
    )


def test_instrument_uninstrument_cycle(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    tool = dspy.Tool(add, name="add")

    for _ in range(2):
        DSPyInstrumentor().instrument(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        )
        DSPyInstrumentor().uninstrument()
        assert tool(x=1, y=2) == 3
        assert not span_exporter.get_finished_spans()


def test_instrument_with_global_providers() -> None:
    instrumentor = DSPyInstrumentor()
    instrumentor.instrument()
    instrumentor.uninstrument()


def test_copy_and_deepcopy_wrapped_callables(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    tool = dspy.Tool(add, name="add", desc="Add two numbers.")
    react = dspy.ReAct("question -> answer", tools=[tool])

    tool_copy = copy.copy(tool)
    tool_deepcopy = copy.deepcopy(tool)
    call_copy = copy.copy(tool.__call__)
    call_deepcopy = copy.deepcopy(tool.__call__)

    assert tool_copy(x=2, y=2) == 4
    assert tool_deepcopy(x=2, y=2) == 4
    assert call_copy(x=2, y=2) == 4
    assert call_deepcopy(x=2, y=2) == 4

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans:
        assert span.name == "execute_tool add"

    react.react = MockSyncPredict()

    react_copy = copy.copy(react)
    react_deepcopy = copy.deepcopy(react)
    forward_copy = copy.copy(react.forward)
    forward_deepcopy = copy.deepcopy(react.forward)

    assert react_copy is not None
    assert react_deepcopy is not None
    assert forward_copy is not None
    assert forward_deepcopy is not None

    res = react_deepcopy(question="What is 2 + 2?")
    assert res.answer == "4"

    spans = span_exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    assert "invoke_agent dspy.ReAct" in span_names
    assert "execute_tool add" in span_names


def test_copy_and_deepcopy_react_v2(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    react_v2_mod = pytest.importorskip("dspy.predict.react_v2")
    react_v2_cls = getattr(react_v2_mod, "ReActV2", None)
    if react_v2_cls is None:
        pytest.skip("ReActV2 not available")

    tool = dspy.Tool(add, name="add", desc="Add two numbers.")
    react_v2 = react_v2_cls("question -> answer", tools=[tool])
    react_v2.react = MockSyncPredictV2()

    react_v2_copy = copy.copy(react_v2)
    react_v2_deepcopy = copy.deepcopy(react_v2)
    assert react_v2_copy is not None
    assert react_v2_deepcopy is not None
    assert copy.copy(react_v2.forward) is not None
    assert copy.deepcopy(react_v2.forward) is not None

    res = react_v2_deepcopy(question="What is 2 + 2?")
    assert res.answer == "4"

    spans = span_exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    assert "invoke_agent dspy.ReActV2" in span_names
    assert "execute_tool add" in span_names


def test_deepcopy_agent_as_tool_module_tree(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    base_tool = dspy.Tool(add, name="add", desc="Add two numbers.")
    sub = dspy.ReAct("question -> answer", tools=[base_tool])
    sub.react = MockSyncPredict()

    subagent_tool = dspy.Tool(func=sub, name="subagent", desc="Subagent tool")
    outer = dspy.ReAct("question -> answer", tools=[subagent_tool])
    outer.react = MockSyncPredict(
        tool_name="subagent", tool_args={"question": "What is 2 + 2?"}
    )

    outer_copy = copy.deepcopy(outer)
    res = outer_copy(question="start")
    assert res.answer == "4"

    spans = span_exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    assert "execute_tool add" in span_names
    assert "execute_tool subagent" in span_names
    assert span_names.count("invoke_agent dspy.ReAct") == 2


@pytest.mark.anyio
async def test_copy_and_deepcopy_async_tool(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    async def async_fn(x: str) -> str:
        return f"async:{x}"

    tool = dspy.Tool(
        func=async_fn, name="async_test_tool", desc="An async test tool"
    )
    tool_copy = copy.copy(tool)
    tool_deepcopy = copy.deepcopy(tool)
    acall_copy = copy.copy(tool.acall)
    acall_deepcopy = copy.deepcopy(tool.acall)

    assert await tool_copy.acall(x="foo") == "async:foo"
    assert await tool_deepcopy.acall(x="bar") == "async:bar"
    assert await acall_copy(x="baz") == "async:baz"
    assert await acall_deepcopy(x="qux") == "async:qux"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans:
        assert span.name == "execute_tool async_test_tool"


def _submit_response(answer: str = "4") -> dspy.lm15.Response:
    return dspy.lm15.Response(
        id="resp-submit",
        model="gpt-4o-mini",
        message=dspy.lm15.Message(
            role="assistant",
            parts=(
                dspy.lm15.ToolCallPart(
                    id="tc-1", name="submit", input={"answer": answer}
                ),
            ),
        ),
        usage=dspy.lm15.Usage(input_tokens=1, output_tokens=1, total_tokens=2),
        finish_reason="tool_call",
    )


class _SubmitEngine:
    def complete(self, request: dspy.lm15.Request) -> dspy.lm15.Response:
        return _submit_response()


class _AsyncSubmitEngine:
    async def complete(self, request: dspy.lm15.Request) -> dspy.lm15.Response:
        return _submit_response()


_MODULE_HOOK_TARGETS: tuple[tuple[ModuleType, str], ...] = (
    (dspy.clients.execution, "finalize"),
    (dspy.clients.embedding, "_cached_compute_embeddings"),
    (dspy.clients.embedding, "_cached_acompute_embeddings"),
    (dspy.clients.embedding, "_response_embeddings"),
)


def test_class_methods_not_wrapped_and_module_hooks_restored(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> None:
    class_targets: list[tuple[type, str]] = [
        (dspy.Tool, "__call__"),
        (dspy.Tool, "acall"),
        (dspy.BaseLM, "__call__"),
        (dspy.BaseLM, "acall"),
        (dspy.LM, "__call__"),
        (dspy.LM, "acall"),
        (dspy.LM, "update_history"),
        (dspy.Module, "__call__"),
        (dspy.Module, "acall"),
        (dspy.ReAct, "__call__"),
        (dspy.ReAct, "acall"),
        (dspy.ReAct, "forward"),
        (dspy.ReAct, "aforward"),
        (dspy.Retrieve, "__call__"),
        (dspy.Retrieve, "forward"),
        (dspy.ColBERTv2, "__call__"),
        (dspy.Embeddings, "__call__"),
        (dspy.Embeddings, "forward"),
        (EmbeddingsWithScores, "forward"),
    ]
    original_methods = {target: getattr(*target) for target in class_targets}
    original_hooks = {
        target: getattr(*target) for target in _MODULE_HOOK_TARGETS
    }

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        for target, original in original_methods.items():
            current = getattr(*target)
            assert current is original, target
            assert not isinstance(current, wrapt.FunctionWrapper), target
        for target, original in original_hooks.items():
            assert getattr(*target) is not original, target

    for target, original in original_hooks.items():
        assert getattr(*target) is original, target


@pytest.mark.parametrize("failure_point", ["finalize", "register_callback"])
def test_patch_dspy_rolls_back_on_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    failure_point: str,
) -> None:
    original_hooks = {
        target: getattr(*target) for target in _MODULE_HOOK_TARGETS
    }
    instrumentor = DSPyInstrumentor()

    with monkeypatch.context() as mp:
        if failure_point == "finalize":
            mp.delattr(dspy.clients.execution, "finalize")
            expected_exc: type[Exception] = AttributeError
        else:

            def _fail_register(callback: BaseCallback) -> None:
                raise RuntimeError("register failed")

            mp.setattr(dspy.utils, "register_callback", _fail_register)
            expected_exc = RuntimeError

        with pytest.raises(expected_exc):
            instrumentor.instrument(
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
            )

    assert not instrumentor.is_instrumented_by_opentelemetry
    assert instrumentor._callback is None
    for target, original in original_hooks.items():
        assert getattr(*target) is original, target

    instrumentor._uninstrument()

    with instrument(
        instrumentor,
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        assert dspy.Tool(add, name="add")(x=1, y=2) == 3

    assert [s.name for s in span_exporter.get_finished_spans()] == [
        "execute_tool add"
    ]
    for target, original in original_hooks.items():
        assert getattr(*target) is original, target


def test_instrument_and_uninstrument_idempotent_and_unpatch_failure(
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> None:
    original_hooks = {
        target: getattr(*target) for target in _MODULE_HOOK_TARGETS
    }
    instrumentor = DSPyInstrumentor()
    instrumentor._uninstrument()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    real_unregister = dspy.utils.unregister_callback
    callback = instrumentor._callback
    assert callback is not None
    try:
        assert DSPyInstrumentor()._callback is callback
        wrapped_hooks = {
            target: getattr(*target) for target in _MODULE_HOOK_TARGETS
        }
        instrumentor._instrument(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        )
        assert instrumentor._callback is callback
        for target, wrapped in wrapped_hooks.items():
            assert getattr(*target) is wrapped, target

        with monkeypatch.context() as mp:

            def _fail_unregister(cb: BaseCallback) -> None:
                raise RuntimeError("unregister failed")

            mp.setattr(dspy.utils, "unregister_callback", _fail_unregister)
            with pytest.raises(RuntimeError, match="unregister failed"):
                DSPyInstrumentor().uninstrument()

        assert instrumentor._callback is None
        for target, original in original_hooks.items():
            assert getattr(*target) is original, target
    finally:
        real_unregister(callback)
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


def test_callback_survives_configure_and_context(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    seen: list[str] = []

    class _UserCallback(BaseCallback):
        def on_tool_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            seen.append("start")

        def on_tool_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            seen.append("end")

    previous_callbacks = list(dspy.settings.get("callbacks", []))
    tool = dspy.Tool(add, name="add")
    try:
        dspy.configure(callbacks=[])
        assert tool(x=1, y=2) == 3
        with dspy.context(callbacks=[_UserCallback()]):
            assert tool(x=3, y=4) == 7
    finally:
        dspy.configure(callbacks=previous_callbacks)

    assert seen == ["start", "end"]
    assert [s.name for s in span_exporter.get_finished_spans()] == [
        "execute_tool add",
        "execute_tool add",
    ]


def test_instrument_and_uninstrument_from_worker_thread(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = DSPyInstrumentor()

    def _run_in_thread(fn: Callable[[], None]) -> None:
        errors: list[BaseException] = []

        def _target() -> None:
            try:
                fn()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=_target)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        if errors:
            raise errors[0]

    tool = dspy.Tool(add, name="add")
    try:
        _run_in_thread(
            lambda: instrumentor.instrument(
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
            )
        )
        assert tool(x=1, y=2) == 3
        assert [s.name for s in span_exporter.get_finished_spans()] == [
            "execute_tool add"
        ]

        _run_in_thread(instrumentor.uninstrument)
        span_exporter.clear()
        assert tool(x=3, y=4) == 7
        assert span_exporter.get_finished_spans() == ()
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


def test_lifo_context_unwinding_with_user_callback(
    instrument_dspy: DSPyInstrumentor,
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    user_tracer = tracer_provider.get_tracer("user")
    observed_in_end: list[str] = []

    class _UserSpanCallback(BaseCallback):
        def __init__(self) -> None:
            self._active: dict[
                str, tuple[trace.Span, Token[otel_context.Context]]
            ] = {}

        def on_tool_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            span = user_tracer.start_span("user_tool_span")
            token = otel_context.attach(trace.set_span_in_context(span))
            self._active[call_id] = (span, token)

        def on_tool_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            span, token = self._active.pop(call_id)
            observed_in_end.append(trace.get_current_span().name)
            otel_context.detach(token)
            span.end()
            observed_in_end.append(trace.get_current_span().name)

    with dspy.context(callbacks=[_UserSpanCallback()]):
        assert dspy.Tool(add, name="add")(x=2, y=3) == 5

    assert observed_in_end == ["user_tool_span", "execute_tool add"]
    assert not trace.get_current_span().get_span_context().is_valid
    finished = span_exporter.get_finished_spans()
    assert len(finished) == 2
    spans = {s.name: s for s in finished}
    assert spans["user_tool_span"].parent is not None
    assert (
        spans["user_tool_span"].parent.span_id
        == spans["execute_tool add"].context.span_id
    )


def test_user_callback_error_does_not_leak_context(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    class _BrokenCallback(BaseCallback):
        def on_tool_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            raise RuntimeError("start failure")

        def on_tool_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            raise RuntimeError("end failure")

    with dspy.context(callbacks=[_BrokenCallback()]):
        assert dspy.Tool(add, name="add")(x=2, y=3) == 5

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "execute_tool add"
    assert span.status.status_code == StatusCode.UNSET
    assert not trace.get_current_span().get_span_context().is_valid


def test_midflight_uninstrument_finishes_active_span(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = DSPyInstrumentor()
    inner = dspy.Tool(add, name="inner")

    def _outer(x: int) -> int:
        instrumentor.uninstrument()
        return inner(x=x, y=1)

    outer = dspy.Tool(_outer, name="outer")
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        assert outer(x=4) == 5
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "execute_tool outer"
    assert span.status.status_code == StatusCode.UNSET
    assert not trace.get_current_span().get_span_context().is_valid


def test_midflight_uninstrument_lm_finishes_span_with_metadata(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    instrumentor = DSPyInstrumentor()

    class _UninstrumentingEngine:
        def complete(self, request: dspy.lm15.Request) -> dspy.lm15.Response:
            instrumentor.uninstrument()
            return _submit_response()

    lm = dspy.LM(
        "openai/gpt-4o-mini", engine=_UninstrumentingEngine(), cache=False
    )
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    try:
        lm("hello")
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "chat gpt-4o-mini"
    assert span.status.status_code == StatusCode.UNSET
    attrs = span.attributes or {}
    assert attrs.get(GenAI.GEN_AI_RESPONSE_ID) == "resp-submit"
    assert attrs.get(GenAI.GEN_AI_RESPONSE_MODEL) == "gpt-4o-mini"
    assert attrs.get(GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 1
    assert attrs.get(GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 1
    assert dspy_patch._current_lm_response_metadata.get() is None
    assert not trace.get_current_span().get_span_context().is_valid


def test_on_start_enter_failure_cleans_up_span_and_context(
    monkeypatch: pytest.MonkeyPatch,
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    def _rm(query: str, k: int = 1, **kwargs: Any) -> list[SimpleNamespace]:
        return [SimpleNamespace(long_text=f"doc {i}") for i in range(k)]

    def _fail_enter(self: RetrievalInvocation) -> RetrievalInvocation:
        raise RuntimeError("attach failed")

    with dspy.context(rm=_rm):
        with monkeypatch.context() as mp:
            mp.setattr(RetrievalInvocation, "__enter__", _fail_enter)
            assert len(dspy.Retrieve(k=1)("first").passages) == 1

        assert dspy_patch._in_retrieval_invocation.get() is False
        assert not trace.get_current_span().get_span_context().is_valid
        assert len(dspy.Retrieve(k=1)("second").passages) == 1

    failed_span, ok_span = span_exporter.get_finished_spans()
    assert failed_span.status.status_code == StatusCode.ERROR
    assert (failed_span.attributes or {}).get(
        error_attributes.ERROR_TYPE
    ) == "RuntimeError"
    assert ok_span.name == "retrieval"
    assert ok_span.status.status_code == StatusCode.UNSET


def test_retrieve_base_exception_resets_context(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    class _Abort(BaseException):
        pass

    should_abort = True

    def _rm(query: str, k: int = 1, **kwargs: Any) -> list[SimpleNamespace]:
        if should_abort:
            raise _Abort("stop")
        return [SimpleNamespace(long_text="doc")]

    with dspy.context(rm=_rm):
        with pytest.raises(_Abort):
            dspy.Retrieve(k=1)("first")
        assert dspy_patch._in_retrieval_invocation.get() is False
        assert not trace.get_current_span().get_span_context().is_valid

        should_abort = False
        assert len(dspy.Retrieve(k=1)("second").passages) == 1

    failed_span, ok_span = span_exporter.get_finished_spans()
    assert failed_span.status.status_code == StatusCode.ERROR
    assert ok_span.name == "retrieval"
    assert ok_span.status.status_code == StatusCode.UNSET


@pytest.mark.anyio
async def test_async_cancellation_finalizes_spans_and_restores_context(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    expected_error_type = (
        f"{asyncio.CancelledError.__module__}."
        f"{asyncio.CancelledError.__qualname__}"
    )

    tool_started = asyncio.Event()
    tool_ctx_valid_after: list[bool] = []

    async def _slow_tool() -> str:
        tool_started.set()
        await asyncio.Event().wait()
        return "done"

    async def _run_tool() -> None:
        try:
            await dspy.Tool(_slow_tool, name="slow_tool").acall()
        finally:
            tool_ctx_valid_after.append(
                trace.get_current_span().get_span_context().is_valid
            )

    tool_task = asyncio.create_task(_run_tool())
    await tool_started.wait()
    tool_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tool_task

    assert tool_ctx_valid_after == [False]
    (tool_span,) = span_exporter.get_finished_spans()
    assert tool_span.name == "execute_tool slow_tool"
    assert tool_span.status.status_code == StatusCode.ERROR
    assert (tool_span.attributes or {}).get(
        error_attributes.ERROR_TYPE
    ) == expected_error_type

    span_exporter.clear()
    lm_started = asyncio.Event()
    react_ctx_valid_after: list[bool] = []

    class _BlockingAsyncEngine:
        async def complete(
            self, request: dspy.lm15.Request
        ) -> dspy.lm15.Response:
            lm_started.set()
            await asyncio.Event().wait()
            return _submit_response()

    lm = dspy.LM(
        "openai/gpt-4o-mini",
        engine=None,
        async_engine=_BlockingAsyncEngine(),
        cache=False,
    )
    react = dspy.ReAct("question -> answer", tools=[])

    async def _run_react() -> None:
        try:
            with dspy.context(lm=lm):
                await react.acall(question="Wait forever?")
        finally:
            react_ctx_valid_after.append(
                trace.get_current_span().get_span_context().is_valid
            )

    react_task = asyncio.create_task(_run_react())
    await lm_started.wait()
    react_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await react_task

    assert react_ctx_valid_after == [False]
    finished = span_exporter.get_finished_spans()
    assert len(finished) == 2
    spans = {s.name: s for s in finished}
    assert set(spans) == {"chat gpt-4o-mini", "invoke_agent dspy.ReAct"}
    for span in spans.values():
        assert span.status.status_code == StatusCode.ERROR
        assert (span.attributes or {}).get(
            error_attributes.ERROR_TYPE
        ) == expected_error_type


@pytest.mark.anyio
async def test_direct_forward_and_aforward_bypass_callbacks(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    lm = dspy.LM(
        "openai/gpt-4o-mini",
        engine=_SubmitEngine(),
        async_engine=_AsyncSubmitEngine(),
        cache=False,
    )
    react = dspy.ReAct("question -> answer", tools=[])
    with dspy.context(lm=lm):
        assert react.forward(question="2 + 2?").answer == "4"
        assert (await react.aforward(question="2 + 2?")).answer == "4"

    def _rm(query: str, k: int = 1, **kwargs: Any) -> list[SimpleNamespace]:
        return [SimpleNamespace(long_text=f"doc {i}") for i in range(k)]

    with dspy.context(rm=_rm):
        assert len(dspy.Retrieve(k=1).forward(query="q").passages) == 1

    def _embed(texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    emb = dspy.Embeddings(corpus=["a", "b"], embedder=_embed, k=1)
    assert len(emb.forward("a").passages) == 1
    scored = EmbeddingsWithScores(corpus=["a", "b"], embedder=_embed, k=1)
    assert len(scored.forward("a").passages) == 1

    span_names = [s.name for s in span_exporter.get_finished_spans()]
    assert span_names == ["chat gpt-4o-mini", "chat gpt-4o-mini"]
    assert not trace.get_current_span().get_span_context().is_valid


@pytest.mark.anyio
async def test_cloudpickle_tool_while_instrumented(
    instrument_dspy: DSPyInstrumentor,
    span_exporter: InMemorySpanExporter,
) -> None:
    async def _async_add(x: int, y: int) -> int:
        return x + y

    tool = dspy.Tool(add, name="add")
    async_tool = dspy.Tool(_async_add, name="async_add")
    restored = cloudpickle.loads(cloudpickle.dumps(tool))
    restored_call = cloudpickle.loads(cloudpickle.dumps(tool.__call__))
    restored_acall = cloudpickle.loads(cloudpickle.dumps(async_tool.acall))
    assert restored(x=4, y=5) == 9
    assert restored_call(x=1, y=2) == 3
    assert await restored_acall(x=3, y=4) == 7
    assert [s.name for s in span_exporter.get_finished_spans()] == [
        "execute_tool add",
        "execute_tool add",
        "execute_tool async_add",
    ]


def test_react_v2_instrumented_before_lazy_import() -> None:
    script = textwrap.dedent(
        """
        import sys
        import dspy
        from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        assert "dspy.predict.react_v2" not in sys.modules

        class _Engine:
            def complete(self, request):
                return dspy.lm15.Response(
                    id="r1",
                    model="gpt-4o-mini",
                    message=dspy.lm15.Message(
                        role="assistant",
                        parts=(
                            dspy.lm15.ToolCallPart(
                                id="tc1", name="submit", input={"answer": "4"}
                            ),
                        ),
                    ),
                    usage=dspy.lm15.Usage(input_tokens=1, output_tokens=1, total_tokens=2),
                    finish_reason="tool_call",
                )

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        instrumentor = DSPyInstrumentor()
        instrumentor.instrument(tracer_provider=provider)
        try:
            lm = dspy.LM("openai/gpt-4o-mini", engine=_Engine(), cache=False)
            with dspy.context(lm=lm):
                res = dspy.ReActV2("question -> answer", tools=[])(question="2+2?")
            assert res.answer == "4"
        finally:
            instrumentor.uninstrument()

        names = [s.name for s in exporter.get_finished_spans()]
        assert names == ["chat gpt-4o-mini", "invoke_agent dspy.ReActV2"], names
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
