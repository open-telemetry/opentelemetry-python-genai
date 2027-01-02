# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import contextlib
import gc
import sys
from collections.abc import AsyncIterator, Iterator
from types import AsyncGeneratorType, GeneratorType
from typing import Any
from uuid import UUID, uuid4

import openai
import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    BaseCallbackHandler,
    CallbackManagerForLLMRun,
)
from langchain_core.callbacks.manager import CallbackManager
from langchain_core.language_models.llms import LLM
from langchain_core.runnables import (
    RunnableGenerator,
    RunnableLambda,
    RunnableParallel,
)
from langchain_openai import ChatOpenAI, OpenAI

from opentelemetry import context, trace
from opentelemetry.instrumentation.genai.langchain import _run_context
from opentelemetry.instrumentation.genai.langchain.callback_handler import (
    OpenTelemetryLangChainCallbackHandler,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.trace import StatusCode

from ._api import invoke
from .test_execution_context import (
    _HTTP_SCOPE,
    _LC_SCOPE,
    _OPENAI_SCOPE,
    _assert_cancellation,
    _child,
    _spans,
    clients,
    no_detach_errors,
)

__all__ = ["clients", "no_detach_errors"]


_RESPONSES_API = "use_responses_api" in ChatOpenAI.model_fields


def _model(clients: Any, **kwargs: Any) -> ChatOpenAI:
    return ChatOpenAI(
        model="test-model",
        api_key="test",
        http_client=clients.http,
        http_async_client=clients.ahttp,
        **kwargs,
    )


def _llm(clients: Any, **kwargs: Any) -> OpenAI:
    return OpenAI(
        model="test-model",
        api_key="test",
        http_client=clients.http,
        http_async_client=clients.ahttp,
        **kwargs,
    )


class _CompletionCallLLM(LLM):
    """Has no native streaming, so LangChain streams it through invoke."""

    client: openai.OpenAI
    async_client: openai.AsyncOpenAI

    @property
    def _llm_type(self) -> str:
        return "completion-call"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": "test-model"}

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        response = self.client.completions.create(
            model="test-model", prompt=prompt
        )
        return response.choices[0].text

    async def _acall(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        response = await self.async_client.completions.create(
            model="test-model", prompt=prompt
        )
        return response.choices[0].text


def _assert_no_runs() -> None:
    handler = next(
        h
        for h in CallbackManager.configure().handlers
        if isinstance(h, OpenTelemetryLangChainCallbackHandler)
    )
    assert handler._invocation_manager._invocations == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_chat_stream_is_lazy_and_restores_consumer_context(
    clients, span_exporter, tracer_provider, asynchronous: bool
) -> None:
    model = _model(clients)
    config = {"run_id": uuid4(), "tags": ["test"]}
    original_config = dict(config)
    with tracer_provider.get_tracer("test").start_as_current_span(
        "request"
    ) as root:
        before = context.get_current()
        stream = (
            model.astream("hello", config=config)
            if asynchronous
            else model.stream("hello", config=config)
        )
        assert isinstance(
            stream, AsyncGeneratorType if asynchronous else GeneratorType
        )
        assert clients.requests == []
        assert span_exporter.get_finished_spans() == ()
        if asynchronous:
            first = await asyncio.create_task(anext(stream))
        else:
            first = next(stream)
        assert first.content == "answer"
        assert context.get_current() is before
        assert _spans(span_exporter, _LC_SCOPE) == []
        clients.http.get("https://example.test/consumer")
        if asynchronous:
            rest = [chunk async for chunk in stream]
        else:
            rest = list(stream)
        assert "".join(chunk.content for chunk in rest) == ""
        assert context.get_current() is before
    assert config == original_config
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    http, consumer_http = _spans(span_exporter, _HTTP_SCOPE)
    assert model_span.parent == root.get_span_context()
    _child(http, model_span)
    assert consumer_http.parent == root.get_span_context()
    _assert_no_runs()


class _RunIdRecorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.run_ids: list[UUID] = []

    def on_chat_model_start(
        self, *args: Any, run_id: UUID, **kwargs: Any
    ) -> None:
        self.run_ids.append(run_id)

    def on_chain_start(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        self.run_ids.append(run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kind", ["model", "lambda"])
async def test_stream_reads_config_on_first_advancement(
    clients, span_exporter, asynchronous: bool, kind: str
) -> None:
    runnable = (
        _model(clients)
        if kind == "model"
        else RunnableLambda(lambda text: [text], afunc=None)
    )
    recorder = _RunIdRecorder()
    config: dict[str, Any] = {"run_id": uuid4(), "callbacks": [recorder]}
    stream = (
        runnable.astream("hello", config=config)
        if asynchronous
        else runnable.stream("hello", config=config)
    )
    # Nothing ran yet, so a caller may still edit the config it passed.
    assert clients.requests == []
    late_run_id = uuid4()
    config["run_id"] = late_run_id
    if asynchronous:
        assert [chunk async for chunk in stream]
    else:
        assert list(stream)
    assert recorder.run_ids == [late_run_id]
    (span,) = _spans(span_exporter, _LC_SCOPE)
    assert span.name.startswith(
        "chat " if kind == "model" else "invoke_workflow "
    )
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _RESPONSES_API, reason="langchain-openai predates the Responses API"
)
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_stream_restores_consumer_context(
    clients, span_exporter, tracer_provider, asynchronous: bool
) -> None:
    model = _model(clients, use_responses_api=True)
    with tracer_provider.get_tracer("test").start_as_current_span(
        "request"
    ) as root:
        before = context.get_current()
        stream = (
            model.astream("hello") if asynchronous else model.stream("hello")
        )
        if asynchronous:
            first = await asyncio.create_task(anext(stream))
        else:
            first = next(stream)
        assert context.get_current() is before
        clients.http.get("https://example.test/consumer")

        async def drain() -> list[Any]:
            return [chunk async for chunk in stream]

        # Later reads move to another task, so each read must attach and
        # detach within its own frame.
        rest = (
            await asyncio.create_task(drain())
            if asynchronous
            else list(stream)
        )
        assert "answer" in "".join(
            str(chunk.content) for chunk in (first, *rest)
        )
        assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    http, consumer_http = _spans(span_exporter, _HTTP_SCOPE)
    assert model_span.parent == root.get_span_context()
    _child(http, model_span)
    assert consumer_http.parent == root.get_span_context()
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ending", ["provider_error", "caller_error", "close"])
async def test_chat_stream_failure_and_close(
    clients, span_exporter, asynchronous: bool, ending: str
) -> None:
    error = ConnectionError("stream failed")
    if ending == "provider_error":
        clients.stream_error = error
    model = _model(clients)
    stream = model.astream("hello") if asynchronous else model.stream("hello")
    before = context.get_current()
    if ending == "caller_error":
        with pytest.raises(ConnectionError) as raised:
            if asynchronous:
                async with contextlib.aclosing(stream):
                    await anext(stream)
                    raise error
            else:
                with contextlib.closing(stream):
                    next(stream)
                    raise error
        assert raised.value is error
    else:
        if asynchronous:
            await anext(stream)
        else:
            next(stream)
        assert context.get_current() is before
        if ending == "close":
            if asynchronous:
                await stream.aclose()
            else:
                stream.close()
        else:
            with pytest.raises(ConnectionError) as raised:
                if asynchronous:
                    await anext(stream)
                else:
                    next(stream)
            assert raised.value is error
    assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    # A caller error inside closing() only reaches the stream as a close.
    if ending == "provider_error":
        assert model_span.status.status_code == StatusCode.ERROR
        assert (
            model_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
    else:
        assert model_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in model_span.attributes
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("caller_error", [True, False], ids=["raise", "break"])
async def test_chat_stream_dropped_mid_iteration_ends_span(
    clients, span_exporter, asynchronous: bool, caller_error: bool
) -> None:
    error = ValueError("boom")
    model = _model(clients)
    stream = model.astream("hello") if asynchronous else model.stream("hello")
    before = context.get_current()
    with (
        pytest.raises(ValueError) if caller_error else contextlib.nullcontext()
    ) as raised:
        if asynchronous:
            async for _ in stream:
                if caller_error:
                    raise error
                break
        else:
            for _ in stream:
                if caller_error:
                    raise error
                break
    if caller_error:
        assert raised.value is error
    del stream
    gc.collect()
    assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert model_span.status.status_code == StatusCode.ERROR
    assert model_span.attributes[error_attributes.ERROR_TYPE] == "_OTHER"


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "ending", ["complete", "provider_error", "caller_error", "close"]
)
async def test_text_completion_stream_ending(
    clients, span_exporter, tracer_provider, asynchronous: bool, ending: str
) -> None:
    error = ConnectionError("stream failed")
    if ending == "provider_error":
        clients.stream_error = error
    llm = _llm(clients)
    with tracer_provider.get_tracer("test").start_as_current_span(
        "request"
    ) as root:
        before = context.get_current()
        stream = llm.astream("hello") if asynchronous else llm.stream("hello")
        if ending == "complete":
            chunks = []
            if asynchronous:
                async for chunk in stream:
                    assert context.get_current() is before
                    chunks.append(chunk)
            else:
                for chunk in stream:
                    assert context.get_current() is before
                    chunks.append(chunk)
            assert "".join(chunks) == "answer"
        elif ending == "caller_error":
            with pytest.raises(ConnectionError) as raised:
                if asynchronous:
                    async with contextlib.aclosing(stream):
                        await anext(stream)
                        assert context.get_current() is before
                        raise error
                else:
                    with contextlib.closing(stream):
                        next(stream)
                        assert context.get_current() is before
                        raise error
            assert raised.value is error
        elif ending == "close":
            if asynchronous:
                await anext(stream)
                assert context.get_current() is before
                await stream.aclose()
            else:
                next(stream)
                assert context.get_current() is before
                stream.close()
        else:
            with pytest.raises(ConnectionError) as raised:
                if asynchronous:
                    async for _ in stream:
                        assert context.get_current() is before
                else:
                    for _ in stream:
                        assert context.get_current() is before
            assert raised.value is error
        assert context.get_current() is before

    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert model_span.name == "text_completion test-model"
    assert model_span.parent == root.get_span_context()
    (http,) = _spans(span_exporter, _HTTP_SCOPE)
    _child(http, model_span)
    if ending == "complete":
        assert model_span.status.status_code == StatusCode.UNSET
        assert model_span.attributes["gen_ai.response.finish_reasons"] == (
            "stop",
        )
    elif ending in ("caller_error", "close"):
        assert model_span.status.status_code == StatusCode.UNSET
        assert error_attributes.ERROR_TYPE not in model_span.attributes
    else:
        assert model_span.status.status_code == StatusCode.ERROR
        assert (
            model_span.attributes[error_attributes.ERROR_TYPE]
            == "ConnectionError"
        )
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_text_completion_stream_without_native_streaming(
    clients, span_exporter, tracer_provider, asynchronous: bool
) -> None:
    llm = _CompletionCallLLM(
        client=clients.openai, async_client=clients.aopenai
    )
    with tracer_provider.get_tracer("test").start_as_current_span(
        "request"
    ) as root:
        before = context.get_current()
        chunks = []
        if asynchronous:
            async for chunk in llm.astream("hello"):
                assert context.get_current() is before
                chunks.append(chunk)
        else:
            for chunk in llm.stream("hello"):
                assert context.get_current() is before
                chunks.append(chunk)
        assert chunks == ["answer"]
        assert context.get_current() is before

    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert model_span.name == "text_completion test-model"
    assert model_span.parent == root.get_span_context()
    assert model_span.status.status_code == StatusCode.UNSET
    (http,) = _spans(span_exporter, _HTTP_SCOPE)
    _child(http, model_span)
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_interleaved_chat_streams_do_not_share_parents(
    clients, span_exporter, tracer_provider, asynchronous: bool
) -> None:
    model = _model(clients)
    one = model.astream("one") if asynchronous else model.stream("one")
    two = model.astream("two") if asynchronous else model.stream("two")
    with tracer_provider.get_tracer("test").start_as_current_span(
        "one"
    ) as first_parent:
        if asynchronous:
            await anext(one)
        else:
            next(one)
        with tracer_provider.get_tracer("test").start_as_current_span(
            "two"
        ) as second_parent:
            if asynchronous:
                await anext(two)
                assert [chunk async for chunk in one]
                assert [chunk async for chunk in two]
            else:
                next(two)
                assert list(one)
                assert list(two)
            assert trace.get_current_span() is second_parent
        assert trace.get_current_span() is first_parent
    model_spans = _spans(span_exporter, _LC_SCOPE)
    assert {span.parent.span_id for span in model_spans} == {
        first_parent.get_span_context().span_id,
        second_parent.get_span_context().span_id,
    }
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    requests = _spans(span_exporter, _HTTP_SCOPE)
    assert len(requests) == 2
    assert {span.parent.span_id for span in requests} == {
        span.context.span_id for span in model_spans
    }
    for request in requests:
        _child(
            request,
            next(
                span for span in model_spans if span.context == request.parent
            ),
        )
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kind", ["lambda", "generator"])
async def test_runnable_stream_correlates_each_step(
    clients, span_exporter, tracer_provider, asynchronous: bool, kind: str
) -> None:
    def produce(text: str) -> Iterator[str]:
        clients.http.get("https://example.test/produce/one")
        yield text
        clients.http.get("https://example.test/produce/two")
        yield "done"

    async def aproduce(text: str) -> AsyncIterator[str]:
        await clients.ahttp.get("https://example.test/produce/one")
        yield text
        await clients.ahttp.get("https://example.test/produce/two")
        yield "done"

    def transform(inputs: Iterator[str]) -> Iterator[str]:
        for text in inputs:
            yield from produce(text)

    async def atransform(inputs: AsyncIterator[str]) -> AsyncIterator[str]:
        async for text in inputs:
            async for chunk in aproduce(text):
                yield chunk

    if kind == "lambda":
        runnable = RunnableLambda(produce, afunc=aproduce)
    else:
        runnable = RunnableGenerator(transform, atransform=atransform)
    with tracer_provider.get_tracer("test").start_as_current_span(
        "request"
    ) as root:
        before = context.get_current()
        stream = (
            runnable.astream("hello")
            if asynchronous
            else runnable.stream("hello")
        )
        assert clients.requests == []
        if asynchronous:
            assert await anext(stream) == "hello"
        else:
            assert next(stream) == "hello"
        assert context.get_current() is before
        clients.http.get("https://example.test/consumer")
        if asynchronous:
            assert [chunk async for chunk in stream] == ["done"]
        else:
            assert list(stream) == ["done"]
        assert context.get_current() is before
    (workflow,) = _spans(span_exporter, _LC_SCOPE)
    one, consumer, two = _spans(span_exporter, _HTTP_SCOPE)
    _child(one, workflow)
    _child(two, workflow)
    assert consumer.parent == root.get_span_context()
    _assert_no_runs()


@pytest.mark.asyncio
async def test_runnable_stream_task_cancellation(
    clients, span_exporter
) -> None:
    waiting = asyncio.Event()
    errors: list[BaseException] = []

    async def produce(text: str) -> AsyncIterator[str]:
        yield text
        await clients.ahttp.get("https://example.test/waiting")
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as error:
            errors.append(error)
            raise

    stream = RunnableLambda(produce).astream("hello")
    before = context.get_current()
    assert await anext(stream) == "hello"

    async def consume() -> None:
        try:
            await anext(stream)
        except asyncio.CancelledError as error:
            _assert_cancellation(error, errors[0])
            raise
        finally:
            assert context.get_current() is before

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert context.get_current() is before
    (workflow,) = _spans(span_exporter, _LC_SCOPE)
    (http,) = _spans(span_exporter, _HTTP_SCOPE)
    _child(http, workflow)
    assert (
        workflow.attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    _assert_no_runs()


@pytest.mark.asyncio
async def test_chat_stream_task_cancellation(clients, span_exporter) -> None:
    waiting = asyncio.Event()
    clients.stream_waiting = waiting
    stream = _model(clients).astream("hello")
    before = context.get_current()
    assert (await anext(stream)).content == "answer"

    async def consume() -> None:
        try:
            await anext(stream)
        finally:
            assert context.get_current() is before

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    assert (
        model_span.attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    _assert_no_runs()


@pytest.mark.asyncio
async def test_chat_ainvoke_task_cancellation(clients, span_exporter) -> None:
    waiting = asyncio.Event()
    clients.stream_waiting = waiting
    model = _model(clients, streaming=True)
    before = context.get_current()

    async def request() -> None:
        try:
            await model.ainvoke("hello")
        finally:
            assert context.get_current() is before

    task = asyncio.create_task(request())
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    assert (
        model_span.attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
async def test_chat_ainvoke_interrupt(
    clients, span_exporter, error: type[BaseException]
) -> None:
    clients.stream_error = error()
    kwargs: dict[str, Any] = {}
    if sys.version_info < (3, 12) and (
        "stream_chunk_timeout" in ChatOpenAI.model_fields
    ):
        # Before 3.12, asyncio.wait_for reads each chunk in a task of its
        # own and re-raises the interrupt when asyncio.run cancels it, so
        # the loop is left again before this caller's finally runs.
        kwargs["stream_chunk_timeout"] = None
    model = _model(clients, streaming=True, **kwargs)
    restored: list[bool] = []

    async def request() -> None:
        before = context.get_current()
        try:
            await model.ainvoke("hello")
        finally:
            restored.append(context.get_current() is before)

    # Raised in a gather child, either leaves the loop from the task step
    # before the gather resolves, and asyncio.run then cancels the caller.
    # Run it on a loop of its own so this test's loop is not the one left.
    with pytest.raises(error):
        await asyncio.to_thread(asyncio.run, request())
    assert restored == [True]
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    assert model_span.status.status_code == StatusCode.ERROR
    assert model_span.attributes[error_attributes.ERROR_TYPE] == error.__name__
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
async def test_chat_invoke_interrupt(
    clients, span_exporter, error: type[BaseException]
) -> None:
    # generate catches the BaseException around _generate_with_cache and
    # reports it, so the callback handler ends this run.
    clients.stream_error = error()
    model = _model(clients, streaming=True)
    before = context.get_current()
    with pytest.raises(error):
        model.invoke("hello")
    assert context.get_current() is before
    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert _spans(span_exporter, _OPENAI_SCOPE) == []
    assert model_span.status.status_code == StatusCode.ERROR
    assert model_span.attributes[error_attributes.ERROR_TYPE] == error.__name__
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kind", ["lambda", "generator"])
async def test_runnable_stream_close(
    clients, span_exporter, asynchronous: bool, kind: str
) -> None:
    def produce(text: str) -> Iterator[str]:
        clients.http.get("https://example.test/produce")
        yield text
        yield "done"

    async def aproduce(text: str) -> AsyncIterator[str]:
        await clients.ahttp.get("https://example.test/produce")
        yield text
        yield "done"

    def transform(inputs: Iterator[str]) -> Iterator[str]:
        for text in inputs:
            yield from produce(text)

    async def atransform(inputs: AsyncIterator[str]) -> AsyncIterator[str]:
        async for text in inputs:
            async for chunk in aproduce(text):
                yield chunk

    runnable = (
        RunnableLambda(produce, afunc=aproduce)
        if kind == "lambda"
        else RunnableGenerator(transform, atransform=atransform)
    )
    before = context.get_current()
    if asynchronous:
        stream = runnable.astream("hello")
        assert await anext(stream) == "hello"
        await stream.aclose()
    else:
        stream = runnable.stream("hello")
        assert next(stream) == "hello"
        stream.close()
    assert context.get_current() is before
    (workflow,) = _spans(span_exporter, _LC_SCOPE)
    (http,) = _spans(span_exporter, _HTTP_SCOPE)
    _child(http, workflow)
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("composite", ["sequence", "parallel"])
async def test_composite_stream_attaches_each_context_once(
    clients, span_exporter, monkeypatch, asynchronous: bool, composite: str
) -> None:
    attached: list[bool] = []
    original = _run_context.attach

    def attach(ctx: context.Context) -> object:
        # Attaching the current context again is a redundant token.
        attached.append(context.get_current() is ctx)
        return original(ctx)

    monkeypatch.setattr(_run_context, "attach", attach)
    steps = [RunnableLambda(lambda text: text) for _ in range(2)]
    chain = (
        steps[0] | steps[1]
        if composite == "sequence"
        else RunnableParallel(one=steps[0], two=steps[1])
    )
    before = context.get_current()
    if asynchronous:
        chunks = [chunk async for chunk in chain.astream("hello")]
    else:
        chunks = list(chain.stream("hello"))
    assert chunks
    assert context.get_current() is before
    assert attached
    assert not any(attached)
    _assert_no_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("make_model", [_model, _llm], ids=["chat", "text"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_server_address_recorded_on_every_call_path(
    clients,
    span_exporter,
    metric_reader,
    make_model: Any,
    asynchronous: bool,
    streaming: bool,
) -> None:
    sdk = openai.AsyncOpenAI(
        api_key="test",
        http_client=clients.ahttp,
        base_url="https://async.example.com:9443/v1",
    )
    model = make_model(
        clients,
        base_url="https://proxy.example.com:8443/v1",
        async_client=sdk.chat.completions
        if make_model is _model
        else sdk.completions,
    )
    if streaming:
        if asynchronous:
            assert [chunk async for chunk in model.astream("hello")]
        else:
            assert list(model.stream("hello"))
    else:
        await invoke(model, "hello", asynchronous)

    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert model_span.status.status_code == StatusCode.UNSET
    request = clients.requests[-1]
    assert request.url.host == (
        "async.example.com" if asynchronous else "proxy.example.com"
    )
    assert (
        model_span.attributes[server_attributes.SERVER_ADDRESS]
        == request.url.host
    )
    assert (
        model_span.attributes[server_attributes.SERVER_PORT]
        == request.url.port
    )

    points = [
        point
        for resource in metric_reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        if scope.scope.name == _LC_SCOPE
        for metric in scope.metrics
        for point in metric.data.data_points
    ]
    assert points
    for point in points:
        assert (
            point.attributes[server_attributes.SERVER_ADDRESS]
            == request.url.host
        )
        assert (
            point.attributes[server_attributes.SERVER_PORT] == request.url.port
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("make_model", [_model, _llm], ids=["chat", "text"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ending", ["provider_error", "close"])
async def test_server_address_recorded_on_unfinished_stream(
    clients,
    span_exporter,
    make_model: Any,
    asynchronous: bool,
    ending: str,
) -> None:
    if ending == "provider_error":
        clients.stream_error = ConnectionError("stream failed")
    model = make_model(clients, base_url="https://proxy.example.com:8443/v1")
    stream = model.astream("hello") if asynchronous else model.stream("hello")
    if ending == "close":
        if asynchronous:
            await anext(stream)
            await stream.aclose()
        else:
            next(stream)
            stream.close()
    else:
        with pytest.raises(ConnectionError):
            if asynchronous:
                async for _ in stream:
                    pass
            else:
                list(stream)

    (model_span,) = _spans(span_exporter, _LC_SCOPE)
    assert model_span.status.status_code == (
        StatusCode.ERROR if ending == "provider_error" else StatusCode.UNSET
    )
    assert (
        model_span.attributes[server_attributes.SERVER_ADDRESS]
        == "proxy.example.com"
    )
    assert model_span.attributes[server_attributes.SERVER_PORT] == 8443


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_stream_endpoint_is_read_at_first_iteration(
    clients, span_exporter, asynchronous
):
    model = _model(clients, base_url="https://before.example.com/v1")
    other = _model(clients, base_url="https://after.example.com:8443/v1")
    if asynchronous:
        stream = model.astream("hello")
        model.async_client = other.async_client
        model.root_async_client = other.root_async_client
        assert [chunk async for chunk in stream]
    else:
        stream = model.stream("hello")
        model.client = other.client
        model.root_client = other.root_client
        assert list(stream)
    (span,) = _spans(span_exporter, _LC_SCOPE)
    url = clients.requests[-1].url
    assert url.host == "after.example.com"
    assert span.attributes[server_attributes.SERVER_ADDRESS] == url.host
    assert span.attributes[server_attributes.SERVER_PORT] == url.port
