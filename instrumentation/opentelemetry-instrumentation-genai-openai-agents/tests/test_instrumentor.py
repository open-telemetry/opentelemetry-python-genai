# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import nullcontext
from typing import Any
from unittest.mock import AsyncMock, MagicMock, NonCallableMock

import agents
import agents.tracing
import pytest
from agents.tracing.provider import TraceProvider
from openai.types.responses import Response, ResponseCompletedEvent

from opentelemetry import trace
from opentelemetry.context import Context, attach, detach
from opentelemetry.instrumentation.genai.openai_agents import (
    OpenAIAgentsInstrumentor,
)
from opentelemetry.instrumentation.genai.openai_agents.package import (
    _instruments,
)
from opentelemetry.instrumentation.genai.openai_agents.processor import (
    GenAITracingProcessor,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes as ErrorAttrs
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.types import AttributeValue

_SUPPORTS_TOOL_CALL_ID = hasattr(
    agents.tracing.TracingProcessor, "on_function_tool_call_id"
)


def _registered_processors() -> tuple:
    get_processors = getattr(agents.tracing, "get_trace_processors", None)
    if get_processors is not None:
        return get_processors()
    provider = agents.tracing.get_trace_provider()
    multi = getattr(provider, "_multi_processor", None)
    return tuple(getattr(multi, "_processors", ()))


def _our_processors():
    return [
        p
        for p in _registered_processors()
        if isinstance(p, GenAITracingProcessor)
    ]


def _assert_agent_call_metrics(
    metric_reader: InMemoryMetricReader,
    span_exporter: InMemorySpanExporter,
    *,
    inference_calls: int | None = 2,
    tool_calls: int | None = 1,
    invocations: int = 1,
) -> None:
    data = metric_reader.get_metrics_data()
    assert data is not None
    metrics = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    for name, calls in (
        ("gen_ai.invoke_agent.inference_calls", inference_calls),
        ("gen_ai.invoke_agent.tool_calls", tool_calls),
    ):
        if calls is None:
            assert name not in metrics
        else:
            (point,) = metrics[name].data.data_points
            assert point.attributes == {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "test_agent",
            }
            assert point.count == invocations
            assert point.sum == calls
            assert isinstance(point.sum, int)
        assert all(
            name not in (span.attributes or {})
            for span in span_exporter.get_finished_spans()
        )


def _usage_payload(tokens: tuple[int, int] | None) -> dict[str, Any] | None:
    if tokens is None:
        return None
    input_tokens, output_tokens = tokens
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + output_tokens,
    }


def _mock_model(
    *outputs: list[dict[str, Any]],
    usage: Sequence[tuple[int, int] | None] | None = None,
) -> MagicMock:
    usages = list(usage) if usage is not None else [None] * len(outputs)
    responses = [
        Response.model_validate(
            {
                "id": f"resp_{index}",
                "object": "response",
                "created_at": 0,
                "model": "test-model",
                "output": output,
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": _usage_payload(tokens),
            }
        )
        for index, (output, tokens) in enumerate(
            zip(outputs, usages, strict=True)
        )
    ]
    model = MagicMock(spec=agents.Model)
    model.get_response.side_effect = [
        agents.ModelResponse(
            output=response.output,
            usage=agents.Usage(
                requests=1,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
            )
            if response.usage is not None
            else agents.Usage(),
            response_id=response.id,
        )
        for response in responses
    ]

    async def stream_response(
        *args: Any, **kwargs: Any
    ) -> AsyncIterator[ResponseCompletedEvent]:
        yield ResponseCompletedEvent(
            type="response.completed",
            response=responses.pop(0),
            sequence_number=0,
        )

    model.stream_response.side_effect = stream_response
    return model


_FINAL_MESSAGE = {
    "type": "message",
    "id": "msg_final",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "Done", "annotations": []}],
}


def test_instrumentation_dependencies_exposed() -> None:
    instrumentor = OpenAIAgentsInstrumentor()
    assert instrumentor.instrumentation_dependencies() == _instruments


def test_instrument_adds_processor_alongside_default() -> None:
    instrumentor = OpenAIAgentsInstrumentor()
    pre_count = len(_registered_processors())
    try:
        instrumentor.instrument()
        post = _registered_processors()
        # Default processor stays in place, ours is appended.
        assert len(post) == pre_count + 1
        assert len(_our_processors()) == 1
    finally:
        instrumentor.uninstrument()
    assert len(_our_processors()) == 0


@pytest.mark.parametrize("disable_openai_trace_export", [False, True])
def test_uninstrument_after_reinstantiation(
    disable_openai_trace_export: bool,
) -> None:
    baseline = _registered_processors()
    runner_methods = {
        name: agents.Runner.__dict__[name]
        for name in ("run", "run_sync", "run_streamed")
    }
    instrumentor = OpenAIAgentsInstrumentor()
    instrumentor.instrument(
        disable_openai_trace_export=disable_openai_trace_export,
    )
    try:
        assert len(_our_processors()) == 1
    finally:
        OpenAIAgentsInstrumentor().uninstrument()
    assert len(_our_processors()) == 0
    assert _registered_processors() == baseline
    assert all(
        agents.Runner.__dict__[name] is method
        for name, method in runner_methods.items()
    )


def test_instrument_with_disable_openai_trace_export_replaces_processors() -> (
    None
):
    # Make sure the default processor is registered before we start,
    # so the "replace" behavior is observable.
    agents.tracing.set_trace_processors(
        [agents.tracing.processors.default_processor()]
    )
    instrumentor = OpenAIAgentsInstrumentor()
    try:
        instrumentor.instrument(disable_openai_trace_export=True)
        post = _registered_processors()
        assert len(post) == 1
        assert isinstance(post[0], GenAITracingProcessor)
    finally:
        instrumentor.uninstrument()


@pytest.mark.parametrize(
    ("env_value", "argument", "replaces_default"),
    [
        ("true", None, True),
        (" TRUE ", None, True),
        ("1", None, False),
        ("FALSE", None, False),
        ("invalid", None, False),
        ("true", False, False),
        ("false", True, True),
    ],
)
def test_disable_openai_trace_export_environment(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    argument: bool | None,
    replaces_default: bool,
) -> None:
    monkeypatch.setenv(
        "OTEL_PYTHON_OPENAI_AGENTS_DISABLE_TRACE_EXPORT",
        env_value,
    )
    baseline = _registered_processors()
    kwargs = (
        {} if argument is None else {"disable_openai_trace_export": argument}
    )
    instrumentor = OpenAIAgentsInstrumentor()
    try:
        instrumentor.instrument(**kwargs)
        processors = _registered_processors()
        if replaces_default:
            assert len(processors) == 1
            assert isinstance(processors[0], GenAITracingProcessor)
        else:
            assert len(processors) == len(baseline) + 1
            assert processors[:-1] == baseline
            assert isinstance(processors[-1], GenAITracingProcessor)
    finally:
        instrumentor.uninstrument()
    assert _registered_processors() == baseline


def test_uninstrument_restores_processors_in_replace_mode() -> None:
    baseline = [
        agents.tracing.processors.default_processor(),
        agents.tracing.processors.default_processor(),
    ]
    agents.tracing.set_trace_processors(baseline)

    instrumentor = OpenAIAgentsInstrumentor()
    try:
        instrumentor.instrument(disable_openai_trace_export=True)
        replaced = _registered_processors()
        assert len(replaced) == 1
        assert isinstance(replaced[0], GenAITracingProcessor)
    finally:
        instrumentor.uninstrument()

    restored = _registered_processors()
    assert restored == tuple(baseline)


def test_double_instrument_is_noop() -> None:
    instrumentor = OpenAIAgentsInstrumentor()
    try:
        instrumentor.instrument()
        first = _our_processors()
        instrumentor.instrument()
        second = _our_processors()
        assert len(first) == 1 and len(second) == 1
        assert first[0] is second[0]
    finally:
        instrumentor.uninstrument()


def test_double_uninstrument_is_noop() -> None:
    instrumentor = OpenAIAgentsInstrumentor()
    instrumentor.instrument()
    instrumentor.uninstrument()
    instrumentor.uninstrument()  # must not raise


@agents.function_tool
def _failing_tool() -> str:
    raise ValueError("database connection failed")


@agents.function_tool
def _get_weather(city: str) -> str:
    """Return a canned forecast for the requested city."""

    return f"The forecast for {city} is sunny."


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_runner_records_tool_call_arguments(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        agent = agents.Agent(
            name="test_agent",
            model="gpt-4o-mini",
            tools=[_get_weather],
        )
        await agents.Runner.run(agent, "what is the weather in Barcelona?")

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    assert "execute_tool _get_weather" in spans
    tool_span = spans["execute_tool _get_weather"]
    assert tool_span.attributes is not None
    if _SUPPORTS_TOOL_CALL_ID:
        assert (
            tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID]
            == "call_47t9aH50qU357sccNgrzt01I"
        )
        assert isinstance(tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID], str)
    else:
        assert GenAI.GEN_AI_TOOL_CALL_ID not in tool_span.attributes
    assert tool_span.attributes["gen_ai.tool.call.arguments"] == {
        "city": "Barcelona"
    }
    assert (
        tool_span.attributes["gen_ai.tool.call.result"]
        == "The forecast for Barcelona is sunny."
    )
    _assert_agent_call_metrics(metric_reader, span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_runner_failing_tool_records_span_error(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        agent = agents.Agent(
            name="test_agent",
            model="gpt-4o-mini",
            tools=[_failing_tool],
        )
        result = await agents.Runner.run(agent, "run tool")

    tool_outputs = [
        item.output
        for item in result.new_items
        if isinstance(item, agents.ToolCallOutputItem)
    ]
    assert len(tool_outputs) == 1

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    assert "execute_tool _failing_tool" in spans
    tool_span = spans["execute_tool _failing_tool"]
    assert tool_span.status.status_code is StatusCode.ERROR
    assert tool_span.status.description
    assert tool_span.attributes is not None
    if _SUPPORTS_TOOL_CALL_ID:
        assert (
            tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID]
            == "call_kgILf35ue3wMpYu9kIkCnpRT"
        )
        assert isinstance(tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID], str)
    else:
        assert GenAI.GEN_AI_TOOL_CALL_ID not in tool_span.attributes
    assert tool_span.attributes["error.type"] == "_OTHER"
    assert tool_span.attributes["gen_ai.tool.call.result"] == tool_outputs[0]
    _assert_agent_call_metrics(metric_reader, span_exporter)


@pytest.mark.parametrize(
    "runner", ["run", "run_sync", "run_streamed", "run_streamed_positional"]
)
def test_runner_entry_points_preserve_hooks(
    runner: str,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    model = _mock_model([_FINAL_MESSAGE])
    application_hooks = MagicMock(spec=type(agents.RunHooks()))
    agent = agents.Agent(name="test_agent", model=model)
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        if runner == "run_sync":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                agents.Runner.run_sync(agent, "hello", hooks=application_hooks)
            finally:
                loop.close()
                asyncio.set_event_loop(None)
        else:

            async def run() -> None:
                if runner == "run":
                    await agents.Runner.run(
                        agent, "hello", hooks=application_hooks
                    )
                else:
                    if runner == "run_streamed_positional":
                        result = agents.Runner.run_streamed(
                            agent, "hello", None, 10, application_hooks
                        )
                    else:
                        result = agents.Runner.run_streamed(
                            agent, "hello", hooks=application_hooks
                        )
                    async for _ in result.stream_events():
                        pass

            asyncio.run(run())
    application_hooks.on_agent_start.assert_awaited_once()
    application_hooks.on_agent_end.assert_awaited_once()
    application_hooks.on_llm_start.assert_awaited_once()
    application_hooks.on_llm_end.assert_awaited_once()
    _assert_agent_call_metrics(
        metric_reader, span_exporter, inference_calls=1, tool_calls=0
    )


@pytest.mark.asyncio
async def test_manual_agent_spans_do_not_record_call_counts(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    runner_finished = asyncio.Event()
    background_tasks: list[asyncio.Task[None]] = []

    async def emit_after_run() -> None:
        await runner_finished.wait()
        with agents.agent_span(name="test_agent"):
            pass

    async def on_agent_start(*args: Any, **kwargs: Any) -> None:
        with agents.agent_span(name="test_agent"):
            pass
        background_tasks.append(asyncio.create_task(emit_after_run()))

    application_hooks = MagicMock(spec=type(agents.RunHooks()))
    application_hooks.on_agent_start.side_effect = on_agent_start
    agent = agents.Agent(
        name="test_agent", model=_mock_model([_FINAL_MESSAGE])
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        await agents.Runner.run(agent, "hello", hooks=application_hooks)
        runner_finished.set()
        await asyncio.gather(*background_tasks)
    _assert_agent_call_metrics(
        metric_reader, span_exporter, inference_calls=1, tool_calls=0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("runner", ["run", "run_streamed"])
async def test_pre_start_abort_omits_call_counts(
    runner: str,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    agent = agents.Agent(
        name="test_agent", model=_mock_model([_FINAL_MESSAGE])
    )
    application_hooks = MagicMock(spec=type(agents.RunHooks()))
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with pytest.raises(agents.MaxTurnsExceeded):
            if runner == "run":
                await agents.Runner.run(
                    agent, "hello", max_turns=0, hooks=application_hooks
                )
            else:
                result = agents.Runner.run_streamed(
                    agent, "hello", max_turns=0, hooks=application_hooks
                )
                async for _ in result.stream_events():
                    pass
        with agents.trace("manual"), agents.agent_span(name="test_agent"):
            pass
    application_hooks.on_agent_start.assert_not_awaited()
    _assert_agent_call_metrics(
        metric_reader, span_exporter, inference_calls=None, tool_calls=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("used_tools", [0, 1])
async def test_unused_function_tools_preserve_call_counts(
    used_tools: int,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    tool_call = {
        "type": "function_call",
        "id": "fc_weather",
        "call_id": "call_weather",
        "name": _get_weather.name,
        "arguments": '{"city":"Barcelona"}',
    }
    outputs = (
        [[tool_call], [_FINAL_MESSAGE]] if used_tools else [[_FINAL_MESSAGE]]
    )
    agent = agents.Agent(
        name="test_agent",
        model=_mock_model(*outputs),
        tools=[_get_weather, _failing_tool],
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        await agents.Runner.run(agent, "hello")
        agent.model = _mock_model([_FINAL_MESSAGE])
        await agents.Runner.run(agent, "hello again")
    _assert_agent_call_metrics(
        metric_reader,
        span_exporter,
        inference_calls=2 + used_tools,
        tool_calls=used_tools,
        invocations=2,
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    not hasattr(agents.ModelSettings, "retry"),
    reason="This SDK does not support runner-managed model retries",
)
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("exhausted", [False, True])
async def test_model_retries_count_one_logical_inference_call(
    streaming: bool,
    exhausted: bool,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    model = _mock_model([_FINAL_MESSAGE])
    failures = 3 if exhausted else 2
    model.get_retry_advice = MagicMock(return_value=None)
    if streaming:
        original_stream = model.stream_response.side_effect

        async def stream_response(
            *args: Any, **kwargs: Any
        ) -> AsyncIterator[ResponseCompletedEvent]:
            if model.stream_response.call_count <= failures:
                raise ValueError("model failed")
            async for event in original_stream(*args, **kwargs):
                yield event

        model.stream_response.side_effect = stream_response
    else:
        model.get_response.side_effect = [
            ValueError("model failed") for _ in range(failures)
        ] + list(model.get_response.side_effect)
    retry_policy = MagicMock(return_value=True)
    agent = agents.Agent(
        name="test_agent",
        model=model,
        model_settings=agents.ModelSettings(
            retry=agents.ModelRetrySettings(
                max_retries=2,
                policy=retry_policy,
                backoff={"initial_delay": 0, "max_delay": 0, "jitter": False},
            )
        ),
    )
    application_hooks = MagicMock(spec=type(agents.RunHooks()))

    async def run() -> None:
        if streaming:
            result = agents.Runner.run_streamed(
                agent, "hello", hooks=application_hooks
            )
            async for _ in result.stream_events():
                pass
        else:
            await agents.Runner.run(agent, "hello", hooks=application_hooks)

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        if exhausted:
            with pytest.raises(ValueError, match="model failed"):
                await run()
        else:
            await run()
    model_method = model.stream_response if streaming else model.get_response
    assert model_method.call_count == 3
    assert retry_policy.call_count == 2
    application_hooks.on_llm_start.assert_awaited_once()
    assert application_hooks.on_llm_end.await_count == (0 if exhausted else 1)
    _assert_agent_call_metrics(
        metric_reader, span_exporter, inference_calls=1, tool_calls=0
    )


@pytest.mark.asyncio
async def test_failed_inference_records_call_count(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    model = _mock_model()
    model.get_response.side_effect = ValueError("model failed")
    model.get_retry_advice = MagicMock(return_value=None)
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        agent = agents.Agent(name="test_agent", model=model)
        with pytest.raises(ValueError, match="model failed"):
            await agents.Runner.run(agent, "hello")
    _assert_agent_call_metrics(
        metric_reader, span_exporter, inference_calls=1, tool_calls=0
    )


def _invoke_agent_usage(
    span_exporter: InMemorySpanExporter,
) -> dict[str, tuple[Any, Any]]:
    return {
        attributes["gen_ai.agent.name"]: (
            attributes.get("gen_ai.usage.input_tokens"),
            attributes.get("gen_ai.usage.output_tokens"),
        )
        for span in span_exporter.get_finished_spans()
        if (attributes := span.attributes or {}).get("gen_ai.operation.name")
        == "invoke_agent"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ([(10, 3), (20, 5)], (30, 8)),
        ([(0, 3), (20, 0)], (20, 3)),
        ([(10, 0), (20, 0)], (30, 0)),
        ([(0, 3), (0, 5)], (0, 8)),
        ([(10, 3), None], (None, None)),
        ([None, (20, 5)], (None, None)),
        ([None, None], (None, None)),
    ],
)
async def test_invoke_agent_records_token_usage(
    streaming: bool,
    usage: list[tuple[int, int] | None],
    expected: tuple[int | None, int | None],
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    tool_call = {
        "type": "function_call",
        "id": "fc_weather",
        "call_id": "call_weather",
        "name": _get_weather.name,
        "arguments": '{"city":"Barcelona"}',
    }
    agent = agents.Agent(
        name="test_agent",
        model=_mock_model([tool_call], [_FINAL_MESSAGE], usage=usage),
        tools=[_get_weather],
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        if streaming:
            result = agents.Runner.run_streamed(agent, "hello")
            async for _ in result.stream_events():
                pass
        else:
            await agents.Runner.run(agent, "hello")
    recorded = _invoke_agent_usage(span_exporter)
    assert recorded == {"test_agent": expected}
    assert all(
        isinstance(tokens, int)
        for tokens in recorded["test_agent"]
        if tokens is not None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_handoff_records_token_usage_per_agent(
    streaming: bool,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    specialist = agents.Agent(
        name="specialist",
        model=_mock_model([_FINAL_MESSAGE], usage=[(20, 5)]),
    )
    handoff_call = {
        "type": "function_call",
        "id": "fc_handoff",
        "call_id": "call_handoff",
        "name": agents.handoff(specialist).tool_name,
        "arguments": "{}",
    }
    triage = agents.Agent(
        name="triage",
        model=_mock_model([handoff_call], usage=[(10, 3)]),
        handoffs=[specialist],
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        if streaming:
            result = agents.Runner.run_streamed(triage, "hello")
            async for _ in result.stream_events():
                pass
        else:
            await agents.Runner.run(triage, "hello")
    assert _invoke_agent_usage(span_exporter) == {
        "triage": (10, 3),
        "specialist": (20, 5),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_failed_inference_keeps_prior_token_usage(
    streaming: bool,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    tool_call = {
        "type": "function_call",
        "id": "fc_weather",
        "call_id": "call_weather",
        "name": _get_weather.name,
        "arguments": '{"city":"Barcelona"}',
    }
    model = _mock_model([tool_call], usage=[(10, 3)])
    model.get_retry_advice = MagicMock(return_value=None)
    if streaming:
        original_stream = model.stream_response.side_effect

        async def stream_response(
            *args: Any, **kwargs: Any
        ) -> AsyncIterator[ResponseCompletedEvent]:
            if model.stream_response.call_count > 1:
                raise ValueError("model failed")
            async for event in original_stream(*args, **kwargs):
                yield event

        model.stream_response.side_effect = stream_response
    else:
        model.get_response.side_effect = [
            *model.get_response.side_effect,
            ValueError("model failed"),
        ]
    agent = agents.Agent(name="test_agent", model=model, tools=[_get_weather])
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with pytest.raises(ValueError, match="model failed"):
            if streaming:
                result = agents.Runner.run_streamed(agent, "hello")
                async for _ in result.stream_events():
                    pass
            else:
                await agents.Runner.run(agent, "hello")
    assert _invoke_agent_usage(span_exporter) == {"test_agent": (10, 3)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_class", "tool_name"),
    [
        ("ComputerTool", "computer"),
        ("LocalShellTool", "local_shell"),
        ("ShellTool", "shell"),
        ("ShellTool", "run_commands"),
        ("ApplyPatchTool", "apply_patch"),
        ("ApplyPatchTool", "edit_files"),
        ("WebSearchTool", "web_search"),
    ],
)
async def test_runner_counts_client_side_tools(
    tool_class: str,
    tool_name: str,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    factory = getattr(agents, tool_class, None)
    if factory is None:
        pytest.skip(f"{tool_class} is unavailable in this SDK version")
    executor = AsyncMock(return_value="ok")
    if tool_class == "ComputerTool":
        computer = NonCallableMock(spec=agents.AsyncComputer)
        computer.environment = "browser"
        computer.dimensions = (100, 100)
        computer.screenshot.return_value = "c2NyZWVu"
        tool = factory(computer=computer)
        payload = {
            "type": "computer_call",
            "action": {"type": "click", "button": "left", "x": 1, "y": 1},
            "pending_safety_checks": [],
        }
    elif tool_class == "LocalShellTool":
        tool = factory(executor=executor)
        payload = {
            "type": "local_shell_call",
            "action": {"type": "exec", "command": ["echo", "test"], "env": {}},
        }
    elif tool_class == "ShellTool":
        tool = factory(executor=executor, name=tool_name)
        payload = {
            "type": "shell_call",
            "name": tool_name,
            "action": {"commands": ["echo test"]},
        }
    elif tool_class == "ApplyPatchTool":
        editor = MagicMock()
        editor.create_file = AsyncMock(return_value=None)
        tool = factory(editor=editor, name=tool_name)
        payload = {
            "type": "apply_patch_call",
            "name": tool_name,
            "operation": {
                "type": "create_file",
                "path": "test.txt",
                "diff": "+test",
            },
        }
    else:
        tool = factory()
        payload = {
            "type": "web_search_call",
            "action": {"type": "search", "query": "weather"},
        }
    payload.update(id="tool_1", call_id="call_1", status="completed")
    provider_executed = tool_class == "WebSearchTool"
    outputs = (
        [[payload, _FINAL_MESSAGE]]
        if provider_executed
        else [[payload], [_FINAL_MESSAGE]]
    )
    application_hooks = MagicMock(spec=type(agents.RunHooks()))
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        agent = agents.Agent(
            name="test_agent", model=_mock_model(*outputs), tools=[tool]
        )
        result = await agents.Runner.run(
            agent, "run tool", hooks=application_hooks
        )
    executed_calls = sum(
        isinstance(item, agents.ToolCallOutputItem)
        for item in result.new_items
    )
    assert application_hooks.on_tool_start.await_count == executed_calls
    assert application_hooks.on_tool_end.await_count == executed_calls
    if tool_class == "LocalShellTool":
        # SDK 0.3.3 accepts local-shell requests without dispatching them.
        assert executor.await_count == executed_calls
    elif tool_class == "ShellTool":
        executor.assert_awaited_once()
    elif tool_class == "ComputerTool":
        computer.click.assert_awaited_once_with(1, 1, "left")
    elif tool_class == "ApplyPatchTool":
        editor.create_file.assert_awaited_once()
    if tool_class != "LocalShellTool":
        assert executed_calls == (0 if provider_executed else 1)
    _assert_agent_call_metrics(
        metric_reader,
        span_exporter,
        inference_calls=1 if provider_executed else 2,
        tool_calls=executed_calls,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_handoff_records_call_counts_per_agent(
    streaming: bool,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    specialist = agents.Agent(
        name="weather_specialist",
        model=_mock_model(
            [
                {
                    "type": "function_call",
                    "id": "fc_weather",
                    "call_id": "call_weather",
                    "name": _get_weather.name,
                    "arguments": '{"city":"Barcelona"}',
                }
            ],
            [_FINAL_MESSAGE],
        ),
        tools=[_get_weather],
    )
    triage = agents.Agent(
        name="triage",
        model=_mock_model(
            [
                {
                    "type": "function_call",
                    "id": "fc_handoff",
                    "call_id": "call_handoff",
                    "name": agents.Handoff.default_tool_name(specialist),
                    "arguments": "{}",
                }
            ]
        ),
        handoffs=[specialist],
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        if streaming:
            result = agents.Runner.run_streamed(triage, "weather?")
            async for _ in result.stream_events():
                pass
        else:
            await agents.Runner.run(triage, "weather?")

    agent_names = sorted(
        (span.attributes or {})[GenAI.GEN_AI_AGENT_NAME]
        for span in span_exporter.get_finished_spans()
        if span.name.startswith("invoke_agent ")
    )
    assert agent_names == ["triage", "weather_specialist"]

    data = metric_reader.get_metrics_data()
    assert data is not None
    metrics = {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    for name, expected in (
        (
            "gen_ai.invoke_agent.inference_calls",
            {"triage": (1, 1), "weather_specialist": (1, 2)},
        ),
        (
            "gen_ai.invoke_agent.tool_calls",
            {"triage": (1, 0), "weather_specialist": (1, 1)},
        ),
    ):
        assert {
            (point.attributes or {})[GenAI.GEN_AI_AGENT_NAME]: (
                point.count,
                point.sum,
            )
            for point in metrics[name].data.data_points
        } == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_spans_are_current_only_inside_their_work(
    streaming: bool,
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    current: dict[str, list[int]] = {"model": [], "tool": []}

    def _current_span_id() -> int:
        return trace.get_current_span().get_span_context().span_id

    @agents.function_tool
    def get_weather(city: str) -> str:
        current["tool"].append(_current_span_id())
        return f"The forecast for {city} is sunny."

    tool_call = {
        "type": "function_call",
        "id": "fc_weather",
        "call_id": "call_weather",
        "name": get_weather.name,
        "arguments": '{"city":"Barcelona"}',
    }
    model = _mock_model([tool_call], [_FINAL_MESSAGE])
    get_response = model.get_response.side_effect
    stream_response = model.stream_response.side_effect

    async def recording_get_response(*args: Any, **kwargs: Any) -> Any:
        current["model"].append(_current_span_id())
        return next(get_response)

    async def recording_stream_response(
        *args: Any, **kwargs: Any
    ) -> AsyncIterator[ResponseCompletedEvent]:
        current["model"].append(_current_span_id())
        async for event in stream_response(*args, **kwargs):
            yield event

    model.get_response.side_effect = recording_get_response
    model.stream_response.side_effect = recording_stream_response
    agent = agents.Agent(name="test_agent", model=model, tools=[get_weather])

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with tracer_provider.get_tracer("test").start_as_current_span(
            "caller"
        ) as caller:
            if streaming:
                result = agents.Runner.run_streamed(agent, "hello")
                assert trace.get_current_span() is caller
                async for _ in result.stream_events():
                    assert trace.get_current_span() is caller
            else:
                await agents.Runner.run(agent, "hello")
            assert trace.get_current_span() is caller

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    caller_span = spans["caller"]
    workflow_span = spans["invoke_workflow"]
    assert "gen_ai.agent.name" not in (workflow_span.attributes or {})
    agent_span = spans["invoke_agent test_agent"]
    tool_span = spans["execute_tool get_weather"]
    assert workflow_span.parent is not None
    assert workflow_span.parent.span_id == caller_span.context.span_id
    assert agent_span.parent is not None
    assert agent_span.parent.span_id == workflow_span.context.span_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id
    assert current["model"] == [agent_span.context.span_id] * 2
    assert current["tool"] == [tool_span.context.span_id]


@pytest.mark.parametrize(
    ("sdk_agent_name", "ambient_mode", "expected_agent_name"),
    [
        ("sdk_parent", "missing", "sdk_parent"),
        ("sdk_parent", "conflicting", "sdk_parent"),
        ("", "conflicting", None),
    ],
    ids=["missing-ambient", "conflicting-ambient", "empty-sdk-parent"],
)
def test_function_span_sampler_uses_sdk_parent_over_ambient_context(
    sdk_agent_name: str,
    ambient_mode: str,
    expected_agent_name: str | None,
    sampled_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    sampling_tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
) -> None:
    other_handler = TelemetryHandler(tracer_provider=sampling_tracer_provider)

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=sampling_tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with (
            agents.trace("sdk_parent_lookup"),
            agents.agent_span(name=sdk_agent_name),
        ):
            if ambient_mode == "missing":
                token = attach(Context())
                try:
                    with agents.function_span(name="get_weather"):
                        pass
                finally:
                    detach(token)
            else:
                with other_handler.invoke_local_agent(
                    agent_name="wrong_ambient"
                ):
                    with agents.function_span(name="get_weather"):
                        pass

    tool_start_attrs = dict(sampled_spans)["execute_tool get_weather"]
    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    if expected_agent_name is None:
        assert GenAI.GEN_AI_AGENT_NAME not in tool_start_attrs
        assert GenAI.GEN_AI_AGENT_NAME not in tool_span.attributes
    else:
        assert tool_start_attrs[GenAI.GEN_AI_AGENT_NAME] == expected_agent_name
        assert isinstance(tool_start_attrs[GenAI.GEN_AI_AGENT_NAME], str)
        assert (
            tool_span.attributes[GenAI.GEN_AI_AGENT_NAME]
            == expected_agent_name
        )


@pytest.mark.parametrize("via_intermediate", [False, True])
def test_function_span_under_agent_sets_agent_name_at_span_start(
    via_intermediate: bool,
    sampled_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    sampling_tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
) -> None:
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=sampling_tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with (
            agents.trace("agent_name_at_start"),
            agents.agent_span(name="weather_specialist"),
            agents.handoff_span(
                from_agent="triage", to_agent="weather_specialist"
            )
            if via_intermediate
            else nullcontext(),
        ):
            if via_intermediate:
                # Clear OTel context so this exercises SDK parent_id traversal
                # through the intermediate span rather than ambient fallback.
                token = attach(Context())
                try:
                    with agents.function_span(name="get_weather"):
                        pass
                finally:
                    detach(token)
            else:
                with agents.function_span(name="get_weather"):
                    pass

    tool_start_attrs = dict(sampled_spans)["execute_tool get_weather"]
    assert tool_start_attrs[GenAI.GEN_AI_AGENT_NAME] == "weather_specialist"
    assert isinstance(tool_start_attrs[GenAI.GEN_AI_AGENT_NAME], str)

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    assert (
        tool_span.attributes[GenAI.GEN_AI_AGENT_NAME] == "weather_specialist"
    )
    assert isinstance(tool_span.attributes[GenAI.GEN_AI_AGENT_NAME], str)


@pytest.mark.parametrize("nested_under_named_agent", [False, True])
def test_function_span_under_unnamed_agent_omits_agent_name(
    nested_under_named_agent: bool,
    sampled_spans: list[tuple[str, dict[str, AttributeValue]]],
    span_exporter: InMemorySpanExporter,
    sampling_tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
) -> None:
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=sampling_tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with (
            agents.trace("unnamed_agent"),
            agents.agent_span(name="outer_agent")
            if nested_under_named_agent
            else nullcontext(),
            agents.agent_span(name=""),
            agents.function_span(name="get_weather"),
        ):
            pass

    tool_start_attrs = dict(sampled_spans)["execute_tool get_weather"]
    assert GenAI.GEN_AI_AGENT_NAME not in tool_start_attrs

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    assert GenAI.GEN_AI_AGENT_NAME not in tool_span.attributes


def test_function_span_inherits_trace_group_id_as_conversation_id(
    tracer_provider: TracerProvider,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: InMemorySpanExporter,
) -> None:
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with (
            agents.trace("Agent workflow", group_id="chat-thread-42"),
            agents.agent_span(name="weather_specialist"),
            agents.function_span(name="get_weather"),
        ):
            pass

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool get_weather"
    )
    assert tool_span.attributes is not None
    assert (
        tool_span.attributes[GenAI.GEN_AI_CONVERSATION_ID] == "chat-thread-42"
    )
    assert isinstance(tool_span.attributes[GenAI.GEN_AI_CONVERSATION_ID], str)
    assert GenAI.GEN_AI_TOOL_CALL_ID not in tool_span.attributes


@pytest.mark.parametrize("runner", ["run", "run_sync", "run_streamed"])
@pytest.mark.parametrize("capture_mode", ["NO_CONTENT", "SPAN_ONLY"])
def test_runner_records_tool_call_id(
    runner: str,
    capture_mode: str,
    vcr: Any,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    cassette = (
        "test_runner_streamed_records_tool_call_id.yaml"
        if runner == "run_streamed"
        else "test_runner_records_tool_call_arguments.yaml"
    )
    agent = agents.Agent(
        name="test_agent",
        model="gpt-4o-mini",
        tools=[_get_weather],
    )
    with vcr.use_cassette(cassette):
        with instrument(
            OpenAIAgentsInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=capture_mode,
        ):
            if runner == "run_sync":
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    agents.Runner.run_sync(
                        agent, "what is the weather in Barcelona?"
                    )
                finally:
                    loop.close()
                    asyncio.set_event_loop(None)
            else:

                async def _run() -> None:
                    if runner == "run":
                        await agents.Runner.run(
                            agent, "what is the weather in Barcelona?"
                        )
                    else:
                        result = agents.Runner.run_streamed(
                            agent, "what is the weather in Barcelona?"
                        )
                        async for _ in result.stream_events():
                            pass

                asyncio.run(_run())

    tool_span = next(
        s
        for s in span_exporter.get_finished_spans()
        if s.name == f"execute_tool {_get_weather.name}"
    )
    assert tool_span.attributes is not None
    if _SUPPORTS_TOOL_CALL_ID:
        assert (
            tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID]
            == "call_47t9aH50qU357sccNgrzt01I"
        )
        assert isinstance(tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ID], str)
    else:
        assert GenAI.GEN_AI_TOOL_CALL_ID not in tool_span.attributes
    if capture_mode == "NO_CONTENT":
        assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in tool_span.attributes
        assert GenAI.GEN_AI_TOOL_CALL_RESULT not in tool_span.attributes
    else:
        assert tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS] == {
            "city": "Barcelona"
        }
        assert (
            tool_span.attributes[GenAI.GEN_AI_TOOL_CALL_RESULT]
            == "The forecast for Barcelona is sunny."
        )


class _MinimalTraceProvider(TraceProvider):
    """Custom provider with no ``_multi_processor`` attribute."""

    def __init__(self, processors: list[Any]) -> None:
        self.processors = list(processors)

    def register_processor(self, tracing_processor: Any) -> None:
        self.processors.append(tracing_processor)

    def set_processors(self, processors: list[Any]) -> None:
        self.processors = list(processors)

    def get_current_trace(self) -> Any:
        return None

    def get_current_span(self) -> Any:
        return None

    def set_disabled(self, disabled: bool) -> None:
        pass

    def time_iso(self) -> str:
        return ""

    def gen_trace_id(self) -> str:
        return "trace_1"

    def gen_span_id(self) -> str:
        return "span_1"

    def gen_group_id(self) -> str:
        return "group_1"

    def create_trace(self, *args: Any, **kwargs: Any) -> Any:
        return MagicMock()

    def create_span(self, *args: Any, **kwargs: Any) -> Any:
        return MagicMock()

    def shutdown(self) -> None:
        pass


class _InspectableTraceProvider(_MinimalTraceProvider):
    """Custom provider implementing the 0.28.0 public processor APIs."""

    def __init__(self, processors: list[Any]) -> None:
        super().__init__(processors)
        self.removed: list[Any] = []

    def get_processors(self) -> tuple[Any, ...]:
        return tuple(self.processors)

    def remove_processor(self, processor: Any) -> None:
        self.removed.append(processor)
        self.processors = [p for p in self.processors if p is not processor]


@pytest.mark.skipif(
    not hasattr(agents.tracing, "get_trace_processors"),
    reason="Public processor lookup/removal requires openai-agents >= 0.28.0",
)
@pytest.mark.parametrize("disable_openai_trace_export", [False, True])
def test_custom_trace_provider_uses_public_processor_apis(
    disable_openai_trace_export: bool,
) -> None:
    original_provider = agents.tracing.get_trace_provider()
    existing = MagicMock(spec=agents.tracing.TracingProcessor)
    provider = _InspectableTraceProvider([existing])
    agents.tracing.set_trace_provider(provider)
    instrumentor = OpenAIAgentsInstrumentor()
    try:
        instrumentor.instrument(
            disable_openai_trace_export=disable_openai_trace_export
        )
        if disable_openai_trace_export:
            assert len(provider.processors) == 1
            assert isinstance(provider.processors[0], GenAITracingProcessor)
        else:
            assert len(provider.processors) == 2
            assert provider.processors[0] is existing
            assert isinstance(provider.processors[1], GenAITracingProcessor)
    finally:
        instrumentor.uninstrument()
        agents.tracing.set_trace_provider(original_provider)

    assert provider.processors == [existing]
    if not disable_openai_trace_export:
        assert len(provider.removed) == 1
        assert isinstance(provider.removed[0], GenAITracingProcessor)


@pytest.mark.parametrize("disable_openai_trace_export", [False, True])
def test_custom_trace_provider_without_inspection_falls_back_cleanly(
    disable_openai_trace_export: bool,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_provider = agents.tracing.get_trace_provider()
    runner_methods = {
        name: agents.Runner.__dict__[name]
        for name in ("run", "run_sync", "run_streamed")
    }
    existing = MagicMock(spec=agents.tracing.TracingProcessor)
    provider = _MinimalTraceProvider([existing])
    agents.tracing.set_trace_provider(provider)
    instrumentor = OpenAIAgentsInstrumentor()
    processor: GenAITracingProcessor | None = None
    with caplog.at_level(
        logging.DEBUG,
        logger="opentelemetry.instrumentation.genai.openai_agents",
    ):
        try:
            instrumentor.instrument(
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                disable_openai_trace_export=disable_openai_trace_export,
            )
            if disable_openai_trace_export:
                assert len(provider.processors) == 1
            else:
                assert len(provider.processors) == 2
                assert provider.processors[0] is existing
            assert isinstance(provider.processors[-1], GenAITracingProcessor)
            processor = provider.processors[-1]
        finally:
            instrumentor.uninstrument()
            agents.tracing.set_trace_provider(original_provider)

    assert processor is not None
    expected = (
        [processor] if disable_openai_trace_export else [existing, processor]
    )
    assert provider.processors == expected
    assert "Skipping trace processor reset on uninstrument" in caplog.text
    assert all(
        agents.Runner.__dict__[name] is method
        for name, method in runner_methods.items()
    )

    after_trace = agents.tracing.trace("after-uninstrument")
    after_span = agents.tracing.agent_span("after-agent", parent=after_trace)
    processor.on_trace_start(after_trace)
    processor.on_span_start(after_span)
    processor.on_span_end(after_span)
    processor.on_trace_end(after_trace)
    assert span_exporter.get_finished_spans() == ()


def _failing_model(exc: BaseException) -> agents.Model:
    model = MagicMock(spec=agents.Model)
    model.get_response = AsyncMock(side_effect=exc)

    def _stream_response(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        async def _events() -> AsyncIterator[Any]:
            raise exc
            if False:  # pragma: no cover - makes this an async generator
                yield None

        return _events()

    model.stream_response = MagicMock(side_effect=_stream_response)
    return model


@pytest.mark.parametrize("runner", ["run", "run_sync", "run_streamed"])
def test_runner_unhandled_exception_fails_workflow_span(
    runner: str,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    agent = agents.Agent(
        name="test_agent", model=_failing_model(RuntimeError("model boom"))
    )
    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        with pytest.raises(RuntimeError, match="model boom"):
            if runner == "run_sync":
                loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(loop)
                    agents.Runner.run_sync(agent, "hello")
                finally:
                    asyncio.set_event_loop(None)
                    loop.close()
            elif runner == "run":
                asyncio.run(agents.Runner.run(agent, "hello"))
            else:

                async def _consume() -> None:
                    result = agents.Runner.run_streamed(agent, "hello")
                    async for _ in result.stream_events():
                        pass

                asyncio.run(_consume())

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    workflow_span = spans["invoke_workflow"]
    assert workflow_span.status.status_code is StatusCode.ERROR
    assert workflow_span.status.description == "model boom"
    assert workflow_span.attributes is not None
    assert workflow_span.attributes[ErrorAttrs.ERROR_TYPE] == "RuntimeError"


@pytest.mark.asyncio
async def test_runner_cancellation_fails_workflow_span(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    started = asyncio.Event()

    async def _slow_response(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        await asyncio.sleep(10)

    model = MagicMock(spec=agents.Model)
    model.get_response = AsyncMock(side_effect=_slow_response)
    agent = agents.Agent(name="test_agent", model=model)

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        task = asyncio.create_task(agents.Runner.run(agent, "hello"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    workflow_span = spans["invoke_workflow"]
    assert workflow_span.status.status_code is StatusCode.ERROR
    assert workflow_span.attributes is not None
    assert (
        workflow_span.attributes[ErrorAttrs.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )


@pytest.mark.asyncio
async def test_runner_inside_except_block_distinguishes_outer_and_inner_errors(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    ok_agent = agents.Agent(
        name="ok_agent", model=_mock_model([_FINAL_MESSAGE])
    )
    failing_agent = agents.Agent(
        name="failing_agent", model=_failing_model(RuntimeError("inner boom"))
    )

    with instrument(
        OpenAIAgentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        try:
            raise ValueError("outer error")
        except ValueError as outer_err:
            await agents.Runner.run(
                ok_agent,
                "recover",
                run_config=agents.RunConfig(workflow_name="recovery"),
            )
            with pytest.raises(RuntimeError, match="inner boom"):
                await agents.Runner.run(
                    failing_agent,
                    "fail-again",
                    run_config=agents.RunConfig(workflow_name="failed-retry"),
                )
            reraising_agent = agents.Agent(
                name="reraising_agent", model=_failing_model(outer_err)
            )
            with pytest.raises(ValueError, match="outer error"):
                await agents.Runner.run(
                    reraising_agent,
                    "reraise-outer",
                    run_config=agents.RunConfig(
                        workflow_name="reraised-outer"
                    ),
                )

    spans = {s.name: s for s in span_exporter.get_finished_spans()}
    recovery_span = spans["invoke_workflow recovery"]
    assert recovery_span.status.status_code is StatusCode.UNSET
    assert ErrorAttrs.ERROR_TYPE not in (recovery_span.attributes or {})

    failed_span = spans["invoke_workflow failed-retry"]
    assert failed_span.status.status_code is StatusCode.ERROR
    assert failed_span.attributes is not None
    assert failed_span.attributes[ErrorAttrs.ERROR_TYPE] == "RuntimeError"

    reraised_span = spans["invoke_workflow reraised-outer"]
    assert reraised_span.status.status_code is StatusCode.ERROR
    assert reraised_span.attributes is not None
    assert reraised_span.attributes[ErrorAttrs.ERROR_TYPE] == "ValueError"
