# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import TextBlock, ToolCallBlock
from llama_index.core.llms import ChatMessage, MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool, ToolOutput

from opentelemetry.instrumentation.genai.llama_index import (
    LlamaIndexInstrumentor,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.types import AnyValue


class _Omitted:
    pass


_OMITTED = _Omitted()


@pytest.fixture
def instrument_content_capture(
    tracer_provider,
    logger_provider,
    meter_provider,
    content_capture: ContentCapturingMode,
) -> Iterator[ContentCapturingMode]:
    with instrument(
        LlamaIndexInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        yield content_capture


def _tool_span(span_exporter, name: str) -> ReadableSpan:
    spans = [
        span
        for span in span_exporter.get_finished_spans()
        if span.name == f"execute_tool {name}"
    ]
    assert len(spans) == 1
    return spans[0]


def _assert_tool_result_error(
    span_exporter,
    log_exporter,
    name: str,
    content_capture: ContentCapturingMode,
    *,
    expected_result: AnyValue | _Omitted = _OMITTED,
    expected_result_substring: str | None = None,
    metric_reader=None,
) -> ReadableSpan:
    tool_span = _tool_span(span_exporter, name)
    assert tool_span.status.status_code == StatusCode.ERROR
    assert tool_span.status.description is None
    attrs = tool_span.attributes or {}
    assert (
        attrs[ErrorAttributes.ERROR_TYPE]
        == ErrorAttributes.ErrorTypeValues.OTHER.value
    )
    assert isinstance(attrs[ErrorAttributes.ERROR_TYPE], str)

    if content_capture is ContentCapturingMode.SPAN_ONLY and (
        expected_result is not _OMITTED
        or expected_result_substring is not None
    ):
        actual_result = attrs[GenAIAttributes.GEN_AI_TOOL_CALL_RESULT]
        if expected_result is not _OMITTED:
            assert actual_result == expected_result
            assert type(actual_result) is type(expected_result)
        if expected_result_substring is not None:
            assert isinstance(actual_result, str)
            assert expected_result_substring in actual_result
    else:
        assert GenAIAttributes.GEN_AI_TOOL_CALL_RESULT not in attrs

    if metric_reader is not None:
        metrics_data = metric_reader.get_metrics_data()
        tool_metric = next(
            metric
            for rm in metrics_data.resource_metrics
            for sm in rm.scope_metrics
            for metric in sm.metrics
            if metric.name == "gen_ai.execute_tool.duration"
        )
        (point,) = tool_metric.data.data_points
        assert (
            point.attributes[ErrorAttributes.ERROR_TYPE]
            == ErrorAttributes.ErrorTypeValues.OTHER.value
        )

    assert [
        log
        for log in log_exporter.get_finished_logs()
        if log.log_record.event_name == "gen_ai.execute_tool.exception"
    ] == []
    return tool_span


@pytest.mark.asyncio
async def test_unknown_tool_output_marks_tool_span_as_error(
    span_exporter,
    metric_reader,
    log_exporter,
    instrument_content_capture: ContentCapturingMode,
) -> None:
    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="done")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="unknown-tool-call",
                    tool_name="nonexistent",
                    tool_kwargs={},
                )
            ],
        )

    agent = FunctionAgent(
        name="unknown-tool-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        streaming=False,
    )

    result = await agent.run(user_msg="Call a tool")
    assert result.response.content == "done"

    _assert_tool_result_error(
        span_exporter,
        log_exporter,
        "nonexistent",
        instrument_content_capture,
        expected_result_substring="nonexistent",
        metric_reader=metric_reader,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_output", "expected_result"),
    [
        ({"error": "service_unavailable"}, {"error": "service_unavailable"}),
        (None, "Service unavailable"),
    ],
)
async def test_tool_output_is_error_without_exception(
    raw_output: dict[str, str] | None,
    expected_result: dict[str, str] | str,
    span_exporter,
    log_exporter,
    metric_reader,
    instrument_content_capture: ContentCapturingMode,
) -> None:
    def _fetch_weather(city: str) -> dict[str, str] | None:
        """Fetch weather."""
        return raw_output

    async def amake_error_output(raw: dict[str, str] | None) -> ToolOutput:
        return ToolOutput(
            content="Service unavailable",
            tool_name="get_weather",
            raw_input={"city": "Paris"},
            raw_output=raw,
            is_error=True,
        )

    error_tool = FunctionTool.from_defaults(
        _fetch_weather,
        name="get_weather",
        async_callback=amake_error_output,
    )

    def response_generator(messages, **kwargs):
        if any(message.role.value == "tool" for message in messages):
            return ChatMessage(role="assistant", content="done")
        return ChatMessage(
            role="assistant",
            blocks=[
                ToolCallBlock(
                    tool_call_id="err-result-call",
                    tool_name="get_weather",
                    tool_kwargs={"city": "Paris"},
                )
            ],
        )

    agent = FunctionAgent(
        name="error-result-agent",
        llm=MockFunctionCallingLLM(
            is_chat_model=True,
            response_generator=response_generator,
        ),
        tools=[error_tool],
        streaming=False,
    )

    result = await agent.run(user_msg="Weather in Paris?")
    assert result.response.content == "done"

    _assert_tool_result_error(
        span_exporter,
        log_exporter,
        "get_weather",
        instrument_content_capture,
        expected_result=expected_result,
        metric_reader=metric_reader,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_standalone_function_tool_error_output_sets_error_status(
    asynchronous: bool,
    span_exporter,
    log_exporter,
    metric_reader,
    instrument_content_capture: ContentCapturingMode,
) -> None:
    def fetch(city: str) -> dict[str, str]:
        """Fetch weather."""
        return {"error": f"unavailable:{city}"}

    def make_error_output(raw: Any) -> ToolOutput:
        return ToolOutput(
            content="Weather service unavailable",
            tool_name="fetch",
            raw_input={"city": "Paris"},
            raw_output=raw,
            is_error=True,
        )

    async def amake_error_output(raw: Any) -> ToolOutput:
        return make_error_output(raw)

    tool = FunctionTool.from_defaults(
        fetch,
        name="fetch",
        callback=make_error_output,
        async_callback=amake_error_output,
    )
    output = (
        await tool.acall(city="Paris")
        if asynchronous
        else tool.call(city="Paris")
    )
    assert output.is_error is True

    _assert_tool_result_error(
        span_exporter,
        log_exporter,
        "fetch",
        instrument_content_capture,
        expected_result={"error": "unavailable:Paris"},
        metric_reader=metric_reader,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("blocks", "expected_result"),
    [
        pytest.param([], _OMITTED, id="bare-error-omits-result"),
        pytest.param(
            [TextBlock(text="")],
            "",
            id="empty-text-block-preserves-empty-string",
        ),
    ],
)
async def test_standalone_function_tool_error_output_without_raw_output(
    asynchronous: bool,
    blocks: list[TextBlock],
    expected_result: AnyValue | _Omitted,
    span_exporter,
    log_exporter,
    instrument_content_capture: ContentCapturingMode,
) -> None:
    def fetch(city: str) -> str:
        """Fetch weather."""
        return city

    def make_error_output(_raw: Any) -> ToolOutput:
        return ToolOutput(
            blocks=list(blocks),
            tool_name="fetch",
            raw_input={"city": "Paris"},
            raw_output=None,
            is_error=True,
        )

    async def amake_error_output(raw: Any) -> ToolOutput:
        return make_error_output(raw)

    tool = FunctionTool.from_defaults(
        fetch,
        name="fetch",
        callback=make_error_output,
        async_callback=amake_error_output,
    )
    output = (
        await tool.acall(city="Paris")
        if asynchronous
        else tool.call(city="Paris")
    )
    assert output.is_error is True
    assert output.blocks == blocks
    assert output.content == ""

    _assert_tool_result_error(
        span_exporter,
        log_exporter,
        "fetch",
        instrument_content_capture,
        expected_result=expected_result,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_standalone_function_tool_returning_none_omits_result(
    asynchronous: bool,
    span_exporter,
    log_exporter,
    instrument_content_capture: ContentCapturingMode,
) -> None:
    def notify(city: str) -> None:
        """Record a notification without returning a value."""
        return

    async def anotify(city: str) -> None:
        """Record a notification without returning a value."""
        return

    tool = FunctionTool.from_defaults(
        fn=notify,
        async_fn=anotify,
        name="notify",
    )
    output = (
        await tool.acall(city="Paris")
        if asynchronous
        else tool.call(city="Paris")
    )
    assert output.is_error is False
    assert output.raw_output is None
    assert output.content == "None"

    span = _tool_span(span_exporter, "notify")
    attrs = span.attributes or {}
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in attrs
    assert GenAIAttributes.GEN_AI_TOOL_CALL_RESULT not in attrs
    assert not log_exporter.get_finished_logs()
