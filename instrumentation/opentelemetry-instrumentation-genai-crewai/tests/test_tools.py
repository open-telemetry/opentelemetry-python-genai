# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""``execute_tool`` spans for CrewAI tool entry points."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import pytest
from crewai.tools import BaseTool

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import SpanKind, StatusCode

from .scripted import (
    TOOL_ERROR,
    TOOL_FAILURE,
    AddTool,
    FailingTool,
    ReportingTool,
    async_multiply,
    multiply,
)


def _tool_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, [span.name for span in spans]
    return spans[0]


def _run(tool: BaseTool) -> object:
    return tool.run(left=2, right=3)


def _arun(tool: BaseTool) -> object:
    return asyncio.run(tool.arun(left=2, right=3))


def _invoke(tool: BaseTool) -> object:
    return tool.to_structured_tool().invoke(input={"left": 2, "right": 3})


def _ainvoke(tool: BaseTool) -> object:
    return asyncio.run(
        tool.to_structured_tool().ainvoke(input={"left": 2, "right": 3})
    )


ENTRY_POINTS = [
    pytest.param(_run, id="run"),
    pytest.param(_arun, id="arun"),
    pytest.param(_invoke, id="invoke"),
    pytest.param(_ainvoke, id="ainvoke"),
]


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("call", ENTRY_POINTS)
def test_tool_span(
    span_exporter: InMemorySpanExporter, call: Callable[[BaseTool], object]
) -> None:
    assert call(AddTool()) == 5

    span = _tool_span(span_exporter)
    assert span.name == "execute_tool add"
    assert span.kind is SpanKind.INTERNAL
    assert span.status.status_code is StatusCode.UNSET
    attributes = dict(span.attributes or {})
    assert attributes[GenAI.GEN_AI_OPERATION_NAME] == "execute_tool"
    assert attributes[GenAI.GEN_AI_TOOL_NAME] == "add"
    assert attributes[GenAI.GEN_AI_TOOL_TYPE] == "function"
    assert attributes[GenAI.GEN_AI_TOOL_DESCRIPTION] == "Add two integers."
    assert GenAI.GEN_AI_TOOL_CALL_ID not in attributes
    assert GenAI.GEN_AI_AGENT_NAME not in attributes
    assert GenAI.GEN_AI_TOOL_CALL_ARGUMENTS not in attributes
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attributes


@pytest.mark.usefixtures("instrument_crewai_with_content")
@pytest.mark.parametrize("call", ENTRY_POINTS)
def test_tool_content(
    span_exporter: InMemorySpanExporter, call: Callable[[BaseTool], object]
) -> None:
    call(AddTool())

    attributes = dict(_tool_span(span_exporter).attributes or {})
    assert json.loads(
        json.dumps(attributes[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS])
    ) == {"left": 2, "right": 3}
    assert attributes[GenAI.GEN_AI_TOOL_CALL_RESULT] == 5


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("call", ENTRY_POINTS)
def test_tool_failure(
    span_exporter: InMemorySpanExporter, call: Callable[[BaseTool], object]
) -> None:
    with pytest.raises(ValueError) as raised:
        call(FailingTool())

    assert raised.value is TOOL_ERROR
    span = _tool_span(span_exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})[error_attributes.ERROR_TYPE] == "ValueError"


@pytest.mark.usefixtures("instrument_crewai")
@pytest.mark.parametrize("call", ENTRY_POINTS)
def test_tool_reported_failure(
    span_exporter: InMemorySpanExporter, call: Callable[[BaseTool], object]
) -> None:
    assert call(ReportingTool()) is TOOL_FAILURE

    span = _tool_span(span_exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description is None
    attributes = dict(span.attributes or {})
    assert attributes[error_attributes.ERROR_TYPE] == "tool_reported"
    assert GenAI.GEN_AI_TOOL_CALL_RESULT not in attributes


@pytest.mark.usefixtures("instrument_crewai")
def test_decorated_tool_run(span_exporter: InMemorySpanExporter) -> None:
    assert multiply.run(left=2, right=3) == 6

    attributes = dict(_tool_span(span_exporter).attributes or {})
    # The name CrewAI sends to the model.
    assert attributes[GenAI.GEN_AI_TOOL_NAME] == "multiply_numbers"
    assert attributes[GenAI.GEN_AI_TOOL_DESCRIPTION] == (
        "Multiply two integers."
    )


@pytest.mark.usefixtures("instrument_crewai")
def test_decorated_tool_arun(span_exporter: InMemorySpanExporter) -> None:
    assert asyncio.run(async_multiply.arun(left=2, right=3)) == 6

    attributes = dict(_tool_span(span_exporter).attributes or {})
    assert attributes[GenAI.GEN_AI_TOOL_NAME] == "async_multiply"


@pytest.mark.usefixtures("instrument_crewai_with_content")
@pytest.mark.parametrize(
    ("tool", "is_async"),
    [
        pytest.param(AddTool(), False, id="run"),
        pytest.param(AddTool(), True, id="arun"),
        pytest.param(multiply, False, id="decorated_run"),
        pytest.param(async_multiply, True, id="decorated_arun"),
    ],
)
def test_positional_arguments(
    span_exporter: InMemorySpanExporter, tool: BaseTool, is_async: bool
) -> None:
    for left, right in [(2, 3), (0, -1), (10, 7)]:
        span_exporter.clear()

        if is_async:
            asyncio.run(tool.arun(left, right))
        else:
            tool.run(left, right=right)

        attributes = dict(_tool_span(span_exporter).attributes or {})
        assert json.loads(
            json.dumps(attributes[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS])
        ) == {"left": left, "right": right}


@pytest.mark.usefixtures("instrument_crewai_with_content")
def test_structured_tool_invoke(span_exporter: InMemorySpanExporter) -> None:
    structured = AddTool().to_structured_tool()

    assert structured.invoke(input='{"left": 2, "right": 3}') == 5

    span = _tool_span(span_exporter)
    attributes = dict(span.attributes or {})
    assert attributes[GenAI.GEN_AI_TOOL_NAME] == "add"
    assert json.loads(
        json.dumps(attributes[GenAI.GEN_AI_TOOL_CALL_ARGUMENTS])
    ) == {
        "left": 2,
        "right": 3,
    }
    assert attributes[GenAI.GEN_AI_TOOL_CALL_RESULT] == 5
