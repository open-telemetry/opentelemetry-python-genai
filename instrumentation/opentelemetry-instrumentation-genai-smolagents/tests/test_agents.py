# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import gc
import inspect
import pathlib
import sys
import tempfile
import weakref
from collections.abc import Generator
from types import GeneratorType, SimpleNamespace
from typing import Any

import pytest
from smolagents import (
    AgentError,
    AgentExecutionError,
    CodeAgent,
    OpenAIModel,
    ToolCallingAgent,
)
from smolagents.memory import ActionStep, FinalAnswerStep
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
)
from smolagents.monitoring import Timing, TokenUsage

from opentelemetry.instrumentation.genai.smolagents import (
    SmolagentsInstrumentor,
)
from opentelemetry.instrumentation.genai.smolagents import (
    patch as patch_module,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import INVALID_SPAN, StatusCode, get_current_span
from opentelemetry.util.genai.types import ContentCapturingMode

from .test_utils import (
    BrokenTool,
    FakeCodeModel,
    FakeStreamingCodeModel,
    ImageTool,
    ModelWithoutModelId,
    NeverFinishingCodeModel,
    attr,
    data_point_attributes,
    metrics_by_name,
    parse_messages,
    spans_by_operation,
)


def _operations(spans: list[Any]) -> list[str]:
    return [
        (span.attributes or {}).get(GenAI.GEN_AI_OPERATION_NAME)
        for span in spans
    ]


def test_tool_calling_agent_with_image(
    instrument_with_content, span_exporter, vcr
) -> None:
    from PIL import Image

    model = OpenAIModel(
        model_id="gpt-4o",
        api_key="test_openai_api_key",
        api_base="https://api.openai.com/v1",
    )
    image_path = pathlib.Path(__file__).parent / "fixtures" / "img.png"
    agent = ToolCallingAgent(tools=[], model=model, max_steps=3)
    with vcr.use_cassette("agent_with_image.yaml"):
        agent.run(
            "Describe what you see in this image briefly.",
            images=[Image.open(image_path)],
        )

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")

    # OpenAI SDK instrumentation is disabled, so only the agent emits a span.
    assert sorted(filter(None, _operations(spans))) == ["invoke_agent"]
    assert agent_span.name == "invoke_agent ToolCallingAgent"
    assert agent_span.attributes[GenAI.GEN_AI_AGENT_NAME] == "ToolCallingAgent"
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 1102
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 34

    agent_inputs = parse_messages(agent_span, GenAI.GEN_AI_INPUT_MESSAGES)
    assert agent_inputs[0]["role"] == "user"
    assert agent_inputs[0]["parts"][0] == {
        "type": "text",
        "content": "Describe what you see in this image briefly.",
    }
    assert agent_inputs[0]["parts"][1]["type"] == "blob"
    assert agent_inputs[0]["parts"][1]["modality"] == "image"


def test_code_agent_non_streaming(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    result = agent.run("Test question")
    assert result == "Test result from CodeAgent"

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")

    assert attr(agent_span, GenAI.GEN_AI_REQUEST_MODEL) == "fake-model"
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)
    assert parse_messages(agent_span, GenAI.GEN_AI_TOOL_DEFINITIONS) == [
        {
            "type": "function",
            "name": "final_answer",
            "description": "Provides a final answer to the given problem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The final answer to the problem",
                    }
                },
                "required": ["answer"],
            },
        }
    ]
    # Binding maps the positional value in ``run(task)`` to the ``task`` parameter.
    inputs = parse_messages(agent_span, GenAI.GEN_AI_INPUT_MESSAGES)
    assert inputs[0] == {
        "role": "user",
        "parts": [{"type": "text", "content": "Test question"}],
    }
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["parts"][0]["content"] == "Test result from CodeAgent"


def test_code_agent_no_content(instrument_no_content, span_exporter) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)
    assert attr(agent_span, GenAI.GEN_AI_TOOL_DEFINITIONS) is None
    assert attr(agent_span, GenAI.GEN_AI_INPUT_MESSAGES) is None
    assert attr(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES) is None


def test_agent_event_only_records_no_inline_content(
    instrument_event_only, span_exporter, log_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_INPUT_MESSAGES) is None
    assert attr(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES) is None
    assert not log_exporter.get_finished_logs()


def test_agent_span_and_event_records_content_on_span_only(
    instrument_span_and_event, span_exporter, log_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    inputs = parse_messages(agent_span, GenAI.GEN_AI_INPUT_MESSAGES)
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert inputs[0]["parts"][0]["content"] == "Test question"
    assert outputs[0]["parts"][0]["content"] == "Test result from CodeAgent"
    assert not log_exporter.get_finished_logs()


def test_additional_args_reach_the_recorded_task(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question", additional_args={"city": "Paris"})

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    (part,) = parse_messages(agent_span, GenAI.GEN_AI_INPUT_MESSAGES)[0][
        "parts"
    ]
    assert part["content"].startswith("Test question")
    assert "city" in part["content"]
    assert "Paris" in part["content"]


def test_run_returning_full_result_records_the_final_answer(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    result = agent.run("Test question", return_full_result=True)
    assert result.output == "Test result from CodeAgent"

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["parts"] == [
        {"type": "text", "content": "Test result from CodeAgent"}
    ]


IMAGE_FINAL_ANSWER = """
Thought: Return the image.
Code:
```py
final_answer(make_image())
```<end_code>
"""


class _ImageAnswerModel(FakeCodeModel):
    def generate(self, messages: list[Any], **kwargs: Any) -> ChatMessage:
        return ChatMessage(
            role="assistant",
            content=IMAGE_FINAL_ANSWER,
            token_usage=TokenUsage(input_tokens=1, output_tokens=1),
        )


def test_image_final_answer_is_recorded_as_a_blob(
    instrument_with_content, span_exporter, monkeypatch
) -> None:
    # Calling ``AgentImage.__str__`` writes a PNG and mutates the instance.
    def _no_temp_dirs(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("telemetry wrote an image to disk")

    monkeypatch.setattr(tempfile, "mkdtemp", _no_temp_dirs)

    agent = CodeAgent(
        tools=[ImageTool()], model=_ImageAnswerModel(), max_steps=2
    )
    agent.run("Make an image")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    (part,) = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)[0][
        "parts"
    ]
    assert part["type"] == "blob"
    assert part["modality"] == "image"
    assert part["mime_type"] == "image/png"


def _first_step_only(agent: CodeAgent) -> None:
    for _ in agent.run("Test question", stream=True):
        break


def test_break_on_final_answer_step_finishes_the_span(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)
    for step in stream:
        if isinstance(step, FinalAnswerStep):
            break

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)


def test_abandoned_streaming_run_finalizes_the_span(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    _first_step_only(agent)
    gc.collect()

    assert (
        len(
            spans_by_operation(
                span_exporter.get_finished_spans(), "invoke_agent"
            )
        )
        == 1
    )


def test_abandoned_streaming_run_does_not_leak_context(
    instrument_with_content, span_exporter, tracer_provider
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    _first_step_only(agent)
    gc.collect()

    with tracer_provider.get_tracer("test").start_as_current_span("unrelated"):
        pass

    (unrelated,) = [
        span
        for span in span_exporter.get_finished_spans()
        if span.name == "unrelated"
    ]
    assert unrelated.parent is None


def test_abandoned_streaming_run_closes_the_run(
    instrument_with_content, span_exporter, monkeypatch
) -> None:
    unraisable: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    _first_step_only(agent)
    gc.collect()

    assert unraisable == []


def test_code_agent_streaming_is_lazy_until_drained(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)

    assert (
        spans_by_operation(span_exporter.get_finished_spans(), "invoke_agent")
        == []
    )

    list(stream)

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["parts"][0]["content"] == "Test result from CodeAgent"
    assert agent_span.status.status_code == StatusCode.UNSET
    assert attr(agent_span, error_attributes.ERROR_TYPE) is None


class _SpanningCodeModel(FakeCodeModel):
    def __init__(self, tracer: Any) -> None:
        super().__init__()
        self._tracer = tracer

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        with self._tracer.start_as_current_span("model work"):
            return super().generate(*args, **kwargs)


def test_streaming_run_is_current_only_while_read(
    instrument_with_content, span_exporter, tracer_provider
) -> None:
    tracer = tracer_provider.get_tracer("test")
    agent = CodeAgent(tools=[], model=_SpanningCodeModel(tracer), max_steps=3)
    stream = agent.run("Test question", stream=True)
    assert get_current_span() is INVALID_SPAN

    next(stream)
    assert get_current_span() is INVALID_SPAN
    with tracer.start_as_current_span("caller"):
        pass
    list(stream)

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")
    (caller,) = [span for span in spans if span.name == "caller"]
    model_work = [span for span in spans if span.name == "model work"]
    assert caller.parent is None
    assert model_work
    assert all(
        span.parent.span_id == agent_span.context.span_id
        for span in model_work
    )


def test_run_is_current_only_during_the_run(
    instrument_with_content, span_exporter, tracer_provider
) -> None:
    tracer = tracer_provider.get_tracer("test")
    agent = CodeAgent(tools=[], model=_SpanningCodeModel(tracer), max_steps=3)
    agent.run("Test question")
    assert get_current_span() is INVALID_SPAN

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")
    model_work = [span for span in spans if span.name == "model work"]
    assert model_work
    assert all(
        span.parent.span_id == agent_span.context.span_id
        for span in model_work
    )


def test_streaming_run_stays_a_generator(
    instrument_with_content, span_exporter
) -> None:
    # Callers branch on these checks, so a wrapper that fails them changes
    # behavior.
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)

    assert isinstance(stream, Generator)
    assert inspect.isgenerator(stream)
    assert stream.__class__ is GeneratorType
    list(stream)


def test_streaming_run_records_no_chunk_metrics(
    instrument_with_content, span_exporter, metric_reader
) -> None:
    # The chunk metrics describe the response stream of a generation call,
    # and a chunk of an agent run is a step object.
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    list(agent.run("Test question", stream=True))

    metrics = metrics_by_name(metric_reader)
    assert "gen_ai.invoke_agent.duration" in metrics
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_streaming_run_with_stream_outputs(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(
        tools=[],
        model=FakeStreamingCodeModel(),
        max_steps=3,
        stream_outputs=True,
    )
    list(agent.run("Test question", stream=True))

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["parts"][0]["content"] == "Test result from CodeAgent"
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7


def test_agent_run_metrics(
    instrument_with_content, span_exporter, metric_reader
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question")

    metrics = metrics_by_name(metric_reader)
    assert set(metrics) == {"gen_ai.invoke_agent.duration"}
    duration = metrics["gen_ai.invoke_agent.duration"]
    assert {
        GenAI.GEN_AI_OPERATION_NAME: "invoke_agent",
        GenAI.GEN_AI_AGENT_NAME: "CodeAgent",
        GenAI.GEN_AI_REQUEST_MODEL: "fake-model",
        "gen_ai.agent.invocation.root": True,
    } in data_point_attributes(duration)
    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7
    assert attr(agent_span, "gen_ai.agent.invocation.root") is True


@pytest.mark.parametrize("stream", [False, True])
def test_run_reports_the_token_usage_of_all_its_steps(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    # Two steps plus the answer synthesized at ``max_steps``: three calls.
    agent = CodeAgent(tools=[], model=NeverFinishingCodeModel(), max_steps=2)
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 9
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 15


def test_run_token_usage_includes_planning_steps(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(
        tools=[], model=FakeCodeModel(), max_steps=3, planning_interval=1
    )
    agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 22
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 14


@pytest.mark.parametrize("reset", [True, False])
def test_run_token_usage_leaves_out_earlier_runs(
    instrument_with_content, span_exporter, reset: bool
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("First question")
    agent.run("Second question", reset=reset)

    spans = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert len(spans) == 2
    for span in spans:
        assert attr(span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
        assert attr(span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7


def test_run_rejected_before_it_starts_reports_no_token_usage(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("First question")
    with pytest.raises(TypeError):
        agent.run("Second question", unknown_argument=True)

    _, rejected = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert rejected.status.status_code == StatusCode.ERROR
    assert attr(rejected, GenAI.GEN_AI_USAGE_INPUT_TOKENS) is None
    assert attr(rejected, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) is None


class _ModelWithTokenUsageOnlyOnTheFirstCall(NeverFinishingCodeModel):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def generate(self, messages: list[Any], **kwargs: Any) -> ChatMessage:
        message = super().generate(messages, **kwargs)
        self.calls += 1
        if self.calls > 1:
            message.token_usage = None
        return message


@pytest.mark.parametrize("stream", [False, True])
def test_run_with_a_later_step_without_token_counts_reports_the_counted_steps(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    agent = CodeAgent(
        tools=[], model=_ModelWithTokenUsageOnlyOnTheFirstCall(), max_steps=2
    )
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 3
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 5


@pytest.mark.parametrize("stream", [False, True])
def test_interrupted_run_reports_the_token_usage_of_finished_steps(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    def _interrupt(step: ActionStep, agent: CodeAgent) -> None:
        agent.interrupt()

    agent = CodeAgent(
        tools=[],
        model=NeverFinishingCodeModel(),
        max_steps=3,
        step_callbacks=[_interrupt],
    )
    with pytest.raises(AgentError, match="interrupted"):
        if stream:
            list(agent.run("Test question", stream=True))
        else:
            agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 3
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 5


def test_streaming_run_closed_early_reports_the_token_usage_of_finished_steps(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=NeverFinishingCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)
    for step in stream:
        if isinstance(step, ActionStep):
            break
    stream.close()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 3
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 5


@pytest.mark.parametrize("reset", [True, False])
def test_streaming_run_closed_after_a_later_run_reports_only_its_own_usage(
    instrument_with_content, span_exporter, reset: bool
) -> None:
    agent = CodeAgent(tools=[], model=NeverFinishingCodeModel(), max_steps=3)
    stream = agent.run("First question", stream=True)
    for step in stream:
        if isinstance(step, ActionStep):
            break
    agent.run("Second question", reset=reset)
    stream.close()

    later, streamed = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(streamed, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 3
    assert attr(streamed, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 5
    assert attr(later, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 12
    assert attr(later, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 20


def test_streaming_run_resumed_after_a_later_run_reports_only_its_own_usage(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=NeverFinishingCodeModel(), max_steps=3)
    stream = agent.run("First question", stream=True)
    for step in stream:
        if isinstance(step, ActionStep):
            break
    agent.run("Second question", reset=False, max_steps=1)
    list(stream)

    later, streamed = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    # The later run leaves the step count at 2, so the streamed run takes one
    # more step and then the max-steps answer: three model calls of its own.
    assert attr(streamed, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 9
    assert attr(streamed, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 15
    assert attr(later, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 6
    assert attr(later, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 10


def test_streaming_run_closed_mid_step_reports_the_step_appended_on_close(
    instrument_with_content, span_exporter
) -> None:
    # smolagents appends the step it was running when the stream is closed,
    # after the last chunk was read.
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)
    for _ in stream:
        break
    with pytest.raises(RuntimeError, match="generator ignored GeneratorExit"):
        stream.close()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7


def test_abandoned_streaming_run_reports_the_step_appended_on_close(
    instrument_with_content, span_exporter
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    _first_step_only(agent)
    gc.collect()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7


@pytest.mark.parametrize(
    ("stream", "stream_outputs"),
    [(False, False), (True, False), (True, True)],
)
def test_run_reports_token_usage_without_content_capture(
    instrument_no_content, span_exporter, stream: bool, stream_outputs: bool
) -> None:
    model = FakeStreamingCodeModel() if stream_outputs else FakeCodeModel()
    agent = CodeAgent(
        tools=[], model=model, max_steps=3, stream_outputs=stream_outputs
    )
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7
    assert attr(agent_span, GenAI.GEN_AI_INPUT_MESSAGES) is None
    assert attr(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES) is None


@pytest.mark.parametrize("stream", [False, True])
def test_run_that_exhausts_max_steps_is_not_reported_as_a_plain_stop(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    # At ``max_steps``, smolagents records ``AgentMaxStepsError`` on the final
    # ``ActionStep`` and returns normally. Reporting "stop" would hide that the
    # agent reached the limit.
    agent = CodeAgent(tools=[], model=NeverFinishingCodeModel(), max_steps=1)
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == (
        "max_steps",
    )
    assert agent_span.status.status_code == StatusCode.UNSET
    assert attr(agent_span, error_attributes.ERROR_TYPE) is None
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["finish_reason"] == "max_steps"


@pytest.mark.parametrize("stream", [False, True])
def test_terminal_step_error_is_reported_as_error_finish_reason(
    instrument_with_content, span_exporter, monkeypatch, stream: bool
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _terminal_error(
        *_args: Any, **_kwargs: Any
    ) -> Generator[FinalAnswerStep, None, None]:
        agent.memory.steps.append(
            ActionStep(
                step_number=1,
                timing=Timing(start_time=0),
                error=AgentExecutionError("terminal error", agent.logger),
            )
        )
        yield FinalAnswerStep(output="fallback")

    monkeypatch.setattr(agent, "_run_stream", _terminal_error)
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == ("error",)
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["finish_reason"] == "error"


def test_streaming_run_close_finalizes_once(
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    content_capture,
) -> None:
    with instrument(
        SmolagentsInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
        stream = agent.run("Test question", stream=True)

        # No ``FinalAnswerStep`` was observed, so no output is recorded.
        stream.close()
        stream.close()

    agent_spans = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code == StatusCode.UNSET
    assert attr(agent_spans[0], GenAI.GEN_AI_OUTPUT_MESSAGES) is None
    assert attr(agent_spans[0], GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == (
        "interrupted",
    )
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        inputs = parse_messages(agent_spans[0], GenAI.GEN_AI_INPUT_MESSAGES)
        assert inputs[0]["parts"] == [
            {"type": "text", "content": "Test question"}
        ]
    else:
        assert attr(agent_spans[0], GenAI.GEN_AI_INPUT_MESSAGES) is None


@pytest.mark.parametrize("use_closing", [True, False])
def test_streaming_run_stopped_midway_preserves_close_error(
    instrument_with_content, span_exporter, use_closing: bool
) -> None:
    # smolagents yields from a finally block, so its generator rejects an early
    # close. Instrumentation must preserve that exception.
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    stream = agent.run("Test question", stream=True)
    with pytest.raises(RuntimeError, match="generator ignored GeneratorExit"):
        if use_closing:
            with contextlib.closing(stream):
                for _ in stream:
                    break
        else:
            for _ in stream:
                break
            stream.close()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "RuntimeError"
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) is None


def test_streaming_run_close_reraises_a_real_cleanup_error(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _failing_cleanup(*args: Any, **kwargs: Any):
        try:
            yield SimpleNamespace(token_usage=None)
        finally:
            raise RuntimeError("cleanup exploded")

    monkeypatch.setattr(agent, "_run_stream", _failing_cleanup)
    stream = agent.run("Test question", stream=True)
    for _ in stream:
        break
    with pytest.raises(RuntimeError, match="cleanup exploded"):
        stream.close()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "RuntimeError"
    assert lifecycle.leaked == []


def test_caller_error_inside_closing(
    instrument_with_content, span_exporter, lifecycle
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    caller_error = ValueError("caller exploded")

    # smolagents rejects the early close, which replaces the caller's error.
    with pytest.raises(
        RuntimeError, match="generator ignored GeneratorExit"
    ) as raised:
        with contextlib.closing(
            agent.run("Test question", stream=True)
        ) as stream:
            next(stream)
            raise caller_error
    assert raised.value.__context__ is caller_error

    agent_spans = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code == StatusCode.ERROR
    assert attr(agent_spans[0], error_attributes.ERROR_TYPE) == "RuntimeError"
    assert attr(agent_spans[0], GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_spans[0], GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7
    assert lifecycle.leaked == []


def test_run_bad_call_records_an_error_span(
    instrument_with_content, span_exporter, lifecycle
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    with pytest.raises(TypeError):
        agent.run()

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "TypeError"
    assert attr(agent_span, GenAI.GEN_AI_INPUT_MESSAGES) is None
    assert lifecycle.leaked == []


def test_run_failure_before_stream(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _boom(*args: Any, **kwargs: Any):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent, "_run_stream", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "RuntimeError"
    assert lifecycle.leaked == []


def test_stream_failure_during_iteration(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _bad_stream(*args: Any, **kwargs: Any):
        yield SimpleNamespace(token_usage=None)
        raise ConnectionError("stream died")

    monkeypatch.setattr(agent, "_run_stream", _bad_stream)
    stream = agent.run("Test question", stream=True)
    with pytest.raises(ConnectionError, match="stream died"):
        list(stream)

    agent_spans = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert len(agent_spans) == 1
    assert agent_spans[0].status.status_code == StatusCode.ERROR
    assert (
        attr(agent_spans[0], error_attributes.ERROR_TYPE) == "ConnectionError"
    )
    assert lifecycle.leaked == []


def test_interrupted_stream_iteration_ends_the_span(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _interrupt(*args: Any, **kwargs: Any):
        if False:
            yield None
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_run_stream", _interrupt)
    stream = agent.run("Test question", stream=True)

    with pytest.raises(KeyboardInterrupt):
        next(stream)

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "KeyboardInterrupt"
    assert lifecycle.leaked == []


def test_interrupted_agent_recording_ends_the_span(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _interrupt(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(patch_module, "to_tool_definitions", _interrupt)

    with pytest.raises(KeyboardInterrupt):
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "KeyboardInterrupt"
    assert lifecycle.leaked == []


@pytest.fixture
def signature_calls(monkeypatch) -> Generator[list[str], None, None]:
    from opentelemetry.util.genai import utils as util_genai_utils

    util_genai_utils._cached_signature.cache_clear()
    original_signature = inspect.signature
    calls: list[str] = []

    def _signature(callable_: Any):
        calls.append(getattr(callable_, "__qualname__", repr(callable_)))
        return original_signature(callable_)

    monkeypatch.setattr(util_genai_utils, "_inspect_signature", _signature)
    yield calls
    util_genai_utils._cached_signature.cache_clear()


def test_agent_run_caches_the_signature(
    instrument_with_content, signature_calls: list[str]
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    agent.run("First question")
    agent.run("Second question")

    assert signature_calls == ["MultiStepAgent.run"]


def test_the_signature_cache_does_not_grow_per_agent(
    instrument_with_content, signature_calls: list[str]
) -> None:
    from opentelemetry.util.genai import utils as util_genai_utils

    agents = [
        CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
        for _ in range(5)
    ]
    for index, agent in enumerate(agents):
        agent.run(f"Question {index}")

    assert signature_calls == ["MultiStepAgent.run"]
    assert util_genai_utils._cached_signature.cache_info().currsize == 1


def test_the_signature_cache_does_not_retain_agents(
    instrument_with_content, signature_calls: list[str]
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)
    agent.run("Test question")
    reference = weakref.ref(agent)

    del agent
    gc.collect()

    assert reference() is None


def test_interrupted_run_ends_the_span(
    instrument_with_content, span_exporter, lifecycle, monkeypatch
) -> None:
    agent = CodeAgent(tools=[], model=FakeCodeModel(), max_steps=3)

    def _interrupt(*args: Any, **kwargs: Any):
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_run_stream", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.ERROR
    assert attr(agent_span, error_attributes.ERROR_TYPE) == "KeyboardInterrupt"
    assert lifecycle.leaked == []


def test_a_model_without_a_model_id_is_supported(
    instrument_with_content, span_exporter, lifecycle
) -> None:
    # smolagents allows models without ``model_id``. Instrumentation must also
    # allow them.
    agent = CodeAgent(tools=[], model=ModelWithoutModelId(), max_steps=3)
    assert agent.run("Test question") == "Test result from CodeAgent"

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_REQUEST_MODEL) is None
    assert lifecycle.leaked == []


class _ManagerModel:
    model_id = "manager-model"
    kwargs: dict[str, Any] = {}

    def generate(self, messages, **kwargs) -> ChatMessage:
        # The first step starts with three messages.
        if len(messages) < 4:
            content = (
                "Thought: delegate.\nCode:\n```py\n"
                'search_agent("Who is the president?")\n```<end_code>'
            )
        else:
            content = (
                "Thought: finish.\nCode:\n```py\n"
                'final_answer("Final report.")\n```<end_code>'
            )
        return ChatMessage(
            role="assistant",
            content=content,
            token_usage=TokenUsage(input_tokens=5, output_tokens=3),
        )

    def __call__(self, *args, **kwargs) -> ChatMessage:
        return self.generate(*args, **kwargs)


class _ManagedModel:
    model_id = "managed-model"
    kwargs: dict[str, Any] = {}

    def generate(self, messages, **kwargs) -> ChatMessage:
        return ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                ChatMessageToolCall(
                    id="call_0",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name="final_answer",
                        arguments="Report on the president",
                    ),
                )
            ],
            token_usage=TokenUsage(input_tokens=4, output_tokens=2),
        )

    def __call__(self, *args, **kwargs) -> ChatMessage:
        return self.generate(*args, **kwargs)

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        return message


def test_managed_agent_run_is_recorded(
    instrument_with_content, span_exporter
) -> None:
    managed = ToolCallingAgent(
        tools=[],
        model=_ManagedModel(),
        max_steps=3,
        name="search_agent",
        description="Runs searches.",
    )
    manager = CodeAgent(
        tools=[],
        model=_ManagerModel(),
        managed_agents=[managed],
        max_steps=4,
    )
    assert manager.run("Fake question.") == "Final report."

    agent_spans = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    by_name = {span.name: span for span in agent_spans}
    assert "invoke_agent search_agent" in by_name
    manager_span = next(
        span for name, span in by_name.items() if "search_agent" not in name
    )
    managed_span = by_name["invoke_agent search_agent"]
    # ``CodeAgent`` runs managed agents in a worker thread without caller
    # context. The managed run therefore starts a separate trace.
    assert managed_span.parent is None
    assert (
        attr(managed_span, GenAI.GEN_AI_AGENT_DESCRIPTION) == "Runs searches."
    )
    assert attr(manager_span, GenAI.GEN_AI_AGENT_DESCRIPTION) is None
    # Each run reports only the token usage of its own steps.
    assert attr(manager_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 10
    assert attr(manager_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 6
    assert attr(managed_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 4
    assert attr(managed_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 2
    # Managed agents are exposed to the manager model as tools.
    definitions = parse_messages(manager_span, GenAI.GEN_AI_TOOL_DEFINITIONS)
    assert [definition["name"] for definition in definitions] == [
        "final_answer",
        "search_agent",
    ]
    search_agent = definitions[1]
    assert search_agent["description"] == "Runs searches."
    assert "task" in search_agent["parameters"]["properties"]


class _RecoveringModel:
    model_id = "recovering-model"
    kwargs: dict[str, Any] = {}

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages, **kwargs) -> ChatMessage:
        self.calls += 1
        if self.calls == 1:
            name, arguments = "broken_tool", {"location": "Paris"}
        else:
            name, arguments = "final_answer", "recovered"
        return ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                ChatMessageToolCall(
                    id=f"call_{self.calls}",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name=name, arguments=arguments
                    ),
                )
            ],
            token_usage=TokenUsage(input_tokens=3, output_tokens=1),
        )

    def __call__(self, *args, **kwargs) -> ChatMessage:
        return self.generate(*args, **kwargs)

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        return message


def test_a_tool_error_the_agent_recovers_from_leaves_the_run_successful(
    instrument_with_content, span_exporter
) -> None:
    # smolagents gives tool errors back to the model, so a recovered run stays
    # successful.
    agent = ToolCallingAgent(
        tools=[BrokenTool()], model=_RecoveringModel(), max_steps=4
    )
    assert agent.run("Do the thing") == "recovered"

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert agent_span.status.status_code == StatusCode.UNSET
    assert attr(agent_span, error_attributes.ERROR_TYPE) is None
    assert attr(agent_span, GenAI.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)
    outputs = parse_messages(agent_span, GenAI.GEN_AI_OUTPUT_MESSAGES)
    assert outputs[0]["parts"][0]["content"] == "recovered"


def test_tool_calling_agent_with_tuple_images(
    instrument_with_content, span_exporter, vcr
) -> None:
    from PIL import Image

    model = OpenAIModel(
        model_id="gpt-4o",
        api_key="test_openai_api_key",
        api_base="https://api.openai.com/v1",
    )
    image_path = pathlib.Path(__file__).parent / "fixtures" / "img.png"
    agent = ToolCallingAgent(tools=[], model=model, max_steps=3)
    with vcr.use_cassette("agent_with_image.yaml"):
        agent.run(
            "Describe what you see in this image briefly.",
            images=(Image.open(image_path),),
        )

    spans = span_exporter.get_finished_spans()
    (agent_span,) = spans_by_operation(spans, "invoke_agent")

    assert agent_span.name == "invoke_agent ToolCallingAgent"

    agent_inputs = parse_messages(agent_span, GenAI.GEN_AI_INPUT_MESSAGES)
    assert agent_inputs[0]["role"] == "user"
    assert agent_inputs[0]["parts"][0] == {
        "type": "text",
        "content": "Describe what you see in this image briefly.",
    }
    assert agent_inputs[0]["parts"][1]["type"] == "blob"
    assert agent_inputs[0]["parts"][1]["modality"] == "image"


class _ModelWithoutTokenUsage(FakeCodeModel):
    def generate(self, messages: list[Any], **kwargs: Any) -> ChatMessage:
        message = super().generate(messages, **kwargs)
        message.token_usage = None
        return message


@pytest.mark.parametrize("stream", [False, True])
def test_run_reports_token_usage_set_by_a_step_callback(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    def _set_usage(step: ActionStep, agent: CodeAgent) -> None:
        step.token_usage = TokenUsage(input_tokens=2, output_tokens=1)

    agent = CodeAgent(
        tools=[],
        model=_ModelWithoutTokenUsage(),
        max_steps=3,
        step_callbacks=[_set_usage],
    )
    if stream:
        list(agent.run("Test question", stream=True))
    else:
        agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 2
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_run_with_a_raising_step_callback_reports_token_usage(
    instrument_with_content, span_exporter, stream: bool
) -> None:
    def _raise(step: ActionStep, agent: CodeAgent) -> None:
        raise KeyError("callback")

    agent = CodeAgent(
        tools=[], model=FakeCodeModel(), max_steps=3, step_callbacks=[_raise]
    )
    with pytest.raises(KeyError):
        if stream:
            list(agent.run("Test question", stream=True))
        else:
            agent.run("Test question")

    (agent_span,) = spans_by_operation(
        span_exporter.get_finished_spans(), "invoke_agent"
    )
    assert attr(agent_span, GenAI.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert attr(agent_span, GenAI.GEN_AI_USAGE_OUTPUT_TOKENS) == 7
