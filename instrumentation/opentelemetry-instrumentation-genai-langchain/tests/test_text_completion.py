# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.language_models.llms import LLM, BaseLLM
from langchain_core.outputs import Generation, GenerationChunk, LLMResult
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAI
from openai import AuthenticationError
from tests._api import finished_span
from tests.conformance.text_completion import completion_llm

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.util.genai.types import ContentCapturingMode

_QUESTION = "What is the capital of France?"
_ANSWER = "\n\nThe capital of France is Paris."
_TEXT_COMPLETION = (
    gen_ai_attributes.GenAiOperationNameValues.TEXT_COMPLETION.value
)


@pytest.fixture(name="openai_llm")
def fixture_openai_llm() -> OpenAI:
    return completion_llm(max_retries=0)


class _StopListLLM(LLM):
    """Reports its stop list as ``finish_reason``, as OllamaLLM does."""

    @property
    def _llm_type(self) -> str:
        return "stop-list"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": "stop-list-model"}

    def _call(
        self, prompt: str, stop: list[str] | None = None, **kwargs: Any
    ) -> str:
        return "Paris."

    def _stream(
        self, prompt: str, stop: list[str] | None = None, **kwargs: Any
    ) -> Iterator[GenerationChunk]:
        for text, info in (
            ("Par", {"finish_reason": ["END"]}),
            ("is.", {"finish_reason": ["END"], "done_reason": "stop"}),
        ):
            yield GenerationChunk(text=text, generation_info=info)


class _FailingLLM(LLM):
    """Has no model name and fails every call."""

    @property
    def _llm_type(self) -> str:
        return "failing"

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        raise ValueError("boom")


class _NoChoicesLLM(BaseLLM):
    """Reports token usage but returns no generations."""

    @property
    def _llm_type(self) -> str:
        return "no-choices"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": "no-choices-model"}

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        return LLMResult(
            generations=[[] for _ in prompts],
            llm_output={
                "token_usage": {"prompt_tokens": 7, "completion_tokens": 0}
            },
        )


class _MultiGenerationLLM(BaseLLM):
    """Returns one generation per configured finish reason."""

    finish_reasons: list[str | None]

    @property
    def _llm_type(self) -> str:
        return "multi-generation"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": "multi-generation-model"}

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        return LLMResult(
            generations=[
                [
                    Generation(
                        text="Paris.",
                        generation_info=None
                        if reason is None
                        else {"finish_reason": reason},
                    )
                    for reason in self.finish_reasons
                ]
                for _ in prompts
            ]
        )


def _captures_on_span(content_capture: ContentCapturingMode) -> bool:
    return content_capture in (
        ContentCapturingMode.SPAN_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    )


def _completion_span(span_exporter: InMemorySpanExporter) -> ReadableSpan:
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion gpt-3.5-turbo-instruct"
    return span


def _assert_request_attributes(span: ReadableSpan) -> None:
    attributes = span.attributes
    assert attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == (
        _TEXT_COMPLETION
    )
    assert attributes[gen_ai_attributes.GEN_AI_PROVIDER_NAME] == "openai"
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == (
        "gpt-3.5-turbo-instruct"
    )
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TEMPERATURE] == 0.1
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_MAX_TOKENS] == 20
    assert (
        attributes[gen_ai_attributes.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.5
    )
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.5
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_SEED] == 100


def _assert_content(
    span: ReadableSpan,
    content_capture: ContentCapturingMode,
    output: str | None,
) -> None:
    attributes = span.attributes
    if not _captures_on_span(content_capture):
        assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes
        return
    assert attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES] == (
        {"role": "user", "parts": ({"type": "text", "content": _QUESTION},)},
    )
    if output is None:
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in attributes
    else:
        assert attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES] == (
            {
                "role": "assistant",
                "parts": ({"type": "text", "content": output},),
            },
        )


def _token_usage_points(
    metric_reader: InMemoryMetricReader,
) -> dict[str, Any]:
    metrics_data = metric_reader.get_metrics_data()
    return {
        metric.name: point
        for resource in metrics_data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name.startswith("gen_ai.client.inference.operation.")
        for point in metric.data.data_points
    }


@pytest.mark.parametrize("asynchronous", [False, True])
def test_text_completion(
    instrument_langchain,
    openai_llm,
    span_exporter,
    metric_reader,
    content_capture,
    vcr,
    asynchronous: bool,
):
    with vcr.use_cassette("test_text_completion.yaml"):
        result = (
            asyncio.run(openai_llm.ainvoke(_QUESTION))
            if asynchronous
            else openai_llm.invoke(_QUESTION)
        )
    assert result == _ANSWER

    span = _completion_span(span_exporter)
    _assert_request_attributes(span)
    attributes = span.attributes
    assert attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] == (
        "gpt-3.5-turbo-instruct"
    )
    assert attributes[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    assert gen_ai_attributes.GEN_AI_REQUEST_STREAM not in attributes
    assert error_attributes.ERROR_TYPE not in attributes
    _assert_content(span, content_capture, _ANSWER)

    points = _token_usage_points(metric_reader)
    assert {
        name: (
            point.sum,
            point.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME],
        )
        for name, point in points.items()
    } == {
        "gen_ai.client.inference.operation.input_tokens": (
            7,
            _TEXT_COMPLETION,
        ),
        "gen_ai.client.inference.operation.output_tokens": (
            8,
            _TEXT_COMPLETION,
        ),
    }


@pytest.mark.parametrize("asynchronous", [False, True])
def test_text_completion_stream(
    instrument_langchain,
    openai_llm,
    span_exporter,
    content_capture,
    vcr,
    asynchronous: bool,
):
    async def astream() -> list[str]:
        return [chunk async for chunk in openai_llm.astream(_QUESTION)]

    with vcr.use_cassette("test_text_completion_stream.yaml"):
        chunks = (
            asyncio.run(astream())
            if asynchronous
            else list(openai_llm.stream(_QUESTION))
        )
    assert "".join(chunks) == _ANSWER

    span = _completion_span(span_exporter)
    _assert_request_attributes(span)
    attributes = span.attributes
    assert attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert isinstance(
        attributes[gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK],
        float,
    )
    assert attributes[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert error_attributes.ERROR_TYPE not in attributes
    _assert_content(span, content_capture, _ANSWER)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_text_completion_with_error(
    instrument_langchain,
    openai_llm,
    span_exporter,
    content_capture,
    vcr,
    asynchronous: bool,
):
    prompt = PromptTemplate.from_template(
        "{question}", name="capital", metadata={"prompt_version": "v1"}
    )
    chain = prompt | openai_llm
    with vcr.use_cassette("test_text_completion_with_error.yaml"):
        with pytest.raises(AuthenticationError):
            if asynchronous:
                asyncio.run(chain.ainvoke(_QUESTION))
            else:
                chain.invoke(_QUESTION)

    span = finished_span(
        span_exporter, "text_completion gpt-3.5-turbo-instruct"
    )
    _assert_request_attributes(span)
    attributes = span.attributes
    assert attributes[gen_ai_attributes.GEN_AI_PROMPT_NAME] == "capital"
    assert attributes["gen_ai.prompt.version"] == "v1"
    assert (
        attributes[error_attributes.ERROR_TYPE] == "openai.AuthenticationError"
    )
    assert gen_ai_attributes.GEN_AI_RESPONSE_MODEL not in attributes
    assert gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS not in attributes
    assert gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes
    assert gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attributes
    _assert_content(span, content_capture, None)


def test_text_completion_batch_counts_tokens_once(
    instrument_langchain, openai_llm, span_exporter, vcr
):
    with vcr.use_cassette("test_text_completion_batch.yaml"):
        result = openai_llm.generate(
            [_QUESTION, "What is the capital of Italy?"]
        )
    assert len(result.generations) == 2

    first, second = span_exporter.get_finished_spans()
    for span in (first, second):
        assert span.name == "text_completion gpt-3.5-turbo-instruct"
        assert span.attributes[
            gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("stop",)
    # The provider reports one usage total for the whole batch.
    assert first.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 14
    assert first.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 16
    assert gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS not in second.attributes
    assert (
        gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS not in second.attributes
    )


def test_text_completion_finish_reason_ignores_stop_list(
    instrument_langchain, span_exporter
):
    assert "".join(_StopListLLM().stream(_QUESTION)) == "Paris."

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion stop-list-model"
    assert span.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)


def test_text_completion_without_finish_reason(
    instrument_langchain, span_exporter
):
    assert _StopListLLM().invoke(_QUESTION) == "Paris."

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion stop-list-model"
    assert (
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    )
    assert error_attributes.ERROR_TYPE not in span.attributes


@pytest.mark.parametrize("asynchronous", [False, True])
def test_text_completion_reported_usage_without_generations(
    instrument_langchain, span_exporter, asynchronous: bool
):
    llm = _NoChoicesLLM()
    if asynchronous:
        asyncio.run(llm.agenerate([_QUESTION]))
    else:
        llm.generate([_QUESTION])

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion no-choices-model"
    assert span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_text_completion_without_model_name(
    instrument_langchain,
    span_exporter,
    streaming: bool,
    asynchronous: bool,
):
    llm = FakeListLLM(responses=["Paris."])

    async def acall() -> str:
        if streaming:
            return "".join([chunk async for chunk in llm.astream(_QUESTION)])
        return await llm.ainvoke(_QUESTION)

    if asynchronous:
        result = asyncio.run(acall())
    elif streaming:
        result = "".join(llm.stream(_QUESTION))
    else:
        result = llm.invoke(_QUESTION)
    assert result == "Paris."

    (span,) = span_exporter.get_finished_spans()
    assert span.name == _TEXT_COMPLETION
    assert (
        span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
        == _TEXT_COMPLETION
    )
    assert gen_ai_attributes.GEN_AI_REQUEST_MODEL not in span.attributes
    assert error_attributes.ERROR_TYPE not in span.attributes


@pytest.mark.parametrize("asynchronous", [False, True])
def test_text_completion_without_model_name_error(
    instrument_langchain, span_exporter, asynchronous: bool
):
    llm = _FailingLLM()
    with pytest.raises(ValueError, match="boom"):
        if asynchronous:
            asyncio.run(llm.ainvoke(_QUESTION))
        else:
            llm.invoke(_QUESTION)

    (span,) = span_exporter.get_finished_spans()
    assert span.name == _TEXT_COMPLETION
    assert span.attributes[error_attributes.ERROR_TYPE] == "ValueError"
    assert gen_ai_attributes.GEN_AI_REQUEST_MODEL not in span.attributes


@pytest.mark.parametrize(
    "finish_reasons, expected",
    [
        (["stop", "length"], ("stop", "length")),
        (["stop", None], None),
        ([None, "length"], None),
    ],
)
def test_text_completion_finish_reasons_follow_generation_order(
    instrument_langchain,
    span_exporter,
    finish_reasons: list[str | None],
    expected: tuple[str, ...] | None,
):
    _MultiGenerationLLM(finish_reasons=finish_reasons).generate([_QUESTION])

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion multi-generation-model"
    if expected is None:
        assert (
            gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    else:
        assert (
            span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS]
            == expected
        )
