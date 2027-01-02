# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real DSPy client against the GenAI conformance HTTP server."""

from __future__ import annotations

import asyncio
import base64
import copy
import importlib.util
import inspect
import logging
import threading
from typing import Any

import dspy
import pytest
from dspy.utils.exceptions import LMInvalidRequestError
from tests.conftest import MockServer
from tests.stream_program import StreamProgram

from opentelemetry import context, trace
from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode

MODEL = "openai/gpt-4o-mini"
PROMPT = "Describe the weather."
ANSWER = "This is a response from the mock server."
STREAM_ANSWER = "This is a mock streamed response."
ENGINES = ["lm15"] if hasattr(dspy, "lm15") else []
if importlib.util.find_spec("litellm"):
    ENGINES.append("litellm")
DEFAULT_MODEL_TYPE = (
    inspect.signature(dspy.LM.__init__).parameters["model_type"].default
)
MODEL_TYPES = [None, "chat"] if DEFAULT_MODEL_TYPE == "auto" else [None]


def _uses_responses(model_type: str | None) -> bool:
    if model_type is not None:
        return model_type == "responses"
    return DEFAULT_MODEL_TYPE == "auto"


def make_lm(
    server: MockServer,
    engine: str = "lm15",
    model_type: str | None = None,
    *,
    cache: bool = False,
) -> dspy.LM:
    extra: dict[str, Any] = {}
    if hasattr(dspy, "lm15"):
        extra["engine"] = engine
    if model_type is not None:
        extra["model_type"] = model_type
    return dspy.LM(
        MODEL,
        **extra,
        api_base=server.url,
        api_key="local-test-key",
        cache=cache,
        num_retries=0,
        timeout=5,
        temperature=0.2,
        max_tokens=40,
    )


def call_lm(
    lm: dspy.LM,
    *,
    asynchronous: bool,
    explicit: bool,
    prompt: str = PROMPT,
    **call_kwargs: Any,
) -> Any:
    argument: Any = prompt
    if explicit:
        if hasattr(dspy, "lm15"):
            argument = dspy.lm15.Request(
                model=MODEL,
                messages=[
                    dspy.lm15.Message(
                        role="user", parts=[dspy.lm15.TextPart(text=prompt)]
                    )
                ],
                config=dspy.lm15.Config(temperature=0.2, max_tokens=40),
            )
        else:
            argument = dspy.LMRequest.from_call(
                model=MODEL, prompt=prompt, temperature=0.2, max_tokens=40
            )
    if asynchronous:
        return asyncio.run(lm.acall(argument, **call_kwargs))
    return lm(argument, **call_kwargs)


def assert_http(server: MockServer, *, uses_responses: bool) -> None:
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["body"]["model"] == "gpt-4o-mini"
    assert request["body"]["temperature"] == 0.2
    if uses_responses:
        assert request["path"] == "/v1/responses"
        assert request["body"]["max_output_tokens"] == 40
        assert PROMPT in str(request["body"]["input"])
    else:
        assert request["path"] == "/v1/chat/completions"
        assert request["body"]["messages"] == [
            {"role": "user", "content": PROMPT}
        ]
        assert (
            request["body"].get(
                "max_tokens", request["body"].get("max_completion_tokens")
            )
            == 40
        )


def assert_result(result: Any, explicit: bool) -> None:
    if explicit:
        assert result.text == ANSWER
    else:
        assert result == [ANSWER]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("engine", ENGINES)
def test_http_inference(
    mock_server: MockServer,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    asynchronous: bool,
    explicit: bool,
    model_type: str | None,
    engine: str,
) -> None:
    uses_responses = _uses_responses(model_type)
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        result = call_lm(
            make_lm(mock_server, engine, model_type=model_type),
            asynchronous=asynchronous,
            explicit=explicit,
        )

    assert_result(result, explicit)
    assert_http(mock_server, uses_responses=uses_responses)
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat gpt-4o-mini"
    attributes = span.attributes
    assert attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert attributes[GenAI.GEN_AI_PROVIDER_NAME] == "openai"
    assert attributes[GenAI.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    assert attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini"
    response_id = attributes[GenAI.GEN_AI_RESPONSE_ID]
    assert isinstance(response_id, str)
    if uses_responses and engine == "litellm":
        assert response_id.startswith("resp_")
        decoded_id = base64.b64decode(
            response_id.removeprefix("resp_")
        ).decode("utf-8")
        assert "response_id:resp-mock-" in decoded_id
    elif uses_responses:
        assert response_id.startswith("resp-mock-")
    else:
        assert response_id == "chatcmpl-mock-001"
    assert attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
    assert attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 12
    assert type(attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS]) is int
    assert type(attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS]) is int
    if uses_responses:
        assert attributes[GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 5
        assert attributes["gen_ai.usage.cache_write.input_tokens"] == 8
        assert attributes[GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3
    assert attributes[GenAI.GEN_AI_REQUEST_TEMPERATURE] == 0.2
    assert attributes[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 40
    inputs = attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    outputs = attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(inputs) == len(outputs) == 1
    assert inputs[0]["role"] == "user"
    assert inputs[0]["parts"] == ({"type": "text", "content": PROMPT},)
    assert outputs[0]["role"] == "assistant"
    assert outputs[0]["parts"] == ({"type": "text", "content": ANSWER},)
    assert outputs[0]["finish_reason"] == "stop"


def test_http_streaming(
    mock_server: MockServer,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        stream_fn = dspy.streamify(
            StreamProgram(make_lm(mock_server, model_type="chat")),
            is_async_program=False,
            async_streaming=False,
        )
        items = list(stream_fn(question=PROMPT))

    assert items[-1].answer == STREAM_ANSWER
    assert mock_server.requests[0]["body"].get("stream") is True
    (span,) = span_exporter.get_finished_spans()
    attributes = span.attributes
    assert attributes[GenAI.GEN_AI_RESPONSE_ID] == "chatcmpl-mock-stream-001"
    assert attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
    assert attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {"role": "user", "parts": ({"type": "text", "content": PROMPT},)},
    )
    assert attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] == (
        {
            "role": "assistant",
            "parts": ({"type": "text", "content": STREAM_ANSWER},),
            "finish_reason": "stop",
        },
    )


@pytest.mark.skipif(
    DEFAULT_MODEL_TYPE != "auto"
    or not hasattr(dspy, "lm15")
    or not importlib.util.find_spec("litellm"),
    reason="requires DSPy 3.5+ and litellm",
)
def test_http_streaming_explicit_request(
    mock_server: MockServer,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
) -> None:
    class RequestStreamProgram(dspy.Module):
        def __init__(self, lm: dspy.LM) -> None:
            super().__init__()
            self.lm = lm

        def forward(self, request: Any) -> dspy.Prediction:
            response = self.lm(request)
            text = "".join(
                part.text
                for part in response.message.parts
                if isinstance(part, dspy.lm15.TextPart)
            )
            return dspy.Prediction(answer=text)

    lm = make_lm(mock_server, engine="litellm", model_type="chat")
    request = dspy.lm15.Request(
        model=lm.model,
        messages=[
            dspy.lm15.Message(
                role="user",
                parts=[
                    dspy.lm15.TextPart(text=PROMPT),
                    dspy.lm15.AudioPart(
                        data="aGVsbG8=",
                        media_type="audio/wav",
                    ),
                ],
            )
        ],
    )
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        stream_fn = dspy.streamify(
            RequestStreamProgram(lm),
            is_async_program=False,
            async_streaming=False,
        )
        items = list(stream_fn(request=request))

    assert len(items) > 1
    assert isinstance(items[-1], dspy.Prediction)
    assert items[-1].answer == STREAM_ANSWER
    assert mock_server.requests[0]["body"].get("stream") is True
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "chatcmpl-mock-stream-001"
    )
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
        {
            "role": "user",
            "parts": (
                {"type": "text", "content": PROMPT},
                {
                    "type": "blob",
                    "modality": "audio",
                    "mime_type": "audio/wav",
                },
            ),
        },
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("engine", ENGINES)
def test_http_after_uninstrumentation(
    mock_server: MockServer,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    asynchronous: bool,
    explicit: bool,
    model_type: str | None,
    engine: str,
) -> None:
    uses_responses = _uses_responses(model_type)
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        result = call_lm(
            make_lm(mock_server, engine, model_type=model_type),
            asynchronous=asynchronous,
            explicit=explicit,
        )
        assert_result(result, explicit)
        assert_http(mock_server, uses_responses=uses_responses)
        assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    mock_server.requests.clear()
    result = call_lm(
        make_lm(mock_server, engine, model_type=model_type),
        asynchronous=asynchronous,
        explicit=explicit,
    )
    assert_result(result, explicit)
    assert_http(mock_server, uses_responses=uses_responses)
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.skipif(
    not hasattr(dspy, "lm15"), reason="Native backend requires DSPy 3.4"
)
def test_native_http_error(
    mock_server: MockServer,
    instrument_dspy: DSPyInstrumentor,
    span_exporter: Any,
    asynchronous: bool,
) -> None:
    uses_responses = _uses_responses(None)
    lm = make_lm(mock_server)
    with pytest.raises(LMInvalidRequestError, match="mock server rejected"):
        if asynchronous:
            asyncio.run(lm.acall("[MOCK_BAD_REQUEST]"))
        else:
            lm("[MOCK_BAD_REQUEST]")

    assert len(mock_server.requests) == 1
    if uses_responses:
        assert mock_server.requests[0]["path"] == "/v1/responses"
        assert "[MOCK_BAD_REQUEST]" in str(
            mock_server.requests[0]["body"]["input"]
        )
    else:
        assert mock_server.requests[0]["path"] == "/v1/chat/completions"
        assert mock_server.requests[0]["body"]["messages"] == [
            {"role": "user", "content": "[MOCK_BAD_REQUEST]"}
        ]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert (
        spans[0].attributes[error_attributes.ERROR_TYPE]
        == "dspy.utils.exceptions.LMInvalidRequestError"
    )
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in spans[0].attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in spans[0].attributes


class _CountingSpanProcessor(SpanProcessor):
    def __init__(
        self, *, excluded_names: frozenset[str] = frozenset()
    ) -> None:
        self.excluded_names = excluded_names
        self.started = 0
        self.ended = 0

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        if span.name not in self.excluded_names:
            self.started += 1

    def on_end(self, span: ReadableSpan) -> None:
        if span.name not in self.excluded_names:
            self.ended += 1


def _reset_dspy_memory_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()


_TOKEN_OPERATION_METRICS = (
    "gen_ai.client.inference.operation.input_tokens",
    "gen_ai.client.inference.operation.output_tokens",
)
_TOKEN_USAGE_METRICS = (
    "gen_ai.client.inference.usage.input_tokens",
    "gen_ai.client.inference.usage.output_tokens",
)


def _token_operation_points(by_name: dict[str, Any]) -> list[Any]:
    return [
        point
        for name in _TOKEN_OPERATION_METRICS
        for point in by_name[name].data.data_points
    ]


def _metrics_by_name(metric_reader: InMemoryMetricReader) -> dict[str, Any]:
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    return {
        metric.name: metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


def _assert_no_context_errors(caplog: pytest.LogCaptureFixture) -> None:
    context_records = [
        record
        for record in caplog.records
        if record.name.startswith("opentelemetry.context")
        and record.levelno >= logging.WARNING
    ]
    assert context_records == []


def _assert_content_capture(
    span: ReadableSpan,
    mode: ContentCapturingMode,
    *,
    expect_input: bool = True,
    expect_output: bool = True,
) -> None:
    attributes = span.attributes or {}
    if mode is ContentCapturingMode.SPAN_ONLY:
        if expect_input:
            assert GenAI.GEN_AI_INPUT_MESSAGES in attributes
        if expect_output:
            assert GenAI.GEN_AI_OUTPUT_MESSAGES in attributes
        else:
            assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attributes
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attributes


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_hit_skips_span_and_metrics(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content_capture: ContentCapturingMode,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    explicit: bool,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor(excluded_names=frozenset({"parent"}))
    tracer_provider.add_span_processor(counter)
    tracer = tracer_provider.get_tracer(__name__)

    with (
        caplog.at_level(logging.WARNING, logger="opentelemetry.context"),
        instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
        tracer.start_as_current_span("parent") as parent_span,
    ):
        parent_ctx = context.get_current()
        lm = make_lm(mock_server, engine, cache=True)
        first = call_lm(lm, asynchronous=asynchronous, explicit=explicit)
        assert context.get_current() is parent_ctx
        second = call_lm(lm, asynchronous=asynchronous, explicit=explicit)
        assert context.get_current() is parent_ctx
        third = call_lm(
            lm,
            asynchronous=asynchronous,
            explicit=explicit,
            prompt="Describe the seasons.",
        )
        assert context.get_current() is parent_ctx

    _assert_no_context_errors(caplog)
    assert_result(first, explicit)
    assert_result(second, explicit)
    assert_result(third, explicit)
    assert len(mock_server.requests) == 2

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name != "parent"
    ]
    assert len(spans) == 2
    assert counter.started == 2
    assert counter.ended == 2
    for span in spans:
        assert span.parent is not None
        assert span.parent.span_id == parent_span.get_span_context().span_id
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 12
        _assert_content_capture(span, content_capture)

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 2
    token_points = _token_operation_points(by_name)
    assert sum(p.count for p in token_points) == 4
    assert sum(p.sum for p in token_points) == 74


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_keyword_overrides(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        uncached_lm = make_lm(mock_server, engine, cache=False)
        first = call_lm(
            uncached_lm,
            asynchronous=asynchronous,
            explicit=False,
            cache=True,
        )
        second = call_lm(
            uncached_lm,
            asynchronous=asynchronous,
            explicit=False,
            cache=True,
        )

        cached_lm = make_lm(mock_server, engine, cache=True)
        third = call_lm(
            cached_lm,
            asynchronous=asynchronous,
            explicit=False,
            cache=False,
        )

    assert_result(first, explicit=False)
    assert_result(second, explicit=False)
    assert_result(third, explicit=False)
    assert len(mock_server.requests) == 2
    assert len(span_exporter.get_finished_spans()) == 2
    assert counter.started == 2
    assert counter.ended == 2

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 2


@pytest.mark.skipif(
    not hasattr(dspy, "LMRequest"),
    reason="dspy.LMRequest cache config requires DSPy 3.3",
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "as_keyword", [False, True], ids=["positional", "keyword"]
)
@pytest.mark.parametrize("engine", ENGINES)
def test_http_lm_request_cache_settings(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    as_keyword: bool,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    def invoke(lm: dspy.LM, req: Any, **call_kwargs: Any) -> Any:
        if as_keyword:
            if asynchronous:
                return asyncio.run(lm.acall(request=req, **call_kwargs))
            return lm(request=req, **call_kwargs)
        if asynchronous:
            return asyncio.run(lm.acall(req, **call_kwargs))
        return lm(req, **call_kwargs)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        uncached_lm = make_lm(mock_server, engine, cache=False)
        req_cache_on = dspy.LMRequest.from_call(
            model=MODEL,
            prompt=PROMPT,
            temperature=0.2,
            max_tokens=40,
            cache=True,
        )
        first = invoke(uncached_lm, req_cache_on)
        second = invoke(uncached_lm, req_cache_on)
        # Call-keyword cache=False overrides request.config.cache.enabled=True.
        third = invoke(uncached_lm, req_cache_on, cache=False)

        cached_lm = make_lm(mock_server, engine, cache=True)
        req_cache_off = dspy.LMRequest.from_call(
            model=MODEL,
            prompt="Describe the tides.",
            temperature=0.2,
            max_tokens=40,
            cache=False,
        )
        fourth = invoke(cached_lm, req_cache_off)
        fifth = invoke(cached_lm, req_cache_off)
        # Call-keyword cache=True overrides request.config.cache.enabled=False.
        sixth = invoke(cached_lm, req_cache_off, cache=True)
        seventh = invoke(cached_lm, req_cache_off, cache=True)

    for res in (first, second, third, fourth, fifth, sixth, seventh):
        assert_result(res, explicit=True)

    # 1st miss + 2nd hit + 3rd miss + 4th miss + 5th miss + 6th miss + 7th hit = 5 HTTP calls.
    assert len(mock_server.requests) == 5
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 5
    assert counter.started == 5
    assert counter.ended == 5

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 5
    token_points = _token_operation_points(by_name)
    assert sum(p.count for p in token_points) == 10
    assert sum(p.sum for p in token_points) == 185


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_enabled_provider_error(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content_capture: ContentCapturingMode,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor(excluded_names=frozenset({"parent"}))
    tracer_provider.add_span_processor(counter)
    tracer = tracer_provider.get_tracer(__name__)

    with (
        caplog.at_level(logging.WARNING, logger="opentelemetry.context"),
        instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
        tracer.start_as_current_span("parent") as parent_span,
    ):
        parent_ctx = context.get_current()
        lm = make_lm(mock_server, engine, cache=True)
        with pytest.raises(
            LMInvalidRequestError, match="mock server rejected"
        ):
            if asynchronous:
                asyncio.run(lm.acall("[MOCK_BAD_REQUEST]"))
            else:
                lm("[MOCK_BAD_REQUEST]")
        assert context.get_current() is parent_ctx
        assert trace.get_current_span() is parent_span

    _assert_no_context_errors(caplog)
    assert len(mock_server.requests) == 1
    spans = [
        s for s in span_exporter.get_finished_spans() if s.name != "parent"
    ]
    assert len(spans) == 1
    assert counter.started == 1
    assert counter.ended == 1
    span = spans[0]
    assert span.parent is not None
    assert span.parent.span_id == parent_span.get_span_context().span_id
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "dspy.utils.exceptions.LMInvalidRequestError"
    )
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes
    _assert_content_capture(span, content_capture, expect_output=False)

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1
    assert (
        duration_points[0].attributes[error_attributes.ERROR_TYPE]
        == "dspy.utils.exceptions.LMInvalidRequestError"
    )
    assert sum(p.sum for p in _token_operation_points(by_name)) == 0
    for metric_name in _TOKEN_USAGE_METRICS:
        assert metric_name not in by_name


@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_enabled_async_cancellation(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content_capture: ContentCapturingMode,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor(excluded_names=frozenset({"parent"}))
    tracer_provider.add_span_processor(counter)
    tracer = tracer_provider.get_tracer(__name__)

    request_entered = threading.Event()
    release_request = threading.Event()

    def block_until_cancelled(_record: dict[str, Any]) -> None:
        request_entered.set()
        release_request.wait(timeout=5)

    mock_server.on_request = block_until_cancelled

    async def run_cancelled() -> tuple[Any, Any, Any]:
        with tracer.start_as_current_span("parent") as parent_span:
            parent_ctx = context.get_current()
            lm = make_lm(mock_server, engine, cache=True)
            task = asyncio.create_task(lm.acall(PROMPT))
            try:
                entered = await asyncio.to_thread(request_entered.wait, 5)
                assert entered
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release_request.set()
            return (
                parent_span,
                parent_ctx,
                (context.get_current(), trace.get_current_span()),
            )

    with (
        caplog.at_level(logging.WARNING, logger="opentelemetry.context"),
        instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
    ):
        parent_span, parent_ctx, (after_ctx, after_span) = asyncio.run(
            run_cancelled()
        )

    assert after_ctx is parent_ctx
    assert after_span is parent_span
    _assert_no_context_errors(caplog)
    assert len(mock_server.requests) == 1

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name != "parent"
    ]
    assert len(spans) == 1
    assert counter.started == 1
    assert counter.ended == 1
    span = spans[0]
    assert span.parent is not None
    assert span.parent.span_id == parent_span.get_span_context().span_id
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in span.attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in span.attributes
    _assert_content_capture(span, content_capture, expect_output=False)

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1
    assert (
        duration_points[0].attributes[error_attributes.ERROR_TYPE]
        == "asyncio.exceptions.CancelledError"
    )
    assert sum(p.sum for p in _token_operation_points(by_name)) == 0
    for metric_name in _TOKEN_USAGE_METRICS:
        assert metric_name not in by_name


@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_enabled_concurrent_async_misses(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content_capture: ContentCapturingMode,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    engine: str,
) -> None:
    _reset_dspy_memory_cache(monkeypatch)
    counter = _CountingSpanProcessor(excluded_names=frozenset({"parent"}))
    tracer_provider.add_span_processor(counter)
    tracer = tracer_provider.get_tracer(__name__)

    barrier = threading.Barrier(2, timeout=5)
    prompt_responses = {
        "Prompt alpha.": ("chatcmpl-alpha", "Alpha answer.", 11, 7),
        "Prompt beta.": ("chatcmpl-beta", "Beta answer.", 31, 19),
    }

    def sync_overlap(_record: dict[str, Any]) -> None:
        barrier.wait()

    def build_response(record: dict[str, Any]) -> dict[str, Any] | None:
        content = record["body"]["messages"][-1]["content"]
        if content not in prompt_responses:
            return None
        resp_id, answer, prompt_tokens, completion_tokens = prompt_responses[
            content
        ]
        return {
            "id": resp_id,
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    mock_server.on_request = sync_overlap
    mock_server.response_factory = build_response

    async def run_concurrent() -> tuple[Any, Any, Any, Any, Any]:
        with tracer.start_as_current_span("parent") as parent_span:
            parent_ctx = context.get_current()
            lm = make_lm(mock_server, engine, model_type="chat", cache=True)
            first_pair = await asyncio.gather(
                lm.acall("Prompt alpha."),
                lm.acall("Prompt beta."),
            )
            assert context.get_current() is parent_ctx
            second_pair = await asyncio.gather(
                lm.acall("Prompt alpha."),
                lm.acall("Prompt beta."),
            )
            assert context.get_current() is parent_ctx
            return (
                parent_span,
                parent_ctx,
                first_pair,
                second_pair,
                (context.get_current(), trace.get_current_span()),
            )

    with (
        caplog.at_level(logging.WARNING, logger="opentelemetry.context"),
        instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
    ):
        (
            parent_span,
            parent_ctx,
            first_pair,
            second_pair,
            (after_ctx, after_span),
        ) = asyncio.run(run_concurrent())

    assert after_ctx is parent_ctx
    assert after_span is parent_span
    _assert_no_context_errors(caplog)
    assert first_pair == [["Alpha answer."], ["Beta answer."]]
    assert second_pair == first_pair
    assert len(mock_server.requests) == 2

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name != "parent"
    ]
    assert len(spans) == 2
    assert counter.started == 2
    assert counter.ended == 2

    by_id = {s.attributes[GenAI.GEN_AI_RESPONSE_ID]: s for s in spans}
    assert set(by_id) == {"chatcmpl-alpha", "chatcmpl-beta"}
    for prompt, (
        resp_id,
        answer,
        in_tokens,
        out_tokens,
    ) in prompt_responses.items():
        span = by_id[resp_id]
        assert span.parent is not None
        assert span.parent.span_id == parent_span.get_span_context().span_id
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == in_tokens
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == out_tokens
        _assert_content_capture(span, content_capture)
        if content_capture is ContentCapturingMode.SPAN_ONLY:
            assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES][0][
                "parts"
            ] == ({"type": "text", "content": prompt},)
            assert span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES][0][
                "parts"
            ] == ({"type": "text", "content": answer},)

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 2
    token_points = _token_operation_points(by_name)
    assert sum(p.count for p in token_points) == 4
    assert sum(p.sum for p in token_points) == 68


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_global_cache_disabled_emits_each_call(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    engine: str,
) -> None:
    monkeypatch.setattr(dspy, "cache", dspy.cache)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        lm = make_lm(mock_server, engine, cache=True)
        first = call_lm(lm, asynchronous=asynchronous, explicit=False)
        second = call_lm(lm, asynchronous=asynchronous, explicit=False)

    assert_result(first, explicit=False)
    assert_result(second, explicit=False)
    assert len(mock_server.requests) == 2
    assert len(span_exporter.get_finished_spans()) == 2
    assert counter.started == 2
    assert counter.ended == 2

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 2


class _MinimalCustomCache(dspy.clients.Cache):
    """Custom cache overriding __init__/get/put without built-in tier flags."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def get(
        self,
        request: dict[str, Any],
        ignored_args_for_cache_key: list[str] | None = None,
    ) -> Any:
        key = self.cache_key(request, ignored_args_for_cache_key)
        value = self._store.get(key)
        return copy.deepcopy(value) if value is not None else None

    def put(
        self,
        request: dict[str, Any],
        value: Any,
        ignored_args_for_cache_key: list[str] | None = None,
        enable_memory_cache: bool = True,
    ) -> None:
        key = self.cache_key(request, ignored_args_for_cache_key)
        self._store[key] = copy.deepcopy(value)


class _ExternalBackendCustomCache(_MinimalCustomCache):
    """Custom cache with built-in memory/disk flags disabled, backed externally."""

    def __init__(self) -> None:
        super().__init__()
        self.enable_memory_cache = False
        self.enable_disk_cache = False


@pytest.mark.parametrize(
    "cache_factory",
    [_MinimalCustomCache, _ExternalBackendCustomCache],
    ids=["no_tier_attrs", "disabled_tier_attrs"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_custom_cache_hit_skips_span_and_metrics(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    cache_factory: type[dspy.clients.Cache],
    asynchronous: bool,
    engine: str,
) -> None:
    monkeypatch.setattr(dspy, "cache", cache_factory())
    counter = _CountingSpanProcessor()
    tracer_provider.add_span_processor(counter)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        lm = make_lm(mock_server, engine, cache=True)
        first = call_lm(lm, asynchronous=asynchronous, explicit=False)
        second = call_lm(lm, asynchronous=asynchronous, explicit=False)

    assert_result(first, explicit=False)
    assert_result(second, explicit=False)
    assert len(mock_server.requests) == 1
    assert len(span_exporter.get_finished_spans()) == 1
    assert counter.started == 1
    assert counter.ended == 1

    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == 1
    token_points = _token_operation_points(by_name)
    assert sum(p.count for p in token_points) == 2
    assert sum(p.sum for p in token_points) == 37
