# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real DSPy client against the GenAI conformance HTTP server."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import inspect
from typing import Any

import dspy
import pytest
from dspy.utils.exceptions import LMInvalidRequestError
from tests.conftest import MockServer
from tests.stream_program import StreamProgram

from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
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
        return asyncio.run(lm.acall(argument))
    return lm(argument)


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
    if uses_responses and engine == "litellm":
        response_id = attributes[GenAI.GEN_AI_RESPONSE_ID]
        assert isinstance(response_id, str)
        assert response_id.startswith("resp_")
        decoded_id = base64.b64decode(
            response_id.removeprefix("resp_")
        ).decode("utf-8")
        assert "response_id:resp-mock-001" in decoded_id
    else:
        assert attributes[GenAI.GEN_AI_RESPONSE_ID] == (
            "resp-mock-001" if uses_responses else "chatcmpl-mock-001"
        )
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


def _metrics_by_name(metric_reader: InMemoryMetricReader) -> dict[str, Any]:
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    return {
        metric.name: metric
        for rm in metrics_data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }


def _assert_uncached_metrics(
    metric_reader: InMemoryMetricReader, *, expected_calls: int
) -> None:
    by_name = _metrics_by_name(metric_reader)
    duration_points = list(
        by_name["gen_ai.client.inference.duration"].data.data_points
    )
    assert sum(p.count for p in duration_points) == expected_calls
    for direction, per_call in (("input", 25), ("output", 12)):
        op_points = list(
            by_name[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ].data.data_points
        )
        assert sum(p.count for p in op_points) == expected_calls
        assert sum(p.sum for p in op_points) == per_call * expected_calls
        usage_points = list(
            by_name[
                f"gen_ai.client.inference.usage.{direction}_tokens"
            ].data.data_points
        )
        assert sum(p.value for p in usage_points) == per_call * expected_calls
    if _uses_responses(None):
        for suffix, per_call in (
            ("cache_read.input_tokens", 5),
            ("cache_write.input_tokens", 8),
            ("reasoning.output_tokens", 3),
        ):
            usage_points = list(
                by_name[
                    f"gen_ai.client.inference.usage.{suffix}"
                ].data.data_points
            )
            assert (
                sum(p.value for p in usage_points) == per_call * expected_calls
            )


def _assert_content_capture(
    span: ReadableSpan, mode: ContentCapturingMode
) -> None:
    attributes = span.attributes or {}
    if mode is ContentCapturingMode.SPAN_ONLY:
        assert GenAI.GEN_AI_INPUT_MESSAGES in attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES in attributes
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attributes


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_hit_marks_span_and_suppresses_usage_and_metrics(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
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
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        lm = make_lm(mock_server, engine, cache=True)
        first = call_lm(lm, asynchronous=asynchronous, explicit=explicit)
        second = call_lm(lm, asynchronous=asynchronous, explicit=explicit)
        third = call_lm(
            lm,
            asynchronous=asynchronous,
            explicit=explicit,
            prompt="Describe the seasons.",
        )

    assert_result(first, explicit)
    assert_result(second, explicit)
    assert_result(third, explicit)
    assert len(mock_server.requests) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3

    miss_first, hit_second, miss_third = spans
    for miss_span in (miss_first, miss_third):
        assert "gen_ai.response.cached" not in miss_span.attributes
        assert miss_span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
        assert miss_span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 12
        _assert_content_capture(miss_span, content_capture)

    assert hit_second.attributes["gen_ai.response.cached"] is True
    assert hit_second.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini"
    assert (
        hit_second.attributes[GenAI.GEN_AI_RESPONSE_ID]
        == miss_first.attributes[GenAI.GEN_AI_RESPONSE_ID]
    )
    if _uses_responses(None) and engine == "litellm":
        response_id = hit_second.attributes[GenAI.GEN_AI_RESPONSE_ID]
        assert isinstance(response_id, str)
        assert response_id.startswith("resp_")
    else:
        assert hit_second.attributes[GenAI.GEN_AI_RESPONSE_ID] == (
            "resp-mock-001" if _uses_responses(None) else "chatcmpl-mock-001"
        )
    assert hit_second.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in hit_second.attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in hit_second.attributes
    _assert_content_capture(hit_second, content_capture)

    _assert_uncached_metrics(metric_reader, expected_calls=2)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_hit_with_disable_history(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    asynchronous: bool,
    explicit: bool,
    engine: str,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    with (
        instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        ),
        dspy.context(disable_history=True),
    ):
        lm = make_lm(mock_server, engine, cache=True)
        first = call_lm(lm, asynchronous=asynchronous, explicit=explicit)
        second = call_lm(lm, asynchronous=asynchronous, explicit=explicit)

    assert_result(first, explicit)
    assert_result(second, explicit)
    assert len(mock_server.requests) == 1

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    assert "gen_ai.response.cached" not in spans[0].attributes
    assert spans[0].attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
    assert spans[1].attributes["gen_ai.response.cached"] is True
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in spans[1].attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in spans[1].attributes

    _assert_uncached_metrics(metric_reader, expected_calls=1)


@pytest.mark.parametrize("engine", ENGINES)
def test_http_cache_hit_concurrent_mixed_async(
    mock_server: MockServer,
    monkeypatch: pytest.MonkeyPatch,
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    metric_reader: InMemoryMetricReader,
    engine: str,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    async def run_mixed(lm: dspy.LM) -> tuple[Any, Any, Any]:
        warm = await lm.acall(PROMPT)
        hit, miss = await asyncio.gather(
            lm.acall(PROMPT),
            lm.acall("Describe the ocean."),
        )
        return warm, hit, miss

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        lm = make_lm(mock_server, engine, cache=True)
        warm, hit, miss = asyncio.run(run_mixed(lm))

    assert_result(warm, explicit=False)
    assert_result(hit, explicit=False)
    assert_result(miss, explicit=False)
    assert len(mock_server.requests) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    cached_spans = [
        s for s in spans if s.attributes.get("gen_ai.response.cached") is True
    ]
    uncached_spans = [
        s for s in spans if "gen_ai.response.cached" not in s.attributes
    ]
    assert len(cached_spans) == 1
    assert len(uncached_spans) == 2
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in cached_spans[0].attributes
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in cached_spans[0].attributes
    for span in uncached_spans:
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 25
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 12

    _assert_uncached_metrics(metric_reader, expected_calls=2)
