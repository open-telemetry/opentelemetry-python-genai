# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import pytest
from google import genai
from google.genai import types

from opentelemetry import context
from opentelemetry.instrumentation.google_genai import (
    GoogleGenAiSdkInstrumentor,
)
from opentelemetry.instrumentation.google_genai.generate_content import (
    _ACTIVE_OUTER_CALL,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.types import ContentCapturingMode

if int(genai.__version__.split(".")[0]) >= 3:
    import httpx2 as ghttpx
else:
    import httpx as ghttpx

_CONFORMANCE_CASSETTES_DIR = Path(__file__).resolve().parents[1] / "cassettes"


def _gemini_payload(
    parts: list[dict[str, object]],
    *,
    model: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    response_id: str,
    finish_reason: str | None = "STOP",
) -> dict[str, object]:
    candidate: dict[str, object] = {
        "content": {"role": "model", "parts": parts},
        "index": 0,
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    payload: dict[str, object] = {
        "candidates": [candidate],
        "modelVersion": model,
        "responseId": response_id,
    }
    if input_tokens is not None and output_tokens is not None:
        payload["usageMetadata"] = {
            "promptTokenCount": input_tokens,
            "candidatesTokenCount": output_tokens,
            "totalTokenCount": input_tokens + output_tokens,
        }
    return payload


def _sse_response(frames: list[dict[str, object]]) -> ghttpx.Response:
    sse = b"".join(
        f"data: {json.dumps(frame)}\r\n\r\n".encode() for frame in frames
    )
    return ghttpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=sse,
    )


def _http_response(
    request: ghttpx.Request, payload: dict[str, object]
) -> ghttpx.Response:
    if "streamGenerateContent" in request.url.path:
        return _sse_response([payload])
    return ghttpx.Response(200, json=payload)


def _build_afc_client(*, split_stream_turns: bool = False) -> genai.Client:
    def handler(request: ghttpx.Request) -> ghttpx.Response:
        body = json.loads(request.content)
        if "gemini-2.5-flash" in request.url.path:
            return _http_response(
                request,
                _gemini_payload(
                    [{"text": "Expert says: 42"}],
                    model="gemini-2.5-flash",
                    input_tokens=100,
                    output_tokens=50,
                    response_id="nested-resp",
                ),
            )
        has_fn_response = any(
            "functionResponse" in part
            for item in body.get("contents", [])
            for part in item.get("parts", [])
        )
        is_stream = "streamGenerateContent" in request.url.path
        if not has_fn_response:
            fn_part: dict[str, object] = {
                "functionCall": {
                    "name": "ask_expert",
                    "args": {"question": "meaning of life?"},
                }
            }
            if split_stream_turns and is_stream:
                return _sse_response(
                    [
                        _gemini_payload(
                            [fn_part],
                            model="gemini-2.5-pro",
                            response_id="outer-turn-1",
                            finish_reason=None,
                        ),
                        _gemini_payload(
                            [],
                            model="gemini-2.5-pro",
                            input_tokens=10,
                            output_tokens=5,
                            response_id="outer-turn-1",
                            finish_reason="STOP",
                        ),
                    ]
                )
            return _http_response(
                request,
                _gemini_payload(
                    [fn_part],
                    model="gemini-2.5-pro",
                    input_tokens=10,
                    output_tokens=5,
                    response_id="outer-turn-1",
                ),
            )
        if split_stream_turns and is_stream:
            return _sse_response(
                [
                    _gemini_payload(
                        [{"text": "The expert "}],
                        model="gemini-2.5-pro",
                        response_id="outer-turn-2",
                        finish_reason=None,
                    ),
                    _gemini_payload(
                        [{"text": "says 42."}],
                        model="gemini-2.5-pro",
                        input_tokens=30,
                        output_tokens=8,
                        response_id="outer-turn-2",
                        finish_reason="STOP",
                    ),
                ]
            )
        return _http_response(
            request,
            _gemini_payload(
                [{"text": "The expert says 42."}],
                model="gemini-2.5-pro",
                input_tokens=30,
                output_tokens=8,
                response_id="outer-turn-2",
            ),
        )

    transport = ghttpx.MockTransport(handler)
    return genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )


def _collect_token_metrics(
    metric_reader: InMemoryMetricReader,
) -> dict[tuple[str, str], tuple[int, float]]:
    results: dict[tuple[str, str], tuple[int, float]] = {}
    metrics_data = metric_reader.get_metrics_data()
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name != gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE:
                    continue
                for point in metric.data.data_points:
                    attrs = point.attributes or {}
                    key = (
                        str(attrs[gen_ai_attributes.GEN_AI_REQUEST_MODEL]),
                        str(attrs[gen_ai_attributes.GEN_AI_TOKEN_TYPE]),
                    )
                    prev_count, prev_sum = results.get(key, (0, 0.0))
                    results[key] = (
                        prev_count + point.count,
                        prev_sum + point.sum,
                    )
    return results


def _span_with_response_id(
    spans: list[ReadableSpan], response_id: str
) -> ReadableSpan:
    return next(
        s
        for s in spans
        if (s.attributes or {}).get(gen_ai_attributes.GEN_AI_RESPONSE_ID)
        == response_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_async", "async_tool"),
    [
        (False, False),
        (True, True),
        (True, False),
    ],
    ids=["sync", "async-coro-tool", "async-sync-tool"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize("has_parent", [False, True], ids=["root", "caller"])
async def test_afc_emits_one_inference_span_per_turn_and_records_nested_inference(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    content_capture: ContentCapturingMode,
    is_async: bool,
    async_tool: bool,
    stream: bool,
    has_parent: bool,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    client = _build_afc_client()
    finished_before_tool: list[list[str]] = []

    def ask_expert_sync(question: str) -> str:
        """Ask a nested model."""
        finished_before_tool.append(
            [s.name for s in span_exporter.get_finished_spans()]
        )
        nested = client.models.generate_content(
            model="gemini-2.5-flash", contents=question
        )
        return nested.text or ""

    async def ask_expert_coro(question: str) -> str:
        """Ask a nested model."""
        finished_before_tool.append(
            [s.name for s in span_exporter.get_finished_spans()]
        )
        nested = await client.aio.models.generate_content(
            model="gemini-2.5-flash", contents=question
        )
        return nested.text or ""

    # Older google-genai versions skip AFC when annotations are strings.
    ask_expert_sync.__name__ = "ask_expert"
    ask_expert_sync.__annotations__ = {"question": str, "return": str}
    ask_expert_coro.__name__ = "ask_expert"
    ask_expert_coro.__annotations__ = {"question": str, "return": str}
    tool_fn = ask_expert_coro if async_tool else ask_expert_sync
    config = types.GenerateContentConfig(tools=[tool_fn])

    with (
        instrument(
            GoogleGenAiSdkInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            content_capture=content_capture.name,
        ),
        tracer.start_as_current_span("caller")
        if has_parent
        else nullcontext() as caller,
    ):
        before = context.get_current()
        prompt = "What is the meaning of life?"
        if is_async and stream:
            async_stream = await client.aio.models.generate_content_stream(
                model="gemini-2.5-pro", contents=prompt, config=config
            )
            async with async_stream:
                chunks = [chunk async for chunk in async_stream]
            assert any(chunk.text == "The expert says 42." for chunk in chunks)
        elif is_async:
            resp = await client.aio.models.generate_content(
                model="gemini-2.5-pro", contents=prompt, config=config
            )
            assert resp.text == "The expert says 42."
        elif stream:
            sync_stream = client.models.generate_content_stream(
                model="gemini-2.5-pro", contents=prompt, config=config
            )
            with sync_stream:
                chunks = list(sync_stream)
            assert any(chunk.text == "The expert says 42." for chunk in chunks)
        else:
            resp = client.models.generate_content(
                model="gemini-2.5-pro", contents=prompt, config=config
            )
            assert resp.text == "The expert says 42."
        assert context.get_current() is before

    assert config.tools == [tool_fn]
    if not stream:
        assert finished_before_tool == [["generate_content gemini-2.5-pro"]]

    spans: list[ReadableSpan] = list(span_exporter.get_finished_spans())
    expected_count = 5 if has_parent else 4
    assert len(spans) == expected_count
    turn1 = _span_with_response_id(spans, "outer-turn-1")
    nested = _span_with_response_id(spans, "nested-resp")
    turn2 = _span_with_response_id(spans, "outer-turn-2")
    tool_span = next(s for s in spans if s.name == "execute_tool ask_expert")

    if has_parent:
        assert caller is not None
        caller_ctx = caller.get_span_context()
        assert turn1.parent == caller_ctx
        assert tool_span.parent == caller_ctx
        assert turn2.parent == caller_ctx
    else:
        assert turn1.parent is None
        trace_ids = {
            s.context.trace_id for s in (turn1, tool_span, nested, turn2)
        }
        assert len(trace_ids) == 1
    assert nested.parent == tool_span.context

    assert turn1.end_time is not None and tool_span.start_time is not None
    assert tool_span.end_time is not None and turn2.start_time is not None
    if not stream:
        assert turn1.end_time <= tool_span.start_time
    assert turn1.end_time <= turn2.start_time
    assert tool_span.end_time <= turn2.start_time

    assert turn1.attributes is not None
    assert nested.attributes is not None
    assert tool_span.attributes is not None
    assert turn2.attributes is not None

    assert type(turn1.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID]) is str
    assert (
        turn1.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID]
        == "outer-turn-1"
    )
    assert (
        type(turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS])
        is int
    )
    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert (
        type(turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS])
        is int
    )
    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5

    assert (
        nested.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID]
        == "nested-resp"
    )
    assert (
        nested.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 100
    )
    assert (
        nested.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 50
    )

    assert (
        turn2.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID]
        == "outer-turn-2"
    )
    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 30
    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8

    if content_capture == ContentCapturingMode.SPAN_ONLY:
        assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS in turn1.attributes
        assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS in turn2.attributes
        assert (
            len(turn1.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]) == 1
        )
        assert (
            len(turn2.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES]) == 3
        )
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES in turn1.attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES in nested.attributes
        assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES in turn2.attributes
        assert tool_span.attributes[
            gen_ai_attributes.GEN_AI_TOOL_CALL_ARGUMENTS
        ] == {"question": "meaning of life?"}
        assert (
            tool_span.attributes[gen_ai_attributes.GEN_AI_TOOL_CALL_RESULT]
            == "Expert says: 42"
        )
    else:
        for s in (turn1, nested, turn2):
            assert gen_ai_attributes.GEN_AI_INPUT_MESSAGES not in (
                s.attributes or {}
            )
            assert gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES not in (
                s.attributes or {}
            )
            assert gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS not in (
                s.attributes or {}
            )
        assert (
            gen_ai_attributes.GEN_AI_TOOL_CALL_ARGUMENTS
            not in tool_span.attributes
        )
        assert (
            gen_ai_attributes.GEN_AI_TOOL_CALL_RESULT
            not in tool_span.attributes
        )

    assert _collect_token_metrics(metric_reader) == {
        ("gemini-2.5-pro", "input"): (2, 40),
        ("gemini-2.5-pro", "output"): (2, 13),
        ("gemini-2.5-flash", "input"): (1, 100),
        ("gemini-2.5-flash", "output"): (1, 50),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_afc_stream_keeps_chunks_after_function_call(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
    is_async: bool,
) -> None:
    client = _build_afc_client(split_stream_turns=True)

    def ask_expert(question: str) -> str:
        """Ask a nested model."""
        nested = client.models.generate_content(
            model="gemini-2.5-flash", contents=question
        )
        return nested.text or ""

    ask_expert.__annotations__ = {"question": str, "return": str}
    config = types.GenerateContentConfig(tools=[ask_expert])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        if is_async:
            async_stream = await client.aio.models.generate_content_stream(
                model="gemini-2.5-pro",
                contents="What is the meaning of life?",
                config=config,
            )
            async with async_stream:
                chunks = [chunk async for chunk in async_stream]
        else:
            sync_stream = client.models.generate_content_stream(
                model="gemini-2.5-pro",
                contents="What is the meaning of life?",
                config=config,
            )
            with sync_stream:
                chunks = list(sync_stream)

    assert "".join(chunk.text or "" for chunk in chunks) == (
        "The expert says 42."
    )
    spans = list(span_exporter.get_finished_spans())
    turn1 = _span_with_response_id(spans, "outer-turn-1")
    turn2 = _span_with_response_id(spans, "outer-turn-2")
    assert turn1.status.status_code == StatusCode.UNSET
    assert turn2.status.status_code == StatusCode.UNSET
    assert turn1.attributes is not None
    assert turn2.attributes is not None

    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert turn1.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)

    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 30
    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 8
    assert turn2.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)
    assert _collect_token_metrics(metric_reader) == {
        ("gemini-2.5-pro", "input"): (2, 40),
        ("gemini-2.5-pro", "output"): (2, 13),
        ("gemini-2.5-flash", "input"): (1, 100),
        ("gemini-2.5-flash", "output"): (1, 50),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_afc_stream_failure_after_function_call_frame_fails_turn_span(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    first_frame = _gemini_payload(
        [
            {
                "functionCall": {
                    "name": "ask_expert",
                    "args": {"question": "meaning of life?"},
                }
            }
        ],
        model="gemini-2.5-pro",
        input_tokens=10,
        output_tokens=5,
        response_id="outer-turn-1",
        finish_reason="STOP",
    )
    first_sse = f"data: {json.dumps(first_frame)}\r\n\r\n".encode()

    def handler(_request: ghttpx.Request) -> ghttpx.Response:
        return ghttpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_FailingByteStream(first_sse),
        )

    transport = ghttpx.MockTransport(handler)
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )

    def ask_expert(question: str) -> str:
        """Return answer."""
        return f"42 ({question})"

    ask_expert.__annotations__ = {"question": str, "return": str}
    config = types.GenerateContentConfig(tools=[ask_expert])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        with pytest.raises(ConnectionError, match="mid-stream disconnect"):
            if is_async:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
                async with async_stream:
                    _ = [chunk async for chunk in async_stream]
            else:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
                with sync_stream:
                    list(sync_stream)
        assert context.get_current() is before

    spans = list(span_exporter.get_finished_spans())
    assert [s.name for s in spans] == [
        "execute_tool ask_expert",
        "generate_content gemini-2.5-pro",
    ]
    tool_span, turn1 = spans
    assert tool_span.status.status_code == StatusCode.UNSET
    assert turn1.status.status_code == StatusCode.ERROR
    assert (turn1.attributes or {})[ERROR_TYPE] == "ConnectionError"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_afc_stream_created_under_span_a_and_read_under_span_b_parents_all_turns_to_a(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
) -> None:
    tracer = tracer_provider.get_tracer(__name__)
    client = _build_afc_client()

    def ask_expert(question: str) -> str:
        """Ask a nested model."""
        nested = client.models.generate_content(
            model="gemini-2.5-flash", contents=question
        )
        return nested.text or ""

    ask_expert.__annotations__ = {"question": str, "return": str}
    config = types.GenerateContentConfig(tools=[ask_expert])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        if is_async:
            with tracer.start_as_current_span("span_a") as span_a:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="What is the meaning of life?",
                    config=config,
                )
            with tracer.start_as_current_span("span_b"):
                async with async_stream:
                    _ = [chunk async for chunk in async_stream]
        else:
            with tracer.start_as_current_span("span_a") as span_a:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="What is the meaning of life?",
                    config=config,
                )
            with tracer.start_as_current_span("span_b"):
                with sync_stream:
                    list(sync_stream)

    spans = list(span_exporter.get_finished_spans())
    turn1 = _span_with_response_id(spans, "outer-turn-1")
    nested = _span_with_response_id(spans, "nested-resp")
    turn2 = _span_with_response_id(spans, "outer-turn-2")
    tool_span = next(s for s in spans if s.name == "execute_tool ask_expert")

    span_a_ctx = span_a.get_span_context()
    assert turn1.parent == span_a_ctx
    assert tool_span.parent == span_a_ctx
    assert turn2.parent == span_a_ctx
    assert nested.parent == tool_span.context


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
async def test_non_finite_top_k_extraction_failure_ends_span_with_error(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    stream: bool,
) -> None:
    transport = ghttpx.MockTransport(
        lambda _req: pytest.fail("HTTP request must not be issued")
    )
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )
    bad_config = types.GenerateContentConfig.model_construct(
        top_k=float("inf")
    )

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        with pytest.raises(OverflowError):
            if is_async and stream:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents="Hello",
                    config=bad_config,
                )
                async with async_stream:
                    _ = [chunk async for chunk in async_stream]
            elif is_async:
                await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="Hello",
                    config=bad_config,
                )
            elif stream:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents="Hello",
                    config=bad_config,
                )
                with sync_stream:
                    list(sync_stream)
            else:
                client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="Hello",
                    config=bad_config,
                )
        assert context.get_current() is before

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert (span.attributes or {})[ERROR_TYPE] == "OverflowError"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_async", "failure_kind"),
    [
        (False, "sync_error"),
        (True, "sync_error"),
        (True, "async_cancel"),
    ],
    ids=["sync-error", "async-sync-error", "async-cancelled"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
async def test_afc_tool_exception_and_cancellation_restore_context_and_fail_tool_span(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    failure_kind: str,
    stream: bool,
) -> None:
    client = _build_afc_client()

    def failing_sync_tool(question: str) -> str:
        """Raise inside sync tool."""
        raise RuntimeError(f"tool failed: {question}")

    async def cancelled_async_tool(question: str) -> str:
        """Cancel inside async tool."""
        raise asyncio.CancelledError(f"tool cancelled: {question}")

    failing_sync_tool.__name__ = "ask_expert"
    failing_sync_tool.__annotations__ = {"question": str, "return": str}
    cancelled_async_tool.__name__ = "ask_expert"
    cancelled_async_tool.__annotations__ = {"question": str, "return": str}

    tool_fn: Any = (
        cancelled_async_tool
        if failure_kind == "async_cancel"
        else failing_sync_tool
    )
    expected_exc: type[BaseException] = (
        asyncio.CancelledError
        if failure_kind == "async_cancel"
        else RuntimeError
    )
    config = types.GenerateContentConfig(tools=[tool_fn])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        if failure_kind == "async_cancel":
            with pytest.raises(asyncio.CancelledError):
                if stream:
                    async_stream = (
                        await client.aio.models.generate_content_stream(
                            model="gemini-2.5-pro",
                            contents="Meaning of life?",
                            config=config,
                        )
                    )
                    async with async_stream:
                        _ = [chunk async for chunk in async_stream]
                else:
                    await client.aio.models.generate_content(
                        model="gemini-2.5-pro",
                        contents="Meaning of life?",
                        config=config,
                    )
        elif is_async and stream:
            async_stream = await client.aio.models.generate_content_stream(
                model="gemini-2.5-pro",
                contents="Meaning of life?",
                config=config,
            )
            async with async_stream:
                text = "".join(
                    [chunk.text or "" async for chunk in async_stream]
                )
            assert text == "The expert says 42."
        elif is_async:
            resp = await client.aio.models.generate_content(
                model="gemini-2.5-pro",
                contents="Meaning of life?",
                config=config,
            )
            assert resp.text == "The expert says 42."
        elif stream:
            sync_stream = client.models.generate_content_stream(
                model="gemini-2.5-pro",
                contents="Meaning of life?",
                config=config,
            )
            with sync_stream:
                text = "".join(chunk.text or "" for chunk in sync_stream)
            assert text == "The expert says 42."
        else:
            resp = client.models.generate_content(
                model="gemini-2.5-pro",
                contents="Meaning of life?",
                config=config,
            )
            assert resp.text == "The expert says 42."
        assert context.get_current() is before
        assert _ACTIVE_OUTER_CALL.get() is None

    spans = list(span_exporter.get_finished_spans())
    turn1 = _span_with_response_id(spans, "outer-turn-1")
    tool_span = next(s for s in spans if s.name == "execute_tool ask_expert")

    assert tool_span.status.status_code == StatusCode.ERROR
    assert expected_exc.__name__ in str(
        (tool_span.attributes or {})[ERROR_TYPE]
    )
    if failure_kind == "async_cancel":
        assert len(spans) == 2
        if stream:
            assert turn1.status.status_code == StatusCode.ERROR
            assert "CancelledError" in str(
                (turn1.attributes or {})[ERROR_TYPE]
            )
        else:
            assert turn1.status.status_code == StatusCode.UNSET
    else:
        assert len(spans) == 3
        turn2 = _span_with_response_id(spans, "outer-turn-2")
        assert turn1.status.status_code == StatusCode.UNSET
        assert turn2.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("exit_mode", ["break", "caller_error"])
async def test_partially_consumed_stream_abandoned_ends_with_other_error(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    exit_mode: str,
) -> None:
    frame = _gemini_payload(
        [{"text": "chunk"}],
        model="gemini-2.5-flash",
        input_tokens=4,
        output_tokens=2,
        response_id="abandoned-1",
    )
    transport = ghttpx.MockTransport(
        lambda _req: _sse_response([frame, frame])
    )
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )

    async def _consume_and_abandon_async() -> None:
        stream = await client.aio.models.generate_content_stream(
            model="gemini-2.5-flash", contents="Hello"
        )
        async for _chunk in stream:
            if exit_mode == "caller_error":
                raise RuntimeError("boom during bare async iteration")
            break

    def _consume_and_abandon_sync() -> None:
        stream = client.models.generate_content_stream(
            model="gemini-2.5-flash", contents="Hello"
        )
        for _chunk in stream:
            if exit_mode == "caller_error":
                raise RuntimeError("boom during bare sync iteration")
            break

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        with (
            pytest.raises(RuntimeError, match="boom during bare")
            if exit_mode == "caller_error"
            else nullcontext()
        ):
            if is_async:
                await _consume_and_abandon_async()
            else:
                _consume_and_abandon_sync()
        gc.collect()
        assert context.get_current() is before

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "abandoned stream"
    assert (span.attributes or {})[ERROR_TYPE] == "_OTHER"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_async", "stream", "cassette_name"),
    [
        (False, True, "tool_calling_streaming_conformance.yaml"),
        (True, False, "tool_calling_conformance.yaml"),
        (True, True, "tool_calling_streaming_conformance.yaml"),
    ],
    ids=["sync-stream", "async-nonstream", "async-stream"],
)
async def test_cassette_backed_afc_async_and_streaming(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    vcr: Any,
    is_async: bool,
    stream: bool,
    cassette_name: str,
) -> None:
    def get_weather(location: str) -> str:
        """Get weather for location"""
        return "sunny"

    get_weather.__annotations__ = {"location": str, "return": str}
    cassette_path = str(_CONFORMANCE_CASSETTES_DIR / cassette_name)

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        with vcr.use_cassette(cassette_path):
            client = genai.Client(
                api_key="test_google_genai_api_key",
                vertexai=False,
            )
            if is_async and stream:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents="What is the weather in Boston?",
                    config={"tools": [get_weather]},
                )
                async with async_stream:
                    text = "".join(
                        [chunk.text or "" async for chunk in async_stream]
                    )
            elif is_async:
                resp = await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="What is the weather in Boston?",
                    config={"tools": [get_weather]},
                )
                text = resp.text or ""
            else:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents="What is the weather in Boston?",
                    config={"tools": [get_weather]},
                )
                with sync_stream:
                    text = "".join(chunk.text or "" for chunk in sync_stream)

    assert text == "The weather in Boston is sunny."
    spans = list(span_exporter.get_finished_spans())
    turn1 = _span_with_response_id(spans, "SDDyari6N5-o5NoPoc-H2AU")
    turn2 = _span_with_response_id(spans, "STDyaoPFMfzMytMP4p6H6AU")
    tool_span = next(s for s in spans if s.name == "execute_tool get_weather")
    assert len(spans) == 3

    assert len({s.context.trace_id for s in (turn1, tool_span, turn2)}) == 1
    assert turn1.status.status_code == StatusCode.UNSET
    assert tool_span.status.status_code == StatusCode.UNSET
    assert turn2.status.status_code == StatusCode.UNSET
    assert turn1.attributes is not None
    assert turn2.attributes is not None
    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 44
    assert turn1.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 73
    assert turn1.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)
    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 74
    assert turn2.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7
    assert turn2.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("stop",)
    if stream:
        assert (
            turn1.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
        )
        assert (
            turn2.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
        )


def test_afc_reusing_config_across_calls_does_not_double_wrap_tools(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    client = _build_afc_client()

    def ask_expert(question: str) -> str:
        """Ask an expert."""
        return f"answered: {question}"

    ask_expert.__annotations__ = {"question": str, "return": str}
    shared_config = types.GenerateContentConfig(tools=[ask_expert])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        for _ in range(2):
            resp = client.models.generate_content(
                model="gemini-2.5-pro",
                contents="What is the meaning of life?",
                config=shared_config,
            )
            assert resp.text == "The expert says 42."

    assert shared_config.tools == [ask_expert]
    tool_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "execute_tool ask_expert"
    ]
    assert len(tool_spans) == 2


class _FailingByteStream(ghttpx.SyncByteStream, ghttpx.AsyncByteStream):
    def __init__(self, first_chunk: bytes) -> None:
        self._first_chunk = first_chunk

    def __iter__(self) -> Iterator[bytes]:
        yield self._first_chunk
        raise ConnectionError("mid-stream disconnect")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first_chunk
        raise ConnectionError("mid-stream disconnect")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ending", ["stream_error", "caller_error", "close"])
async def test_unmocked_stream_error_and_close_paths(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    ending: str,
) -> None:
    payload = _gemini_payload(
        [{"text": "part 1"}],
        model="gemini-2.5-flash",
        input_tokens=4,
        output_tokens=2,
        response_id="stream-1",
    )
    first_sse = f"data: {json.dumps(payload)}\r\n\r\n".encode()

    def handler(_request: ghttpx.Request) -> ghttpx.Response:
        if ending == "stream_error":
            return ghttpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingByteStream(first_sse),
            )
        return ghttpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=first_sse + first_sse,
        )

    transport = ghttpx.MockTransport(handler)
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )
    caller_err = RuntimeError("caller aborted")
    expected_exc: type[BaseException] | None = (
        ConnectionError
        if ending == "stream_error"
        else RuntimeError
        if ending == "caller_error"
        else None
    )

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        with (
            pytest.raises(expected_exc)
            if expected_exc is not None
            else nullcontext()
        ):
            if is_async:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-flash", contents="Hello"
                )
                async with async_stream:
                    async for _chunk in async_stream:
                        if ending == "caller_error":
                            raise caller_err
                        if ending == "close":
                            break
            else:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-flash", contents="Hello"
                )
                with sync_stream:
                    for _chunk in sync_stream:
                        if ending == "caller_error":
                            raise caller_err
                        if ending == "close":
                            break
        assert context.get_current() is before

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes is not None
    if expected_exc is not None:
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes[ERROR_TYPE] == expected_exc.__name__
    else:
        assert span.status.status_code == StatusCode.UNSET
        assert ERROR_TYPE not in span.attributes


def test_afc_tool_cross_provider_inference_is_not_suppressed_or_merged(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    from opentelemetry.util.genai.handler import TelemetryHandler

    other_handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
    client = _build_afc_client()

    def ask_expert(question: str) -> str:
        """Call another instrumented provider inside the tool."""
        with other_handler.inference(
            provider="openai",
            request_model="gpt-4o-mini",
            operation_name="chat",
        ) as inv:
            inv.response_model_name = "gpt-4o-mini-2024-07-18"
            inv.response_id = "chatcmpl-nested"
            inv.input_tokens = 200
            inv.output_tokens = 70
            inv.attributes["openai.response.service_tier"] = "default"
            inv.metric_attributes["openai.response.service_tier"] = "default"
        return f"42 ({question})"

    ask_expert.__annotations__ = {"question": str, "return": str}

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        resp = client.models.generate_content(
            model="gemini-2.5-pro",
            contents="What is the meaning of life?",
            config=types.GenerateContentConfig(tools=[ask_expert]),
        )
        assert resp.text == "The expert says 42."

    spans = list(span_exporter.get_finished_spans())
    assert [s.name for s in spans] == [
        "generate_content gemini-2.5-pro",
        "chat gpt-4o-mini",
        "execute_tool ask_expert",
        "generate_content gemini-2.5-pro",
    ]
    turn1, openai_span, tool_span, turn2 = spans
    assert openai_span.parent == tool_span.context
    assert (
        len(
            {
                s.context.trace_id
                for s in (turn1, openai_span, tool_span, turn2)
            }
        )
        == 1
    )
    for gemini_span in (turn1, turn2):
        attrs = gemini_span.attributes or {}
        assert "openai.response.service_tier" not in attrs
        assert attrs[gen_ai_attributes.GEN_AI_PROVIDER_NAME] == "gemini"
        assert (
            attrs[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] == "gemini-2.5-pro"
        )

    assert _collect_token_metrics(metric_reader) == {
        ("gemini-2.5-pro", "input"): (2, 40),
        ("gemini-2.5-pro", "output"): (2, 13),
        ("gpt-4o-mini", "input"): (1, 200),
        ("gpt-4o-mini", "output"): (1, 70),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
async def test_preflight_outer_error_before_model_call_fails_span(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    stream: bool,
) -> None:
    from pydantic import ValidationError

    transport = ghttpx.MockTransport(
        lambda _req: pytest.fail("HTTP request must not be issued")
    )
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
        ),
    )
    invalid_config = cast(
        types.GenerateContentConfigOrDict, {"not_a_real_field": 1}
    )
    unextractable_contents = cast(types.ContentListUnion, object())

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="SPAN_ONLY",
    ):
        before = context.get_current()
        with pytest.raises(ValidationError):
            if is_async and stream:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents=unextractable_contents,
                    config=invalid_config,
                )
                async with async_stream:
                    _ = [chunk async for chunk in async_stream]
            elif is_async:
                await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=unextractable_contents,
                    config=invalid_config,
                )
            elif stream:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-flash",
                    contents=unextractable_contents,
                    config=invalid_config,
                )
                with sync_stream:
                    list(sync_stream)
            else:
                client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=unextractable_contents,
                    config=invalid_config,
                )
        assert context.get_current() is before

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes is not None
    assert "ValidationError" in str(span.attributes[ERROR_TYPE])


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
async def test_afc_provider_error_on_second_turn_fails_only_second_turn_span(
    tracer_provider: TracerProvider,
    meter_provider: MeterProvider,
    logger_provider: LoggerProvider,
    span_exporter: InMemorySpanExporter,
    is_async: bool,
    stream: bool,
) -> None:
    def handler(request: ghttpx.Request) -> ghttpx.Response:
        body = json.loads(request.content)
        has_fn_response = any(
            "functionResponse" in part
            for item in body.get("contents", [])
            for part in item.get("parts", [])
        )
        if not has_fn_response:
            fn_part: dict[str, object] = {
                "functionCall": {
                    "name": "ask_expert",
                    "args": {"question": "meaning of life?"},
                }
            }
            if "streamGenerateContent" in request.url.path:
                return _sse_response(
                    [
                        _gemini_payload(
                            [fn_part],
                            model="gemini-2.5-pro",
                            response_id="outer-turn-1",
                            finish_reason=None,
                        ),
                        _gemini_payload(
                            [],
                            model="gemini-2.5-pro",
                            input_tokens=10,
                            output_tokens=5,
                            response_id="outer-turn-1",
                            finish_reason="STOP",
                        ),
                    ]
                )
            return _http_response(
                request,
                _gemini_payload(
                    [fn_part],
                    model="gemini-2.5-pro",
                    input_tokens=10,
                    output_tokens=5,
                    response_id="outer-turn-1",
                ),
            )
        return ghttpx.Response(
            500,
            json={"error": {"code": 500, "message": "Internal error"}},
        )

    transport = ghttpx.MockTransport(handler)
    client = genai.Client(
        api_key="test-key",
        vertexai=False,
        http_options=types.HttpOptions(
            client_args={"transport": transport},
            async_client_args={"transport": transport},
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    def ask_expert(question: str) -> str:
        """Return answer."""
        return f"42 ({question})"

    ask_expert.__annotations__ = {"question": str, "return": str}
    config = types.GenerateContentConfig(tools=[ask_expert])

    with instrument(
        GoogleGenAiSdkInstrumentor(),
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
        content_capture="NO_CONTENT",
    ):
        before = context.get_current()
        with pytest.raises(genai.errors.ServerError):
            if is_async and stream:
                async_stream = await client.aio.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
                async with async_stream:
                    _ = [chunk async for chunk in async_stream]
            elif is_async:
                await client.aio.models.generate_content(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
            elif stream:
                sync_stream = client.models.generate_content_stream(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
                with sync_stream:
                    list(sync_stream)
            else:
                client.models.generate_content(
                    model="gemini-2.5-pro",
                    contents="Meaning of life?",
                    config=config,
                )
        assert context.get_current() is before

    spans = list(span_exporter.get_finished_spans())
    turn1 = _span_with_response_id(spans, "outer-turn-1")
    tool_span = next(s for s in spans if s.name == "execute_tool ask_expert")
    turn2 = next(s for s in spans if s is not turn1 and s is not tool_span)
    assert turn1.status.status_code == StatusCode.UNSET
    assert tool_span.status.status_code == StatusCode.UNSET
    assert turn2.status.status_code == StatusCode.ERROR
    assert (turn2.attributes or {})[ERROR_TYPE] == "500"
