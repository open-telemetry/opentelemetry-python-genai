# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from unittest.mock import patch

import openai
import pytest
from openai import _base_client as _openai_base_client
from tests.test_utils import (
    DEFAULT_MODEL,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    REASONING_MODEL,
    REASONING_PROMPT,
    USER_ONLY_PROMPT,
    assert_fetch_response_attributes,
)

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.util.genai.utils import is_experimental_mode

_httpx = (
    getattr(_openai_base_client, "httpx2", None) or _openai_base_client.httpx
)

_DURATION_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
)
_TOKEN_USAGE_BUCKETS = (
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
)


def assert_all_metric_attributes(data_point, latest_experimental_enabled):
    assert GenAIAttributes.GEN_AI_OPERATION_NAME in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )

    provider_name_attr_name = (
        "gen_ai.provider.name"
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_SYSTEM
    )
    assert provider_name_attr_name in data_point.attributes
    assert (
        data_point.attributes[provider_name_attr_name]
        == GenAIAttributes.GenAiSystemValues.OPENAI.value
    )
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL]
        == "gpt-4o-mini"
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in data_point.attributes
    assert (
        data_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-mini-2024-07-18"
    )

    system_fingerprint_attr_key = (
        OpenAIAttributes.OPENAI_RESPONSE_SYSTEM_FINGERPRINT
        if latest_experimental_enabled
        else GenAIAttributes.GEN_AI_OPENAI_RESPONSE_SYSTEM_FINGERPRINT
    )

    assert system_fingerprint_attr_key in data_point.attributes
    assert (
        data_point.attributes[system_fingerprint_attr_key] == "fp_0ba0d124f1"
    )
    assert GEN_AI_REQUEST_SERVICE_TIER not in data_point.attributes
    assert data_point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"
    assert (
        data_point.attributes[ServerAttributes.SERVER_ADDRESS]
        == "api.openai.com"
    )


def _assert_token_metrics(
    metric_data, input_tokens, output_tokens, latest_experimental_enabled
):
    metrics = {metric.name: metric for metric in metric_data}
    assert "gen_ai.client.token.usage" not in metrics
    for direction, count in (
        ("input", input_tokens),
        ("output", output_tokens),
    ):
        (histogram,) = metrics[
            f"gen_ai.client.inference.operation.{direction}_tokens"
        ].data.data_points
        assert histogram.count == 1
        assert histogram.sum == count
        assert histogram.explicit_bounds == _TOKEN_USAGE_BUCKETS
        assert histogram.bucket_counts[2] == 1
        assert "gen_ai.token.type" not in histogram.attributes
        assert "gen_ai.token.modality" not in histogram.attributes
        assert_all_metric_attributes(histogram, latest_experimental_enabled)
        (usage,) = metrics[
            f"gen_ai.client.inference.usage.{direction}_tokens"
        ].data.data_points
        assert usage.value == count
        assert usage.attributes["gen_ai.token.modality"] == "unknown"
        assert_all_metric_attributes(usage, latest_experimental_enabled)


def test_chat_completion_metrics(
    metric_reader, openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_chat_completion_metrics.yaml"):
        openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    assert len(metric_data) == 5

    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None

    duration_point = duration_metric.data.data_points[0]
    assert duration_point.sum > 0
    assert_all_metric_attributes(duration_point, latest_experimental_enabled)
    assert duration_point.explicit_bounds == _DURATION_BUCKETS

    _assert_token_metrics(metric_data, 12, 5, latest_experimental_enabled)


@pytest.mark.asyncio()
async def test_async_chat_completion_metrics(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    latest_experimental_enabled = is_experimental_mode()
    with vcr.use_cassette("test_async_chat_completion_metrics.yaml"):
        await async_openai_client.chat.completions.create(
            messages=USER_ONLY_PROMPT, model=DEFAULT_MODEL, stream=False
        )

    metrics = metric_reader.get_metrics_data().resource_metrics
    assert len(metrics) == 1

    metric_data = metrics[0].scope_metrics[0].metrics
    assert len(metric_data) == 5

    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == "gen_ai.client.inference.duration"
        ),
        None,
    )
    assert duration_metric is not None
    assert duration_metric.data.data_points[0].sum > 0
    assert_all_metric_attributes(
        duration_metric.data.data_points[0], latest_experimental_enabled
    )

    _assert_token_metrics(metric_data, 12, 12, latest_experimental_enabled)


def _metrics_by_name(metric_reader):
    resource_metrics = metric_reader.get_metrics_data().resource_metrics
    by_name = {}
    for rm in resource_metrics:
        for scope in rm.scope_metrics:
            for metric in scope.metrics:
                by_name[metric.name] = metric
    return by_name


def _assert_streaming_timing_metrics(metric_reader):
    """Assert the streaming timing metrics are emitted through the real
    ChatStreamWrapper path.

    Regression coverage for the ``invocation=invocation`` wiring in
    chat_wrappers.py: dropping it would still pass every util-layer test but
    would silently stop emitting TTFC and per-output-chunk metrics for OpenAI
    streaming.
    """
    metrics = _metrics_by_name(metric_reader)

    ttfc = metrics.get("gen_ai.client.inference.time_to_first_chunk")
    assert ttfc is not None
    ttfc_point = ttfc.data.data_points[0]
    # Exactly one time-to-first-chunk record per stream.
    assert ttfc_point.count == 1
    assert ttfc_point.sum >= 0
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    # response.model is set eagerly during streaming, so it lands on the
    # first-chunk metric too.
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4-0613"
    )

    per_chunk = metrics.get("gen_ai.client.inference.time_per_output_chunk")
    assert per_chunk is not None
    per_chunk_point = per_chunk.data.data_points[0]
    # One record per inter-chunk gap; the streaming cassette has several
    # chunks, so at least one gap is recorded.
    assert per_chunk_point.count >= 1
    assert per_chunk_point.sum >= 0
    assert (
        per_chunk_point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4-0613"
    )


def test_chat_completion_streaming_timing_metrics(
    metric_reader, openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    kwargs = {
        "model": "gpt-4",
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with vcr.use_cassette("test_chat_completion_streaming.yaml"):
        response = openai_client.chat.completions.create(**kwargs)
        for _ in response:
            pass

    _assert_streaming_timing_metrics(metric_reader)


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_timing_metrics(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    kwargs = {
        "model": "gpt-4",
        "messages": USER_ONLY_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with vcr.use_cassette("test_async_chat_completion_streaming.yaml"):
        response = await async_openai_client.chat.completions.create(**kwargs)
        async for _ in response:
            pass

    _assert_streaming_timing_metrics(metric_reader)


def _sse_body(events: list[dict[str, object]], *, done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def _chat_chunk(delta: dict[str, object] | None = None, finish_reason=None):
    return {
        "id": "chatcmpl-timing",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": []
        if delta is None
        else [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
        }
        if delta is None
        else None,
    }


def _sse_transport(body: bytes):
    return _httpx.MockTransport(
        lambda request: _httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )


def test_chat_streaming_excludes_metadata_chunks_from_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    events = [
        _chat_chunk({"role": "assistant", "content": ""}),
        _chat_chunk(
            {"tool_calls": [{"index": 0, "id": "call-1", "type": "function"}]}
        ),
        _chat_chunk({"audio": {"id": "audio-1"}}),
        _chat_chunk({"audio": {"expires_at": 1}}),
        _chat_chunk(None),
        _chat_chunk({"content": "Hello"}),
        _chat_chunk({"role": "assistant", "content": ""}),
        _chat_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "function": {"name": "lookup", "arguments": ""},
                    }
                ]
            }
        ),
        _chat_chunk({}),
        _chat_chunk({"refusal": "Cannot comply."}),
        _chat_chunk({"audio": {"data": "YQ=="}}),
        _chat_chunk({}, finish_reason="stop"),
    ]
    # start=100.0; 12 events at +0.1 each -> outputs at idx 5 (100.6),
    # idx 7 (100.8), idx 9 (101.0), idx 10 (101.1); stop=102.0.
    clock = iter([100.0 + 0.1 * i for i in range(13)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(transport=_sse_transport(_sse_body(events))),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.chat.completions.create(
                model="gpt-4o-mini", messages=USER_ONLY_PROMPT, stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.6)

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.6)
    assert (
        ttfc.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-mini-2024-07-18"
    )

    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.2, 0.2, 0.1 -> count=3, sum=0.5.
    assert tpoc.count == 3
    assert tpoc.sum == pytest.approx(0.5)
    assert tpoc.min == pytest.approx(0.1)
    assert tpoc.max == pytest.approx(0.2)


@pytest.mark.asyncio()
async def test_async_chat_streaming_metadata_only_omits_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    events = [
        _chat_chunk({"role": "assistant", "content": ""}),
        _chat_chunk(
            {"tool_calls": [{"index": 0, "id": "call-1", "type": "function"}]}
        ),
        _chat_chunk({"audio": {"id": "audio-1"}}),
        _chat_chunk({}, finish_reason="stop"),
        _chat_chunk(None),
    ]
    async with openai.AsyncOpenAI(
        api_key="test-key",
        http_client=_httpx.AsyncClient(
            transport=_sse_transport(_sse_body(events))
        ),
    ) as client:
        stream = await client.chat.completions.create(
            model="gpt-4o-mini", messages=USER_ONLY_PROMPT, stream=True
        )
        assert len([c async for c in stream]) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_legacy_completion_streaming_excludes_metadata_from_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    events = [
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 0,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "", "finish_reason": None}],
        },
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 0,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "Hello", "finish_reason": None}],
        },
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 0,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
        },
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 0,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        },
    ]
    clock = iter([100.0, 100.1, 100.3, 100.5, 100.7, 101.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(transport=_sse_transport(_sse_body(events))),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.completions.create(
                model="gpt-3.5-turbo-instruct", prompt="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.3)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.3)
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_responses_streaming_excludes_metadata_events_from_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    def _resp_sse(events: list[dict[str, object]]) -> bytes:
        return "".join(
            f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
        ).encode()

    base_response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "gpt-4o-mini-2024-07-18",
        "output": [],
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
    }
    completed_response = {**base_response, "status": "completed"}
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.in_progress",
            "sequence_number": 1,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 2,
            "output_index": 0,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 3,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 4,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
            "logprobs": [],
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 5,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "",
            "logprobs": [],
        },
        {
            "type": "response.output_text.done",
            "sequence_number": 6,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "text": "Hello",
            "logprobs": [],
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 0,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello", "annotations": []}
                ],
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 8,
            "output_index": 1,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "",
                "status": "in_progress",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 9,
            "item_id": "fc_1",
            "output_index": 1,
            "delta": '{"q":"hi"}',
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 10,
            "output_index": 1,
            "item": {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": '{"q":"hi"}',
                "status": "completed",
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 11,
            "response": completed_response,
        },
    ]
    # start=100.0; 12 events at +0.1 each -> qualifying outputs at idx 4 (100.5),
    # idx 8 (100.9), idx 9 (101.0); stop runs inside idx 11 (101.2).
    clock = iter([100.0 + 0.1 * i for i in range(13)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(transport=_sse_transport(_resp_sse(events))),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.5)

    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.5)
    assert (
        ttfc.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-mini-2024-07-18"
    )
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.4 (100.9 - 100.5) and 0.1 (101.0 - 100.9) -> count=2, sum=0.5.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.5)


@pytest.mark.asyncio()
async def test_async_responses_streaming_metadata_only_omits_ttfc_and_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.AsyncOpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = {
        "id": "resp_empty",
        "object": "response",
        "created_at": 0,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "gpt-4o-mini-2024-07-18",
        "output": [],
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
    }
    events = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.in_progress",
            "sequence_number": 1,
            "response": base_response,
        },
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {**base_response, "status": "completed"},
        },
    ]
    body = "".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
    ).encode()
    async with openai.AsyncOpenAI(
        api_key="test-key",
        http_client=_httpx.AsyncClient(transport=_sse_transport(body)),
    ) as client:
        stream = await client.responses.create(
            model="gpt-4o-mini", input="Hi", stream=True
        )
        assert len([e async for e in stream]) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def _base_responses_payload(response_id: str = "resp_1") -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "gpt-4o-mini-2024-07-18",
        "output": [],
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
    }


def _responses_sse_body(events: list[dict[str, object]]) -> bytes:
    return "".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
    ).encode()


def test_responses_streaming_shell_call_command_delta_counts_as_output(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")
    responses_types = getattr(openai.types, "responses", None)
    if responses_types is None or not hasattr(
        responses_types, "ResponseShellCallCommandDeltaEvent"
    ):
        pytest.skip(
            "response.shell_call_command.delta not available in this openai version"
        )

    base_response = _base_responses_payload("resp_shell")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "sh_1",
                "call_id": "call_sh_1",
                "type": "shell_call",
                "status": "in_progress",
                "action": {"commands": []},
            },
        },
        {
            "type": "response.shell_call_command.added",
            "sequence_number": 2,
            "output_index": 0,
            "command_index": 0,
            "command": "",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 3,
            "output_index": 0,
            "command_index": 0,
            "delta": "echo ",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 4,
            "output_index": 0,
            "command_index": 0,
            "delta": "",
        },
        {
            "type": "response.shell_call_command.delta",
            "sequence_number": 5,
            "output_index": 0,
            "command_index": 0,
            "delta": "hi",
        },
        {
            "type": "response.shell_call_command.done",
            "sequence_number": 6,
            "output_index": 0,
            "command_index": 0,
            "command": "echo hi",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 0,
            "item": {
                "id": "sh_1",
                "call_id": "call_sh_1",
                "type": "shell_call",
                "status": "completed",
                "action": {"commands": ["echo hi"]},
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 8,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 9 events at +0.1 each -> qualifying outputs at idx 3 (100.4)
    # and idx 5 (100.6); stop runs inside idx 8 (100.9).
    clock = iter([100.0 + 0.1 * i for i in range(10)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gap: 100.6 - 100.4 = 0.2; repeated output_item.done is excluded.
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.2)


def test_responses_streaming_builtin_tool_calls_count_payload_only(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = _base_responses_payload("resp_builtin")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "in_progress",
                "action": {"type": "search", "query": ""},
            },
        },
        {
            "type": "response.web_search_call.searching",
            "sequence_number": 2,
            "item_id": "ws_1",
            "output_index": 0,
        },
        {
            "type": "response.web_search_call.completed",
            "sequence_number": 3,
            "item_id": "ws_1",
            "output_index": 0,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 4,
            "output_index": 0,
            "item": {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "query": "OpenTelemetry"},
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 5,
            "output_index": 1,
            "item": {
                "id": "fs_1",
                "type": "file_search_call",
                "status": "in_progress",
                "queries": [],
            },
        },
        {
            "type": "response.file_search_call.searching",
            "sequence_number": 6,
            "item_id": "fs_1",
            "output_index": 1,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 1,
            "item": {
                "id": "fs_1",
                "type": "file_search_call",
                "status": "completed",
                "queries": ["OpenTelemetry"],
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 8,
            "output_index": 2,
            "item": {
                "id": "ws_2",
                "type": "web_search_call",
                "status": "in_progress",
                "action": {"type": "search", "query": "GenAI semconv"},
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 9,
            "output_index": 2,
            "item": {
                "id": "ws_2",
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "query": "GenAI semconv"},
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 10,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 11 events at +0.1 each -> qualifying outputs at idx 4 (100.5),
    # idx 7 (100.8), idx 8 (100.9); idx 9 repeats ws_2 query and is excluded.
    clock = iter([100.0 + 0.1 * i for i in range(12)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.5)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.5)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.3 (100.8 - 100.5) and 0.1 (100.9 - 100.8) -> count=2, sum=0.4.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.4)


def test_responses_streaming_reasoning_summary_then_encrypted_content_done(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = _base_responses_payload("resp_reasoning")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 2,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "Thinking...",
        },
        {
            "type": "response.reasoning_summary_text.done",
            "sequence_number": 3,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "text": "Thinking...",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 4,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Thinking..."}],
                "encrypted_content": "gAAAAABencrypted_payload",
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 5,
            "output_index": 1,
            "item": {
                "id": "rs_2",
                "type": "reasoning",
                "summary": [],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 6,
            "item_id": "rs_2",
            "output_index": 1,
            "summary_index": 0,
            "delta": "More thought",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 1,
            "item": {
                "id": "rs_2",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "More thought"}],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 8,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 9 events at +0.1 each -> qualifying outputs at idx 2 (100.3),
    # idx 4 (100.5, newly delivered encrypted_content), and idx 6 (100.7);
    # idx 7 only repeats rs_2 summary and is excluded.
    clock = iter([100.0 + 0.1 * i for i in range(10)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.3)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.3)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.2 (100.5 - 100.3) and 0.2 (100.7 - 100.5) -> count=2, sum=0.4.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.4)


def test_responses_streaming_image_generation_partial_then_final_result(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = _base_responses_payload("resp_image")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": None,
            },
        },
        {
            "type": "response.image_generation_call.generating",
            "sequence_number": 2,
            "item_id": "ig_1",
            "output_index": 0,
        },
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 3,
            "item_id": "ig_1",
            "output_index": 0,
            "partial_image_index": 0,
            "partial_image_b64": "cHJldmlldw==",
        },
        {
            "type": "response.image_generation_call.completed",
            "sequence_number": 4,
            "item_id": "ig_1",
            "output_index": 0,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "completed",
                "result": "ZmluYWw=",
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 6,
            "output_index": 1,
            "item": {
                "id": "ig_2",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": "ZmluYWwy",
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 1,
            "item": {
                "id": "ig_2",
                "type": "image_generation_call",
                "status": "completed",
                "result": "ZmluYWwy",
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 8,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 9 events at +0.1 each -> qualifying outputs at idx 3
    # (100.4, partial_image), idx 5 (100.6, final result), and idx 6
    # (100.7, result on added); idx 7 repeats ig_2 final result and is excluded.
    clock = iter([100.0 + 0.1 * i for i in range(10)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Draw a cat", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.2 (100.6 - 100.4) and 0.1 (100.7 - 100.6) -> count=2, sum=0.3.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.3)


def test_responses_streaming_image_generation_identical_partial_and_final_omits_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = _base_responses_payload("resp_image_same")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": None,
            },
        },
        {
            "type": "response.image_generation_call.generating",
            "sequence_number": 2,
            "item_id": "ig_1",
            "output_index": 0,
        },
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 3,
            "item_id": "ig_1",
            "output_index": 0,
            "partial_image_index": 0,
            "partial_image_b64": "ZmluYWw=",
        },
        {
            "type": "response.image_generation_call.completed",
            "sequence_number": 4,
            "item_id": "ig_1",
            "output_index": 0,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "completed",
                "result": "ZmluYWw=",
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 6,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 7 events at +0.1 each -> only idx 3 (100.4) counts;
    # idx 5 repeats the last partial_image_b64 payload and must not emit TPOC.
    clock = iter([100.0 + 0.1 * i for i in range(8)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Draw a cat", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.4)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.4)
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_responses_streaming_changed_final_item_payload_counts_tpoc(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    base_response = _base_responses_payload("resp_changed_done")
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": "cHJldmlldw==",
            },
        },
        {
            "type": "response.image_generation_call.completed",
            "sequence_number": 2,
            "item_id": "ig_1",
            "output_index": 0,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 3,
            "output_index": 0,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "completed",
                "result": "ZmluYWw=",
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 4,
            "output_index": 1,
            "item": {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "in_progress",
                "action": {"type": "search", "query": "OpenTelemetry"},
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 1,
            "item": {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "query": "OpenTelemetry GenAI"},
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 6,
            "output_index": 2,
            "item": {
                "id": "ig_2",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": "c2FtZQ==",
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 2,
            "item": {
                "id": "ig_2",
                "type": "image_generation_call",
                "status": "completed",
                "result": "c2FtZQ==",
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 8,
            "response": {**base_response, "status": "completed"},
        },
    ]
    # start=100.0; 9 events at +0.1 each -> qualifying outputs at idx 1
    # (100.2, ig_1 added), idx 3 (100.4, ig_1 changed final result), idx 4
    # (100.5, ws_1 added), idx 5 (100.6, ws_1 changed query), and idx 6
    # (100.7, ig_2 added); idx 7 repeats ig_2 result and is excluded.
    clock = iter([100.0 + 0.1 * i for i in range(10)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Draw and search", stream=True
            )
            assert len(list(stream)) == len(events)

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.2)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.2)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.2 (100.4 - 100.2), 0.1 (100.5 - 100.4), 0.1 (100.6 - 100.5),
    # 0.1 (100.7 - 100.6) -> count=4, sum=0.5.
    assert tpoc.count == 4
    assert tpoc.sum == pytest.approx(0.5)


def _populated_part_added_events() -> list[dict[str, object]]:
    base_response = _base_responses_payload("resp_part_added")
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 2,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "Step 1"},
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 3,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 1,
            "part": {"type": "summary_text", "text": "Step 2"},
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 4,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "Step 1"},
                    {"type": "summary_text", "text": "Step 2"},
                ],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 5,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 6,
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 0,
            "part": {
                "type": "output_text",
                "text": "Hello",
                "annotations": [],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 7,
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 1,
            "part": {
                "type": "output_text",
                "text": " world",
                "annotations": [],
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 8,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello",
                        "annotations": [],
                    },
                    {
                        "type": "output_text",
                        "text": " world",
                        "annotations": [],
                    },
                ],
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 9,
            "response": {**base_response, "status": "completed"},
        },
    ]


def _assert_populated_part_added_timing(span_exporter, metric_reader):
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.3)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.3)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Gaps: 0.1 (100.4 - 100.3), 0.3 (100.7 - 100.4), 0.1 (100.8 - 100.7);
    # matching terminal recaps at idx 4 and idx 8 must not add intervals.
    assert tpoc.count == 3
    assert tpoc.sum == pytest.approx(0.5)


def test_responses_streaming_populated_part_added_recaps_excluded(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _populated_part_added_events()
    # start=100.0; 10 events at +0.1 each -> qualifying outputs at idx 2
    # (100.3), idx 3 (100.4), idx 6 (100.7), and idx 7 (100.8); idx 4 and
    # idx 8 recap the added parts and are excluded.
    clock = iter([100.0 + 0.1 * i for i in range(11)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    _assert_populated_part_added_timing(span_exporter, metric_reader)


@pytest.mark.asyncio()
async def test_async_responses_streaming_populated_part_added_recaps_excluded(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.AsyncOpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _populated_part_added_events()
    clock = iter([100.0 + 0.1 * i for i in range(11)] + [102.0])
    async with openai.AsyncOpenAI(
        api_key="test-key",
        http_client=_httpx.AsyncClient(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = await client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len([event async for event in stream]) == len(events)

    _assert_populated_part_added_timing(span_exporter, metric_reader)


def _populated_item_then_part_added_events() -> list[dict[str, object]]:
    base_response = _base_responses_payload("resp_item_then_part")
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Step 1"}],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 2,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 1,
            "part": {"type": "summary_text", "text": "Step 2"},
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 3,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "Step 1"},
                    {"type": "summary_text", "text": "Step 2"},
                ],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 4,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello",
                        "annotations": [],
                    }
                ],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 5,
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 1,
            "part": {
                "type": "output_text",
                "text": " world",
                "annotations": [],
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 6,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello",
                        "annotations": [],
                    },
                    {
                        "type": "output_text",
                        "text": " world",
                        "annotations": [],
                    },
                ],
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 7,
            "output_index": 2,
            "item": {
                "id": "rs_2",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Part A"}],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 8,
            "item_id": "rs_2",
            "output_index": 2,
            "summary_index": 1,
            "part": {"type": "summary_text", "text": "Part B"},
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 9,
            "output_index": 2,
            "item": {
                "id": "rs_2",
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "Part A"},
                    {"type": "summary_text", "text": "Part B"},
                    {"type": "summary_text", "text": "Part C"},
                ],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 10,
            "response": {**base_response, "status": "completed"},
        },
    ]


def _assert_populated_item_then_part_added_timing(
    span_exporter, metric_reader
):
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ] == pytest.approx(0.2)
    metrics = _metrics_by_name(metric_reader)
    (ttfc,) = metrics[
        "gen_ai.client.inference.time_to_first_chunk"
    ].data.data_points
    assert ttfc.count == 1
    assert ttfc.sum == pytest.approx(0.2)
    (tpoc,) = metrics[
        "gen_ai.client.inference.time_per_output_chunk"
    ].data.data_points
    # Outputs at idx 1 (100.2), idx 2 (100.3), idx 4 (100.5), idx 5 (100.6),
    # idx 7 (100.8), idx 8 (100.9), and idx 9 (101.0, newly added Part C);
    # matching terminal recaps at idx 3 and idx 6 must not add intervals.
    # Gaps: 0.1 + 0.2 + 0.1 + 0.2 + 0.1 + 0.1 = 0.8.
    assert tpoc.count == 6
    assert tpoc.sum == pytest.approx(0.8)


def test_responses_streaming_populated_item_then_part_added_recaps_excluded(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _populated_item_then_part_added_events()
    clock = iter([100.0 + 0.1 * i for i in range(12)] + [102.0])
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len(list(stream)) == len(events)

    _assert_populated_item_then_part_added_timing(span_exporter, metric_reader)


@pytest.mark.asyncio()
async def test_async_responses_streaming_populated_item_then_part_added_recaps_excluded(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.AsyncOpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _populated_item_then_part_added_events()
    clock = iter([100.0 + 0.1 * i for i in range(12)] + [102.0])
    async with openai.AsyncOpenAI(
        api_key="test-key",
        http_client=_httpx.AsyncClient(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch("timeit.default_timer", side_effect=clock):
            stream = await client.responses.create(
                model="gpt-4o-mini", input="Hi", stream=True
            )
            assert len([event async for event in stream]) == len(events)

    _assert_populated_item_then_part_added_timing(span_exporter, metric_reader)


def _fetch_replay_events() -> list[dict[str, object]]:
    base_response = _base_responses_payload("resp_fetch_replay")
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": base_response,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Step 1"}],
                "encrypted_content": None,
            },
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 2,
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 1,
            "part": {"type": "summary_text", "text": "Step 2"},
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 3,
            "output_index": 1,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "in_progress",
                "result": None,
            },
        },
        {
            "type": "response.image_generation_call.partial_image",
            "sequence_number": 4,
            "item_id": "ig_1",
            "output_index": 1,
            "partial_image_index": 0,
            "partial_image_b64": "cHJldmlldw==",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 1,
            "item": {
                "id": "ig_1",
                "type": "image_generation_call",
                "status": "completed",
                "result": "ZmluYWw=",
            },
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 6,
            "output_index": 2,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 7,
            "item_id": "msg_1",
            "output_index": 2,
            "content_index": 0,
            "delta": "Hello",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 8,
            "output_index": 2,
            "item": {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello",
                        "annotations": [],
                    }
                ],
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 9,
            "response": {**base_response, "status": "completed"},
        },
    ]


def _assert_fetch_replay_skipped_tracking(
    stream, span_exporter, metric_reader
):
    assert stream._self_output_item_payloads == {}
    assert stream._self_output_item_part_hashers == {}
    assert stream._self_chunk_has_output is False

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id="resp_fetch_replay",
        response_model="gpt-4o-mini-2024-07-18",
        response_status="completed",
        finish_reasons=("stop",),
        request_stream=True,
    )
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


@pytest.mark.skipif(
    sys.version_info >= (3, 15) and openai.__version__.startswith("1."),
    reason="openai 1.x SDK bug: setting __discriminator__ on typing.Union fails on Python 3.15",
)
def test_responses_retrieve_streaming_skips_chunk_output_tracking(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.OpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _fetch_replay_events()
    with openai.OpenAI(
        api_key="test-key",
        http_client=_httpx.Client(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch(
            "opentelemetry.instrumentation.genai.openai.response_wrappers.hashlib.sha256",
            side_effect=AssertionError("fetch replay must not hash payloads"),
        ):
            stream = client.responses.retrieve(
                "resp_fetch_replay", stream=True
            )
            assert len(list(stream)) == len(events)

    _assert_fetch_replay_skipped_tracking(stream, span_exporter, metric_reader)


@pytest.mark.skipif(
    sys.version_info >= (3, 15) and openai.__version__.startswith("1."),
    reason="openai 1.x SDK bug: setting __discriminator__ on typing.Union fails on Python 3.15",
)
@pytest.mark.asyncio()
async def test_async_responses_retrieve_streaming_skips_chunk_output_tracking(
    span_exporter, metric_reader, instrument_no_content
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    if not hasattr(openai.AsyncOpenAI, "responses"):
        pytest.skip("Responses API not available in this openai version")

    events = _fetch_replay_events()
    async with openai.AsyncOpenAI(
        api_key="test-key",
        http_client=_httpx.AsyncClient(
            transport=_sse_transport(_responses_sse_body(events))
        ),
    ) as client:
        with patch(
            "opentelemetry.instrumentation.genai.openai.response_wrappers.hashlib.sha256",
            side_effect=AssertionError("fetch replay must not hash payloads"),
        ):
            stream = await client.responses.retrieve(
                "resp_fetch_replay", stream=True
            )
            assert len([event async for event in stream]) == len(events)

    _assert_fetch_replay_skipped_tracking(stream, span_exporter, metric_reader)


_REASONING_STREAM_KWARGS = {
    "messages": REASONING_PROMPT,
    "model": REASONING_MODEL,
    "stream": True,
    "stream_options": {"include_usage": True},
    "extra_body": {
        "max_completion_tokens": 1024,
        "reasoning_effort": "medium",
    },
}


def _assert_streaming_metrics_response_service_tier(metric_reader):
    metrics = _metrics_by_name(metric_reader)
    for name in (
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
        "gen_ai.client.inference.duration",
    ):
        for point in metrics[name].data.data_points:
            assert point.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


def test_chat_completion_streaming_metrics_record_response_service_tier(
    metric_reader, openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = openai_client.chat.completions.create(
            **_REASONING_STREAM_KWARGS
        )
        for _ in response:
            pass

    _assert_streaming_metrics_response_service_tier(metric_reader)


@pytest.mark.asyncio()
async def test_async_chat_completion_streaming_metrics_record_response_service_tier(
    metric_reader, async_openai_client, instrument_with_content, vcr
):
    if not is_experimental_mode():
        pytest.skip("streaming timing metrics require experimental semconv")
    with vcr.use_cassette(
        "test_chat_completion_streaming_reasoning_tokens.yaml"
    ):
        response = await async_openai_client.chat.completions.create(
            **_REASONING_STREAM_KWARGS
        )
        async for _ in response:
            pass

    _assert_streaming_metrics_response_service_tier(metric_reader)
