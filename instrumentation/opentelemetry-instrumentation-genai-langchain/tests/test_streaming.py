# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Streaming telemetry for the callback-based LangChain instrumentation.

The provider's stream methods are patched rather than replayed from a cassette:
these tests assert on chunk *timing*, which a cassette does not reproduce, and
the LangChain streaming machinery under test (``on_llm_new_token`` dispatch) is
the same either way.
"""

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langchain_openai import ChatOpenAI

from opentelemetry.semconv._incubating.attributes import gen_ai_attributes

_CHUNKS = ("Paris", " is", " the", " capital")


# langchain-core >= 1.9.5 raises IncompleteStreamError unless a chunk carries
# a finish reason.
_FINISH = {"finish_reason": "stop"}


def _chunk(index, token):
    metadata = _FINISH if index == len(_CHUNKS) - 1 else {}
    return ChatGenerationChunk(
        message=AIMessageChunk(content=token, response_metadata=metadata)
    )


def _fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
    for index, token in enumerate(_CHUNKS):
        yield _chunk(index, token)


async def _fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
    for index, token in enumerate(_CHUNKS):
        yield _chunk(index, token)


def _fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
    return ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(content="".join(_CHUNKS)),
                generation_info={"finish_reason": "stop"},
            )
        ]
    )


def _metrics_by_name(metric_reader):
    resource_metrics = metric_reader.get_metrics_data().resource_metrics
    return {
        metric.name: metric
        for metric in resource_metrics[0].scope_metrics[0].metrics
    }


def _assert_stream_span(span):
    assert span.name == "chat gpt-3.5-turbo"
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True

    ttfc = span.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
    ]
    assert isinstance(ttfc, float)
    assert ttfc >= 0.0


def _assert_stream_metrics(metric_reader):
    metrics = _metrics_by_name(metric_reader)

    ttfc = metrics["gen_ai.client.inference.time_to_first_chunk"]
    (ttfc_point,) = ttfc.data.data_points
    assert ttfc_point.count == 1

    per_chunk = metrics["gen_ai.client.inference.time_per_output_chunk"]
    (per_chunk_point,) = per_chunk.data.data_points
    # One gap per chunk after the first. LangChain follows the provider's last
    # chunk with a contentless end-of-stream marker, which must not be counted.
    assert per_chunk_point.count == len(_CHUNKS) - 1

    for point in (ttfc_point, per_chunk_point):
        assert (
            point.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL]
            == "gpt-3.5-turbo"
        )
        assert (
            point.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
            == gen_ai_attributes.GenAiOperationNameValues.CHAT.value
        )


def test_stream_records_stream_attributes_and_timing_metrics(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    monkeypatch.setattr(ChatOpenAI, "_stream", _fake_stream)

    chunks = list(
        chat_openai_gpt_3_5_turbo_model.stream(
            [HumanMessage(content="What is the capital of France?")]
        )
    )
    assert "".join(chunk.content for chunk in chunks) == "".join(_CHUNKS)

    (span,) = span_exporter.get_finished_spans()
    _assert_stream_span(span)
    _assert_stream_metrics(metric_reader)


def test_astream_records_stream_attributes_and_timing_metrics(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    monkeypatch.setattr(ChatOpenAI, "_astream", _fake_astream)

    async def drain():
        return [
            chunk
            async for chunk in chat_openai_gpt_3_5_turbo_model.astream(
                [HumanMessage(content="What is the capital of France?")]
            )
        ]

    chunks = asyncio.run(drain())
    assert "".join(chunk.content for chunk in chunks) == "".join(_CHUNKS)

    (span,) = span_exporter.get_finished_spans()
    _assert_stream_span(span)
    _assert_stream_metrics(metric_reader)


# langchain-openai only surfaces the response tier on the chunk carrying the
# finish reason, so it arrives after the first chunk.
@pytest.mark.skipif(
    "service_tier" not in ChatOpenAI.model_fields,
    reason="older langchain-openai doesn't surface the service tier",
)
@pytest.mark.cassette("inference_streaming_conformance")
@pytest.mark.vcr()
def test_stream_records_late_service_tier(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
):
    llm = chat_openai_gpt_3_5_turbo_model.model_copy(
        update={"service_tier": "auto", "stream_usage": True}
    )
    list(
        llm.stream(
            [
                SystemMessage(content="You are a helpful assistant!"),
                HumanMessage(content="What is the capital of France?"),
            ]
        )
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.service_tier"] == "auto"
    assert span.attributes["gen_ai.response.service_tier"] == "default"

    timing_metrics = {
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    }
    metrics = _metrics_by_name(metric_reader)
    assert timing_metrics < metrics.keys()
    assert "gen_ai.client.inference.operation.input_tokens" in metrics
    for name, metric in metrics.items():
        expected = None if name in timing_metrics else "default"
        for point in metric.data.data_points:
            assert (
                point.attributes.get("gen_ai.response.service_tier")
                == expected
            ), name
            assert "gen_ai.request.service_tier" not in point.attributes


def test_non_streamed_call_omits_stream_telemetry(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    monkeypatch.setattr(ChatOpenAI, "_generate", _fake_generate)

    chat_openai_gpt_3_5_turbo_model.invoke(
        [HumanMessage(content="What is the capital of France?")]
    )

    (span,) = span_exporter.get_finished_spans()
    assert gen_ai_attributes.GEN_AI_REQUEST_STREAM not in span.attributes
    assert (
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )

    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_end_of_stream_marker_omits_timing_metrics(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    """A stream whose only callback is the contentless end marker omits TTFC/TPOC."""

    def one_chunk_stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ):
        message = AIMessageChunk(content="", response_metadata=_FINISH)
        message.chunk_position = "last"
        yield ChatGenerationChunk(message=message)

    monkeypatch.setattr(ChatOpenAI, "_stream", one_chunk_stream)

    list(
        chat_openai_gpt_3_5_turbo_model.stream(
            [HumanMessage(content="What is the capital of France?")]
        )
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_stream_excludes_metadata_chunks_from_ttfc_and_tpoc(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Leading metadata chunks: empty role, signature-only thinking block,
        # id-only tool call chunk.
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "thinking", "signature": "sig-only"}]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": None, "args": "", "id": "call_1", "index": 0}
                ],
            )
        )
        # Qualifying output #1: thinking text.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "thinking", "thinking": "Let me check"}]
            )
        )
        # Interleaved metadata chunk: usage only.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={
                    "input_tokens": 5,
                    "output_tokens": 1,
                    "total_tokens": 6,
                },
            )
        )
        # Qualifying output #2: tool call name with empty text token.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": "lookup", "args": "", "id": "call_1", "index": 0}
                ],
            )
        )
        # Qualifying output #3: text token.
        yield ChatGenerationChunk(message=AIMessageChunk(content="Paris"))
        # Trailing metadata chunk: finish_reason only.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="", response_metadata={"finish_reason": "stop"}
            )
        )

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    # start=100.0; only the 3 qualifying outputs call record_stream_chunk() at
    # 100.4, 100.7, 100.9; stop=101.5.
    clock = iter([100.0, 100.4, 100.7, 100.9, 101.5])
    with patch("timeit.default_timer", side_effect=clock):
        list(
            chat_openai_gpt_3_5_turbo_model.stream(
                [HumanMessage(content="What is the capital of France?")]
            )
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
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
    # Gaps: 0.3 (100.7 - 100.4) and 0.2 (100.9 - 100.7) -> count=2, sum=0.5.
    assert tpoc.count == 2
    assert tpoc.sum == pytest.approx(0.5)


def test_astream_metadata_only_omits_ttfc_and_tpoc(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    async def fake_astream(
        self, messages, stop=None, run_manager=None, **kwargs
    ):
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={
                    "input_tokens": 5,
                    "output_tokens": 0,
                    "total_tokens": 5,
                },
                response_metadata={"finish_reason": "stop"},
            )
        )

    monkeypatch.setattr(ChatOpenAI, "_astream", fake_astream)

    async def drain():
        return [
            chunk
            async for chunk in chat_openai_gpt_3_5_turbo_model.astream(
                [HumanMessage(content="Hi")]
            )
        ]

    asyncio.run(drain())

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert (
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
        not in span.attributes
    )
    metrics = _metrics_by_name(metric_reader)
    assert "gen_ai.client.inference.time_to_first_chunk" not in metrics
    assert "gen_ai.client.inference.time_per_output_chunk" not in metrics


def test_stream_counts_non_empty_compaction_content_and_excludes_metadata(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Empty compaction markers and opaque-only metadata are excluded.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "compaction", "content": None}]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "compaction",
                        "id": "cmp_1",
                        "encrypted_content": "opaque",
                        "signature": "sig-only",
                    }
                ]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "compaction_delta",
                        "content": "",
                        "encrypted_content": "opaque",
                    }
                ]
            )
        )
        # Qualifying output #1: compaction block with summary text.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "compaction",
                        "content": "Summary of prior turns.",
                    }
                ]
            )
        )
        # Interleaved empty compaction marker.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "compaction", "content": ""}]
            )
        )
        # Qualifying output #2: compaction_delta block with summary text.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {"type": "compaction_delta", "content": "More summary."}
                ]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="", response_metadata={"finish_reason": "stop"}
            )
        )

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    # start=100.0; only the 2 non-empty compaction chunks call
    # record_stream_chunk() at 100.3 and 100.8; stop=101.2.
    clock = iter([100.0, 100.3, 100.8, 101.2])
    with patch("timeit.default_timer", side_effect=clock):
        list(
            chat_openai_gpt_3_5_turbo_model.stream(
                [HumanMessage(content="Summarize")]
            )
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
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
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.5)


def test_stream_counts_nested_image_source_payloads_and_excludes_empty(
    span_exporter,
    metric_reader,
    start_instrumentation,
    chat_openai_gpt_3_5_turbo_model,
    monkeypatch,
):
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Empty nested source payloads are excluded.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "",
                        },
                    }
                ]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "image",
                        "source": {"type": "url", "url": ""},
                    }
                ]
            )
        )
        # Qualifying output #1: Anthropic-style base64 source.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "aGVsbG8=",
                        },
                    }
                ]
            )
        )
        # Qualifying output #2: Anthropic-style URL source.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[
                    {
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/image.png",
                        },
                    }
                ]
            )
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="", response_metadata={"finish_reason": "stop"}
            )
        )

    monkeypatch.setattr(ChatOpenAI, "_stream", fake_stream)
    # start=100.0; only the 2 non-empty image source chunks call
    # record_stream_chunk() at 100.3 and 100.8; stop=101.2.
    clock = iter([100.0, 100.3, 100.8, 101.2])
    with patch("timeit.default_timer", side_effect=clock):
        list(
            chat_openai_gpt_3_5_turbo_model.stream(
                [HumanMessage(content="Draw")]
            )
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_STREAM] is True
    assert span.attributes[
        gen_ai_attributes.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK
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
    assert tpoc.count == 1
    assert tpoc.sum == pytest.approx(0.5)
