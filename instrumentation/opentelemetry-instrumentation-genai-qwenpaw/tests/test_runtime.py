# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Drive the installed QwenPaw 2.x runtime and its real envelope protocol."""

from __future__ import annotations

import asyncio
import gc
from contextlib import aclosing, suppress
from importlib.metadata import version
from types import AsyncGeneratorType
from typing import Any
from unittest.mock import MagicMock

import pytest

from opentelemetry.instrumentation.genai.qwenpaw import QwenPawInstrumentor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import SpanKind, StatusCode, get_current_span
from opentelemetry.util.genai.handler import TelemetryHandler

from .harness import make_runtime, patched_runtime_agent, runtime_request

pytestmark = pytest.mark.usefixtures("runtime_module")


async def drain(stream: Any) -> list[Any]:
    return [event async for event in stream]


async def _close_runtime_stream(stream: Any) -> None:
    if version("qwenpaw") == "2.0.0":
        # QwenPaw 2.0.0 catches GeneratorExit and yields an error envelope.
        with pytest.raises(RuntimeError, match="ignored GeneratorExit"):
            await stream.aclose()
        with suppress(GeneratorExit):
            await anext(stream.__wrapped__)
    else:
        await stream.aclose()


def output_text(span: Any) -> list[str]:
    return [
        part["content"]
        for message in span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
        for part in message["parts"]
        if part["type"] == "text"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("keyword", [False, True])
async def test_runtime_turn(
    instrument_with_content: Any,
    span_exporter: Any,
    as_dict: Any,
    keyword: Any,
    metric_reader: Any,
) -> None:
    runtime = make_runtime()
    request = runtime_request()
    if as_dict:
        request = request.model_dump(mode="json")
    stream = runtime.run(request=request) if keyword else runtime.run(request)
    events = await drain(stream)
    assert events[-1].status == "completed"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "invoke_agent Friday"
    assert span.kind is SpanKind.INTERNAL
    assert span.status.status_code is StatusCode.UNSET
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "invoke_agent"
    assert span.attributes[GenAI.GEN_AI_AGENT_NAME] == "Friday"
    assert span.attributes[GenAI.GEN_AI_CONVERSATION_ID] == "sess-2"
    assert GenAI.GEN_AI_AGENT_ID not in span.attributes
    assert isinstance(span.attributes[GenAI.GEN_AI_INPUT_MESSAGES], tuple)
    assert isinstance(span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES], tuple)
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "/test"},
    )
    assert output_text(span) == ["Runtime reply."]
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    assert GenAI.GEN_AI_REQUEST_STREAM not in span.attributes
    metrics = [
        metric
        for resource in metric_reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    ]
    assert [metric.name for metric in metrics] == [
        "gen_ai.invoke_agent.duration"
    ]
    (point,) = metrics[0].data.data_points
    assert point.count == 1
    assert point.sum >= 0
    assert point.attributes[GenAI.GEN_AI_AGENT_NAME] == "Friday"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_dict", [False, True])
async def test_malformed_audio_uri(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
    as_dict: bool,
) -> None:
    from qwenpaw.schemas import AudioContent

    request = runtime_request()
    request.input[0].content.append(
        AudioContent(data="http://[", format="wav")
    )
    sdk_error = None
    try:
        await drain(make_runtime().run(request))
    except ValueError as error:
        sdk_error = error

    with instrument(
        QwenPawInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        stream = make_runtime().run(
            request.model_dump(mode="json") if as_dict else request
        )
        assert isinstance(stream, AsyncGeneratorType)
        assert span_exporter.get_finished_spans() == ()
        if sdk_error is None:
            events = await drain(stream)
            assert events[-1].status == "completed"
        else:
            with pytest.raises(ValueError) as caught:
                await drain(stream)
            assert str(caught.value) == str(sdk_error)
    (span,) = span_exporter.get_finished_spans()
    if sdk_error is None:
        assert span.status.status_code is StatusCode.UNSET
    else:
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes[ERROR_TYPE] == "ValueError"
    if content_capture.name == "SPAN_ONLY":
        assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"] == (
            {"type": "text", "content": "/test"},
            {"type": "uri", "uri": "http://[", "modality": "audio"},
        )
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("ending", ["complete", "error", "close", "abandon"])
async def test_runtime_input_iterators(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
    keyword: bool,
    nested: bool,
    ending: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType
    from pydantic import ValidationError

    async def reply_stream(*, inputs: Any) -> Any:
        del inputs
        for kind, delta in [
            (EventType.TEXT_BLOCK_START, ""),
            (EventType.TEXT_BLOCK_DELTA, "Runtime reply."),
            (EventType.TEXT_BLOCK_END, ""),
        ]:
            yield SimpleNamespace(
                type=kind, block_id="reply", delta=delta, metadata={}
            )

    consumed = []

    def content() -> Any:
        consumed.append("content")
        yield {"type": "text", "text": "/test"}
        if ending == "error":
            raise ValueError("content iterator failed")

    def messages() -> Any:
        consumed.append("input")
        yield {
            "role": "user",
            "content": content()
            if nested
            else [{"type": "text", "text": "/test"}],
        }
        if ending == "error" and not nested:
            raise ValueError("input iterator failed")

    source = messages()
    request = {"input": source, "session_id": "iter-session"}
    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture.name,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        stream = (
            runtime.run(request=request) if keyword else runtime.run(request)
        )
        assert consumed == []
        assert request["input"] is source
        assert span_exporter.get_finished_spans() == ()
        if ending == "close":
            await stream.aclose()
        elif ending == "abandon":
            del stream
            gc.collect()
        elif ending == "error":
            with pytest.raises(ValidationError) as caught:
                await drain(stream)
            assert caught.value.errors()[0]["type"] == "iteration_error"
        else:
            events = await drain(stream)
            assert events[-1].status == "completed"

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_CONVERSATION_ID] == "iter-session"
    if ending in ("close", "abandon"):
        assert consumed == []
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    else:
        assert consumed == (["input", "content"] if nested else ["input"])
        if content_capture.name == "SPAN_ONLY":
            assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES] == (
                {
                    "role": "user",
                    "parts": ({"type": "text", "content": "/test"},),
                },
            )
    if content_capture.name == "NO_CONTENT":
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    if ending == "error":
        assert (
            span.attributes[ERROR_TYPE]
            == "pydantic_core._pydantic_core.ValidationError"
        )
    elif ending == "abandon":
        assert span.attributes[ERROR_TYPE] == "_OTHER"
    else:
        assert span.status.status_code is StatusCode.UNSET


@pytest.mark.asyncio
async def test_disabled_capture(
    instrument_no_content: Any, span_exporter: Any
) -> None:
    await drain(make_runtime().run(runtime_request()))
    (span,) = span_exporter.get_finished_spans()
    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_mode", ["NO_CONTENT", "SPAN_ONLY"])
@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("refusal", ["I cannot help with that.", ""])
async def test_runtime_captures_refusal_history(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    capture_mode: str,
    as_dict: bool,
    refusal: str,
) -> None:
    from qwenpaw.schemas import Message, RefusalContent, Role

    request = runtime_request()
    request.input.insert(
        0,
        Message(
            role=Role.ASSISTANT, content=[RefusalContent(refusal=refusal)]
        ),
    )
    with instrument(
        QwenPawInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=capture_mode,
    ):
        await drain(
            make_runtime().run(
                request.model_dump(mode="json") if as_dict else request
            )
        )
    (span,) = span_exporter.get_finished_spans()
    if capture_mode == "SPAN_ONLY":
        messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert [message["role"] for message in messages] == [
            "assistant",
            "user",
        ]
        assert messages[0]["parts"] == ({"type": "text", "content": refusal},)
        assert messages[1]["parts"] == ({"type": "text", "content": "/test"},)
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_runtime_iteration_limit_has_no_model_finish_reason(
    instrument_with_content: Any, span_exporter: Any
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        yield SimpleNamespace(
            type=EventType.EXCEED_MAX_ITERS, name="Friday", metadata={}
        )

    with patched_runtime_agent(reply_stream) as runtime:
        events = await drain(runtime.run(runtime_request("Run the agent.")))
    assert events[-1].status == "completed"
    (span,) = span_exporter.get_finished_spans()
    assert output_text(span) == [
        "[Warning] Agent 'Friday' has reached the maximum number of iterations."
    ]
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_mode", ["NO_CONTENT", "SPAN_ONLY"])
async def test_runtime_heartbeats_do_not_recapture_completed_media(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    monkeypatch: pytest.MonkeyPatch,
    capture_mode: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType
    from qwenpaw.runtime import executor

    from opentelemetry.instrumentation.genai.qwenpaw import (
        runtime as telemetry,
    )

    decode_media = MagicMock(wraps=telemetry.image_from_url)
    monkeypatch.setattr(telemetry, "image_from_url", decode_media)
    heartbeat_work = []

    async def heartbeat_ticks(agent_iter: Any, interval: float) -> Any:
        del interval
        async for event in agent_iter:
            yield event
            if event.type == EventType.TOOL_RESULT_END:
                for _ in range(3):
                    before = decode_media.call_count
                    yield executor._HEARTBEAT_TICK
                    heartbeat_work.append(decode_media.call_count - before)

    monkeypatch.setattr(executor, "_iter_with_heartbeat", heartbeat_ticks)

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind in (
            EventType.DATA_BLOCK_START,
            EventType.DATA_BLOCK_DELTA,
            EventType.DATA_BLOCK_END,
            EventType.TOOL_CALL_START,
            EventType.TOOL_CALL_END,
            EventType.TOOL_RESULT_START,
            EventType.TOOL_RESULT_END,
        ):
            yield SimpleNamespace(
                type=kind,
                block_id="image",
                media_type="image/png",
                data="YWJj",
                tool_call_id="call-1",
                tool_call_name="weather",
                metadata={},
            )

    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=capture_mode,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        await drain(runtime.run(runtime_request("Describe the image.")))
    assert heartbeat_work == [0, 0, 0]
    (span,) = span_exporter.get_finished_spans()
    if capture_mode == "SPAN_ONLY":
        assert decode_media.call_count > 0
        parts = [
            part
            for message in span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
            for part in message["parts"]
        ]
        assert parts[0] == {
            "type": "blob",
            "content": b"abc",
            "mime_type": "image/png",
            "modality": "image",
        }
    else:
        decode_media.assert_not_called()
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "sess-2"])
async def test_stream_keeps_call_context_and_restores_reader_context(
    instrument_with_content: Any,
    span_exporter: Any,
    tracer_provider: Any,
    session_id: str | None,
) -> None:
    runtime = make_runtime()
    from qwenpaw.runtime.slash_command_registry import CommandSpec

    handler = TelemetryHandler(tracer_provider=tracer_provider)

    async def nested(ctx: Any, args: Any) -> Any:
        from .harness import assistant_reply

        with handler.invoke_local_agent(agent_name="nested"):
            pass
        return assistant_reply("nested reply")

    runtime.workspace.plugins.slash_command_registry.register(
        CommandSpec(name="nested", handler=nested)
    )
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("parent") as parent:
        request = runtime_request("/nested", session_id=session_id)
        stream = runtime.run(request)
        assert request.session_id == session_id
        assert isinstance(stream, AsyncGeneratorType)
        assert stream.__class__ is AsyncGeneratorType
        assert span_exporter.get_finished_spans() == ()
        assert get_current_span() is parent
    with tracer.start_as_current_span("reader") as reader:
        async for _ in stream:
            assert get_current_span() is reader
        assert get_current_span() is reader
    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    assert spans["invoke_agent Friday"].parent == parent.get_span_context()
    assert (
        spans["invoke_agent nested"].parent
        == spans["invoke_agent Friday"].context
    )
    if session_id is not None:
        assert (
            spans["invoke_agent nested"].attributes[
                GenAI.GEN_AI_CONVERSATION_ID
            ]
            == session_id
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,error_type",
    [
        (ConnectionError("transport failed"), "ConnectionError"),
        (asyncio.CancelledError(), "asyncio.exceptions.CancelledError"),
    ],
)
async def test_runtime_stream_error(
    instrument_with_content: Any,
    span_exporter: Any,
    error: Any,
    error_type: Any,
) -> None:
    from qwenpaw.runtime.hooks import HookBase
    from qwenpaw.runtime.phases import Phase

    class FailAfterResponse(HookBase):
        phase = Phase.POST_RESPONSE
        name = "fail-after-response"

        async def run(self: Any, ctx: Any) -> None:
            raise error

    runtime = make_runtime("partial")
    runtime.workspace.plugins.hook_registry.register(FailAfterResponse())
    with pytest.raises(type(error)) as raised:
        await drain(runtime.run(runtime_request()))
    assert raised.value is error
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == error_type
    assert isinstance(span.attributes[ERROR_TYPE], str)
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    assert "partial" in output_text(span)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,status,error_type",
    [
        (
            ConnectionError("transport failed"),
            "failed",
            "upstream_unavailable",
        ),
        (asyncio.CancelledError(), "cancelled", "cancelled"),
    ],
)
async def test_close_after_error_envelope(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
    error: BaseException,
    status: str,
    error_type: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType
    from qwenpaw.runtime.hooks import HookBase, HookResult
    from qwenpaw.runtime.phases import Phase
    from qwenpaw.schemas import AgentResponse

    if status == "cancelled" and version("qwenpaw") == "2.0.0":
        pytest.skip("QwenPaw 2.0.0 emits completed envelopes on cancellation")

    class FailAfterResponse(HookBase):
        phase = Phase.POST_RESPONSE
        name = "fail-after-response"

        async def run(self, ctx: Any) -> None:
            raise error

    class SetErrorCode(HookBase):
        phase = Phase.ON_ERROR
        name = "set-error-code"

        async def run(self, ctx: Any) -> HookResult:
            ctx.extras["_error_code"] = "upstream_unavailable"
            return HookResult()

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind, delta in [
            (EventType.TEXT_BLOCK_START, ""),
            (EventType.TEXT_BLOCK_DELTA, "partial"),
            (EventType.TEXT_BLOCK_END, ""),
        ]:
            yield SimpleNamespace(
                type=kind, block_id="reply", delta=delta, metadata={}
            )

    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture.name,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        runtime.workspace.plugins.hook_registry.register(FailAfterResponse())
        runtime.workspace.plugins.hook_registry.register(SetErrorCode())
        stream = runtime.run(runtime_request("Describe the weather."))
        async for envelope in stream:
            if envelope.object == "response" and envelope.status == status:
                break
        else:
            pytest.fail("Runtime did not emit the expected error envelope")
        assert isinstance(envelope, AgentResponse)
        snapshot = envelope.model_dump()
        assert snapshot.get("error") == (
            {"code": "upstream_unavailable", "message": "transport failed"}
            if status == "failed"
            else None
        )
        assert span_exporter.get_finished_spans() == ()
        await stream.aclose()
        assert envelope.model_dump() == snapshot
        assert stream.ag_frame is None
        await stream.aclose()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert isinstance(span.attributes[ERROR_TYPE], str)
    assert span.attributes[ERROR_TYPE] == error_type
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    if content_capture.name == "SPAN_ONLY":
        assert output_text(span) == ["partial"]
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_caller_error_in_aclosing(
    instrument_with_content: Any, span_exporter: Any
) -> None:
    error = ValueError("caller failed")
    stream = make_runtime().run(runtime_request())
    v2_0_0 = version("qwenpaw") == "2.0.0"
    with pytest.raises(RuntimeError if v2_0_0 else ValueError) as raised:
        async with aclosing(stream):
            await anext(stream)
            await anext(stream)
            raise error
    if v2_0_0:
        # QwenPaw 2.0.0 rejects aclose(), which replaces the caller's error.
        assert raised.value.__context__ is error
        with suppress(GeneratorExit):
            await anext(stream.__wrapped__)
    else:
        assert raised.value is error
    assert stream.ag_frame is None
    (span,) = span_exporter.get_finished_spans()
    # The caller's error only reaches the stream as aclose(), an early end.
    assert span.status.status_code is (
        StatusCode.ERROR if v2_0_0 else StatusCode.UNSET
    )
    if v2_0_0:
        assert span.attributes[ERROR_TYPE] == "RuntimeError"
    else:
        assert ERROR_TYPE not in span.attributes
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    assert output_text(span) == ["Runtime reply."]


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [False, True])
async def test_early_close(
    instrument_with_content: Any, span_exporter: Any, read: Any
) -> None:
    stream = make_runtime().run(runtime_request())
    if read:
        await anext(stream)
        await anext(stream)
        await _close_runtime_stream(stream)
    else:
        await stream.aclose()
    await stream.aclose()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is (
        StatusCode.ERROR
        if read and version("qwenpaw") == "2.0.0"
        else StatusCode.UNSET
    )
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    assert stream.ag_frame is None
    if read:
        assert output_text(span) == ["Runtime reply."]
    else:
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_abandoned_stream(
    instrument_with_content: Any, span_exporter: Any
) -> None:
    stream = make_runtime().run(runtime_request())
    await anext(stream)
    await anext(stream)
    underlying = stream.__wrapped__
    del stream
    gc.collect()
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[ERROR_TYPE] == "_OTHER"
    assert output_text(span) == ["Runtime reply."]
    if version("qwenpaw") == "2.0.0":
        with pytest.raises(RuntimeError, match="ignored GeneratorExit"):
            await underlying.aclose()
    with suppress(GeneratorExit):
        await anext(underlying)


@pytest.mark.asyncio
async def test_runtime_generated_session(
    instrument_no_content: Any, span_exporter: Any
) -> None:
    events = await drain(make_runtime().run(runtime_request(session_id=None)))
    (span,) = span_exporter.get_finished_spans()
    assert isinstance(span.attributes[GenAI.GEN_AI_CONVERSATION_ID], str)
    assert (
        span.attributes[GenAI.GEN_AI_CONVERSATION_ID] == events[-1].session_id
    )


@pytest.mark.asyncio
async def test_completion_hook(
    tracer_provider: Any, logger_provider: Any, meter_provider: Any
) -> None:
    hook = MagicMock()
    with instrument(
        QwenPawInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="NO_CONTENT",
        completion_hook=hook,
    ):
        await drain(make_runtime().run(runtime_request()))
    hook.on_completion.assert_called_once()
    assert (
        hook.on_completion.call_args.kwargs["inputs"][0].parts[0].content
        == "/test"
    )
    assert (
        hook.on_completion.call_args.kwargs["outputs"][0].parts[0].content
        == "Runtime reply."
    )


@pytest.mark.asyncio
async def test_partial_deltas_and_message_snapshots(
    instrument_with_content: Any, span_exporter: Any
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind, delta in [
            (EventType.TEXT_BLOCK_START, ""),
            (EventType.TEXT_BLOCK_DELTA, "hello "),
            (EventType.TEXT_BLOCK_DELTA, "world"),
            (EventType.TEXT_BLOCK_END, ""),
        ]:
            yield SimpleNamespace(
                type=kind, block_id="reply", delta=delta, metadata={}
            )

    with patched_runtime_agent(reply_stream) as runtime:
        stream = runtime.run(runtime_request("Say hello."))
        async for chunk in stream:
            if getattr(chunk, "text", None) == "hello world":
                assert chunk.delta is False
                break
        else:
            pytest.fail("Runtime did not emit the complete text snapshot")
        await _close_runtime_stream(stream)
    (span,) = span_exporter.get_finished_spans()
    assert output_text(span) == ["hello world"]
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes


@pytest.mark.asyncio
async def test_request_message_parts(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
) -> None:
    from qwenpaw.schemas import FileContent, ImageContent, VideoContent

    request = runtime_request()
    request.input[0].content.extend(
        [
            ImageContent(image_url="https://example.invalid/image.png"),
            VideoContent(video_url="https://example.invalid/video.mp4"),
            FileContent(file_url="https://example.invalid/file.pdf"),
        ]
    )
    with instrument(
        QwenPawInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        await drain(make_runtime().run(request))
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    if content_capture.name == "SPAN_ONLY":
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert message["role"] == "user"
        assert message["parts"] == (
            {"type": "text", "content": "/test"},
            {
                "type": "uri",
                "modality": "image",
                "uri": "https://example.invalid/image.png",
            },
            {
                "type": "uri",
                "modality": "video",
                "uri": "https://example.invalid/video.mp4",
            },
            {
                "type": "uri",
                "modality": "document",
                "uri": "https://example.invalid/file.pdf",
            },
        )
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "part_kind", ["reasoning", "tool_call", "tool_result"]
)
async def test_output_message_parts(
    instrument_with_content: Any,
    span_exporter: Any,
    part_kind: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    if part_kind == "reasoning":
        fields = [
            (EventType.THINKING_BLOCK_START, {}),
            (EventType.THINKING_BLOCK_DELTA, {"delta": "thinking"}),
            (EventType.THINKING_BLOCK_END, {}),
        ]
        expected = {"type": "reasoning", "content": "thinking"}
    elif part_kind == "tool_call":
        fields = [
            (EventType.TOOL_CALL_START, {"tool_call_name": "weather"}),
            (EventType.TOOL_CALL_DELTA, {"delta": '{"city":"Paris"}'}),
            (EventType.TOOL_CALL_END, {}),
        ]
        expected = {
            "type": "tool_call",
            "name": "weather",
            "id": "call-1",
            "arguments": {"city": "Paris"},
        }
    else:
        fields = [
            (EventType.TOOL_RESULT_START, {"tool_call_name": "weather"}),
            (EventType.TOOL_RESULT_TEXT_DELTA, {"delta": "sunny"}),
            (EventType.TOOL_RESULT_END, {}),
        ]
        expected = {
            "type": "tool_call_response",
            "id": "call-1",
            "response": "sunny",
        }

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind, extra in fields:
            yield SimpleNamespace(
                type=kind,
                block_id="reply",
                tool_call_id="call-1",
                metadata={},
                **extra,
            )

    with patched_runtime_agent(reply_stream) as runtime:
        await drain(runtime.run(runtime_request("Describe the weather.")))
    (span,) = span_exporter.get_finished_spans()
    (message,) = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert message["parts"] == (expected,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "part_kind", ["reasoning", "partial_tool_call", "tool_call", "tool_result"]
)
async def test_real_envelope_parts(
    instrument_with_content: Any,
    span_exporter: Any,
    monkeypatch: pytest.MonkeyPatch,
    part_kind: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    from opentelemetry.instrumentation.genai.qwenpaw import runtime

    parse_arguments = MagicMock(wraps=runtime._json_value)
    monkeypatch.setattr(runtime, "_json_value", parse_arguments)

    if part_kind == "reasoning":
        event_fields = [
            (EventType.THINKING_BLOCK_START, {}),
            (EventType.THINKING_BLOCK_DELTA, {"delta": "hello "}),
            (EventType.THINKING_BLOCK_DELTA, {"delta": "world"}),
        ]
    else:
        event_fields = [
            (EventType.TOOL_CALL_START, {"tool_call_name": "weather"}),
            (EventType.TOOL_CALL_DELTA, {"delta": '{"city":'}),
            (EventType.TOOL_CALL_DELTA, {"delta": '"Paris"}'}),
        ]
        if part_kind == "tool_result":
            event_fields += [
                (EventType.TOOL_CALL_END, {}),
                (EventType.TOOL_RESULT_START, {"tool_call_name": "weather"}),
                (EventType.TOOL_RESULT_TEXT_DELTA, {"delta": "sunny"}),
                (EventType.TOOL_RESULT_END, {}),
            ]

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        assert get_current_span().get_span_context().is_valid
        for kind, extra in event_fields:
            yield SimpleNamespace(
                type=kind,
                tool_call_id="call-1",
                block_id="thinking-1",
                metadata={},
                **extra,
            )

    request = runtime_request("Describe the weather.", session_id=None)
    with patched_runtime_agent(reply_stream) as agent_runtime:
        stream = agent_runtime.run(request.model_dump(mode="json"))
        assert span_exporter.get_finished_spans() == ()
        if part_kind == "tool_result":
            await drain(stream)
        else:
            async for chunk in stream:
                if part_kind == "reasoning":
                    if (getattr(chunk, "text", "") or "").endswith("world"):
                        break
                else:
                    arguments = (getattr(chunk, "data", None) or {}).get(
                        "arguments", ""
                    )
                    if (
                        part_kind == "partial_tool_call"
                        and arguments == '{"city":'
                    ) or (
                        part_kind == "tool_call"
                        and arguments.endswith('"Paris"}')
                    ):
                        break
            parse_arguments.assert_not_called()
            await _close_runtime_stream(stream)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_CONVERSATION_ID]
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "Describe the weather."},
    )
    messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    parts = [part for msg in messages for part in msg["parts"]]
    if part_kind == "reasoning":
        assert parts == [{"type": "reasoning", "content": "hello world"}]
    else:
        arguments = (
            '{"city":'
            if part_kind == "partial_tool_call"
            else '{"city":"Paris"}'
        )
        parse_arguments.assert_called_once_with(arguments)
        assert parts[0] == {
            "type": "tool_call",
            "name": "weather",
            "id": "call-1",
            "arguments": {"city": "Paris"}
            if part_kind != "partial_tool_call"
            else '{"city":',
        }
        if part_kind == "tool_result":
            assert messages[-1]["role"] == "tool"
            assert parts[-1] == {
                "type": "tool_call_response",
                "id": "call-1",
                "response": "sunny",
            }


@pytest.mark.asyncio
async def test_normalization_error_restores_context(
    instrument_with_content: Any, span_exporter: Any, tracer_provider: Any
) -> None:
    from pydantic import ValidationError

    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("parent") as parent:
        stream = make_runtime().run({"input": "invalid"})
        with pytest.raises(ValidationError):
            await anext(stream)
        assert get_current_span() is parent
        (span,) = span_exporter.get_finished_spans()
        assert span.parent == parent.get_span_context()
        assert (
            span.attributes[ERROR_TYPE]
            == "pydantic_core._pydantic_core.ValidationError"
        )


@pytest.mark.asyncio
async def test_unread_abandoned_stream_finalizes_invocation(
    instrument_no_content: Any, span_exporter: Any
) -> None:
    stream = make_runtime().run(runtime_request())
    del stream
    gc.collect()
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "invoke_agent Friday"
    assert span.attributes[ERROR_TYPE] == "_OTHER"
    assert span.status.description == "abandoned stream"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,error_type",
    [
        (ConnectionError("failed"), "ConnectionError"),
        (asyncio.CancelledError(), "asyncio.exceptions.CancelledError"),
    ],
)
async def test_error_preserves_unfinished_second_block(
    instrument_with_content: Any,
    span_exporter: Any,
    error: BaseException,
    error_type: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType
    from qwenpaw.runtime.hooks import HookBase
    from qwenpaw.runtime.phases import Phase

    class FailAfterResponse(HookBase):
        phase = Phase.POST_RESPONSE
        name = "fail-after-response"

        async def run(self, ctx: Any) -> None:
            raise error

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind, block_id, delta in [
            (EventType.TEXT_BLOCK_START, "first", ""),
            (EventType.TEXT_BLOCK_DELTA, "first", "ready"),
            (EventType.TEXT_BLOCK_END, "first", ""),
            (EventType.TEXT_BLOCK_START, "second", ""),
            (EventType.TEXT_BLOCK_DELTA, "second", "unfinished"),
        ]:
            yield SimpleNamespace(
                type=kind,
                block_id=block_id,
                delta=delta,
                metadata={},
            )

    with patched_runtime_agent(reply_stream) as runtime:
        runtime.workspace.plugins.hook_registry.register(FailAfterResponse())
        with pytest.raises(type(error)) as caught:
            await drain(runtime.run(runtime_request("Describe the weather.")))
    assert caught.value is error
    (span,) = span_exporter.get_finished_spans()
    assert output_text(span) == ["ready", "unfinished"]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == error_type


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "video", "file", "audio"])
async def test_inline_request_media(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
    kind: str,
) -> None:
    block = {"type": kind}
    if kind == "audio":
        block.update(data="YWJj", format="wav")
    else:
        block[f"{kind}_url"] = "data:application/octet-stream;base64,YWJj"
    request = runtime_request().model_dump(mode="json")
    request["input"][0]["content"].append(block)
    with instrument(
        QwenPawInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        await drain(make_runtime().run(request))
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    if content_capture.name == "SPAN_ONLY":
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert message["role"] == "user"
        assert message["parts"] == (
            {"type": "text", "content": "/test"},
            {
                "type": "blob",
                "content": b"abc",
                "modality": "document" if kind == "file" else kind,
                "mime_type": (
                    "audio/wav"
                    if kind == "audio"
                    else "application/octet-stream"
                ),
            },
        )
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_format", [None, "ogg"])
@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid/voice.ogg",
        "/tmp/voice.ogg",
        "voice.ogg",
        "~/voice.ogg",
        r"C:\media\voice.ogg",
    ],
)
async def test_audio_only_request(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    content_capture: Any,
    audio_format: str | None,
    url: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType
    from qwenpaw.schemas import AudioContent

    async def reply_stream(*, inputs: Any) -> Any:
        del inputs
        for kind, delta in [
            (EventType.TEXT_BLOCK_START, ""),
            (EventType.TEXT_BLOCK_DELTA, "Audio received."),
            (EventType.TEXT_BLOCK_END, ""),
        ]:
            yield SimpleNamespace(
                type=kind, block_id="reply", delta=delta, metadata={}
            )

    request = runtime_request()
    request.input[0].content = [AudioContent(data=url, format=audio_format)]
    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture=content_capture.name,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        await drain(runtime.run(request))
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    if content_capture.name == "SPAN_ONLY":
        (message,) = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        assert message["role"] == "user"
        assert message["parts"] == (
            {"type": "uri", "uri": url, "modality": "audio"},
        )
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", ["image/png", "video/mp4", "audio/wav"])
async def test_real_envelope_inline_media(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    mime_type: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    from opentelemetry.util.genai.types import BlobPart

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        for kind in (
            EventType.DATA_BLOCK_START,
            EventType.DATA_BLOCK_DELTA,
            EventType.DATA_BLOCK_END,
        ):
            yield SimpleNamespace(
                type=kind,
                block_id="media",
                media_type=mime_type,
                data="YWJj",
                metadata={},
            )

    hook = MagicMock()
    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            completion_hook=hook,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        await drain(runtime.run(runtime_request("Describe the media.")))
    hook.on_completion.assert_called_once()
    (message,) = hook.on_completion.call_args.kwargs["outputs"]
    assert message.parts == [
        BlobPart(
            content=b"abc",
            mime_type=mime_type,
            modality=mime_type.split("/")[0],
        )
    ]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", ["image/png", "video/mp4", "audio/wav"])
@pytest.mark.parametrize("ending", ["complete", "close", "error"])
async def test_real_envelope_mixed_content(
    tracer_provider: Any,
    logger_provider: Any,
    meter_provider: Any,
    span_exporter: Any,
    mime_type: str,
    ending: str,
) -> None:
    from types import SimpleNamespace

    from agentscope.event import EventType

    from opentelemetry.util.genai.types import BlobPart, TextPart

    error = ConnectionError("mixed content interrupted")

    async def reply_stream(*, inputs: Any) -> Any:
        assert inputs
        assert get_current_span().get_span_context().is_valid
        for kind, block_id, fields in [
            (EventType.TEXT_BLOCK_START, "before", {}),
            (EventType.TEXT_BLOCK_DELTA, "before", {"delta": "before"}),
            (EventType.TEXT_BLOCK_END, "before", {}),
            (EventType.DATA_BLOCK_START, "media", {"media_type": mime_type}),
            (EventType.DATA_BLOCK_DELTA, "media", {"data": "YWJj"}),
            (EventType.DATA_BLOCK_END, "media", {}),
            (EventType.TEXT_BLOCK_START, "after", {}),
            (EventType.TEXT_BLOCK_DELTA, "after", {"delta": "af"}),
            (EventType.TEXT_BLOCK_DELTA, "after", {"delta": "ter"}),
        ]:
            yield SimpleNamespace(
                type=kind, block_id=block_id, metadata={}, **fields
            )
        if ending == "error":
            raise error
        yield SimpleNamespace(
            type=EventType.TEXT_BLOCK_END, block_id="after", metadata={}
        )

    hook = MagicMock()
    with (
        instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
            completion_hook=hook,
        ),
        patched_runtime_agent(reply_stream) as runtime,
    ):
        stream = runtime.run(
            runtime_request("Describe the media.", session_id=None).model_dump(
                mode="json"
            )
        )
        assert span_exporter.get_finished_spans() == ()
        if ending == "close":
            async for chunk in stream:
                if getattr(chunk, "text", None) == "ter":
                    break
            await _close_runtime_stream(stream)
        elif ending == "error":
            with pytest.raises(ConnectionError) as caught:
                await drain(stream)
            assert caught.value is error
        else:
            await drain(stream)
    expected = [
        TextPart(content="before"),
        BlobPart(
            content=b"abc",
            mime_type=mime_type,
            modality=mime_type.split("/")[0],
        ),
        TextPart(content="after"),
    ]
    hook.on_completion.assert_called_once()
    (message,) = hook.on_completion.call_args.kwargs["outputs"]
    assert message.parts == expected
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_CONVERSATION_ID]
    assert span.attributes[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"] == (
        {"type": "text", "content": "Describe the media."},
    )
    (recorded,) = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert recorded["role"] == "assistant"
    assert recorded["parts"] == (
        {"type": "text", "content": "before"},
        {
            "type": "blob",
            "content": b"abc",
            "mime_type": mime_type,
            "modality": mime_type.split("/")[0],
        },
        {"type": "text", "content": "after"},
    )
    assert span.status.status_code is (
        StatusCode.ERROR
        if ending == "error"
        or (ending == "close" and version("qwenpaw") == "2.0.0")
        else StatusCode.UNSET
    )
