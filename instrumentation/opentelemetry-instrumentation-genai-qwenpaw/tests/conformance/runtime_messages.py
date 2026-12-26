# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Drive rich AgentScope events through the 2.x runtime's envelope encoder."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from tests.harness import patched_runtime_agent, runtime_request

from opentelemetry.instrumentation.genai.qwenpaw import QwenPawInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument


class RuntimeMessagesScenario(Scenario):
    expected_spans = {"invoke_agent": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        (span,) = [
            sample["span"] for sample in report["samples"] if "span" in sample
        ]
        attributes = {
            attribute["name"]: attribute["value"]
            for attribute in span["attributes"]
        }
        input_parts = {
            (part["type"], part.get("modality"))
            for message in attributes[GenAI.GEN_AI_INPUT_MESSAGES]
            for part in message["parts"]
        }
        assert {
            ("uri", "image"),
            ("uri", "video"),
            ("uri", "document"),
            ("uri", "audio"),
            ("blob", "image"),
            ("blob", "video"),
            ("blob", "document"),
            ("blob", "audio"),
        } <= input_parts
        output_parts = {
            (part["type"], part.get("modality"))
            for message in attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
            for part in message["parts"]
        }
        assert {
            ("reasoning", None),
            ("tool_call", None),
            ("tool_call_response", None),
            ("blob", "image"),
            ("blob", "video"),
            ("blob", "audio"),
        } <= output_parts

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        del vcr
        with instrument(
            QwenPawInstrumentor(),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            content_capture="SPAN_ONLY",
        ):
            asyncio.run(_drive_events())


async def _drive_events() -> None:
    from agentscope.event import EventType
    from qwenpaw.schemas import (
        AudioContent,
        FileContent,
        ImageContent,
        Message,
        RefusalContent,
        Role,
        VideoContent,
    )

    async def reply_stream(*, inputs: Any) -> Any:
        del inputs
        events = [
            (EventType.THINKING_BLOCK_START, {}),
            (EventType.THINKING_BLOCK_DELTA, {"delta": "Thinking."}),
            (EventType.THINKING_BLOCK_END, {}),
            (EventType.TOOL_CALL_START, {"tool_call_name": "weather"}),
            (EventType.TOOL_CALL_DELTA, {"delta": '{"city":"Paris"}'}),
            (EventType.TOOL_CALL_END, {}),
            (EventType.TOOL_RESULT_START, {"tool_call_name": "weather"}),
            (EventType.TOOL_RESULT_TEXT_DELTA, {"delta": "sunny"}),
            (EventType.TOOL_RESULT_END, {}),
            (EventType.TEXT_BLOCK_START, {}),
            (EventType.TEXT_BLOCK_DELTA, {"delta": "It is sunny."}),
            (EventType.TEXT_BLOCK_END, {}),
        ]
        for kind, extra in events:
            yield SimpleNamespace(
                type=kind,
                block_id="block-1",
                tool_call_id="call-1",
                metadata={},
                **extra,
            )
        for mime_type in ("image/png", "video/mp4", "audio/wav"):
            for kind in (
                EventType.DATA_BLOCK_START,
                EventType.DATA_BLOCK_DELTA,
                EventType.DATA_BLOCK_END,
            ):
                yield SimpleNamespace(
                    type=kind,
                    block_id=mime_type,
                    media_type=mime_type,
                    data="YWJj",
                    metadata={},
                )

    request = runtime_request("Describe the weather.")
    request.input.insert(
        0,
        Message(
            role=Role.ASSISTANT,
            content=[RefusalContent(refusal="I cannot help with that.")],
        ),
    )
    request.input[-1].content.extend(
        [
            ImageContent(image_url="https://example.invalid/image.png"),
            VideoContent(video_url="https://example.invalid/video.mp4"),
            FileContent(file_url="https://example.invalid/file.pdf"),
            AudioContent(data="https://example.invalid/audio.wav"),
            ImageContent(image_url="data:image/png;base64,YWJj"),
            VideoContent(video_url="data:video/mp4;base64,YWJj"),
            FileContent(file_url="data:application/pdf;base64,YWJj"),
            AudioContent(data="YWJj", format="wav"),
        ]
    )
    with patched_runtime_agent(reply_stream) as runtime:
        async for _ in runtime.run(request):
            pass
