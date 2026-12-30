# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate multimodal input and output message parts on QwenPaw 2.x."""

from __future__ import annotations

import asyncio
import pathlib
import sys
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tests.harness import patched_runtime_agent, runtime_request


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


asyncio.run(_drive_events())
