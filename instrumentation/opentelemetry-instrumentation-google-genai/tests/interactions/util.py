# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import io
import json
import struct
import unittest.mock
import wave
import zlib
from typing import Any

try:
    from pydantic import TypeAdapter

    try:
        # Google GenAI < 2.9.0
        from google.genai._interactions.types.interaction_sse_event import (
            InteractionSSEEvent,
        )
    except ImportError:
        # Google GenAI >= 2.9.0
        from google.genai._gaos.types.interactions import InteractionSSEEvent

    _HAS_SSE_EVENT = True
except ImportError:
    _HAS_SSE_EVENT = False


def parse_sse_events(payloads: list[dict[str, Any]]) -> list[Any]:
    """Real SDK event models, so model-only behaviour is exercised.

    A dict double cannot surface the SDK's nested models -- a search result set
    arrives as a list of models, which has to be serializable by the time it
    lands on a span.
    """
    if not _HAS_SSE_EVENT:
        raise RuntimeError("google-genai interactions types are unavailable")
    adapter = TypeAdapter(InteractionSSEEvent)
    return [adapter.validate_python(payload) for payload in payloads]


def create_request_parameters() -> tuple[dict[str, object], dict[str, object]]:
    try:
        from google.genai._interactions.types.generation_config import (
            GenerationConfig,
        )
        from google.genai._interactions.types.text_response_format import (
            TextResponseFormat,
        )
    except ImportError:
        from google.genai._gaos.types.interactions import (
            GenerationConfig,
            TextResponseFormat,
        )

    config: dict[str, object] = {
        "max_output_tokens": 2048,
        "seed": 0,
        "stop_sequences": ["<END>"],
    }
    expected_attributes: dict[str, object] = {
        "gen_ai.request.max_tokens": 2048,
        "gen_ai.request.seed": 0,
        "gen_ai.request.stop_sequences": ["<END>"],
        "gen_ai.output.type": "text",
    }
    for name, value in (("temperature", 0.0), ("top_p", 0.75)):
        if name in GenerationConfig.model_fields:
            config[name] = value
            expected_attributes[f"gen_ai.request.{name}"] = value

    return (
        {
            "generation_config": GenerationConfig(**config),
            "response_format": TextResponseFormat(
                type="text", mime_type="text/plain"
            ),
        },
        expected_attributes,
    )


def create_mock_interaction(
    interaction_id: str = "test-id",
    model_name: str = "test-model",
    input_text: str = "user input",
    output_text: str = "model output",
    input_tokens: int = 10,
    output_tokens: int = 20,
    input_tokens_by_modality: list[Any] | None = None,
    output_tokens_by_modality: list[Any] | None = None,
    cached_tokens_by_modality: list[Any] | None = None,
    status: str = "completed",
) -> Any:
    mock_usage = unittest.mock.MagicMock()
    mock_usage.total_input_tokens = input_tokens
    mock_usage.total_output_tokens = output_tokens
    mock_usage.total_thought_tokens = 0
    mock_usage.total_cached_tokens = 0
    mock_usage.total_tool_use_tokens = None
    mock_usage.input_tokens_by_modality = input_tokens_by_modality
    mock_usage.output_tokens_by_modality = output_tokens_by_modality
    mock_usage.cached_tokens_by_modality = cached_tokens_by_modality
    mock_usage.tool_use_tokens_by_modality = None

    mock_user_step = unittest.mock.MagicMock()
    mock_user_step.type = "user_input"
    mock_user_part = unittest.mock.MagicMock()
    mock_user_part.text = input_text
    mock_user_step.content = [mock_user_part]

    mock_model_step = unittest.mock.MagicMock()
    mock_model_step.type = "model_output"
    mock_model_part = unittest.mock.MagicMock()
    mock_model_part.type = "text"
    mock_model_part.text = output_text
    mock_model_step.content = [mock_model_part]

    mock_interaction = unittest.mock.MagicMock()
    mock_interaction.id = interaction_id
    mock_interaction.model = model_name
    mock_interaction.usage = mock_usage
    mock_interaction.steps = [mock_user_step, mock_model_step]
    mock_interaction.output_text = output_text
    mock_interaction.status = status
    # google-genai >= 2.34 merges continuation hops with `model_copy` when the
    # object has one, and sets attributes in place otherwise. MagicMock
    # auto-creates `model_copy`, so the caller would get a different mock.
    del mock_usage.model_copy
    del mock_interaction.model_copy
    # Only an unread raw response exposes `parse`.
    del mock_interaction.parse

    return mock_interaction


def create_mock_content_event() -> Any:
    event = unittest.mock.MagicMock()
    event.event_type = "content"
    event.interaction = None
    return event


def create_mock_completed_event(interaction: Any) -> Any:
    event = unittest.mock.MagicMock()
    event.event_type = "interaction.completed"
    event.interaction = interaction
    return event


def create_mock_fetched_interaction(
    interaction_id: str = "fetched-id",
    model_name: str = "gemini-2.5-flash",
    status: str = "completed",
    output_text: str = "model output",
    system_instruction: str | None = None,
    tools: list[Any] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 20,
) -> Any:
    interaction = create_mock_interaction(
        interaction_id=interaction_id,
        model_name=model_name,
        output_text=output_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    # Explicit, since a MagicMock would otherwise hand back a truthy mock for
    # every attribute the fetch mapping reads.
    interaction.status = status
    interaction.system_instruction = system_instruction
    interaction.tools = tools
    return interaction


class FakeStream:
    """Minimal stand-in for the SDK's sync ``Stream``."""

    def __init__(
        self,
        events: list[Any],
        error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self._events = events
        self._error = error
        self._close_error = close_error
        self.closed = False

    def __iter__(self) -> Any:
        yield from self._events
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class FakeAsyncStream:
    """Minimal stand-in for the SDK's ``AsyncStream``."""

    def __init__(
        self,
        events: list[Any],
        error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self._events = events
        self._error = error
        self._close_error = close_error
        self.closed = False

    async def __aiter__(self) -> Any:
        for event in self._events:
            yield event
        if self._error is not None:
            raise self._error

    async def aclose(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error

    async def __aenter__(self) -> FakeAsyncStream:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def create_mock_sse_completed_event(interaction: Any) -> Any:
    """A completion event spelled the way the SDK actually parses it."""
    event = unittest.mock.MagicMock()
    event.event_type = "interaction.completed"
    event.interaction = interaction
    return event


def create_mock_error_event(
    message: str = "The model is currently experiencing high demand.",
    code: str = "service_unavailable",
) -> Any:
    """An in-band stream error, as the provider reports over a 200 response."""
    event = unittest.mock.MagicMock()
    event.event_type = "error"
    event.interaction = None
    event.error = {"message": message, "code": code}
    return event


def create_mock_step_event(
    event_type: str,
    index: int = 0,
    step_type: str | None = None,
    text: str | None = None,
    step: dict[str, Any] | None = None,
    delta: dict[str, Any] | None = None,
) -> Any:
    """A step.start / step.delta / step.stop event, as streams emit them.

    ``step.start`` carries the whole step and ``step.delta`` a fragment of it,
    so ``step`` / ``delta`` take full payloads where a tool call needs one.
    """
    event = unittest.mock.MagicMock()
    event.event_type = event_type
    event.interaction = None
    event.index = index
    if step is None and step_type is not None:
        step = {"type": step_type}
    if delta is None and text is not None:
        delta = {"text": text}
    event.step = step
    event.delta = delta
    return event


def _make_minimal_png() -> bytes:
    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        chunk = chunk_type + data
        return (
            struct.pack(">I", len(data))
            + chunk
            + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_minimal_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(b"\x00\x00" * 400)
    return buf.getvalue()


SAMPLE_DOCUMENT_URI = "https://storage.googleapis.com/cloud-samples-data/generative-ai/pdf/salary_table.pdf"
SAMPLE_INLINE_DOCUMENT = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 200 200]/Parent 2 0 R/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>endobj\n"
    b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
    b"5 0 obj<</Length 44>>stream\nBT /F1 12 Tf 20 100 Td (City: Paris) Tj ET\nendstream\nendobj\n"
    b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000056 00000 n \n0000000111 00000 n \n0000000232 00000 n \n0000000297 00000 n \n"
    b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n391\n%%EOF\n"
)
SAMPLE_INLINE_DOCUMENT_B64 = base64.b64encode(SAMPLE_INLINE_DOCUMENT).decode(
    "ascii"
)

SAMPLE_IMAGE_URI = "https://storage.googleapis.com/cloud-samples-data/generative-ai/image/drawing1.png"
SAMPLE_INLINE_IMAGE = _make_minimal_png()
SAMPLE_INLINE_IMAGE_B64 = base64.b64encode(SAMPLE_INLINE_IMAGE).decode("ascii")

SAMPLE_AUDIO_URI = "https://storage.googleapis.com/cloud-samples-data/generative-ai/audio/hello_gemini_are_you_there.wav"
SAMPLE_INLINE_AUDIO = _make_minimal_wav()
SAMPLE_INLINE_AUDIO_B64 = base64.b64encode(SAMPLE_INLINE_AUDIO).decode("ascii")

SAMPLE_VIDEO_URI = "https://storage.googleapis.com/cloud-samples-data/generative-ai/video/cartwheel.mp4"
# Minimal 16x16 H.264 MP4 generated with ffmpeg (no metadata/SEI).
SAMPLE_INLINE_VIDEO_B64 = (
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAMGbW9vdgAAAGxtdmhkAAAAAAAAAA"
    "AAAAAAAAAD6AAAB9AAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAA"
    "AAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAlV0cmFrAAAAXHRraGQAAA"
    "ADAAAAAAAAAAAAAAABAAAAAAAAB9AAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAB"
    "AAAAAAAAAAAAAAAAAABAAAAAABAAAAAQAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAfQAA"
    "AAAAABAAAAAAHNbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAgABVxAAAAAAALWhkbHIA"
    "AAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABeG1pbmYAAAAUdm1oZAAAAA"
    "EAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAThzdGJsAAAA"
    "uHN0c2QAAAAAAAAAAQAAAKhhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAABAAEABIAAAASA"
    "AAAAAAAAABDExhdmMgbGlieDI2NAAAAAAAAAAAAAAAAAAAAAAAAAAAGP//AAAALmF2Y0MBQsAK"
    "/+EAFmdCwArZHsBEAAADAAQAAAMACDxImSABAAVoy4PLIAAAABBwYXNwAAAAAQAAAAEAAAAUYn"
    "RydAAAAAAAAACIAAAAAAAAABhzdHRzAAAAAAAAAAEAAAACAABAAAAAABRzdHNzAAAAAAAAAAEA"
    "AAABAAAAHHN0c2MAAAAAAAAAAQAAAAEAAAACAAAAAQAAABxzdHN6AAAAAAAAAAAAAAACAAAAGA"
    "AAAAoAAAAUc3RjbwAAAAAAAAABAAADNgAAAD11ZHRhAAAANW1ldGEAAAAAAAAAIWhkbHIAAAAA"
    "AAAAAG1kaXJhcHBsAAAAAAAAAAAAAAAACGlsc3QAAAAIZnJlZQAAACptZGF0AAAAFGWIhAW8Ri"
    "gAD9jHAAGwaOAAI0OAAAAABkGaOAr6gA=="
)
SAMPLE_INLINE_VIDEO = base64.b64decode(SAMPLE_INLINE_VIDEO_B64)


def sample_media_sdk_items() -> list[Any]:
    """Return live-valid SDK media content blocks across all four modalities."""
    try:
        from google.genai._interactions.types import (
            AudioContent,
            DocumentContent,
            ImageContent,
            VideoContent,
        )
    except ImportError:
        from google.genai._gaos.types.interactions import (
            AudioContent,
            DocumentContent,
            ImageContent,
            VideoContent,
        )

    return [
        DocumentContent(
            type="document",
            mime_type="application/pdf",
            uri=SAMPLE_DOCUMENT_URI,
        ),
        DocumentContent(
            type="document",
            mime_type="application/pdf",
            data=SAMPLE_INLINE_DOCUMENT_B64,
        ),
        ImageContent(
            type="image",
            mime_type="image/png",
            uri=SAMPLE_IMAGE_URI,
        ),
        ImageContent(
            type="image",
            mime_type="image/png",
            data=SAMPLE_INLINE_IMAGE_B64,
        ),
        AudioContent(
            type="audio",
            mime_type="audio/wav",
            uri=SAMPLE_AUDIO_URI,
        ),
        AudioContent(
            type="audio",
            mime_type="audio/wav",
            data=SAMPLE_INLINE_AUDIO_B64,
        ),
        VideoContent(
            type="video",
            mime_type="video/mp4",
            uri=SAMPLE_VIDEO_URI,
        ),
        VideoContent(
            type="video",
            mime_type="video/mp4",
            data=SAMPLE_INLINE_VIDEO_B64,
        ),
    ]


def sample_media_dict_items() -> list[dict[str, Any]]:
    """Return live-valid dict media content blocks across all four modalities."""
    return [
        {
            "type": "document",
            "mime_type": "application/pdf",
            "uri": SAMPLE_DOCUMENT_URI,
        },
        {
            "type": "document",
            "mime_type": "application/pdf",
            "data": SAMPLE_INLINE_DOCUMENT_B64,
        },
        {
            "type": "image",
            "mime_type": "image/png",
            "uri": SAMPLE_IMAGE_URI,
        },
        {
            "type": "image",
            "mime_type": "image/png",
            "data": SAMPLE_INLINE_IMAGE_B64,
        },
        {
            "type": "audio",
            "mime_type": "audio/wav",
            "uri": SAMPLE_AUDIO_URI,
        },
        {
            "type": "audio",
            "mime_type": "audio/wav",
            "data": SAMPLE_INLINE_AUDIO_B64,
        },
        {
            "type": "video",
            "mime_type": "video/mp4",
            "uri": SAMPLE_VIDEO_URI,
        },
        {
            "type": "video",
            "mime_type": "video/mp4",
            "data": SAMPLE_INLINE_VIDEO_B64,
        },
    ]


def sample_media_expected_parts() -> list[dict[str, Any]]:
    """Return expected OTel uri/blob parts for the sample media inputs."""
    return [
        {
            "type": "uri",
            "modality": "document",
            "mime_type": "application/pdf",
            "uri": SAMPLE_DOCUMENT_URI,
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "application/pdf",
            "content": SAMPLE_INLINE_DOCUMENT,
        },
        {
            "type": "uri",
            "modality": "image",
            "mime_type": "image/png",
            "uri": SAMPLE_IMAGE_URI,
        },
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": SAMPLE_INLINE_IMAGE,
        },
        {
            "type": "uri",
            "modality": "audio",
            "mime_type": "audio/wav",
            "uri": SAMPLE_AUDIO_URI,
        },
        {
            "type": "blob",
            "modality": "audio",
            "mime_type": "audio/wav",
            "content": SAMPLE_INLINE_AUDIO,
        },
        {
            "type": "uri",
            "modality": "video",
            "mime_type": "video/mp4",
            "uri": SAMPLE_VIDEO_URI,
        },
        {
            "type": "blob",
            "modality": "video",
            "mime_type": "video/mp4",
            "content": SAMPLE_INLINE_VIDEO,
        },
    ]


def expected_interaction_output_parts(
    interaction: Any,
) -> list[dict[str, Any]]:
    """Derive expected assistant output parts from a parsed Interaction."""
    parts: list[dict[str, Any]] = []
    for step in interaction.steps or []:
        step_type = getattr(step, "type", None)
        if step_type == "function_call":
            parts.append(
                {
                    "type": "tool_call",
                    "id": step.id,
                    "name": step.name,
                    "arguments": step.arguments,
                }
            )
        elif step_type == "model_output":
            for item in step.content or []:
                if getattr(item, "type", None) == "text" and isinstance(
                    getattr(item, "text", None), str
                ):
                    parts.append({"type": "text", "content": item.text})
    return parts


def expected_streamed_output_parts(events: list[Any]) -> list[dict[str, Any]]:
    """Derive expected assistant output parts from parsed SSE events."""
    steps: dict[Any, dict[str, Any]] = {}
    for event in events:
        event_type = getattr(event, "event_type", None)
        if event_type == "step.start":
            step = getattr(event, "step", None)
            steps[getattr(event, "index", None)] = {
                "step": step,
                "text": [],
                "arg_fragments": [],
            }
        elif event_type == "step.delta":
            entry = steps.get(getattr(event, "index", None))
            if entry is None:
                continue
            delta = getattr(event, "delta", None)
            if delta is None:
                continue
            if isinstance(getattr(delta, "text", None), str):
                entry["text"].append(delta.text)
            if isinstance(getattr(delta, "arguments", None), str):
                entry["arg_fragments"].append(delta.arguments)

    parts: list[dict[str, Any]] = []
    for entry in steps.values():
        step = entry["step"]
        step_type = getattr(step, "type", None)
        if step_type == "function_call":
            arguments = (
                json.loads("".join(entry["arg_fragments"]))
                if entry["arg_fragments"]
                else step.arguments
            )
            parts.append(
                {
                    "type": "tool_call",
                    "id": step.id,
                    "name": step.name,
                    "arguments": arguments,
                }
            )
        elif step_type == "model_output":
            initial_text = "".join(
                item.text
                for item in (getattr(step, "content", None) or [])
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "text", None), str)
            )
            text = initial_text + "".join(entry["text"])
            if text:
                parts.append({"type": "text", "content": text})
    return parts
