# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for multimodal media input capture in Agno instrumentation."""

from __future__ import annotations

import asyncio
import base64
import inspect
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agno.agent import Agent
from agno.media import Audio, File, Image, Video
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.team import Team
from tests.mock_model import MockModel

from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.trace.status import StatusCode


def _run_agent(
    agent: Agent,
    *,
    is_async: bool = False,
    stream: bool = False,
    sent_image_urls: list[str] | None = None,
    **run_kwargs: Any,
) -> None:
    def _record(*args: Any, **kwargs: Any) -> None:
        if sent_image_urls is None:
            return
        messages = kwargs.get("messages") or (args[0] if args else ())
        for msg in messages:
            if getattr(msg, "images", None):
                sent_image_urls.extend(
                    img.url for img in msg.images if img.url
                )

    def _sync_resp(*args: Any, **kwargs: Any) -> ModelResponse:
        _record(*args, **kwargs)
        return ModelResponse(content="ok")

    async def _async_resp(*args: Any, **kwargs: Any) -> ModelResponse:
        _record(*args, **kwargs)
        return ModelResponse(content="ok")

    def _sync_stream(*args: Any, **kwargs: Any):
        _record(*args, **kwargs)
        yield ModelResponse(content="ok")

    async def _async_stream(*args: Any, **kwargs: Any):
        _record(*args, **kwargs)
        yield ModelResponse(content="ok")

    if is_async and stream:

        async def _consume() -> None:
            with patch(
                "agno.models.base.Model.aresponse_stream",
                side_effect=_async_stream,
            ):
                async for _ in agent.arun(stream=True, **run_kwargs):
                    pass

        asyncio.run(_consume())
    elif is_async:
        with patch(
            "agno.models.base.Model.aresponse", side_effect=_async_resp
        ):
            asyncio.run(agent.arun(**run_kwargs))
    elif stream:
        with patch(
            "agno.models.base.Model.response_stream", side_effect=_sync_stream
        ):
            list(agent.run(stream=True, **run_kwargs))
    else:
        with patch("agno.models.base.Model.response", side_effect=_sync_resp):
            agent.run(**run_kwargs)


def _input_parts(span_exporter: Any) -> tuple[dict[str, Any], ...]:
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    messages = spans[0].attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert messages is not None and len(messages) == 1
    assert messages[0]["role"] == "user"
    return messages[0]["parts"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_agent_captures_url_media_parts(
    instrument_agno_content_capture,
    span_exporter,
    is_async: bool,
    stream: bool,
) -> None:
    """Agent.run/arun (sync, async, streaming) capture URL media across all four modalities."""
    agent = Agent(name="media-agent", model=MockModel(id="mock-model"))
    _run_agent(
        agent,
        is_async=is_async,
        stream=stream,
        input="Describe these",
        images=[Image(url="https://example.com/cat.png")],
        audio=[
            Audio(url="https://example.com/clip.mp3", mime_type="audio/mpeg")
        ],
        videos=[Video(url="https://example.com/clip.mp4")],
        files=[
            File(
                url="https://example.com/doc.pdf", mime_type="application/pdf"
            )
        ],
    )

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Describe these"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/cat.png",
        },
        {
            "type": "uri",
            "modality": "audio",
            "mime_type": "audio/mpeg",
            "uri": "https://example.com/clip.mp3",
        },
        {
            "type": "uri",
            "modality": "video",
            "uri": "https://example.com/clip.mp4",
        },
        {
            "type": "uri",
            "modality": "document",
            "mime_type": "application/pdf",
            "uri": "https://example.com/doc.pdf",
        },
    )


def test_agent_captures_blob_data_url_and_filepath_media(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Raw bytes, data URLs, format/filename MIME types, and filepaths map cleanly."""
    agent = Agent(name="blob-agent", model=MockModel(id="mock-model"))
    jpeg_b64 = base64.b64encode(b"\xff\xd8\xff").decode()
    pdf_b64 = base64.b64encode(b"%PDF-1.7").decode()

    _run_agent(
        agent,
        input="Inspect",
        images=[
            Image(content=b"\x89PNG", mime_type="image/png"),
            Image(url=f"data:image/jpeg;base64,{jpeg_b64}"),
            Image(url="data:image/png;base64,!!!not-base64!!!"),
            Image(filepath=Path("/nonexistent/path/cat.png")),
        ],
        audio=[
            Audio(content=b"ID3", format="mp3"),
            Audio(content=b"RIFF", format="wav"),
        ],
        videos=[Video(content=b"\x00\x00\x00\x18", format="video/mp4")],
        files=[
            File(content=b"%PDF-1.4", filename="report.pdf"),
            File(content="a,b\n1,2", mime_type="text/csv"),
            File(url=f"data:application/pdf;base64,{pdf_b64}"),
        ],
    )

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Inspect"},
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": b"\x89PNG",
        },
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/jpeg",
            "content": b"\xff\xd8\xff",
        },
        {
            "type": "uri",
            "modality": "image",
            "uri": Path("/nonexistent/path/cat.png").absolute().as_uri(),
        },
        {
            "type": "blob",
            "modality": "audio",
            "mime_type": "audio/mpeg",
            "content": b"ID3",
        },
        {
            "type": "blob",
            "modality": "audio",
            "mime_type": "audio/wav",
            "content": b"RIFF",
        },
        {
            "type": "blob",
            "modality": "video",
            "mime_type": "video/mp4",
            "content": b"\x00\x00\x00\x18",
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "application/pdf",
            "content": b"%PDF-1.4",
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "text/csv",
            "content": b"a,b\n1,2",
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "application/pdf",
            "content": b"%PDF-1.7",
        },
    )


@pytest.mark.parametrize(
    ("run_kwargs", "expected_parts"),
    [
        (
            {
                "input": None,
                "images": [Image(url="https://example.com/only.png")],
            },
            (
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/only.png",
                },
            ),
        ),
        (
            {
                "input": "",
                "images": [Image(url="https://example.com/only.png")],
            },
            (
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/only.png",
                },
            ),
        ),
        (
            {
                "input": Message(
                    role="user",
                    content="Look",
                    images=[Image(url="https://example.com/msg.png")],
                )
            },
            (
                {"type": "text", "content": "Look"},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
        (
            {
                "input": [
                    Message(
                        role="user",
                        content="Look",
                        images=[Image(url="https://example.com/msg.png")],
                    )
                ]
            },
            (
                {"type": "text", "content": "Look"},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
        (
            {
                "input": [
                    {
                        "role": "user",
                        "content": "Look",
                        "images": [Image(url="https://example.com/msg.png")],
                    }
                ]
            },
            (
                {"type": "text", "content": "Look"},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
        (
            {
                "input": {
                    "role": "user",
                    "content": "Look",
                    "images": [Image(url="https://example.com/msg.png")],
                }
            },
            (
                {"type": "text", "content": "Look"},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
        (
            {
                "input": {
                    "role": "user",
                    "content": "Look",
                    "images": [{"url": "https://example.com/msg.png"}],
                }
            },
            (
                {"type": "text", "content": "Look"},
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
        (
            {
                "input": Message(
                    role="user",
                    content=None,
                    images=[Image(url="https://example.com/msg.png")],
                )
            },
            (
                {
                    "type": "uri",
                    "modality": "image",
                    "uri": "https://example.com/msg.png",
                },
            ),
        ),
    ],
)
def test_agent_media_without_text_and_message_inputs(
    instrument_agno_content_capture,
    span_exporter,
    run_kwargs: dict[str, Any],
    expected_parts: tuple[dict[str, Any], ...],
) -> None:
    """Media-only inputs and Message inputs with attached media omit empty text parts."""
    agent = Agent(name="msg-media-agent", model=MockModel(id="mock-model"))
    _run_agent(agent, **run_kwargs)
    assert _input_parts(span_exporter) == expected_parts


@pytest.mark.parametrize("is_async", [False, True])
def test_agent_message_sequence_preserves_roles_and_attachments(
    instrument_agno_content_capture,
    span_exporter,
    is_async: bool,
) -> None:
    """Message sequence input preserves each message's role and media attachments."""
    agent = Agent(name="multi-msg-agent", model=MockModel(id="mock-model"))
    cat_img = Image(url="https://example.com/cat.png")
    dog_img = Image(url="https://example.com/dog.png")

    input_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        Message(role="user", content="Describe cat", images=[cat_img]),
        {"role": "assistant", "content": "It is a cat."},
        {
            "role": "user",
            "name": "alice",
            "content": "Describe dog",
            "images": [dog_img],
        },
    ]

    _run_agent(agent, is_async=is_async, input=input_messages)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    messages = spans[0].attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert messages is not None
    assert len(messages) == 4

    assert messages[0]["role"] == "system"
    assert messages[0]["parts"] == (
        {"type": "text", "content": "You are a helpful assistant."},
    )

    assert messages[1]["role"] == "user"
    assert messages[1]["parts"] == (
        {"type": "text", "content": "Describe cat"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/cat.png",
        },
    )

    assert messages[2]["role"] == "assistant"
    assert messages[2]["parts"] == (
        {"type": "text", "content": "It is a cat."},
    )

    assert messages[3]["role"] == "user"
    assert messages[3]["name"] == "alice"
    assert messages[3]["parts"] == (
        {"type": "text", "content": "Describe dog"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/dog.png",
        },
    )


@pytest.mark.parametrize(
    "agent_input",
    [
        pytest.param(
            [
                {"role": "system", "content": "System instruction"},
                Message(role="user", content="User prompt"),
            ],
            id="message-list",
        ),
        pytest.param(
            Message(role="user", content="User prompt"), id="message"
        ),
        pytest.param({"role": "user", "content": "User prompt"}, id="dict"),
    ],
)
def test_agent_message_input_ignores_top_level_media(
    instrument_agno_content_capture,
    span_exporter,
    agent_input: Any,
) -> None:
    """An Agent sends ready-made messages as-is, without top-level media."""
    agent = Agent(name="top-media-agent", model=MockModel(id="mock-model"))
    sent_urls: list[str] = []
    _run_agent(
        agent,
        sent_image_urls=sent_urls,
        input=agent_input,
        images=[Image(url="https://example.com/top.png")],
    )

    assert not sent_urls
    messages = span_exporter.get_finished_spans()[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None
    assert messages[-1]["role"] == "user"
    assert messages[-1]["parts"] == (
        {"type": "text", "content": "User prompt"},
    )


def test_agent_mixed_list_is_one_user_message(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """A list whose first item is not a message becomes one user message."""
    agent = Agent(name="mixed-list-agent", model=MockModel(id="mock-model"))
    _run_agent(
        agent,
        input=["intro", Message(role="assistant", content="answer")],
    )

    messages = span_exporter.get_finished_spans()[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None and len(messages) == 1
    assert messages[0]["role"] == "user"
    assert [part["type"] for part in messages[0]["parts"]] == ["text"]


def test_team_message_list_attaches_top_level_media_to_last_user_message(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """A Team sends top-level media with the last user message of a list."""
    team = Team(
        name="list-media-team",
        members=[Agent(name="member", model=MockModel(id="mock-model"))],
        model=MockModel(id="mock-model"),
    )
    sent_urls: list[str] = []
    _run_agent(
        team,
        sent_image_urls=sent_urls,
        input=[
            Message(role="user", content="First"),
            Message(role="assistant", content="Reply"),
            Message(role="user", content="Second"),
        ],
        images=[Image(url="https://example.com/top.png")],
    )

    assert sent_urls == ["https://example.com/top.png"]
    messages = span_exporter.get_finished_spans()[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None
    assert [message["parts"] for message in messages] == [
        ({"type": "text", "content": "First"},),
        ({"type": "text", "content": "Reply"},),
        (
            {"type": "text", "content": "Second"},
            {
                "type": "uri",
                "modality": "image",
                "uri": "https://example.com/top.png",
            },
        ),
    ]


def test_team_message_list_without_user_message_drops_top_level_media(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """A Team list without a user message has nowhere to send top-level media."""
    team = Team(
        name="no-user-media-team",
        members=[Agent(name="member", model=MockModel(id="mock-model"))],
        model=MockModel(id="mock-model"),
    )
    _run_agent(
        team,
        input=[{"role": "system", "content": "System instruction"}],
        images=[Image(url="https://example.com/top.png")],
    )

    messages = span_exporter.get_finished_spans()[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None
    assert all(
        part["type"] == "text"
        for message in messages
        for part in message["parts"]
    )


def test_agent_message_dict_file_infers_mime_type_from_filename(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """A file mapping with only content and a filename gets its MIME type."""
    agent = Agent(name="pdf-dict-agent", model=MockModel(id="mock-model"))
    _run_agent(
        agent,
        input={
            "role": "user",
            "content": "Read",
            "files": [{"content": b"%PDF-1.4", "filename": "report.pdf"}],
        },
    )

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Read"},
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "application/pdf",
            "content": b"%PDF-1.4",
        },
    )


def test_agent_message_sequence_omitted_when_content_capture_disabled(
    instrument_agno,
    span_exporter,
) -> None:
    """Message sequence input is not recorded when content capture is disabled."""
    agent = Agent(
        name="no-capture-seq-agent", model=MockModel(id="mock-model")
    )
    _run_agent(
        agent,
        input=[
            Message(
                role="user",
                content="Describe",
                images=[Image(url="https://example.com/cat.png")],
            )
        ],
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in spans[0].attributes


@pytest.mark.parametrize("is_async", [False, True])
def test_agent_media_omitted_when_content_capture_disabled(
    instrument_agno,
    span_exporter,
    is_async: bool,
) -> None:
    """Media input reaches Agno untouched and is not recorded when content capture is disabled."""
    agent = Agent(name="no-capture-agent", model=MockModel(id="mock-model"))
    sent_urls: list[str] = []
    _run_agent(
        agent,
        is_async=is_async,
        sent_image_urls=sent_urls,
        input="Describe",
        images=[Image(url="https://example.com/cat.png")],
        files=[File(content=b"%PDF", mime_type="application/pdf")],
    )

    assert sent_urls == ["https://example.com/cat.png"]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in spans[0].attributes


def test_agent_agno3_file_id_external_and_media_reference(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Agno 3.x File(id=...), MediaReference, and File(external=...) map cleanly."""
    MediaReference = pytest.importorskip("agno.media.reference").MediaReference
    agent = Agent(name="agno3-media-agent", model=MockModel(id="mock-model"))

    _run_agent(
        agent,
        input="Agno 3 media",
        images=[
            Image(
                media_reference=MediaReference(
                    media_id="m1",
                    storage_key="k1",
                    storage_backend="s3",
                    url="https://s3.example.com/cat.png",
                    mime_type="image/png",
                )
            ),
            Image(
                media_reference=MediaReference(
                    media_id="m2", storage_key="k2", storage_backend="s3"
                )
            ),
        ],
        files=[
            File(id="file-abc123", mime_type="application/pdf"),
            File(external=object()),
            File(
                media_reference=MediaReference(
                    media_id="m3", storage_key="k3", storage_backend="s3"
                )
            ),
        ],
    )

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Agno 3 media"},
        {
            "type": "uri",
            "modality": "image",
            "mime_type": "image/png",
            "uri": "https://s3.example.com/cat.png",
        },
        {
            "type": "file",
            "modality": "document",
            "mime_type": "application/pdf",
            "file_id": "file-abc123",
        },
    )


def test_agent_run_error_preserves_media_input(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Failed Agent.run still records media inputs and sets error.type."""
    agent = Agent(name="err-media-agent", model=MockModel(id="mock-model"))

    with (
        patch.object(
            Agent, "initialize_agent", side_effect=RuntimeError("model boom")
        ),
        pytest.raises(RuntimeError, match="model boom"),
    ):
        agent.run(
            input="Fail with media",
            images=[Image(url="https://example.com/err.png")],
            files=[File(url="https://example.com/err.pdf")],
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert (
        spans[0].attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"
    )
    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Fail with media"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/err.png",
        },
        {
            "type": "uri",
            "modality": "document",
            "uri": "https://example.com/err.pdf",
        },
    )


@pytest.mark.parametrize("is_async", [False, True])
def test_team_run_captures_media_parts(
    instrument_agno_content_capture,
    span_exporter,
    is_async: bool,
) -> None:
    """Team.run and Team.arun capture attached media parts."""
    member = Agent(name="member", model=MockModel(id="mock-model"))
    team = Team(
        name="media-team", members=[member], model=MockModel(id="mock-model")
    )
    kwargs: dict[str, Any] = {
        "input": "Team describe",
        "images": [Image(url="https://example.com/team.png")],
        "files": [File(url="https://example.com/team.pdf")],
    }
    mock_output = ModelResponse(content="team ok")
    if is_async:
        with patch(
            "agno.models.base.Model.aresponse", return_value=mock_output
        ):
            asyncio.run(team.arun(**kwargs))
    else:
        with patch(
            "agno.models.base.Model.response", return_value=mock_output
        ):
            team.run(**kwargs)

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Team describe"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/team.png",
        },
        {
            "type": "uri",
            "modality": "document",
            "uri": "https://example.com/team.pdf",
        },
    )


@pytest.mark.parametrize("mode", ["sync", "async", "background"])
def test_workflow_captures_media_parts(
    instrument_agno_content_capture,
    span_exporter,
    mode: str,
) -> None:
    """Workflow.run, Workflow.arun, and background Workflow.arun capture media parts."""
    pytest.importorskip("fastapi")
    from agno.workflow.workflow import Workflow

    async def step(step_input: Any) -> str:
        return "done"

    workflow = Workflow(
        name="media-workflow",
        steps=[step] if mode == "background" else [],
        telemetry=False,
    )
    kwargs: dict[str, Any] = {
        "input": "Workflow describe",
        "images": [Image(url="https://example.com/wf.png")],
        "files": [File(content=b"hello", mime_type="text/plain")],
    }

    if mode == "sync":
        workflow.run(**kwargs)
    elif mode == "async":
        asyncio.run(workflow.arun(**kwargs))
    else:

        async def _run_bg() -> None:
            await workflow.arun(background=True, **kwargs)
            current = asyncio.current_task()
            pending = [t for t in asyncio.all_tasks() if t is not current]
            if pending:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=5.0,
                )

        asyncio.run(_run_bg())

    assert _input_parts(span_exporter) == (
        {"type": "text", "content": "Workflow describe"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/wf.png",
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "text/plain",
            "content": b"hello",
        },
    )


def test_background_workflow_agent_captures_media_parts(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Background Workflow.arun with a WorkflowAgent captures media parts."""
    import agno
    import packaging.version

    if packaging.version.parse(agno.__version__) < packaging.version.parse(
        "3.0.0"
    ):
        pytest.skip(
            "Agno < 3.0.0 execute_workflow_background does not await _aexecute_workflow_agent"
        )
    pytest.importorskip("fastapi")
    from agno.workflow.agent import WorkflowAgent
    from agno.workflow.workflow import Workflow

    workflow = Workflow(
        name="media-wf-agent",
        agent=WorkflowAgent(model=MockModel(id="mock-model")),
        telemetry=False,
    )

    async def _run_bg() -> None:
        with patch(
            "agno.models.base.Model.aresponse",
            return_value=ModelResponse(content="ok"),
        ):
            await workflow.arun(
                input="Workflow describe",
                images=[Image(url="https://example.com/wf.png")],
                background=True,
            )
            current = asyncio.current_task()
            pending = [t for t in asyncio.all_tasks() if t is not current]
            if pending:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=5.0,
                )

    asyncio.run(_run_bg())

    wf_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    ]
    assert len(wf_spans) == 1
    messages = wf_spans[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None and len(messages) == 1
    assert messages[0]["parts"] == (
        {"type": "text", "content": "Workflow describe"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/wf.png",
        },
    )


def test_workflow_message_input_with_attachments(
    instrument_agno_content_capture,
    span_exporter,
) -> None:
    """Workflow.run(input=Message(...), images=[...]) preserves workflow attachments."""
    from agno.workflow.workflow import Workflow

    def step(step_input: Any) -> str:
        return "done"

    workflow = Workflow(
        name="msg-wf-with-images",
        steps=[step],
        telemetry=False,
    )
    workflow.run(
        input=Message(role="user", content="Inspect"),
        images=[Image(url="https://example.com/wf_attach.png")],
    )

    wf_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    ]
    assert len(wf_spans) == 1
    messages = wf_spans[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert messages is not None and len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"] == (
        {"type": "text", "content": "Inspect"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/wf_attach.png",
        },
    )


def _workflow_input_messages(span_exporter: Any) -> Any:
    spans = [
        span
        for span in span_exporter.get_finished_spans()
        if span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == "invoke_workflow"
    ]
    assert len(spans) == 1
    return spans[0], spans[0].attributes.get(
        GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )


async def _wait_for_background_tasks() -> None:
    current = asyncio.current_task()
    pending = [t for t in asyncio.all_tasks() if t is not current]
    if pending:
        await asyncio.wait_for(
            asyncio.gather(*pending, return_exceptions=True), timeout=5.0
        )


def _mock_db_for_background_stream(workflow: Any) -> None:
    # Newer Agno versions need a database for background streaming.
    if getattr(workflow, "db", None) is None:
        workflow.db = MagicMock()
        if hasattr(workflow, "_has_async_db"):
            workflow._has_async_db = MagicMock(return_value=False)
        if hasattr(workflow, "read_or_create_session"):
            session = MagicMock()
            session.metadata = {}
            workflow.read_or_create_session = MagicMock(return_value=session)


@pytest.mark.parametrize("mode", ["sync", "async", "background"])
def test_workflow_message_input_combines_message_and_run_media(
    instrument_agno_content_capture,
    span_exporter,
    mode: str,
) -> None:
    """Media inside a Message input is recorded with the run's own media."""
    pytest.importorskip("fastapi")
    from agno.workflow.workflow import Workflow

    def step(step_input: Any) -> str:
        return "done"

    async def async_step(step_input: Any) -> str:
        return "done"

    # Agno 2.x cannot run an async step from Workflow.run.
    workflow = Workflow(
        name="msg-media-workflow",
        steps=[step if mode == "sync" else async_step],
        telemetry=False,
    )
    kwargs: dict[str, Any] = {
        "input": Message(
            role="user",
            content="Inspect",
            images=[Image(url="https://example.com/msg.png")],
            files=[File(content=b"%PDF-1.4", mime_type="application/pdf")],
        ),
        "images": [Image(url="https://example.com/run.png")],
    }
    if mode == "sync":
        workflow.run(**kwargs)
    elif mode == "async":
        asyncio.run(workflow.arun(**kwargs))
    else:

        async def _run_bg() -> None:
            await workflow.arun(background=True, **kwargs)
            await _wait_for_background_tasks()

        asyncio.run(_run_bg())

    _, messages = _workflow_input_messages(span_exporter)
    assert messages is not None and len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"] == (
        {"type": "text", "content": "Inspect"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/msg.png",
        },
        {
            "type": "uri",
            "modality": "image",
            "uri": "https://example.com/run.png",
        },
        {
            "type": "blob",
            "modality": "document",
            "mime_type": "application/pdf",
            "content": b"%PDF-1.4",
        },
    )


_WORKFLOW_MEDIA_PARTS = (
    {"type": "text", "content": "Workflow describe"},
    {
        "type": "uri",
        "modality": "image",
        "uri": "https://example.com/wf.png",
    },
)


def _run_workflow_media(mode: str) -> None:
    """Run a media workflow through one public run path, stream or failure."""
    from agno.workflow.workflow import Workflow

    failing = mode.endswith("error")

    def sync_step(step_input: Any):
        yield "chunk 1"
        yield "chunk 2"

    async def async_step(step_input: Any):
        yield "chunk 1"
        yield "chunk 2"

    # A custom executor's exception fails the run; a step list's is caught.
    def failing_executor(execution_input: Any):
        yield "chunk 1"
        raise RuntimeError("workflow step failed")

    async def afailing_executor(execution_input: Any):
        yield "chunk 1"
        raise RuntimeError("workflow step failed")

    if mode.startswith("stream"):
        steps: Any = failing_executor if failing else [sync_step]
    else:
        steps = afailing_executor if failing else [async_step]
    workflow = Workflow(name="media-path-workflow", steps=steps)
    kwargs: dict[str, Any] = {
        "input": "Workflow describe",
        "images": [Image(url="https://example.com/wf.png")],
        "stream": True,
    }

    if mode.startswith("stream"):
        stream = workflow.run(**kwargs)
        if mode == "stream_close":
            for _ in stream:
                break
            stream.close()
        else:
            for _ in stream:
                pass
        return

    async def _run() -> None:
        if mode.startswith("background"):
            _mock_db_for_background_stream(workflow)
            kwargs.update(background=True, websocket=AsyncMock())
        result = workflow.arun(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        if hasattr(result, "__aiter__"):
            async for _ in result:
                if mode == "astream_close":
                    break
            if mode == "astream_close":
                await result.aclose()
        await _wait_for_background_tasks()

    asyncio.run(_run())


_WORKFLOW_PATHS = [
    "stream",
    "astream",
    "background_stream",
    "stream_error",
    "astream_error",
    "background_error",
    "stream_close",
    "astream_close",
]


@pytest.mark.parametrize("mode", _WORKFLOW_PATHS)
def test_workflow_media_input_across_run_paths(
    instrument_agno_content_capture,
    span_exporter,
    mode: str,
) -> None:
    """Workflow media input is recorded on streams, failures and early closes."""
    pytest.importorskip("fastapi")
    try:
        _run_workflow_media(mode)
    except RuntimeError as error:
        assert mode.endswith("error"), error

    span, messages = _workflow_input_messages(span_exporter)
    assert messages is not None and len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"] == _WORKFLOW_MEDIA_PARTS
    if mode.endswith("error"):
        assert span.status.status_code == StatusCode.ERROR
        assert (
            span.attributes.get(ErrorAttributes.ERROR_TYPE) == "RuntimeError"
        )


@pytest.mark.parametrize("mode", _WORKFLOW_PATHS)
def test_workflow_media_input_omitted_when_content_capture_disabled(
    instrument_agno,
    span_exporter,
    mode: str,
) -> None:
    """No workflow input is recorded on any run path without content capture."""
    pytest.importorskip("fastapi")
    try:
        _run_workflow_media(mode)
    except RuntimeError as error:
        assert mode.endswith("error"), error

    _, messages = _workflow_input_messages(span_exporter)
    assert messages is None
