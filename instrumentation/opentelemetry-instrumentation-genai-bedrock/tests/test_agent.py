# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Amazon Bedrock Agent Runtime (invoke_agent and retrieve)."""

from __future__ import annotations

import base64
import gc
import json
import struct
import zlib
from collections.abc import AsyncIterator, Iterator
from contextlib import (
    AbstractContextManager,
    closing,
    contextmanager,
    nullcontext,
)
from typing import Any

import aiobotocore.session
import boto3
import pytest
import pytest_asyncio
from aiobotocore.awsrequest import AioAWSResponse
from aiobotocore.eventstream import AioEventStream
from aiobotocore.parsers import AioEventStreamJSONParser
from botocore.awsrequest import AWSResponse
from botocore.eventstream import EventStream
from botocore.exceptions import ClientError
from botocore.parsers import EventStreamJSONParser
from botocore.stub import Stubber

from opentelemetry import trace
from opentelemetry.instrumentation.genai.bedrock import BedrockInstrumentor
from opentelemetry.instrumentation.genai.bedrock.extractors import (
    extract_retrieve_response,
)
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.semconv._incubating.attributes import (
    aws_attributes,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import (
    server_attributes as ServerAttributes,
)
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import ContentCapturingMode


@pytest.fixture
def agent_client():
    return boto3.client("bedrock-agent-runtime", region_name="us-east-1")


@pytest_asyncio.fixture
async def async_agent_client():
    session = aiobotocore.session.get_session()
    async with session.create_client(
        "bedrock-agent-runtime", region_name="us-east-1"
    ) as client:
        yield client


def _encode_eventstream_header(name: str, value: str) -> bytes:
    name_bytes = name.encode("utf-8")
    value_bytes = value.encode("utf-8")
    # Header value type 7 is UTF-8 string in the AWS event stream wire format.
    return (
        struct.pack("!B", len(name_bytes))
        + name_bytes
        + struct.pack("!BH", 7, len(value_bytes))
        + value_bytes
    )


def _encode_eventstream_event(
    event_type: str, payload_dict: dict[str, Any]
) -> bytes:
    headers = (
        _encode_eventstream_header(":event-type", event_type)
        + _encode_eventstream_header(":content-type", "application/json")
        + _encode_eventstream_header(":message-type", "event")
    )
    payload = json.dumps(payload_dict).encode("utf-8")
    total_len = 12 + len(headers) + len(payload) + 4
    prelude = struct.pack("!II", total_len, len(headers))
    prelude_crc = struct.pack("!I", zlib.crc32(prelude) & 0xFFFFFFFF)
    body = prelude + prelude_crc + headers + payload
    message_crc = struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
    return body + message_crc


def _encode_eventstream_chunk(data: bytes) -> bytes:
    return _encode_eventstream_event(
        "chunk", {"bytes": base64.b64encode(data).decode("ascii")}
    )


class _RawEventStreamBody:
    """HTTP-body stand-in backing a real ``botocore.eventstream.EventStream``."""

    def __init__(
        self,
        frames: list[bytes],
        *,
        error: BaseException | None = None,
    ) -> None:
        self._frames = frames
        self._error = error
        self.frames_yielded = 0
        self.closed = False

    def stream(self) -> Iterator[bytes]:
        for frame in self._frames:
            self.frames_yielded += 1
            yield frame
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self.closed = True


class _AsyncRawEventStreamContent:
    def __init__(
        self,
        frames: list[bytes],
        *,
        error: BaseException | None = None,
    ) -> None:
        self._frames = frames
        self._error = error
        self.frames_yielded = 0

    async def iter_chunks(self) -> AsyncIterator[tuple[bytes, bool]]:
        for frame in self._frames:
            self.frames_yielded += 1
            yield frame, True
        if self._error is not None:
            raise self._error


class _AsyncRawEventStreamBody:
    """HTTP-body stand-in backing a real ``aiobotocore.eventstream.AioEventStream``."""

    def __init__(
        self,
        frames: list[bytes],
        *,
        error: BaseException | None = None,
    ) -> None:
        self.content = _AsyncRawEventStreamContent(frames, error=error)
        self.closed = False

    @property
    def frames_yielded(self) -> int:
        return self.content.frames_yielded

    def close(self) -> None:
        self.closed = True


@contextmanager
def _stub_agent_eventstream(
    client: Any,
    operation: str,
    session_id: str,
    chunks: list[bytes] | None = None,
    *,
    events: list[tuple[str, dict[str, Any]]] | None = None,
    error: BaseException | None = None,
    asynchronous: bool = False,
) -> Iterator[_RawEventStreamBody | _AsyncRawEventStreamBody]:
    """Intercept ``before-send`` with raw binary frames so SDK parsing runs."""
    if events is not None:
        frames = [
            _encode_eventstream_event(event_type, payload)
            for event_type, payload in events
        ]
    else:
        frames = [_encode_eventstream_chunk(chunk) for chunk in (chunks or [])]
    if operation == "RetrieveAndGenerateStream":
        headers = {
            "Content-Type": "application/vnd.amazon.eventstream",
            "x-amzn-bedrock-knowledge-base-session-id": session_id,
        }
    else:
        headers = {
            "Content-Type": "application/vnd.amazon.eventstream",
            "x-amzn-bedrock-agent-content-type": "application/json",
            "x-amz-bedrock-agent-session-id": session_id,
        }
    raw_body: _RawEventStreamBody | _AsyncRawEventStreamBody
    if asynchronous:
        raw_body = _AsyncRawEventStreamBody(frames, error=error)
        response_cls: type[AWSResponse | AioAWSResponse] = AioAWSResponse
    else:
        raw_body = _RawEventStreamBody(frames, error=error)
        response_cls = AWSResponse

    def _respond(request: Any, **_kwargs: Any) -> AWSResponse | AioAWSResponse:
        return response_cls(request.url, 200, headers, raw_body)

    event_name = f"before-send.bedrock-agent-runtime.{operation}"
    client.meta.events.register(event_name, _respond)
    try:
        yield raw_body
    finally:
        client.meta.events.unregister(event_name, _respond)


def _caller_error(raises: bool) -> AbstractContextManager[object]:
    if raises:
        return pytest.raises(RuntimeError, match="caller error")
    return nullcontext()


def _assert_abandoned(span_exporter: Any) -> None:
    assert not trace.get_current_span().get_span_context().is_valid
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "_OTHER"


# --- Sync invoke_agent tests ---


def test_invoke_agent_sync_with_content(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-123",
        [b"Hello ", b"from agent!"],
    ):
        response = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-123",
            inputText="Hi",
        )
        assert isinstance(response["completion"], EventStream)
        chunks = list(response["completion"])
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_ID) == "agent-12345"
    )
    assert GenAIAttributes.GEN_AI_AGENT_VERSION not in span.attributes
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-123"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    assert (
        span.attributes.get(ServerAttributes.SERVER_ADDRESS)
        == "bedrock-agent-runtime.us-east-1.amazonaws.com"
    )

    # Content capture enabled
    input_msgs = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert input_msgs[0]["parts"][0]["content"] == "Hi"

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert output_msgs[0]["parts"][0]["content"] == "Hello from agent!"


def test_invoke_agent_sync_no_content(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-456",
        [b"Secret answer"],
    ):
        response = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-456",
            inputText="Secret question",
        )
        stream = response["completion"]
        assert isinstance(stream, EventStream)
        list(stream)

    assert stream._self_accumulated_text == []

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_ID) == "agent-12345"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True


def test_invoke_agent_sync_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_client_error(
        "invoke_agent",
        service_error_code="ResourceNotFoundException",
        service_message="Agent not found",
        expected_params={
            "agentId": "agent-missing",
            "agentAliasId": "alias-12345",
            "sessionId": "session-123",
            "inputText": "Hi",
        },
    )

    with stubber:
        with pytest.raises(ClientError):
            agent_client.invoke_agent(
                agentId="agent-missing",
                agentAliasId="alias-12345",
                sessionId="session-123",
                inputText="Hi",
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ResourceNotFoundException",
        "botocore.errorfactory.ResourceNotFoundException",
    )


def test_invoke_agent_sync_stream_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-123",
        [b"part 1"],
        error=ConnectionError("Stream broke"),
    ):
        response = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-123",
            inputText="Hi",
        )
        assert isinstance(response["completion"], EventStream)
        with pytest.raises(ConnectionError, match="Stream broke"):
            list(response["completion"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


def test_invoke_agent_sync_caller_error_during_stream(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-123",
        [b"part 1", b"part 2"],
    ) as raw_body:
        response = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-123",
            inputText="Hi",
        )
        assert isinstance(response["completion"], EventStream)
        with pytest.raises(RuntimeError, match="caller error"):
            with closing(response["completion"]) as stream:
                for _ in stream:
                    raise RuntimeError("caller error")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


def test_invoke_agent_sync_early_close(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-early-close",
        [b"part 1", b"part 2"],
    ) as raw_body:
        response = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-early-close",
            inputText="Hi",
        )
        stream = response["completion"]
        assert isinstance(stream, EventStream)
        first = next(iter(stream))
        assert first == {"chunk": {"bytes": b"part 1"}}
        assert raw_body.frames_yielded == 1
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    assert raw_body.closed
    assert raw_body.frames_yielded == 1
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "part 1"


@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
def test_invoke_agent_sync_dropped_without_close(
    caller_raises: bool,
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeAgent",
        "session-dropped",
        [b"part 1", b"part 2"],
    ):
        stream = agent_client.invoke_agent(
            agentId="agent-12345",
            agentAliasId="alias-12345",
            sessionId="session-dropped",
            inputText="Hi",
        )["completion"]
        with _caller_error(caller_raises):
            for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


# --- Sync invoke_inline_agent tests ---


def test_invoke_inline_agent_sync_with_content(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-inline-123",
        [b"Hello from ", b"inline agent!"],
    ):
        response = agent_client.invoke_inline_agent(
            foundationModel="arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-haiku-20241022-v1:0",
            instruction="You are a helpful inline assistant for testing OpenTelemetry.",
            sessionId="session-inline-123",
            inputText="Hi",
            agentName="test-inline-agent",
            guardrailConfiguration={
                "guardrailIdentifier": "gr-inline-1",
                "guardrailVersion": "1",
            },
            knowledgeBases=[
                {
                    "knowledgeBaseId": "kb-inline-1",
                    "description": "Test KB description",
                },
            ],
            actionGroups=[
                {
                    "actionGroupName": "CodeInterpreter",
                    "parentActionGroupSignature": "AMAZON.CodeInterpreter",
                },
                {
                    "actionGroupName": "CustomTools",
                    "functionSchema": {
                        "functions": [
                            {
                                "name": "get_weather",
                                "description": "Get weather for a city",
                                "parameters": {
                                    "city": {"type": "string"},
                                },
                            }
                        ]
                    },
                },
            ],
        )
        assert isinstance(response["completion"], EventStream)
        chunks = list(response["completion"])
        assert len(chunks) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "invoke_agent test-inline-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "anthropic.claude-3-5-haiku-20241022-v1:0"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "test-inline-agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-inline-123"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_GUARDRAIL_ID)
        == "gr-inline-1"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-inline-1"
    )
    assert (
        span.attributes.get(ServerAttributes.SERVER_ADDRESS)
        == "bedrock-agent-runtime.us-east-1.amazonaws.com"
    )

    # Content capture enabled
    sys_instruction = span.attributes.get(
        GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
    )
    assert len(sys_instruction) == 1
    assert (
        sys_instruction[0]["content"]
        == "You are a helpful inline assistant for testing OpenTelemetry."
    )
    assert sys_instruction[0]["type"] == "text"
    input_msgs = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert input_msgs[0]["parts"][0]["content"] == "Hi"

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert output_msgs[0]["parts"][0]["content"] == "Hello from inline agent!"

    tools = span.attributes.get(GenAIAttributes.GEN_AI_TOOL_DEFINITIONS)
    assert len(tools) == 2
    assert tools[0]["name"] == "CodeInterpreter"
    assert tools[0]["type"] == "AMAZON.CodeInterpreter"
    assert tools[1]["name"] == "get_weather"
    assert tools[1]["parameters"] == {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
        },
    }


def test_invoke_inline_agent_sync_no_content(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-inline-no-content",
        [b"Secret answer"],
    ):
        response = agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Secret instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="session-inline-no-content",
            inputText="Secret prompt",
        )
        assert isinstance(response["completion"], EventStream)
        list(response["completion"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "invoke_agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "amazon.nova-micro-v1:0"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-inline-no-content"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_invoke_inline_agent_sync_error(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_client_error(
        "invoke_inline_agent",
        service_error_code="ValidationException",
        service_message="Invalid request",
    )

    with stubber:
        with pytest.raises(ClientError):
            agent_client.invoke_inline_agent(
                foundationModel="amazon.nova-micro-v1:0",
                instruction=(
                    "Test instruction for testing OpenTelemetry inline agent."
                ),
                sessionId="session-err",
                inputText="Hi",
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )


def test_invoke_inline_agent_sync_stream_error(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-err",
        [],
        error=ConnectionError("connection lost"),
    ):
        response = agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="session-err",
            inputText="Hi",
        )
        assert isinstance(response["completion"], EventStream)
        with pytest.raises(ConnectionError, match="connection lost"):
            list(response["completion"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


def test_invoke_inline_agent_sync_caller_error_during_stream(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-caller-err",
        [b"chunk 1"],
    ) as raw_body:
        response = agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="session-caller-err",
            inputText="Hi",
        )
        assert isinstance(response["completion"], EventStream)
        with pytest.raises(RuntimeError, match="caller error"):
            with closing(response["completion"]) as stream:
                for _ in stream:
                    raise RuntimeError("caller error")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


def test_invoke_inline_agent_sync_early_close(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-inline-early-close",
        [b"part 1", b"part 2"],
    ) as raw_body:
        response = agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="session-inline-early-close",
            inputText="Hi",
        )
        stream = response["completion"]
        assert isinstance(stream, EventStream)
        first = next(iter(stream))
        assert first == {"chunk": {"bytes": b"part 1"}}
        assert raw_body.frames_yielded == 1
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    assert raw_body.closed
    assert raw_body.frames_yielded == 1
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "part 1"


@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
def test_invoke_inline_agent_sync_dropped_without_close(
    caller_raises: bool,
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-inline-dropped",
        [b"part 1", b"part 2"],
    ):
        stream = agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="session-inline-dropped",
            inputText="Hi",
        )["completion"]
        with _caller_error(caller_raises):
            for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


def test_invoke_inline_agent_sync_call_between_reads_is_not_nested(
    agent_client,
    instrument_with_content,
    span_exporter,
    tracer_provider,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with _stub_agent_eventstream(
        agent_client,
        "InvokeInlineAgent",
        "session-inline-nested",
        [b"chunk 1"],
    ):
        with handler.workflow(
            "outer-workflow", conversation_id="outer-session"
        ):
            response = agent_client.invoke_inline_agent(
                foundationModel="amazon.nova-micro-v1:0",
                instruction=(
                    "Test instruction for testing OpenTelemetry inline agent."
                ),
                sessionId="session-inline-nested",
                inputText="Hi",
            )
            assert isinstance(response["completion"], EventStream)
            for _ in response["completion"]:
                with handler.inference(provider="aws.bedrock"):
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    nested_span, agent_span, workflow_span = spans

    assert nested_span.name == "chat"
    assert (
        nested_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "outer-session"
    )
    assert nested_span.parent.span_id == workflow_span.context.span_id

    assert agent_span.name == "invoke_agent"
    assert (
        agent_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-inline-nested"
    )
    assert agent_span.parent.span_id == workflow_span.context.span_id

    assert workflow_span.name == "invoke_workflow outer-workflow"
    assert (
        workflow_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "outer-session"
    )


# --- Sync retrieve tests ---


def test_retrieve_sync_with_content(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve",
        service_response={
            "retrievalResults": [
                {
                    "content": {"text": "Document 1 content"},
                    "location": {
                        "type": "S3",
                        "s3Location": {"uri": "s3://my-bucket/doc1.txt"},
                    },
                    "score": 0.95,
                    "metadata": {"author": "Alice"},
                },
                {
                    "content": {"text": "Document 2 content"},
                    "location": {
                        "type": "WEB",
                        "webLocation": {"url": "https://example.com/doc2"},
                    },
                    "score": 0.85,
                },
            ],
        },
        expected_params={
            "knowledgeBaseId": "kb-12345678",
            "retrievalQuery": {"text": "What is OpenTelemetry?"},
            "retrievalConfiguration": {
                "vectorSearchConfiguration": {"numberOfResults": 2},
            },
        },
    )

    with stubber:
        response = agent_client.retrieve(
            knowledgeBaseId="kb-12345678",
            retrievalQuery={"text": "What is OpenTelemetry?"},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": 2},
            },
        )
        assert len(response["retrievalResults"]) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.RETRIEVAL.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_DATA_SOURCE_ID)
        == "kb-12345678"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-12345678"
    )
    top_k = span.attributes.get("gen_ai.retrieval.top_k")
    assert isinstance(top_k, int)
    assert top_k == 2
    assert (
        span.attributes.get(ServerAttributes.SERVER_ADDRESS)
        == "bedrock-agent-runtime.us-east-1.amazonaws.com"
    )

    # Content capture
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_RETRIEVAL_QUERY_TEXT)
        == "What is OpenTelemetry?"
    )
    docs = span.attributes.get(GenAIAttributes.GEN_AI_RETRIEVAL_DOCUMENTS)
    assert len(docs) == 2
    assert docs[0]["id"] == "s3://my-bucket/doc1.txt"
    assert isinstance(docs[0]["score"], float)
    assert docs[0]["score"] == 0.95
    assert docs[1]["id"] == "https://example.com/doc2"
    assert docs[1]["score"] == 0.85


def test_extract_retrieve_response_document_ids(
    tracer_provider,
    span_exporter,
    monkeypatch,
) -> None:
    """Document id resolution across response shapes.

    Driven through the extractor rather than a stubbed client: ``documentId``
    and newer location types are absent from the oldest supported botocore
    service model, so ``Stubber`` would reject them.
    """
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    invocation = handler.retrieval(
        provider=GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value,
        data_source_id="kb-12345678",
    )

    extract_retrieve_response(
        {
            "retrievalResults": [
                {
                    "content": {"text": "Document 1 content"},
                    "documentId": "doc-1",
                    "location": {
                        "type": "S3",
                        "s3Location": {"uri": "s3://my-bucket/doc1.txt"},
                    },
                },
                {
                    "content": {"text": "Document 2 content"},
                    "location": {
                        "type": "GOOGLE_DRIVE",
                        "googleDriveLocation": {
                            "url": "https://drive.google.com/doc2"
                        },
                    },
                },
                {
                    "content": {"text": "Document 3 content"},
                    "location": {
                        "type": "SQL",
                        "sqlLocation": {"query": "SELECT 1"},
                    },
                },
            ]
        },
        invocation,
        capture_content=True,
    )
    invocation.stop()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    docs = spans[0].attributes.get(GenAIAttributes.GEN_AI_RETRIEVAL_DOCUMENTS)
    assert len(docs) == 2
    # documentId wins over the location locator.
    assert docs[0]["id"] == "doc-1"
    # No documentId: fall back to the location locator.
    assert docs[1]["id"] == "https://drive.google.com/doc2"


def test_retrieve_sync_no_content(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve",
        service_response={
            "retrievalResults": [
                {
                    "content": {"text": "Document 1 content"},
                    "score": 0.9,
                }
            ],
        },
        expected_params={
            "knowledgeBaseId": "kb-12345678",
            "retrievalQuery": {"text": "Confidential query"},
        },
    )

    with stubber:
        agent_client.retrieve(
            knowledgeBaseId="kb-12345678",
            retrievalQuery={"text": "Confidential query"},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert GenAIAttributes.GEN_AI_RETRIEVAL_QUERY_TEXT not in span.attributes
    assert GenAIAttributes.GEN_AI_RETRIEVAL_DOCUMENTS not in span.attributes
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_DATA_SOURCE_ID)
        == "kb-12345678"
    )


def test_retrieve_sync_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_client_error(
        "retrieve",
        service_error_code="ResourceNotFoundException",
        service_message="Knowledge base not found",
        expected_params={
            "knowledgeBaseId": "kb-missing123",
            "retrievalQuery": {"text": "Test"},
        },
    )

    with stubber:
        with pytest.raises(ClientError):
            agent_client.retrieve(
                knowledgeBaseId="kb-missing123",
                retrievalQuery={"text": "Test"},
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ResourceNotFoundException",
        "botocore.errorfactory.ResourceNotFoundException",
    )


def _assert_agent_streaming_metrics(
    metric_reader: InMemoryMetricReader,
) -> None:
    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metrics = [
        metric
        for resource_metric in metrics_data.resource_metrics
        for scope_metric in resource_metric.scope_metrics
        for metric in scope_metric.metrics
    ]
    metric_names = {metric.name for metric in metrics}
    duration_metrics = [
        metric
        for metric in metrics
        if metric.name == "gen_ai.client.invoke_agent.duration"
    ]
    assert duration_metrics
    for duration_metric in duration_metrics:
        assert duration_metric.data.data_points
        for point in duration_metric.data.data_points:
            assert GenAIAttributes.GEN_AI_REQUEST_STREAM not in (
                point.attributes or {}
            )
    assert "gen_ai.client.operation.time_to_first_chunk" not in metric_names
    assert "gen_ai.client.operation.time_per_output_chunk" not in metric_names


# --- Async invoke_agent and retrieve tests ---


@pytest.mark.asyncio
async def test_async_invoke_agent_with_content(
    async_agent_client,
    instrument_with_content,
    span_exporter,
    metric_reader,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-123",
        [b"Async ", b"agent response"],
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_agent(
            agentId="async-agent-1",
            agentAliasId="async-alias-1",
            sessionId="async-session-123",
            inputText="Hello async agent",
        )
        assert isinstance(response["completion"], AioEventStream)
        collected = [chunk async for chunk in response["completion"]]

    assert len(collected) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_ID) == "async-agent-1"
    )
    assert GenAIAttributes.GEN_AI_AGENT_VERSION not in span.attributes
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-session-123"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    assert (
        span.attributes.get(ServerAttributes.SERVER_ADDRESS)
        == "bedrock-agent-runtime.us-east-1.amazonaws.com"
    )

    input_msgs = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert input_msgs[0]["parts"][0]["content"] == "Hello async agent"

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert output_msgs[0]["parts"][0]["content"] == "Async agent response"

    _assert_agent_streaming_metrics(metric_reader)


@pytest.mark.asyncio
async def test_async_invoke_agent_no_content(
    async_agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-123",
        [b"Async agent response"],
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_agent(
            agentId="async-agent-1",
            agentAliasId="async-alias-1",
            sessionId="async-session-123",
            inputText="Hello async agent",
        )
        stream = response["completion"]
        assert isinstance(stream, AioEventStream)
        async for _ in stream:
            pass

    assert stream._self_accumulated_text == []

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_ID) == "async-agent-1"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_async_invoke_agent_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_client_error(
        "invoke_agent",
        service_error_code="ResourceNotFoundException",
        service_message="Agent not found",
        http_status_code=404,
    )

    with stubber:
        with pytest.raises(ClientError):
            await async_agent_client.invoke_agent(
                agentId="async-agent-1",
                agentAliasId="async-alias-1",
                sessionId="async-session-123",
                inputText="Hello async agent",
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ResourceNotFoundException",
        "botocore.errorfactory.ResourceNotFoundException",
    )


@pytest.mark.asyncio
async def test_async_invoke_agent_stream_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-123",
        [b"Async part 1"],
        error=ConnectionError("Async stream disconnected"),
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_agent(
            agentId="async-agent-1",
            agentAliasId="async-alias-1",
            sessionId="async-session-123",
            inputText="Hello async agent",
        )
        assert isinstance(response["completion"], AioEventStream)
        with pytest.raises(ConnectionError, match="Async stream disconnected"):
            async for _ in response["completion"]:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


@pytest.mark.asyncio
async def test_async_invoke_agent_caller_error_during_stream(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-123",
        [b"part 1", b"part 2"],
        asynchronous=True,
    ) as raw_body:
        response = await async_agent_client.invoke_agent(
            agentId="async-agent-1",
            agentAliasId="async-alias-1",
            sessionId="async-session-123",
            inputText="Hello async agent",
        )
        assert isinstance(response["completion"], AioEventStream)
        with pytest.raises(RuntimeError, match="caller error"):
            with closing(response["completion"]) as stream:
                async for _ in stream:
                    raise RuntimeError("caller error")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio
async def test_async_invoke_agent_early_close(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-early-close",
        [b"part 1", b"part 2"],
        asynchronous=True,
    ) as raw_body:
        response = await async_agent_client.invoke_agent(
            agentId="async-agent-1",
            agentAliasId="async-alias-1",
            sessionId="async-session-early-close",
            inputText="Hello async agent",
        )
        stream = response["completion"]
        assert isinstance(stream, AioEventStream)
        first = await anext(aiter(stream))
        assert first == {"chunk": {"bytes": b"part 1"}}
        assert raw_body.frames_yielded == 1
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    assert raw_body.closed
    assert raw_body.frames_yielded == 1
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "part 1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
async def test_async_invoke_agent_dropped_without_close(
    caller_raises: bool,
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeAgent",
        "async-session-dropped",
        [b"part 1", b"part 2"],
        asynchronous=True,
    ):
        stream = (
            await async_agent_client.invoke_agent(
                agentId="agent-12345",
                agentAliasId="alias-12345",
                sessionId="async-session-dropped",
                inputText="Hi",
            )
        )["completion"]
        with _caller_error(caller_raises):
            async for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_with_content(
    async_agent_client,
    instrument_with_content,
    span_exporter,
    metric_reader,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-inline-123",
        [b"Async hello ", b"from inline agent!"],
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_inline_agent(
            foundationModel="anthropic.claude-3-5-haiku-20241022-v1:0",
            instruction=(
                "You are a helpful async inline assistant for testing"
                " OpenTelemetry."
            ),
            sessionId="async-session-inline-123",
            inputText="Hi async",
            agentName="async-inline-agent",
            guardrailConfiguration={
                "guardrailIdentifier": "gr-async-1",
                "guardrailVersion": "1",
            },
            knowledgeBases=[
                {
                    "knowledgeBaseId": "kb-async-1",
                    "description": "Async KB description",
                }
            ],
            actionGroups=[
                {
                    "actionGroupName": "CodeInterpreter",
                    "parentActionGroupSignature": "AMAZON.CodeInterpreter",
                },
                {
                    "actionGroupName": "CustomTools",
                    "functionSchema": {
                        "functions": [
                            {
                                "name": "get_weather",
                                "description": "Get weather for a city",
                                "parameters": {
                                    "city": {"type": "string"},
                                },
                            }
                        ]
                    },
                },
            ],
        )
        assert isinstance(response["completion"], AioEventStream)
        collected = [chunk async for chunk in response["completion"]]
        assert len(collected) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "invoke_agent async-inline-agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "anthropic.claude-3-5-haiku-20241022-v1:0"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_AGENT_NAME)
        == "async-inline-agent"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-session-inline-123"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_GUARDRAIL_ID)
        == "gr-async-1"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-async-1"
    )
    assert (
        span.attributes.get(ServerAttributes.SERVER_ADDRESS)
        == "bedrock-agent-runtime.us-east-1.amazonaws.com"
    )

    # Content capture enabled
    sys_instruction = span.attributes.get(
        GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
    )
    assert len(sys_instruction) == 1
    assert (
        sys_instruction[0]["content"]
        == "You are a helpful async inline assistant for testing OpenTelemetry."
    )
    assert sys_instruction[0]["type"] == "text"
    input_msgs = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert input_msgs[0]["parts"][0]["content"] == "Hi async"

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert (
        output_msgs[0]["parts"][0]["content"]
        == "Async hello from inline agent!"
    )

    tools = span.attributes.get(GenAIAttributes.GEN_AI_TOOL_DEFINITIONS)
    assert len(tools) == 2
    assert tools[0]["name"] == "CodeInterpreter"
    assert tools[0]["type"] == "AMAZON.CodeInterpreter"
    assert tools[1]["name"] == "get_weather"
    assert tools[1]["parameters"] == {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
        },
    }

    _assert_agent_streaming_metrics(metric_reader)


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_no_content(
    async_agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-inline-no-content",
        [b"Secret async answer"],
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Secret instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="async-session-inline-no-content",
            inputText="Secret prompt",
        )
        assert isinstance(response["completion"], AioEventStream)
        async for _ in response["completion"]:
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "invoke_agent"
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "amazon.nova-micro-v1:0"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-session-inline-no-content"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_error(
    async_agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_client_error(
        "invoke_inline_agent",
        service_error_code="ValidationException",
        service_message="Invalid request",
    )

    with stubber:
        with pytest.raises(ClientError):
            await async_agent_client.invoke_inline_agent(
                foundationModel="amazon.nova-micro-v1:0",
                instruction=(
                    "Test instruction for testing OpenTelemetry inline agent."
                ),
                sessionId="async-session-err",
                inputText="Hi",
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_stream_error(
    async_agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-err",
        [b"chunk 1"],
        error=ConnectionError("Async stream disconnected"),
        asynchronous=True,
    ):
        response = await async_agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="async-session-err",
            inputText="Hi",
        )
        assert isinstance(response["completion"], AioEventStream)
        with pytest.raises(ConnectionError, match="Async stream disconnected"):
            async for _ in response["completion"]:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_caller_error_during_stream(
    async_agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-caller-err",
        [b"chunk 1"],
        asynchronous=True,
    ) as raw_body:
        response = await async_agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="async-session-caller-err",
            inputText="Hi",
        )
        assert isinstance(response["completion"], AioEventStream)
        with pytest.raises(RuntimeError, match="caller error"):
            with closing(response["completion"]) as stream:
                async for _ in stream:
                    raise RuntimeError("caller error")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_early_close(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-inline-early-close",
        [b"part 1", b"part 2"],
        asynchronous=True,
    ) as raw_body:
        response = await async_agent_client.invoke_inline_agent(
            foundationModel="amazon.nova-micro-v1:0",
            instruction=(
                "Test instruction for testing OpenTelemetry inline agent."
            ),
            sessionId="async-session-inline-early-close",
            inputText="Hi",
        )
        stream = response["completion"]
        assert isinstance(stream, AioEventStream)
        first = await anext(aiter(stream))
        assert first == {"chunk": {"bytes": b"part 1"}}
        assert raw_body.frames_yielded == 1
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    assert raw_body.closed
    assert raw_body.frames_yielded == 1
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM) is True
    assert isinstance(
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STREAM), bool
    )
    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["parts"][0]["content"] == "part 1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
async def test_async_invoke_inline_agent_dropped_without_close(
    caller_raises: bool,
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-inline-dropped",
        [b"part 1", b"part 2"],
        asynchronous=True,
    ):
        stream = (
            await async_agent_client.invoke_inline_agent(
                foundationModel="amazon.nova-micro-v1:0",
                instruction=(
                    "Test instruction for testing OpenTelemetry inline agent."
                ),
                sessionId="async-session-inline-dropped",
                inputText="Hi",
            )
        )["completion"]
        with _caller_error(caller_raises):
            async for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


@pytest.mark.asyncio
async def test_async_invoke_inline_agent_call_between_reads_is_not_nested(
    async_agent_client,
    instrument_with_content,
    span_exporter,
    tracer_provider,
) -> None:
    handler = TelemetryHandler(tracer_provider=tracer_provider)
    with _stub_agent_eventstream(
        async_agent_client,
        "InvokeInlineAgent",
        "async-session-inline-nested",
        [b"chunk 1"],
        asynchronous=True,
    ):
        with handler.workflow(
            "outer-async-workflow", conversation_id="outer-async-session"
        ):
            response = await async_agent_client.invoke_inline_agent(
                foundationModel="amazon.nova-micro-v1:0",
                instruction=(
                    "Test instruction for testing OpenTelemetry inline agent."
                ),
                sessionId="async-session-inline-nested",
                inputText="Hi async",
            )
            assert isinstance(response["completion"], AioEventStream)
            async for _ in response["completion"]:
                with handler.inference(provider="aws.bedrock"):
                    pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    nested_span, agent_span, workflow_span = spans

    assert nested_span.name == "chat"
    assert (
        nested_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "outer-async-session"
    )
    assert nested_span.parent.span_id == workflow_span.context.span_id

    assert agent_span.name == "invoke_agent"
    assert (
        agent_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-session-inline-nested"
    )
    assert agent_span.parent.span_id == workflow_span.context.span_id

    assert workflow_span.name == "invoke_workflow outer-async-workflow"
    assert (
        workflow_span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "outer-async-session"
    )


@pytest.mark.asyncio
async def test_async_retrieve_with_content(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_response(
        "retrieve",
        service_response={
            "retrievalResults": [
                {
                    "content": {"text": "Async doc content"},
                    "score": 0.98,
                    "location": {
                        "type": "S3",
                        "s3Location": {"uri": "s3://my-bucket/async.txt"},
                    },
                }
            ]
        },
        expected_params={
            "knowledgeBaseId": "async-kb-12345",
            "retrievalQuery": {"text": "Async retrieval query"},
            "retrievalConfiguration": {
                "vectorSearchConfiguration": {"numberOfResults": 1},
            },
        },
    )

    with stubber:
        response = await async_agent_client.retrieve(
            knowledgeBaseId="async-kb-12345",
            retrievalQuery={"text": "Async retrieval query"},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": 1},
            },
        )

    assert len(response["retrievalResults"]) == 1

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.RETRIEVAL.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_DATA_SOURCE_ID)
        == "async-kb-12345"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "async-kb-12345"
    )
    assert span.attributes.get("gen_ai.retrieval.top_k") == 1
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_RETRIEVAL_QUERY_TEXT)
        == "Async retrieval query"
    )
    docs = span.attributes.get(GenAIAttributes.GEN_AI_RETRIEVAL_DOCUMENTS)
    assert len(docs) == 1
    assert docs[0]["id"] == "s3://my-bucket/async.txt"
    assert docs[0]["score"] == 0.98


@pytest.mark.asyncio
async def test_async_retrieve_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_client_error(
        "retrieve",
        service_error_code="ValidationException",
        service_message="Invalid KB ID",
        http_status_code=400,
    )

    with stubber:
        with pytest.raises(ClientError):
            await async_agent_client.retrieve(
                knowledgeBaseId="invalid-kb-12345",
                retrievalQuery={"text": "Query"},
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )


def test_retrieve_and_generate_sync_with_content(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Paris is the capital."},
            "sessionId": "session-rag-1",
            "guardrailAction": "NONE",
        },
        expected_params={
            "input": {"text": "What is the capital of France?"},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {"numberOfResults": 3}
                    },
                    "generationConfiguration": {
                        "guardrailConfiguration": {
                            "guardrailId": "gr-456",
                            "guardrailVersion": "1",
                        },
                        "inferenceConfig": {
                            "textInferenceConfig": {
                                "temperature": 0.5,
                                "topP": 0.9,
                                "maxTokens": 100,
                                "stopSequences": ["STOP"],
                            }
                        },
                        "additionalModelRequestFields": {
                            "seed": 42,
                            "topK": 250,
                        },
                    },
                },
            },
            "sessionId": "session-rag-1",
        },
    )

    with stubber:
        response = agent_client.retrieve_and_generate(
            input={"text": "What is the capital of France?"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {"numberOfResults": 3}
                    },
                    "generationConfiguration": {
                        "guardrailConfiguration": {
                            "guardrailId": "gr-456",
                            "guardrailVersion": "1",
                        },
                        "inferenceConfig": {
                            "textInferenceConfig": {
                                "temperature": 0.5,
                                "topP": 0.9,
                                "maxTokens": 100,
                                "stopSequences": ["STOP"],
                            }
                        },
                        "additionalModelRequestFields": {
                            "seed": 42,
                            "topK": 250,
                        },
                    },
                },
            },
            sessionId="session-rag-1",
        )
        assert response["output"]["text"] == "Paris is the capital."

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.AWS_BEDROCK.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "anthropic.claude-3-sonnet-20240229-v1:0"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-123"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_GUARDRAIL_ID)
        == "gr-456"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-rag-1"
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K) == 250
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE) == 0.5
    )
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_P) == 0.9
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS) == 100
    )
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES
    ) == ("STOP",)
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_SEED) == 42
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("stop",)

    input_msgs = span.attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES)
    assert len(input_msgs) == 1
    assert input_msgs[0]["role"] == "user"
    assert (
        input_msgs[0]["parts"][0]["content"]
        == "What is the capital of France?"
    )

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert output_msgs[0]["parts"][0]["content"] == "Paris is the capital."
    assert output_msgs[0]["finish_reason"] == "stop"


def test_retrieve_and_generate_sync_no_content(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Secret answer"},
            "sessionId": "session-rag-2",
        },
        expected_params={
            "input": {"text": "Secret query"},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                },
            },
        },
    )

    with stubber:
        agent_client.retrieve_and_generate(
            input={"text": "Secret query"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                },
            },
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-rag-2"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-123"
    )


def test_retrieve_and_generate_vector_search_does_not_set_top_k(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Answer"},
            "sessionId": "session-rag-no-topk",
        },
        expected_params={
            "input": {"text": "Query"},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {"numberOfResults": 5}
                    },
                },
            },
        },
    )

    with stubber:
        agent_client.retrieve_and_generate(
            input={"text": "Query"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {"numberOfResults": 5}
                    },
                },
            },
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert GenAIAttributes.GEN_AI_REQUEST_TOP_K not in span.attributes


def test_retrieve_and_generate_additional_fields_snake_case_top_k(
    agent_client,
    instrument_no_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Answer"},
            "sessionId": "session-rag-topk-snake",
        },
        expected_params={
            "input": {"text": "Query"},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "generationConfiguration": {
                        "additionalModelRequestFields": {"top_k": 40},
                    },
                },
            },
        },
    )

    with stubber:
        agent_client.retrieve_and_generate(
            input={"text": "Query"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    "generationConfiguration": {
                        "additionalModelRequestFields": {"top_k": 40},
                    },
                },
            },
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_TOP_K) == 40


def test_retrieve_and_generate_sync_guardrail_intervened(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Content filtered by guardrail."},
            "sessionId": "resp-session-99",
            "guardrailAction": "INTERVENED",
        },
        expected_params={
            "input": {"text": "Unsafe query"},
            "retrieveAndGenerateConfiguration": {
                "type": "EXTERNAL_SOURCES",
                "externalSourcesConfiguration": {
                    "modelArn": "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-5-sonnet-20241022-v2:0",
                    "sources": [
                        {
                            "sourceType": "S3",
                            "s3Location": {"uri": "s3://bucket/doc.pdf"},
                        }
                    ],
                },
            },
        },
    )

    with stubber:
        agent_client.retrieve_and_generate(
            input={"text": "Unsafe query"},
            retrieveAndGenerateConfiguration={
                "type": "EXTERNAL_SOURCES",
                "externalSourcesConfiguration": {
                    "modelArn": "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-5-sonnet-20241022-v2:0",
                    "sources": [
                        {
                            "sourceType": "S3",
                            "s3Location": {"uri": "s3://bucket/doc.pdf"},
                        }
                    ],
                },
            },
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "resp-session-99"
    )
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("content_filter",)


def test_retrieve_and_generate_sync_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(agent_client)
    stubber.add_client_error(
        "retrieve_and_generate",
        service_error_code="ValidationException",
        service_message="Invalid configuration",
        http_status_code=400,
    )

    with stubber:
        with pytest.raises(ClientError):
            agent_client.retrieve_and_generate(
                input={"text": "Query"},
                retrieveAndGenerateConfiguration={
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": "invalid-kb",
                        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
                    },
                },
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ValidationException",
        "botocore.errorfactory.ValidationException",
    )


def test_retrieve_and_generate_stream_sync_with_content(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "RetrieveAndGenerateStream",
        "session-stream-1",
        events=[
            ("output", {"text": "Hello "}),
            ("output", {"text": "RAG stream!"}),
        ],
    ):
        response = agent_client.retrieve_and_generate_stream(
            input={"text": "Stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-stream-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], EventStream)
        assert len(span_exporter.get_finished_spans()) == 0
        events = list(response["stream"])
        assert len(events) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "amazon.nova-micro-v1:0"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "kb-stream-123"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "session-stream-1"
    )
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("stop",)

    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert len(output_msgs) == 1
    assert output_msgs[0]["role"] == "assistant"
    assert output_msgs[0]["parts"][0]["content"] == "Hello RAG stream!"
    assert "finish_reason" not in output_msgs[0]


def test_retrieve_and_generate_stream_sync_guardrail_intervened(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "RetrieveAndGenerateStream",
        "session-stream-2",
        events=[
            ("output", {"text": "Blocked"}),
            ("guardrail", {"action": "INTERVENED"}),
        ],
    ):
        response = agent_client.retrieve_and_generate_stream(
            input={"text": "Stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-stream-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], EventStream)
        list(response["stream"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("content_filter",)


def _encode_event_stream_header(name: str, value: str) -> bytes:
    name_bytes = name.encode("utf-8")
    value_bytes = value.encode("utf-8")
    return (
        struct.pack("!B", len(name_bytes))
        + name_bytes
        + struct.pack("!BH", 7, len(value_bytes))
        + value_bytes
    )


def _encode_event_stream_message(
    event_type: str, payload: dict[str, Any]
) -> bytes:
    headers = (
        _encode_event_stream_header(":event-type", event_type)
        + _encode_event_stream_header(":content-type", "application/json")
        + _encode_event_stream_header(":message-type", "event")
    )
    body = json.dumps(payload).encode("utf-8")
    total_len = 12 + len(headers) + len(body) + 4
    prelude = struct.pack("!II", total_len, len(headers))
    message = (
        prelude
        + struct.pack("!I", zlib.crc32(prelude) & 0xFFFFFFFF)
        + headers
        + body
    )
    return message + struct.pack("!I", zlib.crc32(message) & 0xFFFFFFFF)


class _RawSyncEventStream:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.closed = False

    def stream(self):
        yield self._data

    def close(self) -> None:
        self.closed = True


class _RawAsyncEventStreamContent:
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def iter_chunks(self):
        yield self._data, True


class _RawAsyncEventStream:
    def __init__(self, data: bytes) -> None:
        self.content = _RawAsyncEventStreamContent(data)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _assert_rag_early_close_span(span, content_capture: ContentCapturingMode):
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert span.attributes.get(
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ) == ("interrupted",)
    if content_capture == ContentCapturingMode.SPAN_ONLY:
        output_msgs = span.attributes.get(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
        )
        assert len(output_msgs) == 1
        assert output_msgs[0]["role"] == "assistant"
        assert output_msgs[0]["parts"][0]["content"] == "partial"
        assert "finish_reason" not in output_msgs[0]
    else:
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_retrieve_and_generate_stream_early_close_records_interrupted(
    agent_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    content_capture,
) -> None:
    payload = _encode_event_stream_message(
        "output", {"text": "partial"}
    ) + _encode_event_stream_message("output", {"text": " more"})
    stream_shape = agent_client.meta.service_model.operation_model(
        "RetrieveAndGenerateStream"
    ).output_shape.members["stream"]
    raw_stream = _RawSyncEventStream(payload)
    event_stream = EventStream(
        raw_stream,
        stream_shape,
        EventStreamJSONParser(),
        "RetrieveAndGenerateStream",
    )
    params = {
        "input": {"text": "Stream question"},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": "kb-stream-123",
                "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
            },
        },
    }
    stubber = Stubber(agent_client)
    stubber._validate_response = lambda *args, **kwargs: None
    stubber.add_response(
        "retrieve_and_generate_stream",
        service_response={
            "sessionId": "session-stream-early-close",
            "stream": event_stream,
        },
        expected_params=params,
    )

    with instrument(
        BedrockInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        with stubber:
            response = agent_client.retrieve_and_generate_stream(**params)
            stream = response["stream"]
            assert next(stream) == {"output": {"text": "partial"}}
            stream.close()

    assert raw_stream.closed
    (span,) = span_exporter.get_finished_spans()
    _assert_rag_early_close_span(span, content_capture)


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_stream_early_close_records_interrupted(
    async_agent_client,
    tracer_provider,
    logger_provider,
    meter_provider,
    span_exporter,
    content_capture,
) -> None:
    payload = _encode_event_stream_message(
        "output", {"text": "partial"}
    ) + _encode_event_stream_message("output", {"text": " more"})
    stream_shape = async_agent_client.meta.service_model.operation_model(
        "RetrieveAndGenerateStream"
    ).output_shape.members["stream"]
    raw_stream = _RawAsyncEventStream(payload)
    event_stream = AioEventStream(
        raw_stream,
        stream_shape,
        AioEventStreamJSONParser(),
        "RetrieveAndGenerateStream",
    )
    params = {
        "input": {"text": "Async stream question"},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": "async-kb-123",
                "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
            },
        },
    }
    stubber = Stubber(async_agent_client)
    stubber._validate_response = lambda *args, **kwargs: None
    stubber.add_response(
        "retrieve_and_generate_stream",
        service_response={
            "sessionId": "async-stream-early-close",
            "stream": event_stream,
        },
        expected_params=params,
    )

    with instrument(
        BedrockInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture.name,
    ):
        with stubber:
            response = await async_agent_client.retrieve_and_generate_stream(
                **params
            )
            stream = response["stream"]
            assert await anext(stream) == {"output": {"text": "partial"}}
            stream.close()

    assert raw_stream.closed
    (span,) = span_exporter.get_finished_spans()
    _assert_rag_early_close_span(span, content_capture)


def test_retrieve_and_generate_stream_sync_stream_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "RetrieveAndGenerateStream",
        "session-stream-err",
        events=[("output", {"text": "part 1"})],
        error=ConnectionError("Stream dropped"),
    ):
        response = agent_client.retrieve_and_generate_stream(
            input={"text": "Stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-stream-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], EventStream)
        with pytest.raises(ConnectionError, match="Stream dropped"):
            list(response["stream"])

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


def test_retrieve_and_generate_stream_sync_caller_error(
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "RetrieveAndGenerateStream",
        "session-stream-caller-err",
        events=[
            ("output", {"text": "part 1"}),
            ("output", {"text": "part 2"}),
        ],
    ) as raw_body:
        response = agent_client.retrieve_and_generate_stream(
            input={"text": "Stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-stream-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], EventStream)
        with pytest.raises(ValueError, match="caller failed"):
            with closing(response["stream"]) as stream:
                for _ in stream:
                    raise ValueError("caller failed")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
def test_retrieve_and_generate_stream_sync_dropped_without_close(
    caller_raises: bool,
    agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        agent_client,
        "RetrieveAndGenerateStream",
        "session-stream-dropped",
        events=[
            ("output", {"text": "part 1"}),
            ("output", {"text": "part 2"}),
        ],
    ):
        stream = agent_client.retrieve_and_generate_stream(
            input={"text": "Stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "kb-stream-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )["stream"]
        with _caller_error(caller_raises):
            for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_with_content(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_response(
        "retrieve_and_generate",
        service_response={
            "output": {"text": "Async RAG answer."},
            "sessionId": "async-rag-session-1",
            "guardrailAction": "NONE",
        },
        expected_params={
            "input": {"text": "Async RAG question"},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "async-kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        },
    )

    with stubber:
        response = await async_agent_client.retrieve_and_generate(
            input={"text": "Async RAG question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "async-kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert response["output"]["text"] == "Async RAG answer."

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "amazon.nova-micro-v1:0"
    )
    assert (
        span.attributes.get(aws_attributes.AWS_BEDROCK_KNOWLEDGE_BASE_ID)
        == "async-kb-123"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-rag-session-1"
    )


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    stubber = Stubber(async_agent_client)
    stubber.add_client_error(
        "retrieve_and_generate",
        service_error_code="ResourceNotFoundException",
        service_message="KB not found",
        http_status_code=404,
    )

    with stubber:
        with pytest.raises(ClientError):
            await async_agent_client.retrieve_and_generate(
                input={"text": "Async question"},
                retrieveAndGenerateConfiguration={
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": "missing-kb",
                        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                    },
                },
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) in (
        "ResourceNotFoundException",
        "botocore.errorfactory.ResourceNotFoundException",
    )


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_stream_with_content(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "RetrieveAndGenerateStream",
        "async-stream-session-1",
        events=[
            ("output", {"text": "Async "}),
            ("output", {"text": "streamed RAG!"}),
        ],
        asynchronous=True,
    ):
        response = await async_agent_client.retrieve_and_generate_stream(
            input={"text": "Async stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "async-kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], AioEventStream)
        assert len(span_exporter.get_finished_spans()) == 0
        events = [event async for event in response["stream"]]
        assert len(events) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_CONVERSATION_ID)
        == "async-stream-session-1"
    )
    output_msgs = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert output_msgs[0]["parts"][0]["content"] == "Async streamed RAG!"


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_stream_stream_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "RetrieveAndGenerateStream",
        "async-stream-err",
        events=[],
        error=ConnectionError("Async stream dropped"),
        asynchronous=True,
    ):
        response = await async_agent_client.retrieve_and_generate_stream(
            input={"text": "Async stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "async-kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], AioEventStream)
        with pytest.raises(ConnectionError, match="Async stream dropped"):
            async for _ in response["stream"]:
                pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ErrorAttributes.ERROR_TYPE) == "ConnectionError"


@pytest.mark.asyncio
async def test_async_retrieve_and_generate_stream_caller_error(
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "RetrieveAndGenerateStream",
        "async-stream-caller-err",
        events=[
            ("output", {"text": "part 1"}),
            ("output", {"text": "part 2"}),
        ],
        asynchronous=True,
    ) as raw_body:
        response = await async_agent_client.retrieve_and_generate_stream(
            input={"text": "Async stream question"},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": "async-kb-123",
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                },
            },
        )
        assert isinstance(response["stream"], AioEventStream)
        with pytest.raises(RuntimeError, match="async caller failed"):
            with closing(response["stream"]) as stream:
                async for _ in stream:
                    raise RuntimeError("async caller failed")

    assert raw_body.closed

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_raises", [True, False], ids=["raise", "break"]
)
async def test_async_retrieve_and_generate_stream_dropped_without_close(
    caller_raises: bool,
    async_agent_client,
    instrument_with_content,
    span_exporter,
) -> None:
    with _stub_agent_eventstream(
        async_agent_client,
        "RetrieveAndGenerateStream",
        "async-stream-dropped",
        events=[
            ("output", {"text": "part 1"}),
            ("output", {"text": "part 2"}),
        ],
        asynchronous=True,
    ):
        stream = (
            await async_agent_client.retrieve_and_generate_stream(
                input={"text": "Stream question"},
                retrieveAndGenerateConfiguration={
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": "kb-stream-123",
                        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0",
                    },
                },
            )
        )["stream"]
        with _caller_error(caller_raises):
            async for _ in stream:
                if caller_raises:
                    raise RuntimeError("caller error")
                break
        assert span_exporter.get_finished_spans() == ()
        del stream
        gc.collect()

    _assert_abandoned(span_exporter)


def test_convert_bedrock_parameters_to_json_schema():
    from opentelemetry.instrumentation.genai.bedrock.extractors import (
        _convert_bedrock_parameters_to_json_schema,
    )

    assert _convert_bedrock_parameters_to_json_schema(None) == {
        "type": "object",
        "properties": {},
    }
    assert _convert_bedrock_parameters_to_json_schema({}) == {
        "type": "object",
        "properties": {},
    }

    params = {
        "city": {
            "type": "string",
            "description": "City name",
            "required": True,
        },
        "days": {
            "type": "integer",
            "description": "Number of days",
            "required": False,
        },
    }
    expected = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name",
            },
            "days": {
                "type": "integer",
                "description": "Number of days",
            },
        },
        "required": ["city"],
    }
    assert _convert_bedrock_parameters_to_json_schema(params) == expected

    # Parameter named "type" should still be converted
    named_type_param = {
        "type": {
            "type": "string",
            "description": "Event type",
            "required": True,
        }
    }
    assert _convert_bedrock_parameters_to_json_schema(named_type_param) == {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "description": "Event type",
            },
        },
        "required": ["type"],
    }
