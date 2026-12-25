# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import inspect
import json
import sys

import openai
import openai._base_client as base_client
import pytest

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from openai import (
    APIConnectionError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    Stream,
)
from pydantic import BaseModel, TypeAdapter, ValidationError

from opentelemetry import trace
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.instrumentation.genai.openai.response_wrappers import (
    ResponseStreamManagerWrapper,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    error_attributes as ErrorAttributes,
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
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.test_util_genai.content import get_content_attribute
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai.utils import is_experimental_mode

from .test_utils import (
    COMPACTED_INPUT,
    COMPACTION_CONTEXT_MANAGEMENT,
    COMPACTION_MODEL,
    COMPACTION_TRIGGER_INPUT,
    COMPUTER_SCREENSHOT_DATA_URL,
    CUSTOM_TOOL_CALL_ID,
    CUSTOM_TOOL_INPUT,
    CUSTOM_TOOL_MODEL,
    DEFAULT_MODEL,
    EXPECTED_CUSTOM_TOOL_INPUT_MESSAGES,
    EXPECTED_TOOL_DEFINITIONS,
    EXPECTED_TOOL_LOOP_INPUT_MESSAGES,
    GEN_AI_CONVERSATION_COMPACTED,
    GEN_AI_REQUEST_SERVICE_TIER,
    GEN_AI_RESPONSE_SERVICE_TIER,
    GEN_AI_RESPONSE_STATUS,
    USER_ONLY_EXPECTED_INPUT_MESSAGES,
    USER_ONLY_PROMPT,
    ErrorInjectingStreamDelegate,
    assert_all_attributes,
    assert_cache_attributes,
    assert_fetch_response_attributes,
    assert_fetch_usage_details,
    assert_inference_event_without_content,
    assert_messages_attribute,
    assert_pending_fetch,
    assert_reasoning_attributes,
    format_simple_expected_output_message,
    get_responses_custom_tool_definition,
    get_responses_custom_tool_loop_input,
    get_responses_tool_loop_input,
    get_responses_weather_tool_definition,
)

try:
    # Responses is not available in the oldest supported OpenAI SDK, so keep
    # this import guarded. Pylint runs against the oldest dependency set and
    # cannot resolve this optional module there.
    # pylint: disable-next=no-name-in-module
    from openai.resources.responses.responses import Responses as _Responses

    HAS_RESPONSES_API = True
    _create_params = set(inspect.signature(_Responses.create).parameters)
    _has_tools_param = "tools" in _create_params
    _has_reasoning_param = "reasoning" in _create_params
    _has_conversation_param = "conversation" in _create_params
    _has_context_management_param = "context_management" in _create_params
    _stream_params = set(inspect.signature(_Responses.stream).parameters)
    _stream_has_service_tier = "service_tier" in _stream_params
    _has_custom_tool_types = (
        importlib.util.find_spec(
            "openai.types.responses.response_custom_tool_call"
        )
        is not None
    )
except ImportError:
    HAS_RESPONSES_API = False
    _has_tools_param = False
    _has_reasoning_param = False
    _has_conversation_param = False
    _has_context_management_param = False
    _stream_has_service_tier = False
    _has_custom_tool_types = False

_has_computer_call_type: bool
try:
    from openai.types.responses.response_computer_tool_call import (
        ResponseComputerToolCall,
    )

    _has_computer_call_type = True
except ImportError:
    ResponseComputerToolCall = None
    _has_computer_call_type = False

_has_computer_call_output_input_type: bool
try:
    from openai.types.responses.response_input_item_param import (
        ComputerCallOutput,
    )

    _has_computer_call_output_input_type = True
except ImportError:
    ComputerCallOutput = None
    _has_computer_call_output_input_type = False

_has_computer_tool_type: bool
try:
    _has_computer_tool_type = (
        importlib.util.find_spec("openai.types.responses.computer_tool_param")
        is not None
    )
except ImportError:
    _has_computer_tool_type = False

_COMPUTER_CALL_RESPONSE_OUTPUT_ADAPTER: TypeAdapter[object] | None
try:
    from openai.types.responses.response_output_item import ResponseOutputItem

    _COMPUTER_CALL_RESPONSE_OUTPUT_ADAPTER = TypeAdapter(ResponseOutputItem)
except ImportError:
    _COMPUTER_CALL_RESPONSE_OUTPUT_ADAPTER = None


pytestmark = pytest.mark.skipif(
    not HAS_RESPONSES_API, reason="Responses API requires a newer openai SDK"
)

_HAS_RESPONSES_PARSE = HAS_RESPONSES_API and hasattr(_Responses, "parse")

SYSTEM_INSTRUCTIONS = "You are a helpful assistant."
EXPECTED_SYSTEM_INSTRUCTIONS = [
    {
        "type": "text",
        "content": SYSTEM_INSTRUCTIONS,
    }
]
INVALID_MODEL = "this-model-does-not-exist"
CONVERSATION_ID = "conv_0a1b2c3d4e5f60718293a4b5c6d7e8f9"
REASONING_MODEL = "gpt-5.4"
REASONING_PROMPT = """
Write a bash script that takes a matrix represented as a string with
format '[1,2],[3,4],[5,6]' and prints the transpose in the same format.
"""


def _skip_if_not_latest():
    """Skip Responses API tests outside the latest experimental semconv path.

    Responses instrumentation is implemented with the GenAI latest
    experimental semantic conventions only. The regular test matrix can still
    exercise older or non-experimental semconv paths, so those runs should not
    assert telemetry this instrumentation does not emit.
    """
    if not is_experimental_mode():
        pytest.skip(
            "Responses create instrumentation only supports the latest experimental semconv path"
        )


def _load_span_messages(span, attribute):
    return get_content_attribute(span.attributes, attribute)


def _local_computer_call_response_item() -> dict[str, object]:
    computer_call = ResponseComputerToolCall(
        id="ct_local_computer_call",
        call_id="call_local_computer",
        pending_safety_checks=[],
        status="completed",
        type="computer_call",
        actions=[
            {
                "type": "click",
                "x": 1,
                "y": 2,
                "button": "left",
            }
        ],
    )
    return computer_call.model_dump(mode="json", exclude_none=True)


def _supports_computer_call_response_output() -> bool:
    if (
        not _has_computer_call_type
        or _COMPUTER_CALL_RESPONSE_OUTPUT_ADAPTER is None
    ):
        return False
    try:
        response_item = _COMPUTER_CALL_RESPONSE_OUTPUT_ADAPTER.validate_python(
            _local_computer_call_response_item()
        )
    except ValidationError:
        return False
    return getattr(response_item, "actions", None) is not None


def _assert_response_content(span, response, log_exporter):
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        USER_ONLY_EXPECTED_INPUT_MESSAGES,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS],
        EXPECTED_SYSTEM_INSTRUCTIONS,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )
    assert_inference_event_without_content(log_exporter.get_finished_logs())


def _assert_conversation_id(span):
    """Assert the conversation id landed, or is absent when the SDK lacks the param."""
    if _has_conversation_param:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_CONVERSATION_ID]
            == CONVERSATION_ID
        )
    else:
        assert GenAIAttributes.GEN_AI_CONVERSATION_ID not in span.attributes


def _assert_request_attrs(
    span,
    *,
    temperature=None,
    top_p=None,
    max_tokens=None,
    output_type=None,
):
    if temperature is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE]
            == temperature
        )
    if top_p is not None:
        assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == top_p
    if max_tokens is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS]
            == max_tokens
        )
    if output_type is not None:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_TYPE] == output_type
        )


def _statusless_reasoning_transport(stream: bool) -> httpx.MockTransport:
    def respond(_request: httpx.Request) -> httpx.Response:
        payload = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0.0,
            "model": DEFAULT_MODEL,
            "status": "completed",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": "rs_1",
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": "Thought step"}
                    ],
                },
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Done",
                            "annotations": [],
                        },
                    ],
                },
            ],
        }
        if stream:
            event = {
                "type": "response.completed",
                "sequence_number": 0,
                "response": payload,
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"event: response.completed\ndata: {json.dumps(event)}\n\n",
            )
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(respond)


def _assert_statusless_reasoning_content(
    span_exporter, log_exporter, mode: str
) -> None:
    expected = [
        {
            "role": "assistant",
            "parts": [{"type": "reasoning", "content": "Thought step"}],
            "finish_reason": "stop",
        },
        *format_simple_expected_output_message("Done"),
    ]
    (span,) = span_exporter.get_finished_spans()
    output_key = GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    if mode in ("span_only", "span_and_event"):
        assert_messages_attribute(span.attributes[output_key], expected)
    else:
        assert output_key not in span.attributes

    if mode == "disabled":
        assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes

    logs = log_exporter.get_finished_logs()
    if mode in ("event_only", "span_and_event"):
        (log,) = logs
        assert_messages_attribute(
            log.log_record.attributes[output_key], expected
        )
    else:
        assert_inference_event_without_content(logs)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("capture_content", [False, True])
def test_responses_create_with_statusless_reasoning(
    request, span_exporter, log_exporter, content_mode, stream, capture_content
) -> None:
    request.getfixturevalue(
        "instrument_with_content"
        if capture_content
        else "instrument_no_content"
    )
    with OpenAI(
        api_key="test_openai_api_key",
        http_client=httpx.Client(
            transport=_statusless_reasoning_transport(stream)
        ),
    ) as client:
        if stream:
            _collect_completed_response(
                client.responses.create(
                    model=DEFAULT_MODEL, input="Think", stream=True
                )
            )
        else:
            client.responses.create(model=DEFAULT_MODEL, input="Think")

    _assert_statusless_reasoning_content(
        span_exporter,
        log_exporter,
        content_mode[1] if capture_content else "disabled",
    )


def _collect_completed_response(stream):
    response = None
    for event in stream:
        if event.type == "response.completed":
            response = event.response
    assert response is not None
    return response


def _collect_metrics(metric_reader):
    metrics = {}
    for rm in metric_reader.get_metrics_data().resource_metrics:
        for scope in rm.scope_metrics:
            for metric in scope.metrics:
                metrics[metric.name] = metric
    return metrics


def assert_responses_streaming_timing_metrics(metric_reader):
    """Assert the streaming timing metrics are emitted through the real
    Responses stream wrapper path.

    Regression coverage for the ``invocation=invocation`` wiring in
    ``response_wrappers.py``: dropping it would keep every span/attribute test
    green but silently stop emitting TTFC and per-output-chunk metrics for the
    Responses streaming path.
    """
    metrics = _collect_metrics(metric_reader)

    ttfc = metrics.get("gen_ai.client.inference.time_to_first_chunk")
    assert ttfc is not None
    ttfc_point = ttfc.data.data_points[0]
    assert ttfc_point.count == 1
    assert ttfc_point.sum >= 0
    assert (
        ttfc_point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    )

    per_chunk = metrics.get("gen_ai.client.inference.time_per_output_chunk")
    assert per_chunk is not None
    per_chunk_point = per_chunk.data.data_points[0]
    assert per_chunk_point.count >= 1
    assert per_chunk_point.sum >= 0


def test_responses_uninstrument_removes_patching(
    span_exporter, tracer_provider, logger_provider, meter_provider
):
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    assert len(span_exporter.get_finished_spans()) == 0


def test_responses_multiple_instrument_uninstrument_cycles(
    tracer_provider, logger_provider, meter_provider
):
    instrumentor = OpenAIInstrumentor()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.uninstrument()


@pytest.mark.vcr()
def test_responses_create_basic(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=False,
    )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert (
        span.attributes[OpenAIAttributes.OPENAI_API_TYPE]
        == OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GEN_AI_CONVERSATION_COMPACTED not in span.attributes


@pytest.mark.parametrize(
    "variant, tier_kwargs",
    [
        ("kwarg", {"service_tier": "auto"}),
        ("extra_body", {"extra_body": {"service_tier": "auto"}}),
        (
            "extra_body_overrides_kwarg",
            {
                "service_tier": "default",
                "extra_body": {"service_tier": "auto"},
            },
        ),
    ],
)
def test_responses_create_records_auto_service_tier(
    span_exporter,
    openai_client,
    instrument_no_content,
    vcr,
    variant,
    tier_kwargs,
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        f"test_responses_create_auto_service_tier_{variant}.yaml"
    ):
        openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
            **tier_kwargs,
        )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_REQUEST_SERVICE_TIER] == "auto"
    assert span.attributes[GEN_AI_RESPONSE_SERVICE_TIER] == "default"


@pytest.mark.cassette("test_responses_create_basic[content_mode0]")
@pytest.mark.vcr()
def test_responses_create_records_compacted_input(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=COMPACTED_INPUT,
        stream=False,
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


_requires_context_management = pytest.mark.skipif(
    not _has_context_management_param,
    reason="openai SDK too old to support 'context_management' on Responses.create",
)


@pytest.mark.vcr()
@_requires_context_management
def test_responses_create_records_server_compaction(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=COMPACTION_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=COMPACTION_TRIGGER_INPUT,
        context_management=COMPACTION_CONTEXT_MANAGEMENT,
        stream=False,
    )

    assert any(item.type == "compaction" for item in response.output)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


@pytest.mark.vcr()
@_requires_context_management
def test_responses_create_streaming_records_server_compaction(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.create(
        model=COMPACTION_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=COMPACTION_TRIGGER_INPUT,
        context_management=COMPACTION_CONTEXT_MANAGEMENT,
        stream=True,
    ) as stream:
        response = _collect_completed_response(stream)

    assert any(item.type == "compaction" for item in response.output)
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True


SERVER_COMPACTION_STREAM_CASSETTE = (
    "test_responses_create_streaming_records_server_compaction[content_mode0]"
)


def is_compaction_item_event(event) -> bool:
    return (
        event.type == "response.output_item.done"
        and getattr(event.item, "type", None) == "compaction"
    )


def _create_compaction_stream(openai_client):
    return openai_client.responses.create(
        model=COMPACTION_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=COMPACTION_TRIGGER_INPUT,
        context_management=COMPACTION_CONTEXT_MANAGEMENT,
        stream=True,
    )


@pytest.mark.cassette(SERVER_COMPACTION_STREAM_CASSETTE)
@pytest.mark.vcr()
@_requires_context_management
def test_responses_streaming_close_after_compaction_records_compaction(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    stream = _create_compaction_stream(openai_client)
    for event in stream:
        if is_compaction_item_event(event):
            break
    stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.cassette(SERVER_COMPACTION_STREAM_CASSETTE)
@pytest.mark.vcr()
@_requires_context_management
def test_responses_streaming_caller_error_after_compaction_records_compaction(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises(ValueError, match="caller error after compaction"):
        with _create_compaction_stream(openai_client) as stream:
            for event in stream:
                if is_compaction_item_event(event):
                    raise ValueError("caller error after compaction")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.cassette(SERVER_COMPACTION_STREAM_CASSETTE)
@pytest.mark.vcr()
@_requires_context_management
def test_responses_streaming_stream_error_after_compaction_records_compaction(
    span_exporter, openai_client, instrument_no_content, monkeypatch
):
    _skip_if_not_latest()

    stream = _create_compaction_stream(openai_client)

    class FailAfterCompaction:
        def __init__(self, inner):
            self._inner = inner
            self._compacted = False

        def __iter__(self):
            return self

        def __next__(self):
            if self._compacted:
                raise ConnectionError("connection reset after compaction")
            event = next(self._inner)
            self._compacted = is_compaction_item_event(event)
            return event

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(stream, "stream", FailAfterCompaction(stream.stream))

    with pytest.raises(
        ConnectionError, match="connection reset after compaction"
    ):
        with stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GEN_AI_CONVERSATION_COMPACTED] is True
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


RETRIEVE_RESPONSE_ID = (
    "resp_0a7ce3756805d7b1006af3356ea88087d2a5d9d1c9f9a62de4"
)
RETRIEVE_INCOMPLETE_RESPONSE_ID = (
    "resp_0c436e01c08c0f13006af3356ffe5487d2ad3d5192056bfd9f"
)
RETRIEVE_FAILED_RESPONSE_ID = (
    "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237027"
)
RETRIEVE_CANCELLED_RESPONSE_ID = (
    "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237028"
)
RETRIEVE_STREAM_RESPONSE_ID = (
    "resp_00ee3bff4090fb05006af335712cc087d29d67d187fd25e890"
)
RETRIEVE_MISSING_RESPONSE_ID = (
    "resp_doesnotexist0000000000000000000000000000000000"
)
RETRIEVE_STREAM_CURSOR = 3


@pytest.mark.vcr()
def test_responses_retrieve_basic(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    response = openai_client.responses.retrieve(RETRIEVE_RESPONSE_ID)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )
    assert_fetch_usage_details(span.attributes)
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes


def test_responses_retrieve_usage_details(
    span_exporter, openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()
    with vcr.use_cassette(
        "responses_fetch_conformance.yaml", record_mode="none"
    ):
        response = openai_client.responses.retrieve(RETRIEVE_RESPONSE_ID)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=1_536,
        output_tokens=40,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )
    assert_fetch_usage_details(
        span.attributes, cache_read=1_024, cache_write=128, reasoning=32
    )


def test_responses_retrieve_pending_without_usage(
    span_exporter, metric_reader, openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()
    with vcr.use_cassette(
        "responses_fetch_in_progress.yaml", record_mode="none"
    ):
        response = openai_client.responses.retrieve(RETRIEVE_RESPONSE_ID)

    assert response.status == "in_progress"
    assert response.usage is None
    assert_pending_fetch(span_exporter, metric_reader)


@pytest.mark.vcr()
def test_responses_retrieve_captures_content(
    span_exporter, log_exporter, openai_client, instrument_with_content
):
    _skip_if_not_latest()

    response = openai_client.responses.retrieve(RETRIEVE_RESPONSE_ID)

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS],
        EXPECTED_SYSTEM_INSTRUCTIONS,
    )
    # A fetched response does not carry the original input messages.
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.vcr()
def test_responses_retrieve_incomplete(
    span_exporter, openai_client, instrument_no_content
):
    """An incomplete stored response surfaces via status and finish reasons."""
    _skip_if_not_latest()

    response = openai_client.responses.retrieve(
        RETRIEVE_INCOMPLETE_RESPONSE_ID
    )

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="incomplete",
        finish_reasons=("length",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.vcr()
def test_responses_retrieve_failed_generation_is_not_a_fetch_error(
    span_exporter, openai_client, instrument_no_content
):
    """A stored response whose generation failed is not a failure of the fetch."""
    _skip_if_not_latest()

    response = openai_client.responses.retrieve(RETRIEVE_FAILED_RESPONSE_ID)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="failed",
        finish_reasons=("error",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.cassette("test_responses_retrieve_cancelled")
@pytest.mark.vcr()
def test_responses_retrieve_cancelled(
    span_exporter, openai_client, instrument_no_content
):
    """A cancelled stored response reports ``interrupted`` with unset status."""
    _skip_if_not_latest()

    response = openai_client.responses.retrieve(RETRIEVE_CANCELLED_RESPONSE_ID)

    assert response.status == "cancelled"
    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        response_status="cancelled",
        finish_reasons=("interrupted",),
        response_service_tier=response.service_tier,
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes


@pytest.mark.vcr()
def test_responses_retrieve_streaming(
    span_exporter, openai_client, instrument_with_content
):
    """A streamed replay finalizes only once the caller drains the stream."""
    _skip_if_not_latest()

    stream = openai_client.responses.retrieve(
        RETRIEVE_STREAM_RESPONSE_ID,
        stream=True,
        starting_after=RETRIEVE_STREAM_CURSOR,
    )
    assert isinstance(stream, Stream)
    assert span_exporter.get_finished_spans() == ()

    response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
        response_service_tier=response.service_tier,
    )
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
        format_simple_expected_output_message(response.output_text),
    )


RETRIEVE_STREAM_CASSETTE = (
    "test_responses_retrieve_streaming[content_mode0].yaml"
)


def test_responses_retrieve_streaming_no_content(
    span_exporter, log_exporter, openai_client, instrument_no_content, vcr
):
    """A streamed replay omits content attributes when capture is disabled."""
    _skip_if_not_latest()

    with vcr.use_cassette(RETRIEVE_STREAM_CASSETTE):
        stream = openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        assert isinstance(stream, Stream)
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
        response_service_tier=response.service_tier,
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes
    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.parametrize("accessor", ["raw", "streaming"])
def test_responses_retrieve_streaming_raw_accessor_closed_without_parsing(
    span_exporter, openai_client, instrument_with_content, vcr, accessor
):
    """Closing a streaming raw retrieve without parsing keeps the body unread."""
    _skip_if_not_latest()

    with vcr.use_cassette(RETRIEVE_STREAM_CASSETTE):
        if accessor == "raw":
            raw_response = openai_client.responses.with_raw_response.retrieve(
                RETRIEVE_STREAM_RESPONSE_ID,
                stream=True,
                starting_after=RETRIEVE_STREAM_CURSOR,
            )
            assert not raw_response.http_response.is_stream_consumed
            assert not raw_response.http_response.is_closed
            assert span_exporter.get_finished_spans() == ()
            raw_response.http_response.close()
        else:
            with openai_client.responses.with_streaming_response.retrieve(
                RETRIEVE_STREAM_RESPONSE_ID,
                stream=True,
                starting_after=RETRIEVE_STREAM_CURSOR,
            ) as raw_response:
                assert not raw_response.http_response.is_stream_consumed
                assert not raw_response.http_response.is_closed
                assert span_exporter.get_finished_spans() == ()

    assert not raw_response.http_response.is_stream_consumed
    assert raw_response.http_response.is_closed
    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        finish_reasons=("interrupted",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes


def test_responses_retrieve_streaming_early_close(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """Closing a streamed retrieve before completion finalizes with request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(RETRIEVE_STREAM_CASSETTE):
        stream = openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        first = next(iter(stream))
        assert first.type != "response.completed"
        assert span_exporter.get_finished_spans() == ()
        stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        finish_reasons=("interrupted",),
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_responses_retrieve_streaming_mid_stream_error(
    span_exporter, openai_client, instrument_no_content, monkeypatch, vcr
):
    """A mid-stream error on retrieve re-raises and keeps request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(RETRIEVE_STREAM_CASSETTE):
        stream = openai_client.responses.retrieve(
            RETRIEVE_STREAM_RESPONSE_ID,
            stream=True,
            starting_after=RETRIEVE_STREAM_CURSOR,
        )
        monkeypatch.setattr(
            stream,
            "stream",
            ErrorInjectingStreamDelegate(
                stream.stream,
                ConnectionError("connection reset during retrieve stream"),
            ),
        )

        with pytest.raises(
            ConnectionError, match="connection reset during retrieve stream"
        ):
            with stream:
                for _ in stream:
                    pass

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


def test_responses_retrieve_streaming_caller_exception(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """A caller exception during streamed retrieve re-raises and keeps request.stream=True."""
    _skip_if_not_latest()

    with vcr.use_cassette(RETRIEVE_STREAM_CASSETTE):
        with pytest.raises(
            ValueError, match="caller error during retrieve stream"
        ):
            with openai_client.responses.retrieve(
                RETRIEVE_STREAM_RESPONSE_ID,
                stream=True,
                starting_after=RETRIEVE_STREAM_CURSOR,
            ) as stream:
                for _ in stream:
                    raise ValueError("caller error during retrieve stream")

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=RETRIEVE_STREAM_RESPONSE_ID,
        request_stream=True,
        stream_cursor=str(RETRIEVE_STREAM_CURSOR),
    )
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
def test_responses_retrieve_raw_response(
    span_exporter, openai_client, instrument_no_content
):
    """``with_raw_response`` keeps returning the raw response, still traced."""
    _skip_if_not_latest()

    raw_response = openai_client.responses.with_raw_response.retrieve(
        RETRIEVE_RESPONSE_ID
    )
    response = raw_response.parse()

    (span,) = span_exporter.get_finished_spans()
    assert_fetch_response_attributes(
        span,
        response_id=response.id,
        response_model=response.model,
        input_tokens=response.usage.input_tokens if response.usage else None,
        output_tokens=response.usage.output_tokens if response.usage else None,
        response_status="completed",
        finish_reasons=("stop",),
        response_service_tier=response.service_tier,
    )


@pytest.mark.vcr()
def test_responses_retrieve_with_streaming_response_stays_lazy(
    span_exporter, openai_client, instrument_no_content
):
    """``with_streaming_response`` must not have its body read by telemetry."""
    _skip_if_not_latest()

    with openai_client.responses.with_streaming_response.retrieve(
        RETRIEVE_RESPONSE_ID
    ) as raw_response:
        # Building telemetry must not consume or close the body before the
        # caller reads it.
        assert not raw_response.http_response.is_stream_consumed
        assert not raw_response.http_response.is_closed
        response = raw_response.parse()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "fetch_response"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == RETRIEVE_RESPONSE_ID
    )
    assert GenAIAttributes.GEN_AI_REQUEST_STREAM not in span.attributes
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    )
    assert response.id == RETRIEVE_RESPONSE_ID


@pytest.mark.vcr()
def test_responses_retrieve_api_error(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises(NotFoundError) as exc_info:
        openai_client.responses.retrieve(RETRIEVE_MISSING_RESPONSE_ID)

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert (
        span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "fetch_response"
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == RETRIEVE_MISSING_RESPONSE_ID
    )
    assert span.status.status_code is StatusCode.ERROR
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )
    # The fetch failed before any response existed to describe.
    assert GEN_AI_RESPONSE_STATUS not in span.attributes


def test_responses_retrieve_streaming_api_error(
    span_exporter, instrument_no_content
):
    """A streaming retrieve that fails before returning a stream keeps request.stream=True."""
    _skip_if_not_latest()

    def _not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": {
                    "message": "Response not found.",
                    "type": "invalid_request_error",
                }
            },
            request=request,
        )

    client = OpenAI(
        api_key="test_openai_api_key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(_not_found)),
    )
    with pytest.raises(NotFoundError) as exc_info:
        client.responses.retrieve(RETRIEVE_MISSING_RESPONSE_ID, stream=True)

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "fetch_response"
    assert span.status.status_code is StatusCode.ERROR
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True
    assert isinstance(
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
    )


def test_responses_retrieve_does_not_record_token_usage_metric(
    span_exporter, metric_reader, openai_client, instrument_no_content, vcr
):
    """A fetch consumes no tokens, so only the duration metric is recorded."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_retrieve_basic[content_mode0].yaml"):
        response = openai_client.responses.retrieve(RETRIEVE_RESPONSE_ID)

    assert response.usage is not None
    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == response.usage.input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    metrics = _collect_metrics(metric_reader)
    assert set(metrics) == {gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION}

    duration = metrics[gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION]
    (point,) = duration.data.data_points
    assert (
        point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == "fetch_response"
    )
    assert (
        point.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL]
        == "gpt-4o-mini-2024-07-18"
    )
    # The response id is high cardinality and must stay off metrics.
    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in point.attributes


@pytest.mark.vcr()
def test_responses_create_captures_content(
    request,
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content,
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=False,
        text={"format": {"type": "text"}},
    )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.vcr()
def test_responses_create_with_all_params(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    conversation_kwargs = (
        {"conversation": CONVERSATION_ID} if _has_conversation_param else {}
    )
    response = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        max_output_tokens=50,
        temperature=0.7,
        top_p=0.9,
        service_tier="default",
        text={"format": {"type": "text"}},
        **conversation_kwargs,
    )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_request_attrs(
        span,
        temperature=0.7,
        top_p=0.9,
        max_tokens=50,
        output_type="text",
    )
    _assert_conversation_id(span)


@pytest.mark.cassette("test_responses_stream_until_done[content_mode0]")
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_conversation_param,
    reason="openai SDK too old to support 'conversation' on Responses.create",
)
def test_responses_stream_records_conversation_id(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        service_tier="default",
        conversation=CONVERSATION_ID,
    ) as stream:
        stream.get_final_response()

    (span,) = span_exporter.get_finished_spans()
    _assert_conversation_id(span)


@pytest.mark.vcr()
def test_responses_create_token_usage(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input="Count to 5.",
    )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == response.usage.input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )


@pytest.mark.vcr()
def test_responses_create_aggregates_cache_tokens(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
    )

    (span,) = span_exporter.get_finished_spans()
    assert_cache_attributes(span, response.usage)


@pytest.mark.vcr()
def test_responses_create_stop_reason(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input="Say hi.",
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )


def test_responses_create_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = OpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        client.responses.create(  # pylint: disable=no-member
            model=DEFAULT_MODEL,
            input="Hello",
            timeout=0.1,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ServerAttributes.SERVER_ADDRESS] == "localhost"
    assert span.attributes[ServerAttributes.SERVER_PORT] == 4242
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.vcr()
def test_responses_create_api_error(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises((BadRequestError, NotFoundError)) as exc_info:
        openai_client.responses.create(
            model=INVALID_MODEL,
            input="Hello",
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == INVALID_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )


def test_responses_create_streaming_timing_metrics(
    metric_reader, openai_client, instrument_no_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        with openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        ) as stream:
            _collect_completed_response(stream)

    assert_responses_streaming_timing_metrics(metric_reader)


@pytest.mark.vcr()
def test_responses_create_streaming(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        service_tier="default",
        stream=True,
    ) as stream:
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM] is True


@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
@pytest.mark.skipif(
    sys.version_info >= (3, 15) and openai.__version__.startswith("1."),
    reason="openai 1.x SDK bug: setting __discriminator__ on typing.Union fails on Python 3.15",
)
def test_responses_create_records_server_tool_call(
    span_exporter, openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette("responses_server_tool_calling_conformance.yaml"):
        response = openai_client.responses.create(
            model="gpt-4o-mini",
            input="Search for OpenTelemetry.",
            tools=[{"type": "web_search"}],
        )

    (span,) = span_exporter.get_finished_spans()
    tool_message, text_message = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert tool_message["parts"] == [
        {
            "type": "server_tool_call",
            "id": "ws_06c917418b3ed119006af335ca865487d28a7b3cc64c107d7b",
            "name": "web_search",
            "server_tool_call": {
                "type": "web_search",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "OpenTelemetry overview and features",
                    "queries": ["OpenTelemetry overview and features"],
                },
            },
        },
    ]
    assert text_message["parts"] == [
        {"type": "text", "content": response.output_text}
    ]


def test_responses_with_raw_response_streaming(
    span_exporter, openai_client, instrument_with_content, vcr
):
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        raw_response = openai_client.responses.with_raw_response.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        )

        # Raw-response metadata resolves natively off the wrapper (issue #46).
        assert "openai-version" in raw_response.headers
        assert raw_response.request_id is not None

        response = _collect_completed_response(raw_response.parse())

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


def test_responses_with_streaming_response_parse(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """``with_streaming_response`` + ``parse()`` traces like a plain stream."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        with openai_client.responses.with_streaming_response.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        ) as raw_response:
            # Metadata resolves natively off the wrapper.
            assert "openai-version" in raw_response.headers

            response = _collect_completed_response(raw_response.parse())

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


class _UnrelatedEvent(BaseModel):
    """An event type unrelated to the Responses stream events."""

    foo: str = "bar"


def test_responses_with_raw_response_streaming_unknown_event_type(
    span_exporter, openai_client, instrument_with_content, vcr
):
    # A caller can parse the raw stream into an event type we don't recognize.
    # Telemetry extraction must not break iteration: the caller must drain the
    # same events it would with instrumentation disabled, and the span must
    # still close (empty telemetry) instead of leaking.
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_streaming[content_mode0].yaml"
    ):
        raw_response = openai_client.responses.with_raw_response.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            service_tier="default",
            stream=True,
        )
        events = list(raw_response.parse(to=Stream[_UnrelatedEvent]))

    assert len(events) > 0  # drained fine, same as disabled instrumentation

    (span,) = span_exporter.get_finished_spans()  # span closed, did not leak
    assert span.end_time is not None


def test_responses_stream_returns_wrapped_manager(
    openai_client, instrument_no_content
):
    _skip_if_not_latest()

    manager = openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
    )

    assert isinstance(manager, ResponseStreamManagerWrapper)


def test_responses_stream_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = OpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        with client.responses.stream(
            model=DEFAULT_MODEL,
            input="Hello",
            timeout=0.1,
        ):
            pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.vcr()
def test_responses_stream_captures_content(
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content,
):
    _skip_if_not_latest()

    with openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
    ) as stream:
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _stream_has_service_tier,
    reason="openai SDK too old to support 'service_tier' on Responses.stream",
)
def test_responses_stream_until_done(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.stream(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        service_tier="default",
    ) as stream:
        response = stream.get_final_response()

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        request_service_tier="default",
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.vcr()
def test_responses_stream_user_exception(
    span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises(ValueError, match="User raised exception"):
        with openai_client.responses.stream(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
        ) as stream:
            for _ in stream:
                raise ValueError("User raised exception")

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
def test_responses_create_streaming_aggregates_cache_tokens(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=True,
    ) as stream:
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_cache_attributes(span, response.usage)


@pytest.mark.vcr()
def test_responses_create_streaming_captures_content(
    request,
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content,
):
    _skip_if_not_latest()

    with openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=True,
    ) as stream:
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    _assert_response_content(span, response, log_exporter)


@pytest.mark.vcr()
def test_responses_create_streaming_iteration(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    stream = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input="Say hi.",
        stream=True,
    )
    events = list(stream)

    assert len(events) > 0

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_ID in span.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS in span.attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS in span.attributes


@pytest.mark.vcr()
def test_responses_create_streaming_delegates_response_attribute(
    request, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    stream = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input="Say hi.",
        stream=True,
    )

    assert stream.response is not None
    assert stream.response.status_code == 200
    assert stream.response.headers.get("x-request-id") is not None
    stream.close()


def test_responses_create_streaming_connection_error(
    span_exporter, instrument_no_content
):
    _skip_if_not_latest()

    client = OpenAI(base_url="http://localhost:4242")

    with pytest.raises(APIConnectionError):
        client.responses.create(  # pylint: disable=no-member
            model=DEFAULT_MODEL,
            input="Hello",
            stream=True,
            timeout=0.1,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )


@pytest.mark.vcr()
def test_responses_stream_wrapper_finalize_idempotent(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    stream = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=True,
    )

    response = _collect_completed_response(stream)
    stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert_all_attributes(
        spans[0],
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )


@pytest.mark.vcr()
def test_responses_create_stream_propagation_error(
    request, span_exporter, openai_client, instrument_no_content, monkeypatch
):
    _skip_if_not_latest()

    stream = openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=True,
    )

    monkeypatch.setattr(
        stream,
        "stream",
        ErrorInjectingStreamDelegate(
            stream.stream, ConnectionError("connection reset during stream")
        ),
    )

    with pytest.raises(
        ConnectionError, match="connection reset during stream"
    ):
        with stream:
            for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ConnectionError"


@pytest.mark.vcr()
def test_responses_create_streaming_user_exception(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with pytest.raises(ValueError, match="User raised exception"):
        with openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=True,
        ) as stream:
            for _ in stream:
                raise ValueError("User raised exception")

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[ErrorAttributes.ERROR_TYPE] == "ValueError"


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
def test_responses_create_captures_tool_loop_history(
    request, span_exporter, openai_client, instrument_with_content
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        input=get_responses_tool_loop_input(),
        tools=[get_responses_weather_tool_definition()],
    )

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        EXPECTED_TOOL_LOOP_INPUT_MESSAGES,
    )


@pytest.mark.skipif(
    not _has_custom_tool_types,
    reason="openai SDK too old to support custom tool call types",
)
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
def test_responses_create_captures_custom_tool_call_output(
    request, span_exporter, openai_client, instrument_with_content
):
    """A custom tool call the model requests is recorded on the output side too."""
    _skip_if_not_latest()

    openai_client.responses.create(
        model=CUSTOM_TOOL_MODEL,
        input="Use the run_sql tool to count the rows in the users table.",
        tools=[get_responses_custom_tool_definition()],
        tool_choice="auto",
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    tool_calls = [
        part
        for message in output_messages
        for part in message.get("parts", [])
        if part.get("type") == "tool_call"
    ]
    (tool_call,) = tool_calls
    assert tool_call["name"] == "run_sql"
    assert tool_call["id"] == CUSTOM_TOOL_CALL_ID
    # The same id the replayed history correlates on, so the two spans join up.
    assert tool_call["arguments"] == CUSTOM_TOOL_INPUT


@pytest.mark.skipif(
    not _has_custom_tool_types,
    reason="openai SDK too old to support custom tool call types",
)
@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
def test_responses_create_captures_custom_tool_history(
    request, span_exporter, openai_client, instrument_with_content
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=CUSTOM_TOOL_MODEL,
        input=get_responses_custom_tool_loop_input(),
        tools=[get_responses_custom_tool_definition()],
        tool_choice="auto",
    )

    (span,) = span_exporter.get_finished_spans()
    # The replayed `reasoning` item is not recorded: it carries no readable
    # text, and the response path drops such items too.
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
        EXPECTED_CUSTOM_TOOL_INPUT_MESSAGES,
    )


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_computer_call_output_input_type
    or not _has_computer_tool_type
    or not _supports_computer_call_response_output(),
    reason="openai SDK cannot parse the GA computer tool loop",
)
def test_responses_create_captures_computer_tool_loop(
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
    instrument_with_content: OpenAIInstrumentor,
) -> None:
    _skip_if_not_latest()

    history = [
        {"role": "user", "content": "Take a screenshot of the current page."}
    ]
    first_response = openai_client.responses.create(
        model="gpt-6-luna",
        tools=[{"type": "computer"}],
        input=history,
        tool_choice="required",
    )
    (computer_call,) = [
        item
        for item in first_response.output
        if isinstance(item, ResponseComputerToolCall)
    ]
    openai_client.responses.create(
        model="gpt-6-luna",
        tools=[{"type": "computer"}],
        input=[
            *history,
            *first_response.output,
            ComputerCallOutput(
                type="computer_call_output",
                call_id=computer_call.call_id,
                output={
                    "type": "computer_screenshot",
                    "image_url": COMPUTER_SCREENSHOT_DATA_URL,
                },
            ),
        ],
    )

    first_span, second_span = span_exporter.get_finished_spans()
    assert first_span.attributes[
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
    ] == ("tool_call",)
    first_output = _load_span_messages(
        first_span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    (tool_call,) = [
        part
        for message in first_output
        for part in message["parts"]
        if part["type"] == "tool_call"
    ]
    assert tool_call["name"] == "computer"
    assert tool_call["id"] == computer_call.call_id
    assert isinstance(tool_call["arguments"]["actions"], list)

    second_input = _load_span_messages(
        second_span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert second_input[0]["role"] == "user"
    assert second_input[1]["role"] == "assistant"
    assert second_input[1]["parts"] == [
        {
            "type": "tool_call",
            "id": computer_call.call_id,
            "name": "computer",
            "arguments": tool_call["arguments"],
        }
    ]
    assert second_input[2]["role"] == "tool"
    assert second_input[2]["parts"] == [
        {
            "type": "tool_call_response",
            "id": computer_call.call_id,
            "response": {
                "type": "computer_screenshot",
                "image_url": COMPUTER_SCREENSHOT_DATA_URL,
            },
        }
    ]


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
def test_responses_create_captures_tool_call_content(
    request, span_exporter, openai_client, instrument_with_content
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        input="What's the weather in Seattle right now?",
        tools=[get_responses_weather_tool_definition()],
        tool_choice={"type": "function", "name": "get_current_weather"},
    )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == DEFAULT_MODEL
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "tool_call",
    )

    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    assert input_messages[0]["role"] == "user"

    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )

    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    tool_call_parts = [
        part
        for message in output_messages
        for part in message.get("parts", [])
        if part.get("type") == "tool_call"
    ]
    assert len(tool_call_parts) > 0
    assert tool_call_parts[0]["name"] == "get_current_weather"
    assert "arguments" in tool_call_parts[0]


@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.create",
)
def test_responses_create_streaming_captures_tool_definitions(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """The definitions come from the request, so a streamed call records them too."""
    _skip_if_not_latest()

    # Reuses the plain streaming cassette: VCR does not match on the request
    # body and this attribute is read off the request, not the response.
    with vcr.use_cassette(
        "test_responses_create_streaming_captures_content[content_mode0].yaml"
    ):
        with openai_client.responses.create(
            model=DEFAULT_MODEL,
            input=USER_ONLY_PROMPT[0]["content"],
            tools=[get_responses_weather_tool_definition()],
            stream=True,
        ) as stream:
            _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )


@pytest.mark.skipif(
    not _has_tools_param,
    reason="openai SDK too old to support 'tools' parameter on Responses.stream",
)
def test_responses_stream_captures_tool_definitions(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """`responses.stream()` builds its invocation separately from `create`."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_stream_captures_content[content_mode0].yaml"
    ):
        with openai_client.responses.stream(
            model=DEFAULT_MODEL,
            input=USER_ONLY_PROMPT[0]["content"],
            tools=[get_responses_weather_tool_definition()],
        ) as stream:
            _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_messages_attribute(
        span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS],
        EXPECTED_TOOL_DEFINITIONS,
    )


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_reasoning_param,
    reason=(
        "openai SDK too old to support 'reasoning' parameter on Responses.create"
    ),
)
def test_responses_create_reports_reasoning_tokens(
    request, span_exporter, openai_client, instrument_with_content
):
    _skip_if_not_latest()

    response = openai_client.responses.create(
        model=REASONING_MODEL,
        reasoning={"effort": "low"},
        input=[
            {
                "role": "user",
                "content": REASONING_PROMPT,
            }
        ],
        max_output_tokens=300,
        timeout=30.0,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    (span,) = spans
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == (
        REASONING_MODEL
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        == response.usage.input_tokens
    )
    assert (
        span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == response.usage.output_tokens
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )

    assert_reasoning_attributes(span, response.usage, require_reasoning=True)

    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert len(output_messages) > 0


@pytest.mark.vcr()
@pytest.mark.skipif(
    not _has_reasoning_param,
    reason=(
        "openai SDK too old to support 'reasoning' parameter on Responses.create"
    ),
)
def test_responses_create_streaming_reports_reasoning_tokens(
    request, span_exporter, openai_client, instrument_no_content
):
    _skip_if_not_latest()

    with openai_client.responses.create(
        model=REASONING_MODEL,
        reasoning={"effort": "low"},
        input=REASONING_PROMPT,
        max_output_tokens=1000,
        stream=True,
    ) as stream:
        response = _collect_completed_response(stream)

    (span,) = span_exporter.get_finished_spans()
    assert_reasoning_attributes(span, response.usage, require_reasoning=True)


@pytest.mark.vcr()
def test_responses_create_with_content_span_unsampled(
    request,
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content_unsampled,
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=False,
    )

    assert len(span_exporter.get_finished_spans()) == 0
    assert_inference_event_without_content(log_exporter.get_finished_logs())


@pytest.mark.vcr()
def test_responses_create_with_content_shapes(
    request,
    span_exporter,
    log_exporter,
    openai_client,
    instrument_with_content,
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=False,
    )

    (span,) = span_exporter.get_finished_spans()
    input_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_INPUT_MESSAGES
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )

    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["type"] == "text"
    assert_inference_event_without_content(log_exporter.get_finished_logs())


@pytest.mark.vcr()
def test_responses_create_event_only_no_content_in_span(
    request, span_exporter, log_exporter, openai_client, instrument_event_only
):
    _skip_if_not_latest()

    openai_client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=USER_ONLY_PROMPT[0]["content"],
        stream=False,
    )

    (span,) = span_exporter.get_finished_spans()
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS not in span.attributes

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    assert (
        logs[0].log_record.event_name
        == "gen_ai.client.inference.operation.details"
    )


class _ParseCalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_parse_basic(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """Responses.parse() emits a GenAI span like create()."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_parse_basic[content_mode0].yaml"):
        response = openai_client.responses.parse(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_ParseCalendarEvent,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert (
        span.attributes[OpenAIAttributes.OPENAI_API_TYPE]
        == OpenAIAttributes.OpenaiApiTypeValues.RESPONSES.value
    )
    # parse(text_format=...) records the JSON output type, not the schema.
    _assert_request_attrs(span, output_type="json")
    assert "_ParseCalendarEvent" not in str(span.attributes)


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_parse_wrapping_lifecycle(
    tracer_provider, logger_provider, meter_provider
):
    """instrument() wraps parse() and uninstrument() restores it."""
    from openai.resources.responses.responses import (  # pylint: disable=no-name-in-module
        AsyncResponses,
        Responses,
    )

    before_sync = Responses.parse
    before_async = AsyncResponses.parse

    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    assert hasattr(Responses.parse, "__wrapped__")
    assert hasattr(AsyncResponses.parse, "__wrapped__")

    instrumentor.uninstrument()
    assert Responses.parse is before_sync
    assert AsyncResponses.parse is before_async


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_create_output_type_unchanged_by_parse(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """Responses.create() behaviour is unchanged by the parse() wrapper."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_create_basic[content_mode0].yaml"):
        response = openai_client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        response.id,
        response.model,
        response.usage.input_tokens,
        response.usage.output_tokens,
        response_service_tier=getattr(response, "service_tier", None),
    )
    assert GenAIAttributes.GEN_AI_OUTPUT_TYPE not in span.attributes


class _MissingFieldCalendarEvent(BaseModel):
    # Absent from the recorded body, so parsing it must fail.
    field_that_is_never_present: str


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_with_raw_response_parse_defers_validation(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """``with_raw_response.parse()`` keeps validation deferred."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_parse_basic[content_mode0].yaml"):
        raw_response = openai_client.responses.with_raw_response.parse(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_MissingFieldCalendarEvent,
            stream=False,
        )

        # The raw response comes back untouched; telemetry is already recorded.
        (span,) = span_exporter.get_finished_spans()
        assert_all_attributes(
            span,
            DEFAULT_MODEL,
            True,
            "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237099",
            "gpt-4o-mini-2024-07-18",
            22,
            6,
            response_service_tier="default",
        )

        # Validation still happens only when the caller parses.
        with pytest.raises(ValidationError):
            raw_response.parse()


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_with_raw_response_parse_captures_content(
    span_exporter, openai_client, instrument_with_content, vcr
):
    """Content capture works for raw-response parse calls."""
    _skip_if_not_latest()

    with vcr.use_cassette("test_responses_parse_basic[content_mode0].yaml"):
        openai_client.responses.with_raw_response.parse(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_INSTRUCTIONS,
            input=USER_ONLY_PROMPT[0]["content"],
            text_format=_MissingFieldCalendarEvent,
            stream=False,
        )

    (span,) = span_exporter.get_finished_spans()
    assert_all_attributes(
        span,
        DEFAULT_MODEL,
        True,
        "resp_0f4faba17dcd0f1e0069e2f3e4907881909179832ba1237099",
        "gpt-4o-mini-2024-07-18",
        22,
        6,
        response_service_tier="default",
    )
    output_messages = _load_span_messages(
        span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES
    )
    assert "science fair" in json.dumps(output_messages)


@pytest.mark.skipif(
    not _HAS_RESPONSES_PARSE,
    reason="Responses.parse requires a newer openai SDK",
)
def test_responses_parse_api_error(
    span_exporter, openai_client, instrument_no_content, vcr
):
    """A parse call that fails at the API level still records telemetry."""
    _skip_if_not_latest()

    with vcr.use_cassette(
        "test_responses_create_api_error[content_mode0].yaml"
    ):
        with pytest.raises((BadRequestError, NotFoundError)) as exc_info:
            openai_client.responses.parse(
                model=INVALID_MODEL,
                input="Hello",
                text_format=_ParseCalendarEvent,
                stream=False,
            )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == INVALID_MODEL
    )
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == f"openai.{type(exc_info.value).__name__}"
    )


def test_responses_create_malformed_input_reaches_the_client(
    span_exporter, instrument_with_content
):
    _skip_if_not_latest()

    client = OpenAI(base_url="http://localhost:4242", max_retries=0)

    # A list where the item type should be a string makes request extraction
    # raise before the client sees the request.
    with pytest.raises(APIConnectionError):
        client.responses.create(  # pylint: disable=no-member
            model=DEFAULT_MODEL,
            input=[{"type": ["function_call"]}],
            timeout=0.1,
        )

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[ErrorAttributes.ERROR_TYPE]
        == "openai.APIConnectionError"
    )
    assert not trace.get_current_span().get_span_context().is_valid


# Newer openai releases vendor httpx as httpx2.
_httpx = getattr(base_client, "httpx2", None) or base_client.httpx


class _ResponsesByteStream(_httpx.SyncByteStream, _httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        mid = len(body) // 2
        self._parts = [body[:mid], body[mid:]]

    def __iter__(self):
        yield from self._parts

    async def __aiter__(self):
        for part in self._parts:
            yield part


def _non_terminal_responses_sse_handler(_request):
    event = {
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_stream_1",
            "object": "response",
            "created_at": 1,
            "model": DEFAULT_MODEL,
            "status": "in_progress",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    }
    body = f"event: response.created\ndata: {json.dumps(event)}\n\n".encode()
    return _httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_ResponsesByteStream(body),
    )


@pytest.mark.parametrize("raw_response", [False, True], ids=["direct", "raw"])
@pytest.mark.parametrize(
    ("operation", "drain", "expected_reasons"),
    [
        pytest.param("create", False, ("interrupted",), id="create_close"),
        pytest.param("create", True, None, id="create_eof"),
        pytest.param("retrieve", False, ("interrupted",), id="retrieve_close"),
        pytest.param("retrieve", True, ("error",), id="retrieve_eof"),
    ],
)
def test_responses_stream_missing_terminal_event_finish_reasons(
    span_exporter,
    instrument_no_content,
    raw_response,
    operation,
    drain,
    expected_reasons,
):
    client = OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=_httpx.Client(
            transport=_httpx.MockTransport(_non_terminal_responses_sse_handler)
        ),
    )
    resource = (
        client.responses.with_raw_response
        if raw_response
        else client.responses
    )
    if operation == "create":
        result = resource.create(model=DEFAULT_MODEL, input="hi", stream=True)
    else:
        result = resource.retrieve("resp_stream_1", stream=True)
    stream = result.parse() if raw_response else result

    if drain:
        assert len(list(stream)) == 1
    else:
        next(stream)
        stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if expected_reasons is None:
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    else:
        assert (
            span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
            == expected_reasons
        )


@pytest.mark.parametrize("operation", ["create", "retrieve"])
@pytest.mark.parametrize("read_mode", ["closed", "full_raw", "consumed"])
def test_responses_raw_response_stream_unparsed_finish_reasons(
    span_exporter,
    instrument_no_content,
    operation,
    read_mode,
):
    client = OpenAI(
        api_key="x",
        base_url="http://mock/v1",
        max_retries=0,
        http_client=_httpx.Client(
            transport=_httpx.MockTransport(_non_terminal_responses_sse_handler)
        ),
    )
    resource = client.responses.with_raw_response
    if operation == "create":
        raw = resource.create(model=DEFAULT_MODEL, input="hi", stream=True)
    else:
        raw = resource.retrieve("resp_stream_1", stream=True)

    if read_mode == "consumed":
        assert raw.http_response.read()
    elif read_mode == "full_raw":
        assert b"".join(raw.http_response.iter_raw())
    else:
        raw.http_response.close()
        assert not raw.http_response.is_stream_consumed

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    if read_mode in ("consumed", "full_raw"):
        assert (
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
            not in span.attributes
        )
    else:
        assert span.attributes[
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS
        ] == ("interrupted",)


def _completed_responses_sse_body() -> bytes:
    event = {
        "type": "response.completed",
        "sequence_number": 1,
        "response": {
            "id": "resp_completed_1",
            "object": "response",
            "created_at": 1,
            "model": DEFAULT_MODEL,
            "status": "completed",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "hi",
                            "annotations": [],
                        }
                    ],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 12,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 17,
            },
        },
    }
    return f"event: response.completed\ndata: {json.dumps(event)}\n\n".encode()


def _assert_completed_stream_span(span_exporter, event) -> None:
    assert event.type == "response.completed"
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert ErrorAttributes.ERROR_TYPE not in span.attributes
    assert (
        span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID]
        == "resp_completed_1"
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
    )
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5


def test_responses_stream_response_close_during_pending_read_preserves_terminal_event(
    span_exporter, instrument_no_content
):
    """Closing ``stream.response`` during a read defers to the read's event."""
    _skip_if_not_latest()

    class _CloseDuringReadStream(_httpx.SyncByteStream):
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.stream_wrapper = None
            self.closed = False

        def __iter__(self):
            assert self.stream_wrapper is not None
            self.stream_wrapper.response.close()
            assert not span_exporter.get_finished_spans()
            yield self._body

        def close(self) -> None:
            self.closed = True

    byte_stream = _CloseDuringReadStream(_completed_responses_sse_body())
    with _httpx.Client(
        transport=_httpx.MockTransport(
            lambda _request: _httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=byte_stream,
            )
        )
    ) as http_client:
        client = OpenAI(
            api_key="x",
            base_url="http://mock/v1",
            max_retries=0,
            http_client=http_client,
        )
        stream = client.responses.create(
            model=DEFAULT_MODEL, input="hi", stream=True
        )
        byte_stream.stream_wrapper = stream
        try:
            event = next(stream)
        finally:
            byte_stream.stream_wrapper = None

    assert byte_stream.closed
    _assert_completed_stream_span(span_exporter, event)
