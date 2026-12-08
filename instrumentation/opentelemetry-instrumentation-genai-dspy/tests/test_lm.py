# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for DSPy LM (inference) instrumentation."""

from __future__ import annotations

import asyncio
import copy
import threading
from collections.abc import Mapping
from contextlib import closing
from typing import Any
from unittest import mock

import dspy
import pytest
from dspy.utils import DummyLM

try:
    from litellm.types.utils import (
        CachedTokensDetails,
        CompletionTokensDetailsWrapper,
        PromptTokensDetailsWrapper,
    )
    from litellm.types.utils import (
        Usage as LiteLLMUsage,
    )
except ModuleNotFoundError:
    CachedTokensDetails = None
    CompletionTokensDetailsWrapper = None
    PromptTokensDetailsWrapper = None
    LiteLLMUsage = None

from opentelemetry import trace
from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.instrumentation.genai.dspy.utils import (
    extract_lm_input_messages,
    parse_provider_and_model,
    resolve_provider,
    resolve_request_model,
)
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import StatusCode

_USES_CUSTOM_ENGINE = not hasattr(dspy.BaseLM, "forward")


class AttrDict(dict):
    """Dictionary supporting attribute access for cross-DSPy-version compatibility."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def _build_lm15_usage(usage_spec: Mapping[str, Any] | object) -> Any:
    if isinstance(usage_spec, dspy.lm15.Usage):
        return usage_spec

    def _get(obj: Any, key: str) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key)
        return getattr(obj, key, None)

    prompt_details = _get(usage_spec, "prompt_tokens_details")
    if prompt_details is None:
        prompt_details = _get(usage_spec, "input_tokens_details")
    completion_details = _get(usage_spec, "completion_tokens_details")
    if completion_details is None:
        completion_details = _get(usage_spec, "output_tokens_details")

    in_tokens = _get(usage_spec, "prompt_tokens")
    if in_tokens is None:
        in_tokens = _get(usage_spec, "input_tokens")
    out_tokens = _get(usage_spec, "completion_tokens")
    if out_tokens is None:
        out_tokens = _get(usage_spec, "output_tokens")

    cache_read = _get(usage_spec, "cache_read_tokens")
    if cache_read is None and prompt_details is not None:
        cache_read = _get(prompt_details, "cached_tokens")

    cache_write = _get(usage_spec, "cache_write_tokens")
    if cache_write is None and prompt_details is not None:
        cache_write = _get(prompt_details, "cache_write_tokens")
        if cache_write is None:
            cache_write = _get(prompt_details, "cache_creation_tokens")

    reasoning = _get(usage_spec, "reasoning_tokens")
    if reasoning is None and completion_details is not None:
        reasoning = _get(completion_details, "reasoning_tokens")
        if reasoning is None:
            reasoning = _get(completion_details, "thinking_tokens")

    input_audio = (
        _get(prompt_details, "audio_tokens")
        if prompt_details is not None
        else None
    )
    if input_audio is None:
        input_audio = _get(usage_spec, "input_audio_tokens")

    output_audio = (
        _get(completion_details, "audio_tokens")
        if completion_details is not None
        else None
    )
    if output_audio is None:
        output_audio = _get(usage_spec, "output_audio_tokens")

    return dspy.lm15.Usage(
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        input_audio_tokens=input_audio,
        output_audio_tokens=output_audio,
    )


class _ScriptedEngine:
    def __init__(self, handler: Any, stream_handler: Any = None) -> None:
        self._handler = handler
        self._stream_handler = stream_handler
        self.requests: list[Any] = []
        self.stream_requests: list[Any] = []

    def complete(self, request: Any) -> Any:
        self.requests.append(request)
        return self._handler(request)

    def stream(self, request: Any) -> Any:
        self.stream_requests.append(request)
        if self._stream_handler is not None:
            return self._stream_handler(request)
        return dspy.lm15.response_to_events(self._handler(request))


class _ScriptedAsyncEngine:
    def __init__(self, handler: Any, stream_handler: Any = None) -> None:
        self._handler = handler
        self._stream_handler = stream_handler
        self.requests: list[Any] = []
        self.stream_requests: list[Any] = []

    async def complete(self, request: Any) -> Any:
        self.requests.append(request)
        result = self._handler(request)
        if hasattr(result, "__await__"):
            return await result
        return result

    async def stream(self, request: Any) -> Any:
        self.stream_requests.append(request)
        if self._stream_handler is not None:
            async for event in self._stream_handler(request):
                yield event
            return
        result = self._handler(request)
        if hasattr(result, "__await__"):
            result = await result
        for event in dspy.lm15.response_to_events(result):
            yield event


class FakeLM(dspy.LM):
    """Test helper inheriting directly from dspy.LM."""

    def __init__(
        self,
        responses: list[str] | None = None,
        model: str = "openai/gpt-4o",
        model_type: str = "chat",
        **kwargs: Any,
    ) -> None:
        self._responses = list(responses or ["Paris"])
        self._idx = 0
        if _USES_CUSTOM_ENGINE:
            kwargs.pop("api_key", None)
            kwargs.setdefault("cache", False)
            super().__init__(
                model=model,
                model_type=model_type,
                engine=_ScriptedEngine(self._complete_lm15),
                async_engine=_ScriptedAsyncEngine(self._complete_lm15),
                **kwargs,
            )
        else:
            super().__init__(
                model=model,
                api_key="fake-api-key",
                model_type=model_type,
                **kwargs,
            )

    def _next_usage_spec(self) -> Mapping[str, Any] | object:
        return {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }

    def _complete_lm15(self, request: Any) -> Any:
        resp_text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        usage_spec = self._next_usage_spec()
        if isinstance(usage_spec, Mapping):
            provider_data = {"usage": dict(usage_spec)}
        elif hasattr(usage_spec, "model_dump"):
            provider_data = {"usage": usage_spec.model_dump()}
        else:
            provider_data = None
        return dspy.lm15.Response(
            id="chatcmpl-123",
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(
                dspy.lm15.TextPart(str(resp_text))
            ),
            finish_reason="stop",
            usage=_build_lm15_usage(usage_spec),
            provider_data=provider_data,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        resp_text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        choice = AttrDict(
            {
                "message": AttrDict(
                    {
                        "content": str(resp_text),
                        "role": "assistant",
                        "reasoning_content": None,
                        "tool_calls": None,
                    }
                ),
                "finish_reason": "stop",
            }
        )
        return AttrDict(
            {
                "choices": [choice],
                "model": "gpt-4o-2024-05-13",
                "id": "chatcmpl-123",
                "usage": self._next_usage_spec(),
            }
        )

    async def aforward(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


def test_lm_call_sync_prompt(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM(responses=["Paris"])
        res = lm("What is the capital of France?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gpt-4o"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "openai"
    assert span.attributes[GenAI.GEN_AI_REQUEST_MODEL] == "gpt-4o"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-2024-05-13"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5

    input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(input_messages) == 1
    assert input_messages[0]["role"] == "user"
    assert (
        input_messages[0]["parts"][0]["content"]
        == "What is the capital of France?"
    )

    output_messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == "Paris"
    assert output_messages[0]["finish_reason"] == "stop"


def test_lm_call_sync_messages(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM(responses=["Berlin"])
        if _USES_CUSTOM_ENGINE:
            res = lm(
                dspy.lm15.Request(
                    model=lm.model,
                    messages=[dspy.lm15.Message.user("Capital of Germany?")],
                )
            )
        else:
            res = lm(
                messages=[{"role": "user", "content": "Capital of Germany?"}]
            )

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(input_messages) == 1
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Capital of Germany?"


@pytest.mark.anyio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "capture_content", [True, False], ids=["span", "none"]
)
async def test_lm_inline_audio_video_exported_as_contentless_blob_parts(
    asynchronous: bool,
    capture_content: bool,
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "data": "aGVsbG8=",
                    "media_type": "audio/wav",
                },
                {
                    "type": "video",
                    "data": "aGVsbG8=",
                    "media_type": "video/mp4",
                },
            ],
        }
    ]
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY" if capture_content else "NO_CONTENT",
    ):
        lm = FakeLM(responses=["Described"])
        if asynchronous:
            res = await lm.acall(messages=messages)
        else:
            res = lm(messages=messages)

    assert res is not None
    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    if capture_content:
        assert attrs[GenAI.GEN_AI_INPUT_MESSAGES] == (
            {
                "role": "user",
                "parts": (
                    {
                        "type": "blob",
                        "modality": "audio",
                        "mime_type": "audio/wav",
                    },
                    {
                        "type": "blob",
                        "modality": "video",
                        "mime_type": "video/mp4",
                    },
                ),
            },
        )
        for part in attrs[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"]:
            assert "content" not in part
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in attrs
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in attrs


def test_lm_call_request_parameters(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["42"])
    res = lm(
        "Compute meaning",
        temperature=0.7,
        max_tokens=100,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.2,
        stop=["STOP"],
        seed=42,
        n=2,
    )

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAI.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.attributes[GenAI.GEN_AI_REQUEST_MAX_TOKENS] == 100
    assert span.attributes[GenAI.GEN_AI_REQUEST_TOP_P] == 0.9
    assert span.attributes[GenAI.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.5
    assert span.attributes[GenAI.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.2
    assert span.attributes[GenAI.GEN_AI_REQUEST_STOP_SEQUENCES] == ("STOP",)
    assert span.attributes[GenAI.GEN_AI_REQUEST_SEED] == 42
    assert span.attributes[GenAI.GEN_AI_REQUEST_CHOICE_COUNT] == 2


def _make_request(lm: FakeLM, **kwargs: Any) -> Any:
    if hasattr(dspy, "lm15"):
        return dspy.lm15.Request(
            model=lm.model,
            messages=[
                dspy.lm15.Message(
                    role="user",
                    parts=[dspy.lm15.TextPart(text="Capital of France?")],
                )
            ],
            config=dspy.lm15.Config(**kwargs),
        )
    from dspy.clients.base_lm import LMRequest

    return LMRequest.from_call(
        model=lm.model,
        prompt="Capital of France?",
        **kwargs,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "parameter,value,attribute,unset_attribute",
    [
        (
            "temperature",
            0.2,
            GenAI.GEN_AI_REQUEST_TEMPERATURE,
            GenAI.GEN_AI_REQUEST_MAX_TOKENS,
        ),
        (
            "max_tokens",
            37,
            GenAI.GEN_AI_REQUEST_MAX_TOKENS,
            GenAI.GEN_AI_REQUEST_TEMPERATURE,
        ),
    ],
)
async def test_explicit_request_parameters(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    use_async: bool,
    parameter: str,
    value: float,
    attribute: str,
    unset_attribute: str,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM(temperature=0.9, max_tokens=100)
        request = _make_request(lm, **{parameter: value})

        if _USES_CUSTOM_ENGINE:
            if use_async:
                await lm.acall(request=request)
                recorded_request = lm.async_engine.requests[-1]
            else:
                lm(request=request)
                recorded_request = lm.engine.requests[-1]
            assert getattr(recorded_request.config, parameter) == value
        else:
            method = "aforward" if use_async else "forward"
            with mock.patch.object(
                lm, method, wraps=getattr(lm, method)
            ) as forward:
                if use_async:
                    await lm.acall(request=request)
                else:
                    lm(request=request)
            expected_kwarg = forward.call_args.kwargs.get(
                parameter
            ) or forward.call_args.kwargs.get("max_completion_tokens")
            assert expected_kwarg == value

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[attribute] == value
    if _USES_CUSTOM_ENGINE:
        assert unset_attribute not in span.attributes
    input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert len(input_messages) == 1
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"] == (
        {"type": "text", "content": "Capital of France?"},
    )


def test_lm_call_typed_response(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = DetailedUsageLM(
            responses=["Rome"],
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"audio_tokens": 2},
                "completion_tokens_details": {"audio_tokens": 3},
            },
        )
        if hasattr(dspy, "lm15"):
            req = dspy.lm15.Request(
                model="openai/gpt-4o",
                messages=[
                    dspy.lm15.Message(
                        role="user",
                        parts=[dspy.lm15.TextPart(text="Capital of Italy?")],
                    )
                ],
            )
            res = lm(req)
            assert hasattr(res, "text") or hasattr(res, "outputs")
        else:
            with dspy.context(experimental=True):
                res = lm("Capital of Italy?")
            assert hasattr(res, "outputs")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-2024-05-13"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes["gen_ai.usage.audio.input_tokens"] == 2
    assert span.attributes["gen_ai.usage.audio.output_tokens"] == 3

    output_messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["finish_reason"] == "stop"


def test_lm_call_text_model_type(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["Madrid"], model_type="text")
    res = lm("Capital of Spain?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gpt-4o"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"


def test_lm_call_gemini_provider(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["Madrid"], model="gemini/gemini-1.5-pro")
    res = lm("Capital of Spain?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gemini-1.5-pro"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.gemini"


def test_lm_call_vertex_provider(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["Madrid"], model="vertex_ai/gemini-1.5-pro")
    res = lm("Capital of Spain?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gemini-1.5-pro"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.vertex_ai"


@pytest.mark.parametrize(
    "model",
    ["mistral/mistral-large-latest", "mistral_ai/mistral-large-latest"],
)
def test_lm_call_mistral_provider(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
    model: str,
) -> None:
    lm = FakeLM(responses=["Paris"], model=model)
    res = lm("Capital of France?")

    assert res is not None

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "chat mistral-large-latest"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "mistral"


def test_lm_call_model_name_only_provider(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["Madrid"], model="gemini-1.5-flash")
    res = lm("Capital of Spain?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gemini-1.5-flash"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_PROVIDER_NAME] == "gcp.gemini"


def test_lm_call_error(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    if _USES_CUSTOM_ENGINE:
        from dspy.utils.exceptions import LMUnexpectedError

        def _fail(_request: Any) -> Any:
            raise RuntimeError("Model unreachable")

        lm = dspy.LM(
            "openai/gpt-4o",
            engine=_ScriptedEngine(_fail),
            num_retries=0,
            cache=False,
        )
        with pytest.raises(LMUnexpectedError, match="Model unreachable"):
            lm("Hello")
        expected_error_type = "dspy.utils.exceptions.LMUnexpectedError"
    else:
        lm = FakeLM()
        with mock.patch.object(
            lm, "forward", side_effect=RuntimeError("Model unreachable")
        ):
            with pytest.raises(RuntimeError, match="Model unreachable"):
                lm("Hello")
        expected_error_type = "RuntimeError"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[error_attributes.ERROR_TYPE] == expected_error_type


@pytest.mark.anyio
async def test_lm_acall_async(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM(responses=["Tokyo"])
        res = await lm.acall("Capital of Japan?")

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.name == "chat gpt-4o"
    assert span.attributes[GenAI.GEN_AI_OPERATION_NAME] == "chat"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)

    input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert input_messages[0]["parts"][0]["content"] == "Capital of Japan?"


@pytest.mark.anyio
async def test_lm_acall_async_messages(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM(responses=["London"])
        if _USES_CUSTOM_ENGINE:
            res = await lm.acall(
                dspy.lm15.Request(
                    model=lm.model,
                    messages=[dspy.lm15.Message.user("Capital of UK?")],
                )
            )
        else:
            res = await lm.acall(
                messages=[{"role": "user", "content": "Capital of UK?"}]
            )

    assert res is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    input_messages = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert input_messages[0]["parts"][0]["content"] == "Capital of UK?"


@pytest.mark.anyio
async def test_lm_acall_async_typed_response(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = DetailedUsageLM(
        responses=["Ottawa"],
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"audio_tokens": 2},
            "completion_tokens_details": {"audio_tokens": 3},
        },
    )
    if hasattr(dspy, "lm15"):
        req = dspy.lm15.Request(
            model="openai/gpt-4o",
            messages=[
                dspy.lm15.Message(
                    role="user",
                    parts=[dspy.lm15.TextPart(text="Capital of Canada?")],
                )
            ],
        )
        res = await lm.acall(req)
        assert hasattr(res, "text") or hasattr(res, "outputs")
    else:
        with dspy.context(experimental=True):
            res = await lm.acall("Capital of Canada?")
        assert hasattr(res, "outputs")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes["gen_ai.usage.audio.input_tokens"] == 2
    assert span.attributes["gen_ai.usage.audio.output_tokens"] == 3


@pytest.mark.anyio
async def test_lm_acall_async_error(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    if _USES_CUSTOM_ENGINE:
        from dspy.utils.exceptions import LMUnexpectedError

        async def _afail(_request: Any) -> Any:
            raise ConnectionError("Network timeout")

        lm = dspy.LM(
            "openai/gpt-4o",
            engine=_ScriptedEngine(lambda _req: None),
            async_engine=_ScriptedAsyncEngine(_afail),
            num_retries=0,
            cache=False,
        )
        with pytest.raises(LMUnexpectedError, match="Network timeout"):
            await lm.acall("Hello")
        expected_error_type = "dspy.utils.exceptions.LMUnexpectedError"
    else:
        lm = FakeLM()
        with mock.patch.object(
            lm, "aforward", side_effect=ConnectionError("Network timeout")
        ):
            with pytest.raises(ConnectionError, match="Network timeout"):
                await lm.acall("Hello")
        expected_error_type = "ConnectionError"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[error_attributes.ERROR_TYPE] == expected_error_type


def test_lm_content_capture_disabled(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="false",
    ):
        lm = FakeLM(responses=["Canberra"])
        lm("Capital of Australia?")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def test_dummy_lm_not_instrumented(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    dummy = DummyLM([{"answer": "Paris"}])
    res = dummy("What is the capital of France?")
    expected = (
        ["<answer>\nParis\n</answer>"]
        if _USES_CUSTOM_ENGINE
        else ["[[ ## answer ## ]]\nParis"]
    )
    assert res == expected

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 0


def test_provider_and_model_resolution() -> None:
    assert parse_provider_and_model("openai/gpt-4o") == ("openai", "gpt-4o")
    assert parse_provider_and_model("anthropic/claude-3-5-sonnet") == (
        "anthropic",
        "claude-3-5-sonnet",
    )
    assert parse_provider_and_model("bedrock/anthropic.claude-3-sonnet") == (
        "bedrock",
        "anthropic.claude-3-sonnet",
    )
    assert parse_provider_and_model("text-completion-openai/davinci") == (
        "openai",
        "davinci",
    )
    assert parse_provider_and_model(None) == (None, None)
    assert parse_provider_and_model("gpt-4o") == (None, "gpt-4o")

    class MockLM:
        def __init__(
            self,
            model: str | None = None,
            model_name: str | None = None,
            provider: object | None = None,
        ):
            self.model = model
            self.model_name = model_name
            self.provider = provider

    class OpenAIProvider:
        pass

    assert resolve_provider(MockLM("openai/gpt-4o")) == "openai"
    assert resolve_request_model(MockLM("openai/gpt-4o")) == "gpt-4o"

    assert resolve_provider(MockLM("anthropic/claude-3")) == "anthropic"
    assert resolve_request_model(MockLM("anthropic/claude-3")) == "claude-3"

    assert (
        resolve_provider(MockLM("bedrock/anthropic.claude")) == "aws.bedrock"
    )
    assert (
        resolve_request_model(MockLM("bedrock/anthropic.claude"))
        == "anthropic.claude"
    )

    assert resolve_provider(MockLM("vertex_ai/gemini-pro")) == "gcp.vertex_ai"
    assert resolve_provider(MockLM("gemini/gemini-pro")) == "gcp.gemini"

    assert (
        resolve_provider(MockLM("custom-model", provider=OpenAIProvider()))
        == "openai"
    )
    assert (
        resolve_request_model(MockLM("custom-model", model_name="my-custom"))
        == "my-custom"
    )

    assert resolve_provider(DummyLM([])) == "dummy"
    assert resolve_request_model(DummyLM([])) == "dummy"


def test_copy_and_deepcopy_lm(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
) -> None:
    lm = FakeLM(responses=["Copy test"])
    lm_copy = copy.copy(lm)
    lm_deepcopy = copy.deepcopy(lm)

    assert lm_copy("test 1") is not None
    assert lm_deepcopy("test 2") is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.name == "chat gpt-4o"


def test_extract_message_rich_parts() -> None:
    from opentelemetry.instrumentation.genai.dspy.utils import (
        _extract_single_message,
        extract_lm_output_messages,
    )
    from opentelemetry.util.genai.types import (
        ReasoningPart,
        TextPart,
        ToolCallRequestPart,
        ToolCallResponsePart,
    )

    # 1. Tool result message dict
    tool_msg = _extract_single_message(
        {"role": "tool", "tool_call_id": "call_123", "content": "42"}
    )
    assert tool_msg is not None
    assert tool_msg.role == "tool"
    assert len(tool_msg.parts) == 1
    assert isinstance(tool_msg.parts[0], ToolCallResponsePart)
    assert tool_msg.parts[0].id == "call_123"
    assert tool_msg.parts[0].response == "42"

    # 2. Assistant message dict with tool calls and reasoning
    asst_msg = _extract_single_message(
        {
            "role": "assistant",
            "content": "Let me check.",
            "reasoning_content": "Thinking about the question...",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"query": "weather"}',
                    },
                }
            ],
        }
    )
    assert asst_msg is not None
    assert asst_msg.role == "assistant"
    assert len(asst_msg.parts) == 3
    assert isinstance(asst_msg.parts[0], ToolCallRequestPart)
    assert asst_msg.parts[0].name == "lookup"
    assert asst_msg.parts[0].arguments == {"query": "weather"}
    assert isinstance(asst_msg.parts[1], ReasoningPart)
    assert asst_msg.parts[1].content == "Thinking about the question..."
    assert isinstance(asst_msg.parts[2], TextPart)
    assert asst_msg.parts[2].content == "Let me check."

    # 3. LMMessage / Message object with thinking and tool call
    if hasattr(dspy, "lm15"):
        lm_msg = dspy.lm15.Message(
            role="assistant",
            parts=[
                dspy.lm15.ThinkingPart(text="Analyzing request"),
                dspy.lm15.ToolCallPart(
                    id="call_99", name="fetch", input={"id": 1}
                ),
                dspy.lm15.TextPart(text="Done"),
            ],
        )
    else:
        from dspy.core.types import (
            LMMessage,
            LMTextPart,
            LMThinkingPart,
            LMToolCallPart,
        )

        lm_msg = LMMessage(
            role="assistant",
            parts=[
                LMThinkingPart(text="Analyzing request"),
                LMToolCallPart(id="call_99", name="fetch", args={"id": 1}),
                LMTextPart(text="Done"),
            ],
        )
    extracted_lm_msg = _extract_single_message(lm_msg)
    assert extracted_lm_msg is not None
    assert len(extracted_lm_msg.parts) == 3
    assert isinstance(extracted_lm_msg.parts[0], ReasoningPart)
    assert extracted_lm_msg.parts[0].content == "Analyzing request"
    assert isinstance(extracted_lm_msg.parts[1], ToolCallRequestPart)
    assert extracted_lm_msg.parts[1].id == "call_99"
    assert extracted_lm_msg.parts[1].name == "fetch"
    assert isinstance(extracted_lm_msg.parts[2], TextPart)
    assert extracted_lm_msg.parts[2].content == "Done"

    # 4. extract_lm_output_messages with LMResponse / Response
    if hasattr(dspy, "lm15"):
        lm_resp = dspy.lm15.Response(
            id="chatcmpl-123",
            model="gpt-4o",
            message=dspy.lm15.Message(
                role="assistant",
                parts=[
                    dspy.lm15.ThinkingPart(text="Output thinking"),
                    dspy.lm15.TextPart(text="Result text"),
                    dspy.lm15.ToolCallPart(
                        id="call_out", name="calc", input={"a": 2}
                    ),
                ],
            ),
            finish_reason="tool_call",
            usage=dspy.lm15.Usage(
                input_tokens=10, output_tokens=5, total_tokens=15
            ),
        )
    else:
        from dspy.core.types import (
            LMResponse,
            LMThinkingPart,
            LMToolCallPart,
        )

        lm_resp = LMResponse.from_text("Result text")
        lm_resp.outputs[0].parts.insert(
            0, LMThinkingPart(text="Output thinking")
        )
        lm_resp.outputs[0].parts.append(
            LMToolCallPart(id="call_out", name="calc", args={"a": 2})
        )
    output_msgs = extract_lm_output_messages(
        lm_resp, finish_reason="tool_calls"
    )
    assert len(output_msgs) == 1
    assert len(output_msgs[0].parts) == 3
    assert isinstance(output_msgs[0].parts[0], ReasoningPart)
    assert output_msgs[0].parts[0].content == "Output thinking"
    assert isinstance(output_msgs[0].parts[1], TextPart)
    assert output_msgs[0].parts[1].content == "Result text"
    assert isinstance(output_msgs[0].parts[2], ToolCallRequestPart)
    assert output_msgs[0].parts[2].name == "calc"
    assert output_msgs[0].finish_reason in ("tool_calls", "tool_call")

    # 5. extract_lm_output_messages with legacy dict item
    legacy_msgs = extract_lm_output_messages(
        [
            {
                "text": "Answer",
                "reasoning_content": "Deep thought",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                ],
                "finish_reason": "stop",
            }
        ]
    )
    assert len(legacy_msgs) == 1
    assert len(legacy_msgs[0].parts) == 3
    assert isinstance(legacy_msgs[0].parts[0], TextPart)
    assert isinstance(legacy_msgs[0].parts[1], ReasoningPart)
    assert isinstance(legacy_msgs[0].parts[2], ToolCallRequestPart)

    # 6. capture_content=False omits tool call arguments
    no_content_msg = _extract_single_message(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"query": "weather"}',
                    },
                }
            ],
        },
        capture_content=False,
    )
    assert no_content_msg is not None
    assert isinstance(no_content_msg.parts[0], ToolCallRequestPart)
    assert no_content_msg.parts[0].arguments is None

    no_content_out = extract_lm_output_messages(
        lm_resp, finish_reason="tool_calls", capture_content=False
    )
    assert len(no_content_out) == 1
    assert isinstance(no_content_out[0].parts[2], ToolCallRequestPart)
    assert no_content_out[0].parts[2].arguments is None


def test_extract_multimodal_and_generic_parts() -> None:
    from opentelemetry.instrumentation.genai.dspy.utils import (
        _extract_part,
        _extract_single_message,
        extract_lm_output_messages,
    )
    from opentelemetry.util.genai.types import (
        BlobPart,
        GenericPart,
        UriPart,
    )

    # 1. UriPart for URL specified (image, audio, video, document, dict)
    if hasattr(dspy, "lm15"):
        lm_msg = dspy.lm15.Message(
            role="user",
            parts=[
                dspy.lm15.ImagePart(
                    url="https://example.com/img.png", media_type="image/png"
                ),
                dspy.lm15.AudioPart(
                    url="https://example.com/audio.mp3", media_type="audio/mp3"
                ),
                dspy.lm15.VideoPart(
                    url="https://example.com/video.mp4", media_type="video/mp4"
                ),
                dspy.lm15.DocumentPart(
                    url="https://example.com/doc.pdf",
                    media_type="application/pdf",
                ),
            ],
        )
    else:
        from dspy.core.types import (
            LMAudioPart,
            LMDocumentPart,
            LMImagePart,
            LMMessage,
            LMVideoPart,
        )

        lm_msg = LMMessage(
            role="user",
            parts=[
                LMImagePart(
                    url="https://example.com/img.png", media_type="image/png"
                ),
                LMAudioPart(
                    url="https://example.com/audio.mp3", media_type="audio/mp3"
                ),
                LMVideoPart(
                    url="https://example.com/video.mp4", media_type="video/mp4"
                ),
                LMDocumentPart(
                    url="https://example.com/doc.pdf",
                    media_type="application/pdf",
                ),
            ],
        )
    msg = _extract_single_message(lm_msg)
    assert msg is not None
    assert len(msg.parts) == 4
    assert msg.parts[0] == UriPart(
        mime_type="image/png",
        modality="image",
        uri="https://example.com/img.png",
    )
    assert msg.parts[1] == UriPart(
        mime_type="audio/mp3",
        modality="audio",
        uri="https://example.com/audio.mp3",
    )
    assert msg.parts[2] == UriPart(
        mime_type="video/mp4",
        modality="video",
        uri="https://example.com/video.mp4",
    )
    assert msg.parts[3] == UriPart(
        mime_type="application/pdf",
        modality="document",
        uri="https://example.com/doc.pdf",
    )

    # Dict with image_url
    dict_msg = _extract_single_message(
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/pic.jpg"},
                }
            ],
        }
    )
    assert dict_msg is not None
    assert dict_msg.parts[0] == UriPart(
        mime_type=None, modality="image", uri="https://example.com/pic.jpg"
    )

    # Data URL (data:<mime>;base64,...) decoded into BlobPart
    data_url_dict_msg = _extract_single_message(
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,aGVsbG8="},
                }
            ],
        }
    )
    assert data_url_dict_msg is not None
    assert data_url_dict_msg.parts[0] == BlobPart(
        mime_type="image/png", modality="image", content=b"hello"
    )

    if hasattr(dspy, "lm15"):
        data_url_part_msg = _extract_single_message(
            dspy.lm15.Message(
                role="user",
                parts=[
                    dspy.lm15.ImagePart(url="data:image/png;base64,aGVsbG8=")
                ],
            )
        )
    else:
        from dspy.core.types import LMImagePart, LMMessage

        data_url_part_msg = _extract_single_message(
            LMMessage(
                role="user",
                parts=[LMImagePart(url="data:image/png;base64,aGVsbG8=")],
            )
        )
    assert data_url_part_msg is not None
    assert data_url_part_msg.parts[0] == BlobPart(
        mime_type="image/png", modality="image", content=b"hello"
    )

    # 2. BlobPart for inline data (images, documents, binary, source)
    if hasattr(dspy, "lm15"):
        blob_msg = dspy.lm15.Message(
            role="user",
            parts=[
                dspy.lm15.ImagePart(data="aGVsbG8=", media_type="image/png"),
                dspy.lm15.DocumentPart(
                    data="aGVsbG8=", media_type="application/pdf"
                ),
                dspy.lm15.BinaryPart(
                    data="aGVsbG8=", media_type="application/octet-stream"
                ),
            ],
        )
    else:
        from dspy.core.types import (
            LMBinaryPart,
            LMDocumentPart,
            LMImagePart,
            LMMessage,
        )

        blob_msg = LMMessage(
            role="user",
            parts=[
                LMImagePart(data="aGVsbG8=", media_type="image/png"),
                LMDocumentPart(data="aGVsbG8=", media_type="application/pdf"),
                LMBinaryPart(
                    data="aGVsbG8=", media_type="application/octet-stream"
                ),
            ],
        )
    extracted_blob = _extract_single_message(blob_msg)
    assert extracted_blob is not None
    assert len(extracted_blob.parts) == 3
    assert extracted_blob.parts[0] == BlobPart(
        mime_type="image/png", modality="image", content=b"hello"
    )
    assert extracted_blob.parts[1] == BlobPart(
        mime_type="application/pdf", modality="document", content=b"hello"
    )
    assert extracted_blob.parts[2] == BlobPart(
        mime_type="application/octet-stream",
        modality="document",
        content=b"hello",
    )

    # LMSourcePart extracted directly and from dict
    try:
        from dspy.core.types import LMSourcePart

        assert _extract_part(
            LMSourcePart(
                type="source", data="aGVsbG8=", media_type="text/html"
            )
        ) == BlobPart(
            mime_type="text/html", modality="document", content=b"hello"
        )
    except ImportError:
        pass

    source_dict_msg = _extract_single_message(
        {
            "role": "user",
            "parts": [
                {
                    "type": "source",
                    "data": "aGVsbG8=",
                    "media_type": "text/html",
                }
            ],
        }
    )
    assert source_dict_msg is not None
    assert source_dict_msg.parts[0] == BlobPart(
        mime_type="text/html", modality="document", content=b"hello"
    )

    # 3. Inline audio / video recorded as BlobPart without content
    if hasattr(dspy, "lm15"):
        av_msg = dspy.lm15.Message(
            role="user",
            parts=[
                dspy.lm15.AudioPart(data="aGVsbG8=", media_type="audio/wav"),
                dspy.lm15.VideoPart(data="aGVsbG8=", media_type="video/mp4"),
            ],
        )
    else:
        from dspy.core.types import LMAudioPart, LMMessage, LMVideoPart

        av_msg = LMMessage(
            role="user",
            parts=[
                LMAudioPart(data="aGVsbG8=", media_type="audio/wav"),
                LMVideoPart(data="aGVsbG8=", media_type="video/mp4"),
            ],
        )
    extracted_av = _extract_single_message(av_msg)
    assert extracted_av is not None
    assert len(extracted_av.parts) == 2
    assert extracted_av.parts[0] == BlobPart(
        mime_type="audio/wav", modality="audio"
    )
    assert extracted_av.parts[1] == BlobPart(
        mime_type="video/mp4", modality="video"
    )
    assert extracted_av.parts[0].content is None
    assert extracted_av.parts[1].content is None

    av_dict_msg = _extract_single_message(
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "data": "aGVsbG8=",
                    "media_type": "audio/wav",
                },
                {
                    "type": "video",
                    "data": "aGVsbG8=",
                    "media_type": "video/mp4",
                },
            ],
        }
    )
    assert av_dict_msg is not None
    assert av_dict_msg.parts == [
        BlobPart(mime_type="audio/wav", modality="audio"),
        BlobPart(mime_type="video/mp4", modality="video"),
    ]

    # 4. GenericPart fallback for other parts (refusal, citation, custom dict, invalid b64)
    if hasattr(dspy, "lm15"):
        refusal_msg = dspy.lm15.Message(
            role="assistant",
            parts=[
                dspy.lm15.RefusalPart(text="I cannot fulfill this request."),
            ],
        )
    else:
        from dspy.core.types import LMMessage, LMRefusalPart

        refusal_msg = LMMessage(
            role="assistant",
            parts=[
                LMRefusalPart(text="I cannot fulfill this request."),
            ],
        )
    extracted_refusal = _extract_single_message(refusal_msg)
    assert extracted_refusal is not None
    assert extracted_refusal.parts[0] == GenericPart(type="refusal")

    refusal_dict_msg = _extract_single_message(
        {
            "role": "assistant",
            "parts": [{"type": "refusal", "text": "I refuse."}],
        }
    )
    assert refusal_dict_msg is not None
    assert refusal_dict_msg.parts[0] == GenericPart(type="refusal")

    invalid_b64_msg = _extract_single_message(
        {
            "role": "user",
            "parts": [{"type": "image", "data": "invalid-base64-!@#$"}],
        }
    )
    assert invalid_b64_msg is not None
    assert invalid_b64_msg.parts[0] == GenericPart(type="image")

    if hasattr(dspy, "lm15"):
        other_msg = dspy.lm15.Message(
            role="assistant",
            parts=[
                dspy.lm15.CitationPart(text="cite", title="title"),
            ],
        )
    else:
        from dspy.core.types import LMCitationPart, LMMessage

        other_msg = LMMessage(
            role="assistant",
            parts=[
                LMCitationPart(text="cite", title="title"),
            ],
        )
    extracted_other = _extract_single_message(other_msg)
    assert extracted_other is not None
    assert len(extracted_other.parts) == 1
    assert extracted_other.parts[0] == GenericPart(type="citation")

    custom_dict_msg = _extract_single_message(
        {
            "role": "user",
            "content": [
                {"type": "custom_extension", "val": 123},
            ],
        }
    )
    assert custom_dict_msg is not None
    assert len(custom_dict_msg.parts) == 1
    assert custom_dict_msg.parts[0] == GenericPart(type="custom_extension")

    # 5. Output messages with multimodal and generic parts in Response / LMResponse
    if hasattr(dspy, "lm15"):
        lm_resp = dspy.lm15.Response(
            id="chatcmpl-out",
            model="gpt-4o",
            message=dspy.lm15.Message(
                role="assistant",
                parts=[
                    dspy.lm15.TextPart(text="Text output"),
                    dspy.lm15.ImagePart(
                        url="https://example.com/out.png",
                        media_type="image/png",
                    ),
                    dspy.lm15.CitationPart(text="source", title="title"),
                ],
            ),
            finish_reason="stop",
            usage=dspy.lm15.Usage(
                input_tokens=10, output_tokens=5, total_tokens=15
            ),
        )
    else:
        from dspy.core.types import LMCitationPart, LMImagePart, LMResponse

        lm_resp = LMResponse.from_text("Text output")
        lm_resp.outputs[0].parts.append(
            LMImagePart(
                url="https://example.com/out.png", media_type="image/png"
            )
        )
        lm_resp.outputs[0].parts.append(
            LMCitationPart(text="source", title="title")
        )
    out_msgs = extract_lm_output_messages(lm_resp)
    assert len(out_msgs) == 1
    assert len(out_msgs[0].parts) == 3
    assert out_msgs[0].parts[1] == UriPart(
        mime_type="image/png",
        modality="image",
        uri="https://example.com/out.png",
    )
    assert out_msgs[0].parts[2] == GenericPart(type="citation")


def test_safe_numeric_overflow() -> None:
    from opentelemetry.instrumentation.genai.dspy.utils import (
        safe_float,
        safe_int,
    )

    assert safe_int(float("inf")) is None
    assert safe_int(float("-inf")) is None
    assert safe_int(float("nan")) is None
    assert safe_float(10**1000) is None


def test_lm_multiple_choices_different_finish_reasons(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    class MultiChoiceLM(dspy.LM):
        def __init__(self) -> None:
            self._choice_idx = 0
            if _USES_CUSTOM_ENGINE:
                super().__init__(
                    model="openai/gpt-4o",
                    model_type="chat",
                    engine=_ScriptedEngine(self._complete_lm15),
                    cache=False,
                )
            else:
                super().__init__(
                    model="openai/gpt-4o",
                    api_key="fake-api-key",
                    model_type="chat",
                )

        def _complete_lm15(self, _request: Any) -> Any:
            choices = [
                ("First choice", "stop"),
                ("Second choice", "length"),
            ]
            text, finish_reason = choices[self._choice_idx % len(choices)]
            self._choice_idx += 1
            return dspy.lm15.Response(
                id="chatcmpl-multi",
                model="gpt-4o-2024-05-13",
                message=dspy.lm15.Message.assistant(dspy.lm15.TextPart(text)),
                finish_reason=finish_reason,
                usage=dspy.lm15.Usage(input_tokens=5, output_tokens=10),
            )

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            c1 = AttrDict(
                {
                    "message": AttrDict(
                        {
                            "content": "First choice",
                            "reasoning_content": None,
                            "tool_calls": None,
                        }
                    ),
                    "finish_reason": "stop",
                }
            )
            c2 = AttrDict(
                {
                    "message": AttrDict(
                        {
                            "content": "Second choice",
                            "reasoning_content": None,
                            "tool_calls": None,
                        }
                    ),
                    "finish_reason": "length",
                }
            )
            return AttrDict(
                {
                    "choices": [c1, c2],
                    "model": "gpt-4o-2024-05-13",
                    "id": "chatcmpl-multi",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 20,
                        "total_tokens": 30,
                    },
                }
            )

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = MultiChoiceLM()
        res = lm("Tell me two things", n=2)

    assert len(res) == 2
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "stop",
        "length",
    )
    output_messages = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert len(output_messages) == 2
    assert output_messages[0]["parts"][0]["content"] == "First choice"
    assert output_messages[0]["finish_reason"] == "stop"
    assert output_messages[1]["parts"][0]["content"] == "Second choice"
    assert output_messages[1]["finish_reason"] == "length"


@pytest.mark.anyio
async def test_lm_concurrent_history_isolation(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
) -> None:
    import asyncio

    class InterleavedLM(dspy.LM):
        def __init__(self) -> None:
            if _USES_CUSTOM_ENGINE:
                super().__init__(
                    model="openai/gpt-4o",
                    model_type="chat",
                    engine=_ScriptedEngine(lambda _req: None),
                    async_engine=_ScriptedAsyncEngine(self._acomplete_lm15),
                    cache=False,
                )
            else:
                super().__init__(
                    model="openai/gpt-4o",
                    api_key="fake-api-key",
                    model_type="chat",
                )

        async def _acomplete_lm15(self, request: Any) -> Any:
            call_id = (request.config.extensions or {}).get("call_id")
            delay = 0.05 if call_id == "call-1" else 0.01
            await asyncio.sleep(delay)
            return dspy.lm15.Response(
                id=f"id-{call_id}",
                model=f"gpt-4o-{call_id}",
                message=dspy.lm15.Message.assistant(
                    dspy.lm15.TextPart(f"Result for {call_id}")
                ),
                finish_reason="stop",
                usage=dspy.lm15.Usage(
                    input_tokens=5 if call_id == "call-1" else 10,
                    output_tokens=5,
                ),
            )

        async def aforward(self, *args: Any, **kwargs: Any) -> Any:
            call_id = kwargs.get("call_id")
            delay = 0.05 if call_id == "call-1" else 0.01
            await asyncio.sleep(delay)

            resp = mock.MagicMock()
            c = mock.MagicMock()
            c.message.content = f"Result for {call_id}"
            c.message.reasoning_content = None
            c.message.tool_calls = None
            c.finish_reason = "stop"

            resp.choices = [c]
            resp.model = f"gpt-4o-{call_id}"
            resp.id = f"id-{call_id}"
            resp.usage = {
                "prompt_tokens": 5 if call_id == "call-1" else 10,
                "completion_tokens": 5,
            }
            return resp

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = InterleavedLM()
        res1, res2 = await asyncio.gather(
            lm.acall(prompt="Prompt 1", call_id="call-1"),
            lm.acall(prompt="Prompt 2", call_id="call-2"),
        )

    assert res1 is not None
    assert res2 is not None

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2

    # Map spans by their prompt content
    span_by_prompt = {}
    for s in spans:
        input_msgs = s.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        prompt_text = input_msgs[0]["parts"][0]["content"]
        span_by_prompt[prompt_text] = s

    span1 = span_by_prompt["Prompt 1"]
    span2 = span_by_prompt["Prompt 2"]

    assert span1.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-call-1"
    assert span1.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 5
    out1 = span1.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert out1[0]["parts"][0]["content"] == "Result for call-1"

    assert span2.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-call-2"
    assert span2.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    out2 = span2.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
    assert out2[0]["parts"][0]["content"] == "Result for call-2"


def test_lm_signature_binding_and_keyword_history(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def legacy_call(
        self: Any,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        self.update_history(
            entry={
                "response_model": "gpt-4o-positional",
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        )
        return ["Positional answer"]

    monkeypatch.setattr(dspy.LM, "__call__", legacy_call)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture="SPAN_ONLY",
    ):
        lm = FakeLM()
        res = lm(
            None,
            [{"role": "user", "content": "Positional message"}],
            temperature=0.3,
        )

    assert res == ["Positional answer"]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes[GenAI.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-positional"
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 3
    input_msgs = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
    assert input_msgs[0]["parts"][0]["content"] == "Positional message"


def test_lm_call_does_not_inherit_earlier_instance_history(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_history_call(self: Any, *args: Any, **kwargs: Any) -> list[str]:
        return ["Answer without history"]

    monkeypatch.setattr(dspy.LM, "__call__", no_history_call)

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        lm = FakeLM()
        lm.history = [
            {
                "response_model": "old-stale-model",
                "usage": {"prompt_tokens": 99, "completion_tokens": 88},
                "response": {"id": "old-stale-id"},
            }
        ]
        res = lm("Question")

    assert res == ["Answer without history"]
    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes or {}
    assert GenAI.GEN_AI_RESPONSE_MODEL not in attrs
    assert GenAI.GEN_AI_USAGE_INPUT_TOKENS not in attrs
    assert GenAI.GEN_AI_USAGE_OUTPUT_TOKENS not in attrs
    assert GenAI.GEN_AI_RESPONSE_ID not in attrs


@pytest.mark.skipif(not hasattr(dspy, "lm15"), reason="requires DSPy 3.4+")
def test_lm15_tool_result_id(instrument_dspy) -> None:
    from dspy.lm15 import Message, Request, TextPart, ToolResultPart

    request = Request(
        model="openai/gpt-4o",
        messages=[
            Message(role="user", parts=[TextPart(text="What is 6*7?")]),
            Message(
                role="tool",
                parts=[
                    ToolResultPart(id="call_1", content=[TextPart(text="42")])
                ],
            ),
        ],
    )

    messages = extract_lm_input_messages({"request": request})

    assert messages[1].parts[0].id == "call_1"


class DetailedUsageLM(FakeLM):
    def __init__(
        self, usage: Mapping[str, Any] | object | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._usage = (
            usage
            if usage is not None
            else LiteLLMUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                prompt_tokens_details=PromptTokensDetailsWrapper(
                    cached_tokens=4,
                    cache_write_tokens=2,
                    text_tokens=6,
                    image_tokens=3,
                    audio_tokens=1,
                    cached_tokens_details=CachedTokensDetails(
                        text_tokens=2,
                        image_tokens=1,
                        audio_tokens=1,
                    ),
                ),
                completion_tokens_details=CompletionTokensDetailsWrapper(
                    reasoning_tokens=3,
                    text_tokens=4,
                    image_tokens=1,
                    audio_tokens=2,
                ),
            )
        )

    def _next_usage_spec(self) -> Mapping[str, Any] | object:
        return self._usage


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content_capture",
    ["SPAN_ONLY", "NO_CONTENT"],
    ids=["span_only", "no_content"],
)
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "usage,expected_attrs,omitted_attrs",
    [
        pytest.param(
            None,
            {
                GenAI.GEN_AI_USAGE_INPUT_TOKENS: 10,
                GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 5,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 4,
                "gen_ai.usage.cache_write.input_tokens": 2,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 3,
                "gen_ai.usage.text.input_tokens": 6,
                "gen_ai.usage.image.input_tokens": 3,
                "gen_ai.usage.audio.input_tokens": 1,
                "gen_ai.usage.text.cache_read.input_tokens": 2,
                "gen_ai.usage.image.cache_read.input_tokens": 1,
                "gen_ai.usage.audio.cache_read.input_tokens": 1,
                "gen_ai.usage.text.output_tokens": 4,
                "gen_ai.usage.image.output_tokens": 1,
                "gen_ai.usage.audio.output_tokens": 2,
            },
            (),
            id="prompt_and_completion_details",
            marks=pytest.mark.skipif(
                LiteLLMUsage is None, reason="requires litellm"
            ),
        ),
        pytest.param(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {
                    "cached_tokens": 4,
                    "cache_write_tokens": 2,
                    "text_tokens": 6,
                    "image_tokens": 3,
                    "audio_tokens": 1,
                    "cached_tokens_details": {
                        "text_tokens": 2,
                        "image_tokens": 1,
                        "audio_tokens": 1,
                    },
                },
                "completion_tokens_details": {
                    "reasoning_tokens": 3,
                    "text_tokens": 4,
                    "image_tokens": 1,
                    "audio_tokens": 2,
                },
            },
            {
                GenAI.GEN_AI_USAGE_INPUT_TOKENS: 10,
                GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 5,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 4,
                "gen_ai.usage.cache_write.input_tokens": 2,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 3,
                "gen_ai.usage.text.input_tokens": 6,
                "gen_ai.usage.image.input_tokens": 3,
                "gen_ai.usage.audio.input_tokens": 1,
                "gen_ai.usage.text.cache_read.input_tokens": 2,
                "gen_ai.usage.image.cache_read.input_tokens": 1,
                "gen_ai.usage.audio.cache_read.input_tokens": 1,
                "gen_ai.usage.text.output_tokens": 4,
                "gen_ai.usage.image.output_tokens": 1,
                "gen_ai.usage.audio.output_tokens": 2,
            },
            (),
            id="prompt_and_completion_details_dict",
        ),
        pytest.param(
            {
                "input_tokens": 12,
                "output_tokens": 7,
                "input_tokens_details": {
                    "cached_tokens": 5,
                    "cache_creation_tokens": 3,
                    "text_tokens": 8,
                    "image_tokens": 4,
                },
                "output_tokens_details": {
                    "thinking_tokens": 2,
                    "text_tokens": 5,
                    "audio_tokens": 2,
                },
            },
            {
                GenAI.GEN_AI_USAGE_INPUT_TOKENS: 12,
                GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 7,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 5,
                "gen_ai.usage.cache_write.input_tokens": 3,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 2,
                "gen_ai.usage.text.input_tokens": 8,
                "gen_ai.usage.image.input_tokens": 4,
                "gen_ai.usage.text.output_tokens": 5,
                "gen_ai.usage.audio.output_tokens": 2,
            },
            (
                "gen_ai.usage.audio.input_tokens",
                "gen_ai.usage.image.output_tokens",
            ),
            id="input_and_output_details_aliases",
        ),
        pytest.param(
            {
                "input_tokens": 9,
                "output_tokens": 4,
                "cache_read_tokens": 3,
                "cache_write_tokens": 1,
                "reasoning_tokens": 2,
                "input_audio_tokens": 2,
                "output_audio_tokens": 3,
            },
            {
                GenAI.GEN_AI_USAGE_INPUT_TOKENS: 9,
                GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 4,
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 3,
                "gen_ai.usage.cache_write.input_tokens": 1,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 2,
                "gen_ai.usage.audio.input_tokens": 2,
                "gen_ai.usage.audio.output_tokens": 3,
            },
            (
                "gen_ai.usage.text.input_tokens",
                "gen_ai.usage.image.input_tokens",
                "gen_ai.usage.text.output_tokens",
                "gen_ai.usage.image.output_tokens",
            ),
            id="lm15_usage_fields",
        ),
        pytest.param(
            {
                "input_tokens": 8,
                "output_tokens": 3,
                "input_audio_tokens": 5,
                "output_audio_tokens": 6,
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 2,
                    "text_tokens": 0,
                    "image_tokens": None,
                    "audio_tokens": 0,
                },
                "output_tokens_details": {
                    "reasoning_tokens": 0,
                    "text_tokens": 0,
                    "audio_tokens": 0,
                },
            },
            {
                GenAI.GEN_AI_USAGE_INPUT_TOKENS: 8,
                GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 3,
                "gen_ai.usage.cache_write.input_tokens": 2,
            },
            (
                GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
                "gen_ai.usage.text.input_tokens",
                "gen_ai.usage.image.input_tokens",
                "gen_ai.usage.audio.input_tokens",
                "gen_ai.usage.text.output_tokens",
                "gen_ai.usage.audio.output_tokens",
            ),
            id="zero_and_missing_values",
        ),
    ],
)
async def test_lm_call_cached_and_reasoning_tokens(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    content_capture: str,
    use_async: bool,
    usage: Mapping[str, Any] | object | None,
    expected_attrs: dict[str, int],
    omitted_attrs: tuple[str, ...],
) -> None:
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        lm = DetailedUsageLM(usage=usage)
        if use_async:
            await lm.acall("Capital of France?")
        else:
            lm("Capital of France?")

    (span,) = span_exporter.get_finished_spans()
    for key, value in expected_attrs.items():
        assert span.attributes[key] == value
    for key in omitted_attrs:
        assert key not in span.attributes
    if content_capture == "NO_CONTENT":
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES in span.attributes


@pytest.mark.skipif(not hasattr(dspy, "lm15"), reason="requires DSPy 3.4+")
def test_lm_native_backend_finish_reason(
    instrument_dspy, span_exporter
) -> None:
    from dspy._vendor.lm15.testing import FakeLM as FakeEngine
    from dspy.lm15 import Message, Response, TextPart, Usage

    response = Response(
        id="resp_1",
        model="gpt-4o-2024-05-13",
        message=Message(role="assistant", parts=[TextPart(text="Paris")]),
        finish_reason="length",
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    lm = dspy.LM(
        "openai/gpt-4o",
        engine=FakeEngine(responses=[response]),
        cache=False,
    )
    assert lm("Capital of France?") == ["Paris"]

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "resp_1"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)


@pytest.mark.skipif(not hasattr(dspy, "lm15"), reason="requires DSPy 3.4+")
def test_lm_native_backend_finish_reasons_multiple(
    instrument_dspy, span_exporter
) -> None:
    from dspy._vendor.lm15.testing import FakeLM as FakeEngine
    from dspy.lm15 import Message, Response, TextPart, Usage

    response1 = Response(
        id="resp_1",
        model="gpt-4o-2024-05-13",
        message=Message(role="assistant", parts=[TextPart(text="Paris")]),
        finish_reason="length",
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    response2 = Response(
        id="resp_2",
        model="gpt-4o-2024-05-13",
        message=Message(role="assistant", parts=[TextPart(text="London")]),
        finish_reason="stop",
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    lm = dspy.LM(
        "openai/gpt-4o",
        engine=FakeEngine(responses=[response1, response2]),
        cache=False,
    )
    assert lm("Capital of France?", n=2) == ["Paris", "London"]

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "resp_1"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
        "length",
        "stop",
    )


def test_lm_call_disable_history_keeps_response_metadata(
    instrument_dspy, span_exporter
) -> None:
    with dspy.context(disable_history=True):
        FakeLM()("Capital of France?")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-2024-05-13"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "chatcmpl-123"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5


@pytest.mark.anyio
async def test_lm_acall_disable_history_keeps_response_metadata(
    instrument_dspy, span_exporter
) -> None:
    with dspy.context(disable_history=True):
        await FakeLM().acall("Capital of France?")

    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-2024-05-13"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "chatcmpl-123"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ custom engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_lm_native_multi_candidate_usage_breakdown(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    responses = [
        dspy.lm15.Response(
            id="resp_1",
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(dspy.lm15.TextPart("Paris")),
            finish_reason="stop",
            usage=dspy.lm15.Usage(
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=4,
                cache_write_tokens=2,
                reasoning_tokens=3,
                input_audio_tokens=1,
                output_audio_tokens=2,
            ),
            provider_data={
                "usage": {
                    "prompt_tokens_details": {
                        "text_tokens": 6,
                        "image_tokens": 3,
                        "audio_tokens": 1,
                        "cached_tokens_details": {
                            "text_tokens": 2,
                            "image_tokens": 1,
                            "audio_tokens": 1,
                        },
                    },
                    "completion_tokens_details": {
                        "text_tokens": 4,
                        "image_tokens": 1,
                        "audio_tokens": 2,
                    },
                }
            },
        ),
        dspy.lm15.Response(
            id="resp_2",
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(dspy.lm15.TextPart("Lyon")),
            finish_reason="length",
            usage=dspy.lm15.Usage(
                input_tokens=12,
                output_tokens=7,
                cache_read_tokens=5,
                cache_write_tokens=3,
                reasoning_tokens=2,
                input_audio_tokens=2,
                output_audio_tokens=3,
            ),
            provider_data={
                "usage": {
                    "input_tokens_details": {
                        "text_tokens": 8,
                        "image_tokens": 4,
                        "audio_tokens": 2,
                        "cached_tokens_details": {
                            "text_tokens": 3,
                            "audio_tokens": 2,
                        },
                    },
                    "output_tokens_details": {
                        "text_tokens": 5,
                        "image_tokens": 2,
                        "audio_tokens": 3,
                    },
                }
            },
        ),
    ]
    idx = 0

    def _next(_request: Any) -> Any:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    lm = dspy.LM(
        "openai/gpt-4o",
        engine=_ScriptedEngine(_next),
        async_engine=_ScriptedAsyncEngine(_next),
        cache=True,
    )
    prompt = f"Two French cities ({use_async})?"
    if use_async:
        res = await lm.acall(prompt, n=2)
    else:
        res = lm(prompt, n=2)
    assert res == ["Paris", "Lyon"]

    (span,) = span_exporter.get_finished_spans()
    expected_attrs = {
        GenAI.GEN_AI_USAGE_INPUT_TOKENS: 22,
        GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 12,
        GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 9,
        "gen_ai.usage.cache_write.input_tokens": 5,
        GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 5,
        "gen_ai.usage.text.input_tokens": 14,
        "gen_ai.usage.image.input_tokens": 7,
        "gen_ai.usage.audio.input_tokens": 3,
        "gen_ai.usage.text.cache_read.input_tokens": 5,
        "gen_ai.usage.image.cache_read.input_tokens": 1,
        "gen_ai.usage.audio.cache_read.input_tokens": 3,
        "gen_ai.usage.text.output_tokens": 9,
        "gen_ai.usage.image.output_tokens": 3,
        "gen_ai.usage.audio.output_tokens": 5,
    }
    for key, value in expected_attrs.items():
        assert span.attributes[key] == value
        assert type(span.attributes[key]) is int

    # Cached repeat must not emit leaked provider_data modality breakdowns.
    span_exporter.clear()
    if use_async:
        cached_res = await lm.acall(prompt, n=2)
    else:
        cached_res = lm(prompt, n=2)
    assert cached_res == ["Paris", "Lyon"]
    assert idx == 2

    (cached_span,) = span_exporter.get_finished_spans()
    for key in expected_attrs:
        assert key not in cached_span.attributes


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ custom engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_lm_cached_explicit_request_omits_usage(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    lm = DetailedUsageLM(
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {
                "cached_tokens": 4,
                "cache_write_tokens": 2,
                "text_tokens": 6,
                "image_tokens": 3,
                "audio_tokens": 1,
                "cached_tokens_details": {
                    "text_tokens": 2,
                    "image_tokens": 1,
                    "audio_tokens": 1,
                },
            },
            "completion_tokens_details": {
                "reasoning_tokens": 3,
                "text_tokens": 4,
                "image_tokens": 1,
                "audio_tokens": 2,
            },
        },
        cache=True,
    )
    request = dspy.lm15.Request(
        model=lm.model,
        messages=[dspy.lm15.Message.user(f"Cached request ({use_async})?")],
    )

    if use_async:
        res1 = await lm.acall(request)
    else:
        res1 = lm(request)
    assert res1.text == "Paris"

    expected_attrs = {
        GenAI.GEN_AI_USAGE_INPUT_TOKENS: 10,
        GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 5,
        GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 4,
        "gen_ai.usage.cache_write.input_tokens": 2,
        GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 3,
        "gen_ai.usage.text.input_tokens": 6,
        "gen_ai.usage.image.input_tokens": 3,
        "gen_ai.usage.audio.input_tokens": 1,
        "gen_ai.usage.text.cache_read.input_tokens": 2,
        "gen_ai.usage.image.cache_read.input_tokens": 1,
        "gen_ai.usage.audio.cache_read.input_tokens": 1,
        "gen_ai.usage.text.output_tokens": 4,
        "gen_ai.usage.image.output_tokens": 1,
        "gen_ai.usage.audio.output_tokens": 2,
    }
    (miss_span,) = span_exporter.get_finished_spans()
    for key, value in expected_attrs.items():
        assert miss_span.attributes[key] == value

    span_exporter.clear()
    if use_async:
        res2 = await lm.acall(request)
        assert len(lm.async_engine.requests) == 1
    else:
        res2 = lm(request)
        assert len(lm.engine.requests) == 1
    assert res2.text == "Paris"

    (hit_span,) = span_exporter.get_finished_spans()
    for key in expected_attrs:
        assert key not in hit_span.attributes


class _StreamProgram(dspy.Module):
    def __init__(
        self,
        lm: dspy.LM,
        done_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.done_event = done_event

    def forward(self, question: str) -> dspy.Prediction:
        try:
            outputs = self.lm(question)
            return dspy.Prediction(answer=outputs[0])
        finally:
            if self.done_event is not None:
                self.done_event.set()

    async def aforward(self, question: str) -> dspy.Prediction:
        try:
            outputs = await self.lm.acall(question)
            return dspy.Prediction(answer=outputs[0])
        finally:
            if self.done_event is not None:
                self.done_event.set()


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ streaming engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode",
    [
        "sync_generator",
        "sync_program_async_stream",
        "async_program_async_stream",
    ],
)
@pytest.mark.parametrize("content_capture", ["SPAN_ONLY", "NO_CONTENT"])
async def test_lm_streamify_completion(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    mode: str,
    content_capture: str,
) -> None:
    def _no_complete(_request: Any) -> Any:
        raise AssertionError("complete() must not be called while streaming")

    usage = dspy.lm15.Usage(
        input_tokens=14,
        output_tokens=8,
        cache_read_tokens=4,
        cache_write_tokens=2,
        reasoning_tokens=3,
        input_audio_tokens=1,
        output_audio_tokens=2,
    )
    provider_data = {
        "usage": {
            "prompt_tokens": 14,
            "completion_tokens": 8,
            "prompt_tokens_details": {
                "cached_tokens": 4,
                "cache_write_tokens": 2,
                "text_tokens": 13,
                "audio_tokens": 1,
            },
            "completion_tokens_details": {
                "reasoning_tokens": 3,
                "text_tokens": 6,
                "audio_tokens": 2,
            },
        }
    }

    def _sync_stream(_request: Any) -> Any:
        yield dspy.lm15.StreamStartEvent(
            id="resp-stream-1", model="gpt-4o-2024-05-13"
        )
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("Hello "))
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("world"))
        yield dspy.lm15.StreamEndEvent(
            finish_reason="stop",
            usage=usage,
            provider_data=provider_data,
        )

    async def _async_stream(_request: Any) -> Any:
        yield dspy.lm15.StreamStartEvent(
            id="resp-stream-1", model="gpt-4o-2024-05-13"
        )
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("Hello "))
        await asyncio.sleep(0)
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("world"))
        yield dspy.lm15.StreamEndEvent(
            finish_reason="stop",
            usage=usage,
            provider_data=provider_data,
        )

    sync_engine = _ScriptedEngine(_no_complete, stream_handler=_sync_stream)
    async_engine = _ScriptedAsyncEngine(
        _no_complete, stream_handler=_async_stream
    )
    lm = dspy.LM(
        "openai/gpt-4o",
        cache=False,
        num_retries=0,
        engine=sync_engine,
        async_engine=async_engine,
    )

    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        content_capture=content_capture,
    ):
        program = _StreamProgram(lm)
        if mode == "sync_generator":
            stream_fn = dspy.streamify(
                program, is_async_program=False, async_streaming=False
            )
            items = list(stream_fn(question="Greet me"))
        else:
            is_async = mode == "async_program_async_stream"
            stream_fn = dspy.streamify(
                program, is_async_program=is_async, async_streaming=True
            )
            items = [item async for item in stream_fn(question="Greet me")]

    assert not trace.get_current_span().is_recording()
    predictions = [i for i in items if isinstance(i, dspy.Prediction)]
    assert len(predictions) == 1
    assert predictions[0].answer == "Hello world"
    assert len(items) > 1
    assert sync_engine.requests == []
    assert async_engine.requests == []
    if mode == "async_program_async_stream":
        assert len(async_engine.stream_requests) == 1
        assert sync_engine.stream_requests == []
    else:
        assert len(sync_engine.stream_requests) == 1
        assert async_engine.stream_requests == []

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes[GenAI.GEN_AI_RESPONSE_ID] == "resp-stream-1"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_MODEL] == "gpt-4o-2024-05-13"
    assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    expected_usage = {
        GenAI.GEN_AI_USAGE_INPUT_TOKENS: 14,
        GenAI.GEN_AI_USAGE_OUTPUT_TOKENS: 8,
        GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 4,
        "gen_ai.usage.cache_write.input_tokens": 2,
        GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 3,
        "gen_ai.usage.text.input_tokens": 13,
        "gen_ai.usage.audio.input_tokens": 1,
        "gen_ai.usage.text.output_tokens": 6,
        "gen_ai.usage.audio.output_tokens": 2,
    }
    for key, value in expected_usage.items():
        assert span.attributes[key] == value
        assert type(span.attributes[key]) is int

    if content_capture == "SPAN_ONLY":
        inputs = span.attributes[GenAI.GEN_AI_INPUT_MESSAGES]
        outputs = span.attributes[GenAI.GEN_AI_OUTPUT_MESSAGES]
        assert len(inputs) == 1
        assert inputs[0]["role"] == "user"
        assert inputs[0]["parts"] == ({"type": "text", "content": "Greet me"},)
        assert len(outputs) == 1
        assert outputs[0]["role"] == "assistant"
        assert outputs[0]["parts"] == (
            {"type": "text", "content": "Hello world"},
        )
        assert outputs[0]["finish_reason"] == "stop"
    else:
        assert GenAI.GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GenAI.GEN_AI_OUTPUT_MESSAGES not in span.attributes


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ streaming engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode",
    [
        "sync_generator",
        "sync_program_async_stream",
        "async_program_async_stream",
    ],
)
async def test_lm_streamify_interruption(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    mode: str,
) -> None:
    def _no_complete(_request: Any) -> Any:
        raise AssertionError("complete() must not be called while streaming")

    def _sync_stream(_request: Any) -> Any:
        yield dspy.lm15.StreamStartEvent(
            id="resp-err-1", model="gpt-4o-2024-05-13"
        )
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("partial"))
        raise dspy.lm15.ProviderError("stream interrupted", provider="openai")

    async def _async_stream(_request: Any) -> Any:
        yield dspy.lm15.StreamStartEvent(
            id="resp-err-1", model="gpt-4o-2024-05-13"
        )
        yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("partial"))
        await asyncio.sleep(0)
        raise dspy.lm15.ProviderError("stream interrupted", provider="openai")

    lm = dspy.LM(
        "openai/gpt-4o",
        cache=False,
        num_retries=0,
        engine=_ScriptedEngine(_no_complete, stream_handler=_sync_stream),
        async_engine=_ScriptedAsyncEngine(
            _no_complete, stream_handler=_async_stream
        ),
    )

    chunks: list[Any] = []
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        program = _StreamProgram(lm)
        with pytest.raises(dspy.utils.exceptions.LMProviderError):
            if mode == "sync_generator":
                stream_fn = dspy.streamify(
                    program, is_async_program=False, async_streaming=False
                )
                for item in stream_fn(question="Greet me"):
                    chunks.append(item)
            else:
                is_async = mode == "async_program_async_stream"
                stream_fn = dspy.streamify(
                    program, is_async_program=is_async, async_streaming=True
                )
                async for item in stream_fn(question="Greet me"):
                    chunks.append(item)

    assert len(chunks) >= 1
    assert not trace.get_current_span().is_recording()
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert (
        span.attributes[error_attributes.ERROR_TYPE]
        == "dspy.utils.exceptions.LMProviderError"
    )
    assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ streaming engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode",
    [
        "sync_generator",
        "sync_program_async_stream",
        "async_program_async_stream",
    ],
)
async def test_lm_streamify_early_closure(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
    span_exporter,
    mode: str,
) -> None:
    def _no_complete(_request: Any) -> Any:
        raise AssertionError("complete() must not be called while streaming")

    release_sync = threading.Event()
    sync_stream_closed = threading.Event()
    async_stream_closed = False
    program_done = threading.Event()

    def _sync_stream(_request: Any) -> Any:
        try:
            yield dspy.lm15.StreamStartEvent(
                id="resp-close-1", model="gpt-4o-2024-05-13"
            )
            yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("chunk-0"))
            if mode == "sync_program_async_stream":
                release_sync.wait(timeout=5)
            for idx in range(1, 5):
                yield dspy.lm15.StreamDeltaEvent(
                    dspy.lm15.TextDelta(f" chunk-{idx}")
                )
            yield dspy.lm15.StreamEndEvent(
                finish_reason="stop",
                usage=dspy.lm15.Usage(input_tokens=5, output_tokens=5),
            )
        finally:
            sync_stream_closed.set()

    async def _async_stream(_request: Any) -> Any:
        nonlocal async_stream_closed
        try:
            yield dspy.lm15.StreamStartEvent(
                id="resp-close-1", model="gpt-4o-2024-05-13"
            )
            yield dspy.lm15.StreamDeltaEvent(dspy.lm15.TextDelta("chunk-0"))
            await asyncio.sleep(10)
            yield dspy.lm15.StreamEndEvent(
                finish_reason="stop",
                usage=dspy.lm15.Usage(input_tokens=5, output_tokens=1),
            )
        finally:
            async_stream_closed = True

    lm = dspy.LM(
        "openai/gpt-4o",
        cache=False,
        num_retries=0,
        engine=_ScriptedEngine(_no_complete, stream_handler=_sync_stream),
        async_engine=_ScriptedAsyncEngine(
            _no_complete, stream_handler=_async_stream
        ),
    )

    received: list[Any] = []
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ):
        program = _StreamProgram(lm, done_event=program_done)
        if mode == "sync_generator":
            stream_fn = dspy.streamify(
                program, is_async_program=False, async_streaming=False
            )
            with closing(stream_fn(question="Greet me")) as gen:
                for item in gen:
                    received.append(item)
                    break
            assert program_done.wait(timeout=5)
            assert sync_stream_closed.is_set()
        else:
            is_async = mode == "async_program_async_stream"
            stream_fn = dspy.streamify(
                program, is_async_program=is_async, async_streaming=True
            )
            got_first = asyncio.Event()

            async def _consume() -> None:
                async for item in stream_fn(question="Greet me"):
                    received.append(item)
                    got_first.set()

            task = asyncio.create_task(_consume())
            await got_first.wait()
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release_sync.set()
            assert await asyncio.to_thread(program_done.wait, 5)
            if is_async:
                assert async_stream_closed
            else:
                assert sync_stream_closed.is_set()

    assert len(received) == 1
    assert not trace.get_current_span().is_recording()
    (span,) = span_exporter.get_finished_spans()
    if mode == "sync_generator":
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes[GenAI.GEN_AI_RESPONSE_FINISH_REASONS] == (
            "stop",
        )
        assert span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS] == 5
        assert span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    else:
        assert span.status.status_code == StatusCode.ERROR
        expected_error = (
            "asyncio.exceptions.CancelledError"
            if mode == "async_program_async_stream"
            else "dspy.utils.exceptions.LMUnexpectedError"
        )
        assert span.attributes[error_attributes.ERROR_TYPE] == expected_error
        assert GenAI.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes


@pytest.mark.skipif(
    not _USES_CUSTOM_ENGINE, reason="requires DSPy 3.5+ custom engine"
)
@pytest.mark.anyio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["list", "request"])
async def test_lm_response_id_falls_back_to_provider_data(
    instrument_dspy: DSPyInstrumentor,
    span_exporter,
    use_async: bool,
    explicit: bool,
) -> None:
    def _complete(_request: Any) -> Any:
        return dspy.lm15.Response(
            id=None,
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(dspy.lm15.TextPart("Paris")),
            finish_reason="stop",
            usage=dspy.lm15.Usage(input_tokens=4, output_tokens=2),
            provider_data={"id": "chatcmpl-from-provider-data"},
        )

    lm = dspy.LM(
        "openai/gpt-4o",
        cache=False,
        num_retries=0,
        engine=_ScriptedEngine(_complete),
        async_engine=_ScriptedAsyncEngine(_complete),
    )
    arg: Any = (
        dspy.lm15.Request(
            model=lm.model,
            messages=[dspy.lm15.Message.user("Capital of France?")],
        )
        if explicit
        else "Capital of France?"
    )
    if use_async:
        await lm.acall(arg)
    else:
        lm(arg)

    (span,) = span_exporter.get_finished_spans()
    assert (
        span.attributes[GenAI.GEN_AI_RESPONSE_ID]
        == "chatcmpl-from-provider-data"
    )
