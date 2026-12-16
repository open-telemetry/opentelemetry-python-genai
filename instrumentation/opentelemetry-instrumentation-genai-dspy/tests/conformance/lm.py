# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: language model (inference) execution for DSPy."""

from __future__ import annotations

from typing import Any

import dspy

from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    ExpectedViolation,
    Scenario,
)
from opentelemetry.test_util_genai.instrumentor import instrument


def _attr(span: dict[str, Any], name: str) -> Any:
    for entry in span["attributes"]:
        if entry["name"] == name:
            return entry["value"]
    return None


class _FakeEngine:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def complete(self, request: Any) -> Any:
        return self._handler(request)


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
        super().__init__(
            model=model,
            model_type=model_type,
            engine=_FakeEngine(self._complete),
            cache=False,
            **kwargs,
        )

    def _complete(self, _request: Any) -> Any:
        resp_text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return dspy.lm15.Response(
            id="chatcmpl-123",
            model="gpt-4o-2024-05-13",
            message=dspy.lm15.Message.assistant(
                dspy.lm15.TextPart(str(resp_text))
            ),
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
                }
            },
        )


class LMScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
        "gen_ai.client.inference.usage.cache_read.input_tokens",
        "gen_ai.client.inference.usage.cache_write.input_tokens",
        "gen_ai.client.inference.usage.reasoning.output_tokens",
    )
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
        ),
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            DSPyInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            lm = FakeLM(responses=["Paris"])
            lm(
                dspy.lm15.Request(
                    model=lm.model,
                    messages=[
                        dspy.lm15.Message(
                            role="user",
                            parts=[
                                dspy.lm15.TextPart(
                                    text="What is the capital of France?"
                                ),
                                dspy.lm15.AudioPart(
                                    data="aGVsbG8=",
                                    media_type="audio/wav",
                                ),
                                dspy.lm15.VideoPart(
                                    data="aGVsbG8=",
                                    media_type="video/mp4",
                                ),
                            ],
                        )
                    ],
                )
            )

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        span = next(
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "chat"
        )
        expected_usage = {
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 5,
            "gen_ai.usage.cache_read.input_tokens": 4,
            "gen_ai.usage.cache_write.input_tokens": 2,
            "gen_ai.usage.reasoning.output_tokens": 3,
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
        for name, expected in expected_usage.items():
            assert _attr(span, name) == expected, name

        assert _attr(span, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [
                    {
                        "type": "text",
                        "content": "What is the capital of France?",
                    },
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
                ],
            }
        ]


class LMResponsesScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
        ),
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from ..conftest import run_mock_server

        with (
            run_mock_server() as server,
            instrument(
                DSPyInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ),
        ):
            lm = dspy.LM(
                "openai/gpt-4o-mini",
                api_base=server.url,
                api_key="local-test-key",
                cache=False,
                num_retries=0,
                timeout=5,
                temperature=0.2,
                max_tokens=40,
            )
            lm("Describe the weather.")
            assert len(server.requests) == 1
            assert server.requests[0]["path"] == "/v1/responses"

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        span = next(
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "chat"
        )
        assert _attr(span, "gen_ai.response.id") == "resp-mock-001"
        assert _attr(span, "gen_ai.usage.input_tokens") == 25
        assert _attr(span, "gen_ai.usage.output_tokens") == 12
        assert _attr(span, "gen_ai.usage.cache_read.input_tokens") == 5
        assert _attr(span, "gen_ai.usage.cache_write.input_tokens") == 8
        assert _attr(span, "gen_ai.usage.reasoning.output_tokens") == 3
        assert _attr(span, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [
                    {"type": "text", "content": "Describe the weather."}
                ],
            }
        ]
        assert _attr(span, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": "This is a response from the mock server.",
                    }
                ],
                "finish_reason": "stop",
            }
        ]


class _StreamProgram(dspy.Module):
    def __init__(self, lm: dspy.LM) -> None:
        super().__init__()
        self.lm = lm

    def forward(self, request: dspy.lm15.Request) -> dspy.Prediction:
        response = self.lm(request)
        text = "".join(
            part.text
            for part in response.message.parts
            if isinstance(part, dspy.lm15.TextPart)
        )
        return dspy.Prediction(answer=text)


class LMStreamingScenario(Scenario):
    expected_spans = {"chat": 1}
    expected_metrics = (
        "gen_ai.client.inference.duration",
        "gen_ai.client.inference.operation.input_tokens",
        "gen_ai.client.inference.operation.output_tokens",
        "gen_ai.client.inference.usage.input_tokens",
        "gen_ai.client.inference.usage.output_tokens",
    )
    expected_violations = (
        ExpectedViolation(
            advice_id="genai_expected_attribute_missing",
            message_substring="server.address",
        ),
    )

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        from ..conftest import run_mock_server

        with (
            run_mock_server() as server,
            instrument(
                DSPyInstrumentor(),
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
                content_capture="SPAN_ONLY",
            ),
        ):
            lm = dspy.LM(
                "openai/gpt-4o-mini",
                model_type="chat",
                api_base=server.url,
                api_key="local-test-key",
                cache=False,
                num_retries=0,
                timeout=5,
                temperature=0.2,
                max_tokens=40,
            )
            stream_fn = dspy.streamify(
                _StreamProgram(lm),
                is_async_program=False,
                async_streaming=False,
            )
            items = list(
                stream_fn(
                    request=dspy.lm15.Request(
                        model=lm.model,
                        messages=[
                            dspy.lm15.Message(
                                role="user",
                                parts=[
                                    dspy.lm15.TextPart(
                                        text="Describe the weather."
                                    ),
                                    dspy.lm15.AudioPart(
                                        data="aGVsbG8=",
                                        media_type="audio/wav",
                                    ),
                                ],
                            )
                        ],
                    )
                )
            )
            assert len(items) > 1
            assert isinstance(items[-1], dspy.Prediction)
            assert items[-1].answer == "This is a mock streamed response."
            assert len(server.requests) == 1
            assert server.requests[0]["path"] == "/v1/chat/completions"
            assert server.requests[0]["body"].get("stream") is True

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        span = next(
            entry["span"]
            for entry in report["samples"]
            if "span" in entry
            and _attr(entry["span"], "gen_ai.operation.name") == "chat"
        )
        assert _attr(span, "gen_ai.response.id") == "chatcmpl-mock-stream-001"
        assert _attr(span, "gen_ai.response.finish_reasons") == ["stop"]
        assert _attr(span, "gen_ai.usage.input_tokens") == 25
        assert _attr(span, "gen_ai.usage.output_tokens") == 6
        assert _attr(span, "gen_ai.input.messages") == [
            {
                "role": "user",
                "parts": [
                    {"type": "text", "content": "Describe the weather."},
                    {
                        "type": "blob",
                        "modality": "audio",
                        "mime_type": "audio/wav",
                    },
                ],
            }
        ]
        assert _attr(span, "gen_ai.output.messages") == [
            {
                "role": "assistant",
                "parts": [
                    {
                        "type": "text",
                        "content": "This is a mock streamed response.",
                    }
                ],
                "finish_reason": "stop",
            }
        ]
