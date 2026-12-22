# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from unittest import TestCase
from unittest.mock import patch

import pytest

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import server_attributes
from opentelemetry.trace import INVALID_SPAN, SpanKind
from opentelemetry.trace.status import StatusCode
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import FetchResponseInvocation
from opentelemetry.util.genai.types import (
    Error,
    FunctionToolDefinition,
    OutputMessage,
    TextPart,
)

# TODO: use the semconv constants once these attributes are released in
# opentelemetry-semantic-conventions.
GEN_AI_REQUEST_STREAM_CURSOR = "gen_ai.request.stream_cursor"
GEN_AI_RESPONSE_STATUS = "gen_ai.response.status"

RESPONSE_ID = "resp_123"


class _FetchResponseTestBase(TestCase):
    def setUp(self) -> None:
        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(
            SimpleSpanProcessor(self.span_exporter)
        )
        self.metric_reader = InMemoryMetricReader()
        self.meter_provider = MeterProvider(
            metric_readers=[self.metric_reader]
        )
        self.handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )

    def _fetch_response(self, **kwargs) -> FetchResponseInvocation:
        response_id = kwargs.pop("response_id", RESPONSE_ID)
        return self.handler.fetch_response(
            "openai", response_id=response_id, **kwargs
        )

    def _get_finished_spans(self):
        return self.span_exporter.get_finished_spans()

    def _get_metrics(self):
        metrics = {}
        data = self.metric_reader.get_metrics_data()
        for resource_metric in data.resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                for metric in scope_metric.metrics:
                    metrics[metric.name] = metric
        return metrics


class TelemetryHandlerFetchResponseTest(_FetchResponseTestBase):
    # ------------------------------------------------------------------
    # span creation
    # ------------------------------------------------------------------

    def test_fetch_response_creates_span(self) -> None:
        invocation = self._fetch_response()
        self.assertIsNot(invocation.span, INVALID_SPAN)
        invocation.stop()

    def test_span_name_omits_the_high_cardinality_response_id(self) -> None:
        self._fetch_response().stop()

        spans = self._get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].name, "fetch_response")

    def test_span_kind_is_client(self) -> None:
        self._fetch_response().stop()

        self.assertEqual(self._get_finished_spans()[0].kind, SpanKind.CLIENT)

    def test_records_monotonic_start(self) -> None:
        with patch("timeit.default_timer", return_value=42.0):
            invocation = self._fetch_response()
        self.assertEqual(invocation._monotonic_start_s, 42.0)
        invocation.stop()

    # ------------------------------------------------------------------
    # required and conditionally required attributes
    # ------------------------------------------------------------------

    def test_required_attributes_are_set_at_span_creation(self) -> None:
        invocation = self._fetch_response()

        attrs = invocation.span.attributes
        self.assertEqual(attrs[GenAI.GEN_AI_OPERATION_NAME], "fetch_response")
        self.assertEqual(attrs[GenAI.GEN_AI_PROVIDER_NAME], "openai")
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_ID], RESPONSE_ID)
        invocation.stop()

    def test_response_id_is_exposed(self) -> None:
        invocation = self._fetch_response()
        self.assertEqual(invocation.response_id, RESPONSE_ID)
        invocation.stop()

    def test_request_stream_set_at_creation(self) -> None:
        invocation = self._fetch_response(request_stream=True)

        self.assertIs(invocation.request_stream, True)
        # gen_ai.request.stream is not sampling-relevant on fetch_response.
        self.assertNotIn(
            GenAI.GEN_AI_REQUEST_STREAM, invocation.span.attributes
        )
        invocation.stop()
        attrs = self._get_finished_spans()[0].attributes
        self.assertIs(attrs[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertIsInstance(attrs[GenAI.GEN_AI_REQUEST_STREAM], bool)
        metric_points = self._get_metrics()[
            "gen_ai.client.operation.duration"
        ].data.data_points
        self.assertNotIn(
            GenAI.GEN_AI_REQUEST_STREAM, metric_points[0].attributes
        )

    def test_request_stream_set_at_creation_recorded_on_fail(self) -> None:
        invocation = self._fetch_response(request_stream=True)
        self.assertNotIn(
            GenAI.GEN_AI_REQUEST_STREAM, invocation.span.attributes
        )
        invocation.fail(ValueError("boom"))

        attrs = self._get_finished_spans()[0].attributes
        self.assertIs(attrs[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertIsInstance(attrs[GenAI.GEN_AI_REQUEST_STREAM], bool)

    def test_request_stream_set_after_construction_lands_on_span(self) -> None:
        invocation = self._fetch_response()
        invocation.request_stream = True
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertIs(attrs[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertIsInstance(attrs[GenAI.GEN_AI_REQUEST_STREAM], bool)

    def test_suppressed_fetch_response_propagates_request_stream(self) -> None:
        with self._fetch_response():
            inner = self._fetch_response()
            inner.request_stream = True
            inner.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertIs(attrs[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertIsInstance(attrs[GenAI.GEN_AI_REQUEST_STREAM], bool)

    def test_request_stream_false_omits_attribute(self) -> None:
        invocation = self._fetch_response(request_stream=False)
        self.assertNotIn(
            GenAI.GEN_AI_REQUEST_STREAM, invocation.span.attributes
        )
        invocation.request_stream = False
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertNotIn(GenAI.GEN_AI_REQUEST_STREAM, attrs)

    def test_stop_sets_server_address_and_port(self) -> None:
        self._fetch_response(
            server_address="api.openai.com", server_port=8080
        ).stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(
            attrs[server_attributes.SERVER_ADDRESS], "api.openai.com"
        )
        self.assertEqual(attrs[server_attributes.SERVER_PORT], 8080)

    def test_stop_sets_stream_cursor(self) -> None:
        invocation = self._fetch_response()
        invocation.stream_cursor = "42"
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(attrs[GEN_AI_REQUEST_STREAM_CURSOR], "42")

    # ------------------------------------------------------------------
    # recommended attributes
    # ------------------------------------------------------------------

    def test_stop_sets_response_model_status_and_finish_reasons(self) -> None:
        invocation = self._fetch_response()
        invocation.response_model_name = "gpt-4o-mini-2024-07-18"
        invocation.response_status = "completed"
        invocation.finish_reasons = ["stop"]
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(
            attrs[GenAI.GEN_AI_RESPONSE_MODEL], "gpt-4o-mini-2024-07-18"
        )
        self.assertEqual(attrs[GEN_AI_RESPONSE_STATUS], "completed")
        self.assertEqual(
            attrs[GenAI.GEN_AI_RESPONSE_FINISH_REASONS], ("stop",)
        )

    def test_stop_sets_response_service_tier_on_span_only(self) -> None:
        invocation = self._fetch_response()
        invocation.response_service_tier = "default"
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(attrs["gen_ai.response.service_tier"], "default")
        (point,) = self._get_metrics()[
            "gen_ai.client.operation.duration"
        ].data.data_points
        self.assertNotIn("gen_ai.response.service_tier", point.attributes)

    def test_stop_omits_unset_attributes(self) -> None:
        self._fetch_response().stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertNotIn(GenAI.GEN_AI_RESPONSE_MODEL, attrs)
        self.assertNotIn(GEN_AI_RESPONSE_STATUS, attrs)
        self.assertNotIn(GenAI.GEN_AI_RESPONSE_FINISH_REASONS, attrs)
        self.assertNotIn(GenAI.GEN_AI_REQUEST_STREAM, attrs)
        self.assertNotIn(GEN_AI_REQUEST_STREAM_CURSOR, attrs)
        self.assertNotIn("gen_ai.response.service_tier", attrs)
        self.assertNotIn(server_attributes.SERVER_ADDRESS, attrs)
        self.assertNotIn(server_attributes.SERVER_PORT, attrs)

    def test_stop_sets_custom_attributes(self) -> None:
        invocation = self._fetch_response()
        invocation.attributes["openai.api.type"] = "responses"
        invocation.stop()

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(attrs["openai.api.type"], "responses")

    # ------------------------------------------------------------------
    # metrics — a fetch performs no inference, so no token usage
    # ------------------------------------------------------------------

    def _assert_fetch_usage_on_span_only(
        self, error: ValueError | None = None
    ) -> None:
        invocation = self._fetch_response()
        invocation.input_tokens = 23
        invocation.output_tokens = 6
        invocation.cache_read_input_tokens = 8
        invocation.cache_write_input_tokens = 2
        invocation.thinking_tokens = 3
        if error is None:
            invocation.stop()
        else:
            invocation.fail(error)

        (span,) = self._get_finished_spans()
        for key, expected in (
            (GenAI.GEN_AI_USAGE_INPUT_TOKENS, 23),
            (GenAI.GEN_AI_USAGE_OUTPUT_TOKENS, 6),
            (GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, 8),
            ("gen_ai.usage.cache_write.input_tokens", 2),
            (GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, 3),
        ):
            self.assertIs(type(span.attributes[key]), int)
            self.assertEqual(span.attributes[key], expected)
        metrics = self._get_metrics()
        self.assertEqual(set(metrics), {"gen_ai.client.operation.duration"})
        (point,) = metrics["gen_ai.client.operation.duration"].data.data_points
        self.assertEqual(point.count, 1)
        self.assertFalse(
            any(k.startswith("gen_ai.usage.") for k in point.attributes)
        )
        if error is not None:
            self.assertEqual(span.status.status_code, StatusCode.ERROR)
            self.assertEqual(span.attributes["error.type"], "ValueError")
            self.assertEqual(point.attributes["error.type"], "ValueError")

    def test_fetch_records_original_usage_only_on_span(self) -> None:
        self._assert_fetch_usage_on_span_only()

    def test_failed_fetch_records_original_usage_only_on_span(self) -> None:
        self._assert_fetch_usage_on_span_only(ValueError("failed after usage"))

    def test_fetches_keep_usage_on_spans_when_chat_usage_is_unset(
        self,
    ) -> None:
        with self.handler.inference(
            "openai", request_model="gpt-4o-mini"
        ) as chat:
            with self._fetch_response() as poll:
                poll.input_tokens = 25
                poll.output_tokens = 12
            chat.response_id = RESPONSE_ID

        with self._fetch_response() as later:
            later.input_tokens = 25
            later.output_tokens = 12

        completed, inference, reread = self._get_finished_spans()
        self.assertEqual(completed.parent.span_id, inference.context.span_id)
        self.assertIsNone(reread.parent)
        for span in (completed, inference, reread):
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_RESPONSE_ID], RESPONSE_ID
            )
        self.assertFalse(
            any(k.startswith("gen_ai.usage.") for k in inference.attributes)
        )
        for span in (completed, reread):
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_OPERATION_NAME], "fetch_response"
            )
            for key, expected in (
                (GenAI.GEN_AI_USAGE_INPUT_TOKENS, 25),
                (GenAI.GEN_AI_USAGE_OUTPUT_TOKENS, 12),
            ):
                self.assertIs(type(span.attributes[key]), int)
                self.assertEqual(span.attributes[key], expected)

        metrics = self._get_metrics()
        token_histograms = (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
        )
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.operation.duration",
                "gen_ai.client.inference.duration",
                *token_histograms,
            },
        )
        (duration,) = metrics[
            "gen_ai.client.operation.duration"
        ].data.data_points
        self.assertEqual(duration.count, 2)
        self.assertEqual(
            duration.attributes[GenAI.GEN_AI_OPERATION_NAME], "fetch_response"
        )
        for name in token_histograms:
            (point,) = metrics[name].data.data_points
            self.assertEqual(
                point.attributes[GenAI.GEN_AI_OPERATION_NAME], "chat"
            )
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, 0)

    def test_suppressed_fetch_keeps_zero_totals_and_omits_zero_details(
        self,
    ) -> None:
        with self._fetch_response():
            inner = self._fetch_response()
            inner.input_tokens = 0
            inner.output_tokens = 0
            inner.cache_read_input_tokens = 0
            inner.cache_write_input_tokens = 0
            inner.thinking_tokens = 0
            inner.stop()

        (span,) = self._get_finished_spans()
        for key in (
            GenAI.GEN_AI_USAGE_INPUT_TOKENS,
            GenAI.GEN_AI_USAGE_OUTPUT_TOKENS,
        ):
            self.assertIs(type(span.attributes[key]), int)
            self.assertEqual(span.attributes[key], 0)
        for key in (
            GenAI.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            "gen_ai.usage.cache_write.input_tokens",
            GenAI.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
        ):
            self.assertNotIn(key, span.attributes)

    def test_stop_records_duration_without_token_usage(self) -> None:
        invocation = self._fetch_response()
        invocation.response_model_name = "gpt-4o-mini-2024-07-18"
        invocation.stop()

        (span,) = self._get_finished_spans()
        self.assertFalse(
            any(k.startswith("gen_ai.usage.") for k in span.attributes)
        )
        metrics = self._get_metrics()
        self.assertEqual(set(metrics), {"gen_ai.client.operation.duration"})

        duration = metrics["gen_ai.client.operation.duration"]
        (point,) = duration.data.data_points
        self.assertEqual(
            point.attributes[GenAI.GEN_AI_OPERATION_NAME], "fetch_response"
        )
        self.assertEqual(
            point.attributes[GenAI.GEN_AI_RESPONSE_MODEL],
            "gpt-4o-mini-2024-07-18",
        )
        # High cardinality — must stay off the metric.
        self.assertNotIn(GenAI.GEN_AI_RESPONSE_ID, point.attributes)

    # ------------------------------------------------------------------
    # fail
    # ------------------------------------------------------------------

    def test_fail_sets_error_status_and_type(self) -> None:
        invocation = self._fetch_response()
        invocation.fail(Error(message="not found", type="NotFoundError"))

        span = self._get_finished_spans()[0]
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.status.description, "not found")
        self.assertEqual(span.attributes["error.type"], "NotFoundError")

    def test_fail_with_exception_instance(self) -> None:
        invocation = self._fetch_response()
        invocation.fail(ValueError("oops"))

        span = self._get_finished_spans()[0]
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.attributes["error.type"], "ValueError")

    def test_fail_records_error_type_on_duration_metric(self) -> None:
        self._fetch_response().fail(ValueError("oops"))

        duration = self._get_metrics()["gen_ai.client.operation.duration"]
        (point,) = duration.data.data_points
        self.assertEqual(point.attributes["error.type"], "ValueError")

    # ------------------------------------------------------------------
    # context manager
    # ------------------------------------------------------------------

    def test_context_manager_ends_span(self) -> None:
        with self._fetch_response() as invocation:
            self.assertIsInstance(invocation, FetchResponseInvocation)

        spans = self._get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].status.status_code, StatusCode.UNSET)

    def test_context_manager_reraises_exception(self) -> None:
        with pytest.raises(ValueError, match="fetch failed"):
            with self._fetch_response():
                raise ValueError("fetch failed")

        span = self._get_finished_spans()[0]
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.attributes["error.type"], "ValueError")

    def test_fetch_response_with_explicit_context(self) -> None:
        parent_inv = self._fetch_response(response_id="parent_resp")
        parent_inv.stop()
        tracer = self.tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("ambient") as ambient_span:
            child_inv = self._fetch_response(
                response_id="child_resp", context=parent_inv.context
            )
            child_inv.stop()

        spans = self._get_finished_spans()
        child_span = next(
            s
            for s in spans
            if s.attributes.get(GenAI.GEN_AI_RESPONSE_ID) == "child_resp"
        )
        parent_span = next(
            s
            for s in spans
            if s.attributes.get(GenAI.GEN_AI_RESPONSE_ID) == "parent_resp"
        )
        self.assertEqual(
            child_span.parent.span_id, parent_span.context.span_id
        )
        self.assertNotEqual(
            child_span.parent.span_id, ambient_span.get_span_context().span_id
        )
        self.assertEqual(
            child_span.context.trace_id, parent_span.context.trace_id
        )

    def test_fetch_response_with_attach_to_context_false(self) -> None:
        from opentelemetry.trace import get_current_span

        tracer = self.tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("ambient") as ambient_span:
            inv = self._fetch_response(
                response_id="detached_resp", _attach_to_context=False
            )
            self.assertEqual(get_current_span(), ambient_span)
            inv.stop()
            self.assertEqual(get_current_span(), ambient_span)

        spans = self._get_finished_spans()
        detached_span = next(
            s
            for s in spans
            if s.attributes.get(GenAI.GEN_AI_RESPONSE_ID) == "detached_resp"
        )
        self.assertIsNotNone(detached_span.parent)
        self.assertEqual(
            detached_span.parent.span_id,
            ambient_span.get_span_context().span_id,
        )


class TelemetryHandlerFetchResponseContentTest(_FetchResponseTestBase):
    # ------------------------------------------------------------------
    # opt-in content
    # ------------------------------------------------------------------

    def _fetch_with_content(
        self, handler: TelemetryHandler | None = None
    ) -> None:
        if handler is not None:
            invocation = handler.fetch_response(
                "openai", response_id=RESPONSE_ID
            )
        else:
            invocation = self._fetch_response()
        invocation.output_messages = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="This is a test.")],
                finish_reason="stop",
            )
        ]
        invocation.system_instruction = [
            TextPart(content="You are a helpful assistant.")
        ]
        invocation.tool_definitions = [
            FunctionToolDefinition(
                name="get_weather", description=None, parameters=None
            )
        ]
        invocation.stop()

    def test_content_captured_on_span_when_enabled(self) -> None:
        with patch.dict(
            os.environ,
            {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
        ):
            handler = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            self._fetch_with_content(handler)

        attrs = self._get_finished_spans()[0].attributes
        self.assertEqual(
            attrs[GenAI.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "This is a test.", "type": "text"},),
                    "finish_reason": "stop",
                },
            ),
        )
        self.assertEqual(
            attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS],
            ({"content": "You are a helpful assistant.", "type": "text"},),
        )
        # A fetched response carries no input messages.
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, attrs)

    def test_content_suppressed_on_span_when_disabled(self) -> None:
        self._fetch_with_content()

        attrs = self._get_finished_spans()[0].attributes
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, attrs)
        self.assertNotIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, attrs)

    def test_content_suppressed_on_span_in_event_only_mode(self) -> None:
        with patch.dict(
            os.environ,
            {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "EVENT_ONLY"},
        ):
            handler = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            self._fetch_with_content(handler)

        attrs = self._get_finished_spans()[0].attributes
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, attrs)
        self.assertNotIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, attrs)
