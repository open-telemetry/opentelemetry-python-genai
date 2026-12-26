# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import unittest
from unittest.mock import patch

from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    exception_attributes,
)
from opentelemetry.util.genai._inference_invocation import (
    InferenceInvocation,
)
from opentelemetry.util.genai.completion_hook import (
    _NoOpCompletionHook,
    _SafeCompletionHook,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.stream import AbandonedStreamError
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    Error,
    OutputMessage,
    ToolCallResponsePart,
)

from .test_utils import (
    _create_input_message,
    _create_output_message,
    _create_system_instruction,
    _get_single_span,
    _get_span_attributes,
    _normalize_to_dict,
    _normalize_to_list,
)

INFERENCE_EXCEPTION_EVENT = "gen_ai.client.inference.exception"


class RateLimitError(Exception):
    pass


def _raise_rate_limit():
    raise RateLimitError("rate limit reached")


class TestTelemetryHandlerEvents(unittest.TestCase):
    def setUp(self):
        self.span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(
            SimpleSpanProcessor(self.span_exporter)
        )
        self.log_exporter = InMemoryLogRecordExporter()
        logger_provider = LoggerProvider()
        logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(self.log_exporter)
        )
        self.tracer_provider = tracer_provider
        self.logger_provider = logger_provider
        self.telemetry_handler = TelemetryHandler(
            tracer_provider=tracer_provider, logger_provider=logger_provider
        )

    def tearDown(self):
        self.span_exporter.clear()
        self.log_exporter.clear()

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_emits_llm_event(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="event-model"
        )
        invocation.input_messages = [_create_input_message("test query")]
        invocation.system_instruction = _create_system_instruction()
        invocation.conversation_id = "event-conv-id"
        invocation.temperature = 0.7
        invocation.max_tokens = 100
        invocation.response_model_name = "response-model"
        invocation.response_id = "event-response-id"
        invocation.request_service_tier = "flex"
        invocation.response_service_tier = "flex"
        invocation.input_tokens = 10
        invocation.output_tokens = 20
        invocation.output_messages = [_create_output_message("test response")]
        invocation.stop()

        # Check that event was emitted
        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record

        # Verify event name and severity
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(log_record.severity_number, SeverityNumber.DEBUG)

        # Verify event attributes
        attrs = log_record.attributes
        self.assertIsNotNone(attrs)
        self.assertEqual(attrs[GenAI.GEN_AI_OPERATION_NAME], "chat")
        self.assertEqual(attrs[GenAI.GEN_AI_REQUEST_MODEL], "event-model")
        self.assertEqual(attrs[GenAI.GEN_AI_PROVIDER_NAME], "test-provider")
        self.assertEqual(attrs[GenAI.GEN_AI_CONVERSATION_ID], "event-conv-id")
        self.assertEqual(attrs[GenAI.GEN_AI_REQUEST_TEMPERATURE], 0.7)
        self.assertEqual(attrs[GenAI.GEN_AI_REQUEST_MAX_TOKENS], 100)
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_MODEL], "response-model")
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_ID], "event-response-id")
        self.assertEqual(attrs["gen_ai.request.service_tier"], "flex")
        self.assertEqual(attrs["gen_ai.response.service_tier"], "flex")
        self.assertEqual(attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS], 10)
        self.assertEqual(attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS], 20)

        # Verify messages are in structured format (not JSON string)
        # OpenTelemetry may convert lists to tuples, so we normalize
        input_msg = _normalize_to_dict(
            _normalize_to_list(attrs[GenAI.GEN_AI_INPUT_MESSAGES])[0]
        )
        self.assertEqual(input_msg["role"], "Human")
        self.assertEqual(
            _normalize_to_list(input_msg["parts"])[0]["content"], "test query"
        )

        output_msg = _normalize_to_dict(
            _normalize_to_list(attrs[GenAI.GEN_AI_OUTPUT_MESSAGES])[0]
        )
        self.assertEqual(output_msg["role"], "AI")
        self.assertEqual(
            _normalize_to_list(output_msg["parts"])[0]["content"],
            "test response",
        )
        self.assertEqual(output_msg["finish_reason"], "stop")

        # Verify system instruction is present in event in structured format
        sys_instr = _normalize_to_dict(
            _normalize_to_list(attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS])[0]
        )
        self.assertEqual(sys_instr["content"], "You are a helpful assistant.")
        self.assertEqual(sys_instr["type"], "text")

        # Verify event context matches span context
        span = _get_single_span(self.span_exporter)
        self.assertIsNotNone(log_record.trace_id)
        self.assertIsNotNone(log_record.span_id)
        self.assertIsNotNone(span.context)
        self.assertEqual(log_record.trace_id, span.context.trace_id)
        self.assertEqual(log_record.span_id, span.context.span_id)

        # In EVENT_ONLY mode, messages must not be attached to span
        span_attrs = span.attributes or {}
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, span_attrs)
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, span_attrs)
        self.assertNotIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, span_attrs)

    def test_cached_inference_event_sets_cached_and_omits_usage(self) -> None:
        with patch("timeit.default_timer", return_value=100.0):
            invocation = self.telemetry_handler.inference(
                "test-provider", request_model="event-model"
            )
        invocation.response_model_name = "response-model"
        invocation.response_id = "event-response-id"
        invocation.input_tokens = 15
        invocation.text_input_tokens = 10
        invocation.output_tokens = 9
        invocation.text_output_tokens = 6
        invocation.cache_read_input_tokens = 4
        invocation.text_cache_read_input_tokens = 2
        invocation.cache_write_input_tokens = 3
        invocation.thinking_tokens = 2
        invocation.response_cached = True
        with patch("timeit.default_timer", return_value=100.05):
            invocation.record_stream_chunk()
        invocation.stop()

        (log,) = self.log_exporter.get_finished_logs()
        log_record = log.log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(log_record.severity_number, SeverityNumber.DEBUG)
        attrs = log_record.attributes
        self.assertIsNotNone(attrs)
        self.assertIs(attrs["gen_ai.response.cached"], True)
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_MODEL], "response-model")
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_ID], "event-response-id")
        self.assertAlmostEqual(
            attrs[GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK], 0.05, places=6
        )
        self.assertEqual(
            [key for key in attrs if key.startswith("gen_ai.usage.")], []
        )

    def test_cached_inference_fail_event_sets_cached_and_omits_usage(
        self,
    ) -> None:
        invocation = self.telemetry_handler.inference(
            "test-provider", request_model="event-model"
        )
        invocation.input_tokens = 12
        invocation.output_tokens = 4
        invocation.cache_read_input_tokens = 3
        invocation.cache_write_input_tokens = 2
        invocation.thinking_tokens = 1
        invocation.response_cached = True
        invocation.fail(ValueError("boom"))

        detail_events = [
            log.log_record
            for log in self.log_exporter.get_finished_logs()
            if log.log_record.event_name
            == "gen_ai.client.inference.operation.details"
        ]
        (log_record,) = detail_events
        attrs = log_record.attributes
        self.assertIsNotNone(attrs)
        self.assertIs(attrs["gen_ai.response.cached"], True)
        self.assertEqual(attrs[error_attributes.ERROR_TYPE], "ValueError")
        self.assertEqual(
            [key for key in attrs if key.startswith("gen_ai.usage.")], []
        )

    def test_uncached_inference_event_omits_cached_attribute(self) -> None:
        for cached in (None, False):
            invocation = self.telemetry_handler.inference(
                "test-provider", request_model="event-model"
            )
            invocation.input_tokens = 10
            invocation.output_tokens = 20
            invocation.response_cached = cached
            invocation.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 2)
        for log in logs:
            attrs = log.log_record.attributes
            self.assertNotIn("gen_ai.response.cached", attrs)
            self.assertEqual(attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS], 10)
            self.assertEqual(attrs[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS], 20)

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_event_messages_with_noop_hooks(self) -> None:
        for hook in (
            None,
            _NoOpCompletionHook(),
            _SafeCompletionHook(_NoOpCompletionHook()),
        ):
            for error in (None, Error(message="failed", type="TestError")):
                with self.subTest(
                    hook=type(hook).__name__, failed=error is not None
                ):
                    self.log_exporter.clear()
                    handler = TelemetryHandler(
                        tracer_provider=self.tracer_provider,
                        logger_provider=self.logger_provider,
                        completion_hook=hook,
                    )
                    invocation = handler.inference("test-provider")
                    invocation.input_messages = [
                        _create_input_message("test query")
                    ]
                    invocation.output_messages = [
                        _create_output_message("test response")
                    ]
                    if error is None:
                        invocation.stop()
                    else:
                        invocation.fail(error)
                    logs = self.log_exporter.get_finished_logs()
                    self.assertEqual(len(logs), 1)
                    attrs = logs[0].log_record.attributes
                    for key, content in (
                        (GenAI.GEN_AI_INPUT_MESSAGES, "test query"),
                        (GenAI.GEN_AI_OUTPUT_MESSAGES, "test response"),
                    ):
                        self.assertEqual(
                            attrs[key][0]["parts"][0]["content"], content
                        )

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_message_snapshot_precedes_completion_hook(self) -> None:
        def mutate_messages(*, inputs, outputs, **kwargs) -> None:
            inputs[0].parts[0].content = "changed"
            outputs[0].parts[0].response["result"] = "changed"
            inputs.clear()
            outputs.clear()

        hook = unittest.mock.MagicMock(on_completion=mutate_messages)
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
            completion_hook=hook,
        )
        for error in (None, Error(message="failed", type="TestError")):
            with self.subTest(failed=error is not None):
                self.log_exporter.clear()
                invocation = handler.inference("test-provider")
                invocation.input_messages = [_create_input_message("hello")]
                invocation.output_messages = [
                    OutputMessage(
                        role="assistant",
                        parts=[
                            ToolCallResponsePart(
                                response={"result": "original"}, id=None
                            )
                        ],
                    )
                ]
                if error is None:
                    invocation.stop()
                else:
                    invocation.fail(error)
                self.assertEqual(invocation.input_messages, [])
                self.assertEqual(invocation.output_messages, [])
                logs = self.log_exporter.get_finished_logs()
                self.assertEqual(len(logs), 1)
                attrs = logs[0].log_record.attributes
                input_part = attrs[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"][0]
                output_part = attrs[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"][
                    0
                ]
                self.assertEqual(input_part["content"], "hello")
                self.assertEqual(output_part["response"]["result"], "original")

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_AND_EVENT",
        },
    )
    def test_emits_llm_event_and_span(self):
        message = _create_input_message("combined test")
        chat_generation = _create_output_message("combined response")
        system_instruction = _create_system_instruction("System prompt here")

        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="combined-model"
        )
        invocation.input_messages = [message]
        invocation.system_instruction = system_instruction
        invocation.output_messages = [chat_generation]
        invocation.stop()

        # Check span was created
        span = _get_single_span(self.span_exporter)
        span_attrs = _get_span_attributes(span)
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, span_attrs)

        # Check event was emitted
        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, log_record.attributes)
        # Verify system instruction in both span and event
        self.assertIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, span_attrs)
        span_system = span_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
        self.assertEqual(span_system[0]["content"], "System prompt here")
        event_attrs = log_record.attributes
        self.assertIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, event_attrs)
        event_system = event_attrs[GenAI.GEN_AI_SYSTEM_INSTRUCTIONS]
        event_system_list = (
            list(event_system)
            if isinstance(event_system, tuple)
            else event_system
        )
        event_sys_instr = (
            dict(event_system_list[0])
            if isinstance(event_system_list[0], tuple)
            else event_system_list[0]
        )
        self.assertEqual(event_sys_instr["content"], "System prompt here")
        # Verify event context matches span context
        span = _get_single_span(self.span_exporter)
        self.assertIsNotNone(log_record.trace_id)
        self.assertIsNotNone(log_record.span_id)
        self.assertIsNotNone(span.context)
        self.assertEqual(log_record.trace_id, span.context.trace_id)
        self.assertEqual(log_record.span_id, span.context.span_id)

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_emits_llm_event_with_error(self):
        class TestError(RuntimeError):
            pass

        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        message = _create_input_message("error test")
        invocation = handler.inference(
            "test-provider", request_model="error-model"
        )
        invocation.input_messages = [message]
        error = Error(message="Test error occurred", type="TestError")
        invocation.fail(error)

        # Check event was emitted
        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        attrs = log_record.attributes

        # Verify error attribute is present
        self.assertEqual(attrs[error_attributes.ERROR_TYPE], "TestError")
        self.assertEqual(attrs[GenAI.GEN_AI_OPERATION_NAME], "chat")
        self.assertEqual(attrs[GenAI.GEN_AI_REQUEST_MODEL], "error-model")
        # Verify event context matches span context
        span = _get_single_span(self.span_exporter)
        self.assertIsNotNone(log_record.trace_id)
        self.assertIsNotNone(log_record.span_id)
        self.assertIsNotNone(span.context)
        self.assertEqual(log_record.trace_id, span.context.trace_id)
        self.assertEqual(log_record.span_id, span.context.span_id)

    def test_programmatic_content_mode_overrides_environment(self) -> None:
        for env_mode in ContentCapturingMode:
            for mode in [None, *ContentCapturingMode]:
                with (
                    self.subTest(env_mode=env_mode, mode=mode),
                    patch.dict(
                        os.environ,
                        {
                            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": env_mode.name,
                        },
                    ),
                ):
                    self.span_exporter.clear()
                    self.log_exporter.clear()
                    handler = TelemetryHandler(
                        tracer_provider=self.tracer_provider,
                        logger_provider=self.logger_provider,
                        content_capturing_mode=mode,
                    )
                    invocation = handler.inference(
                        "test-provider", request_model="default-model"
                    )
                    invocation.input_messages = [
                        _create_input_message("test query")
                    ]
                    invocation.output_messages = [
                        _create_output_message("test response")
                    ]
                    invocation.stop()

                    expected_mode = env_mode if mode is None else mode
                    span_attrs = _get_span_attributes(
                        _get_single_span(self.span_exporter)
                    )
                    (log,) = self.log_exporter.get_finished_logs()
                    for attrs, capture in (
                        (
                            span_attrs,
                            expected_mode
                            in (
                                ContentCapturingMode.SPAN_ONLY,
                                ContentCapturingMode.SPAN_AND_EVENT,
                            ),
                        ),
                        (
                            log.log_record.attributes,
                            expected_mode
                            in (
                                ContentCapturingMode.EVENT_ONLY,
                                ContentCapturingMode.SPAN_AND_EVENT,
                            ),
                        ),
                    ):
                        self.assertEqual(
                            GenAI.GEN_AI_INPUT_MESSAGES in attrs, capture
                        )
                        self.assertEqual(
                            GenAI.GEN_AI_OUTPUT_MESSAGES in attrs, capture
                        )

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
        },
    )
    def test_emits_llm_event_without_messages_for_no_content(self):
        """Test that event is emitted but messages are omitted when content_capturing is NO_CONTENT."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="default-model"
        )
        invocation.input_messages = [_create_input_message("default test")]
        invocation.output_messages = [
            _create_output_message("default response")
        ]
        invocation.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, log_record.attributes)
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, log_record.attributes)

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY",
        },
    )
    def test_emits_llm_event_without_messages_for_span_only(self):
        """Test that event is emitted but messages are on span only when content_capturing is SPAN_ONLY."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="default-model"
        )
        invocation.input_messages = [_create_input_message("default test")]
        invocation.output_messages = [
            _create_output_message("default response")
        ]
        invocation.stop()

        span = _get_single_span(self.span_exporter)
        span_attrs = _get_span_attributes(span)
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, span_attrs)

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, log_record.attributes)
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, log_record.attributes)

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_emits_llm_event_by_default_for_event_only(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="default-model"
        )
        invocation.input_messages = [_create_input_message("default test")]
        invocation.output_messages = [
            _create_output_message("default response")
        ]
        invocation.stop()

        # Check that event was emitted (EVENT_ONLY defaults to True)
        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_AND_EVENT",
        },
    )
    def test_emits_llm_event_by_default_for_span_and_event(self):
        """Test that event is emitted when content_capturing is SPAN_AND_EVENT."""
        message = _create_input_message("span and event test")
        chat_generation = _create_output_message("span and event response")
        system_instruction = _create_system_instruction("System prompt")

        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="span-and-event-model"
        )
        invocation.input_messages = [message]
        invocation.system_instruction = system_instruction
        invocation.output_messages = [chat_generation]
        invocation.stop()

        # Check span was created
        span = _get_single_span(self.span_exporter)
        span_attrs = _get_span_attributes(span)
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, span_attrs)

        # Check that event was emitted (SPAN_AND_EVENT defaults to True)
        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        log_record = logs[0].log_record
        self.assertEqual(
            log_record.event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, log_record.attributes)

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_emit_event_determined_at_construction_time(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="event-model"
        )
        invocation.input_messages = [_create_input_message("test")]
        invocation.output_messages = [_create_output_message("response")]

        # Changing os.environ after construction should have no effect
        with patch.dict(
            os.environ,
            {
                "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT"
            },
        ):
            invocation.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)

    def test_inference_invocation_derives_emit_event_from_logger_enabled(
        self,
    ):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        logger_enabled = self.logger_provider.get_logger("test-enabled")
        logger_enabled.enabled = unittest.mock.MagicMock(return_value=True)

        inv_enabled = InferenceInvocation(
            self.tracer_provider.get_tracer("test"),
            handler._instruments,
            logger_enabled,
            handler._completion_hook,
            provider="test-provider",
            content_capturing_mode=ContentCapturingMode.NO_CONTENT,
        )
        self.assertTrue(inv_enabled._emit_event)
        inv_enabled.stop()

        logger_disabled = self.logger_provider.get_logger("test-disabled")
        logger_disabled.enabled = unittest.mock.MagicMock(return_value=False)

        inv_disabled = InferenceInvocation(
            self.tracer_provider.get_tracer("test"),
            handler._instruments,
            logger_disabled,
            handler._completion_hook,
            provider="test-provider",
            content_capturing_mode=ContentCapturingMode.EVENT_ONLY,
        )
        self.assertFalse(inv_disabled._emit_event)
        inv_disabled.stop()

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_emits_llm_event_with_debug_severity(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        invocation = handler.inference(
            "test-provider", request_model="event-model"
        )
        invocation.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        self.assertEqual(
            logs[0].log_record.severity_number, SeverityNumber.DEBUG
        )

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_event_not_emitted_when_logger_disabled(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        logger = self.logger_provider.get_logger("test")
        enabled_mock = unittest.mock.MagicMock(return_value=False)
        logger.enabled = enabled_mock

        inv = InferenceInvocation(
            self.tracer_provider.get_tracer("test"),
            handler._instruments,
            logger,
            handler._completion_hook,
            provider="test-provider",
            content_capturing_mode=ContentCapturingMode.EVENT_ONLY,
        )
        inv.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 0)
        enabled_mock.assert_called_once()
        _, kwargs = enabled_mock.call_args
        self.assertEqual(
            kwargs.get("event_name"),
            "gen_ai.client.inference.operation.details",
        )
        self.assertEqual(
            kwargs.get("severity_number"),
            SeverityNumber.DEBUG,
        )

    @patch.dict(
        os.environ,
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_event_emitted_when_logger_enabled(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        logger = self.logger_provider.get_logger("test")
        enabled_mock = unittest.mock.MagicMock(return_value=True)
        logger.enabled = enabled_mock

        inv = InferenceInvocation(
            self.tracer_provider.get_tracer("test"),
            handler._instruments,
            logger,
            handler._completion_hook,
            provider="test-provider",
            content_capturing_mode=ContentCapturingMode.EVENT_ONLY,
        )
        inv.stop()

        logs = self.log_exporter.get_finished_logs()
        self.assertEqual(len(logs), 1)
        enabled_mock.assert_called_once()
        _, kwargs = enabled_mock.call_args
        self.assertEqual(
            kwargs.get("event_name"),
            "gen_ai.client.inference.operation.details",
        )
        self.assertEqual(
            kwargs.get("severity_number"),
            SeverityNumber.DEBUG,
        )

    def _exception_events(self, event_name=INFERENCE_EXCEPTION_EVENT):
        return [
            log.log_record
            for log in self.log_exporter.get_finished_logs()
            if log.log_record.event_name == event_name
        ]

    def _any_exception_events(self):
        return [
            log.log_record
            for log in self.log_exporter.get_finished_logs()
            if (log.log_record.event_name or "").endswith(".exception")
        ]

    def test_failed_operation_emits_its_exception_event(self):
        handler = self.telemetry_handler
        operations = {
            "inference": (
                lambda: handler.inference("provider"),
                "gen_ai.client.inference.exception",
            ),
            "embedding": (
                lambda: handler.embedding("provider"),
                "gen_ai.client.embeddings.exception",
            ),
            "retrieval": (
                lambda: handler.retrieval(provider="provider"),
                "gen_ai.client.operation.exception",
            ),
            "fetch_response": (
                lambda: handler.fetch_response(
                    "provider", response_id="resp_1"
                ),
                "gen_ai.client.fetch_response.exception",
            ),
            "invoke_remote_agent": (
                lambda: handler.invoke_remote_agent("provider"),
                "gen_ai.client.invoke_agent.exception",
            ),
            "tool": (
                lambda: handler.tool("get_weather"),
                "gen_ai.execute_tool.exception",
            ),
            "invoke_local_agent": (
                lambda: handler.invoke_local_agent(),
                "gen_ai.invoke_agent.exception",
            ),
            "workflow": (
                lambda: handler.workflow("workflow"),
                "gen_ai.invoke_agent.exception",
            ),
        }
        for name, (start, event_name) in operations.items():
            with self.subTest(operation=name):
                self.span_exporter.clear()
                self.log_exporter.clear()
                with self.assertRaises(RateLimitError):
                    with start():
                        _raise_rate_limit()

                (event,) = self._any_exception_events()
                self.assertEqual(event.event_name, event_name)
                span = _get_single_span(self.span_exporter)
                self.assertEqual(event.severity_number, SeverityNumber.WARN)
                self.assertEqual(event.trace_id, span.context.trace_id)
                self.assertEqual(event.span_id, span.context.span_id)
                self.assertEqual(
                    event.attributes[exception_attributes.EXCEPTION_TYPE],
                    f"{__name__}.RateLimitError",
                )
                self.assertEqual(
                    event.attributes[exception_attributes.EXCEPTION_MESSAGE],
                    "rate limit reached",
                )
                stacktrace = event.attributes[
                    exception_attributes.EXCEPTION_STACKTRACE
                ]
                self.assertIn("in _raise_rate_limit", stacktrace)
                self.assertTrue(
                    stacktrace.endswith("RateLimitError: rate limit reached\n")
                )

    def test_no_exception_event_without_a_raised_exception(self):
        failures = {
            "success": None,
            "error_without_exception": Error(
                type="response.failed", message="server error"
            ),
            "cancelled": asyncio.CancelledError(),
            "keyboard_interrupt": KeyboardInterrupt(),
            "generator_exit": GeneratorExit(),
        }
        for name, error in failures.items():
            with self.subTest(failure=name):
                self.log_exporter.clear()
                invocation = self.telemetry_handler.inference("provider")
                if error is None:
                    invocation.stop()
                else:
                    invocation.fail(error)

                self.assertEqual(self._any_exception_events(), [])

    def test_abandoned_stream_emits_exception_event(self):
        invocation = self.telemetry_handler.inference("provider")
        invocation.fail(AbandonedStreamError())

        (event,) = self._exception_events()
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_TYPE],
            "opentelemetry.util.genai.stream.AbandonedStreamError",
        )
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_MESSAGE],
            "abandoned stream",
        )

    def test_exception_event_type_is_not_the_resolved_error_type(self):
        invocation = self.telemetry_handler.inference(
            "provider", error_type_resolver=lambda _: "rate_limited"
        )
        invocation.fail(RateLimitError("rate limit reached"))

        span = _get_single_span(self.span_exporter)
        self.assertEqual(
            span.attributes[error_attributes.ERROR_TYPE], "rate_limited"
        )
        (event,) = self._exception_events()
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_TYPE],
            f"{__name__}.RateLimitError",
        )

    def test_exception_event_for_builtin_exception_not_raised(self):
        invocation = self.telemetry_handler.inference("provider")
        invocation.fail(ValueError("bad request"))

        (event,) = self._exception_events()
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_TYPE],
            "ValueError",
        )
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_STACKTRACE],
            "ValueError: bad request\n",
        )

    def test_suppressed_inference_emits_no_exception_event(self):
        with self.telemetry_handler.inference("framework"):
            nested = self.telemetry_handler.inference("provider")
            nested.fail(RateLimitError("rate limit reached"))

        self.assertEqual(self._any_exception_events(), [])

    def test_failing_twice_emits_one_exception_event(self):
        invocation = self.telemetry_handler.inference("provider")
        invocation.fail(RateLimitError("first"))
        invocation.fail(RateLimitError("second"))

        (event,) = self._exception_events()
        self.assertEqual(
            event.attributes[exception_attributes.EXCEPTION_MESSAGE], "first"
        )

    def test_exception_event_not_emitted_when_logger_disabled(self):
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
        )
        logger = self.logger_provider.get_logger("test")
        enabled_mock = unittest.mock.MagicMock(return_value=False)
        logger.enabled = enabled_mock

        inv = InferenceInvocation(
            self.tracer_provider.get_tracer("test"),
            handler._instruments,
            logger,
            handler._completion_hook,
            provider="test-provider",
        )
        inv.fail(RateLimitError("rate limit reached"))

        self.assertEqual(len(self.log_exporter.get_finished_logs()), 0)
        _, kwargs = enabled_mock.call_args
        self.assertEqual(kwargs.get("event_name"), INFERENCE_EXCEPTION_EVENT)
        self.assertEqual(kwargs.get("severity_number"), SeverityNumber.WARN)
