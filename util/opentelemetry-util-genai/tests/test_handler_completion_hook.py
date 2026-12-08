# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from unittest import TestCase
from unittest.mock import MagicMock, patch

from opentelemetry.context import (
    attach,
    create_key,
    detach,
    get_value,
    set_value,
)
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
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import get_current_span, set_span_in_context
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
    _SafeCompletionHook,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
    CLIENT_INFERENCE_CONTEXT_KEY,
    FetchResponseData,
    InferenceData,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    FunctionToolDefinition,
    InputMessage,
    OutputMessage,
    TextPart,
)

_CAPTURE_EVENT_ENV = {
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "EVENT_ONLY",
}


class TestHandlerCompletionHook(TestCase):  # pylint: disable=too-many-public-methods
    def setUp(self) -> None:
        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(
            SimpleSpanProcessor(self.span_exporter)
        )
        self.log_exporter = InMemoryLogRecordExporter()
        self.logger_provider = LoggerProvider()
        self.logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(self.log_exporter)
        )

    def _make_handler(self, hook=None, content_capturing_mode=None):
        return TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=self.logger_provider,
            completion_hook=hook,
            content_capturing_mode=content_capturing_mode,
        )

    def test_hook_called_on_stop(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]
        output_messages = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="hi")],
                finish_reason="stop",
            )
        ]
        system_instruction = [TextPart(content="be helpful")]
        tool_definitions = [
            FunctionToolDefinition(
                name="get_weather",
                description="Get the weather",
                parameters={"type": "object", "properties": {}},
            )
        ]

        invocation = handler.inference("openai", request_model="gpt-4o")
        invocation.input_messages = input_messages
        invocation.output_messages = output_messages
        invocation.system_instruction = system_instruction
        invocation.tool_definitions = tool_definitions
        invocation.stop()

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], input_messages)
        self.assertEqual(kwargs["outputs"], output_messages)
        self.assertEqual(kwargs["system_instruction"], system_instruction)
        self.assertEqual(kwargs["tool_definitions"], tool_definitions)
        self.assertIsNotNone(kwargs["span"])

    def test_hook_called_on_fail(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]

        invocation = handler.inference("openai", request_model="gpt-4o")
        invocation.input_messages = input_messages
        invocation.fail(ValueError("boom"))

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], input_messages)
        self.assertIsNotNone(kwargs["span"])

    def test_hook_not_called_when_not_set(self):
        # No hook — stop should not raise
        handler = self._make_handler()
        handler.inference("openai", request_model="gpt-4o").stop()

    def test_log_record_is_none_when_events_disabled(self):
        # When logger is disabled (or no logger_provider configured), no event is created.
        # Also pins that tool_definitions defaults to None when unset
        # (the upload hook hashes off None vs []).
        hook = MagicMock()
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            completion_hook=hook,
        )

        handler.inference("openai", request_model="gpt-4o").stop()

        kwargs = hook.on_completion.call_args.kwargs
        self.assertIsNone(kwargs["log_record"])
        self.assertIsNone(kwargs["tool_definitions"])

    @patch.dict(os.environ, _CAPTURE_EVENT_ENV)
    def test_log_record_passed_when_events_enabled(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        handler.inference("openai", request_model="gpt-4o").stop()

        kwargs = hook.on_completion.call_args.kwargs
        self.assertIsNotNone(kwargs["log_record"])

    @patch.dict(os.environ, _CAPTURE_EVENT_ENV)
    def test_hook_can_stamp_attrs_on_log_record(self):
        # Verify that attrs stamped by the hook are on the same log_record that gets emitted

        stamped_record = None

        def stamp_ref(*, log_record, **kwargs):
            nonlocal stamped_record
            stamped_record = log_record
            if log_record is not None:
                log_record.attributes = {
                    **(log_record.attributes or {}),
                    "gen_ai.input_messages_ref": "s3://bucket/inputs.json",
                }

        hook = MagicMock(on_completion=stamp_ref)
        handler = self._make_handler(hook)

        handler.inference("openai", request_model="gpt-4o").stop()

        # The record the hook stamped is the same one that would be emitted
        self.assertIsNotNone(stamped_record)
        self.assertEqual(
            stamped_record.attributes.get("gen_ai.input_messages_ref"),
            "s3://bucket/inputs.json",
        )
        self.assertEqual(
            self.log_exporter.get_finished_logs()[0].log_record.attributes[
                "gen_ai.input_messages_ref"
            ],
            "s3://bucket/inputs.json",
        )

    def test_workflow_hook_called_on_stop_with_messages(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        input_messages = [
            InputMessage(role="user", parts=[TextPart(content="what is 2+2?")])
        ]
        output_messages = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="4")],
                finish_reason="stop",
            )
        ]

        invocation = handler.workflow(name="my-workflow")
        invocation.input_messages = input_messages
        invocation.output_messages = output_messages
        invocation.stop()

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], input_messages)
        self.assertEqual(kwargs["outputs"], output_messages)
        self.assertEqual(kwargs["system_instruction"], [])
        # Workflows don't carry tool_definitions — must be None, not [].
        self.assertIsNone(kwargs["tool_definitions"])
        self.assertIsNotNone(kwargs["span"])
        self.assertIsNone(kwargs["log_record"])

    def test_workflow_hook_called_on_fail(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        invocation = handler.workflow(name="my-workflow")
        invocation.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]
        invocation.fail(RuntimeError("workflow failed"))

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertIsNotNone(kwargs["span"])

    def test_workflow_hook_called_with_empty_messages_when_none_set(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        handler.workflow(name="my-workflow").stop()

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], [])
        self.assertEqual(kwargs["outputs"], [])

    def test_local_agent_hook_called_on_stop_with_messages(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        input_messages = [
            InputMessage(role="user", parts=[TextPart(content="what is 2+2?")])
        ]
        output_messages = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="4")],
                finish_reason="stop",
            )
        ]
        system_instruction = [TextPart(content="be helpful")]
        tool_definitions = [
            FunctionToolDefinition(
                name="get_weather",
                description="Get the weather",
                parameters={"type": "object", "properties": {}},
            )
        ]

        invocation = handler.invoke_local_agent(
            request_model="gpt-4", agent_name="Math Tutor"
        )
        invocation.input_messages = input_messages
        invocation.output_messages = output_messages
        invocation.system_instruction = system_instruction
        invocation.tool_definitions = tool_definitions
        invocation.stop()

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], input_messages)
        self.assertEqual(kwargs["outputs"], output_messages)
        self.assertEqual(kwargs["system_instruction"], system_instruction)
        self.assertEqual(kwargs["tool_definitions"], tool_definitions)
        self.assertIsNotNone(kwargs["span"])
        self.assertIsNone(kwargs.get("log_record"))

    def test_local_agent_hook_called_on_fail(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        invocation = handler.invoke_local_agent(request_model="gpt-4")
        invocation.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]
        invocation.fail(RuntimeError("agent failed"))

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertIsNotNone(kwargs["span"])

    def test_retrieval_hook_not_called(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        invocation = handler.retrieval(data_source_id="ds-1")
        self.assertFalse(invocation.should_capture_content)
        invocation.query_text = "search query"
        invocation.stop()

        failed_inv = handler.retrieval(data_source_id="ds-1")
        failed_inv.fail(RuntimeError("retrieval failed"))

        hook.on_completion.assert_not_called()

    def test_embedding_and_tool_hook_not_called(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        emb_inv = handler.embedding("openai", request_model="text-embedding-3")
        self.assertFalse(emb_inv.should_capture_content)
        emb_inv.stop()

        tool_inv = handler.tool("get_weather")
        self.assertFalse(tool_inv.should_capture_content)
        tool_inv.arguments = {"city": "Paris"}
        tool_inv.tool_result = "sunny"
        tool_inv.stop()

        failed_tool_inv = handler.tool("get_weather")
        failed_tool_inv.fail(RuntimeError("tool failed"))

        hook.on_completion.assert_not_called()

    def test_remote_agent_hook_called_on_stop_with_messages(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hi")])
        ]
        output_messages = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="hello")],
                finish_reason="stop",
            )
        ]

        tool_definitions = [
            FunctionToolDefinition(
                name="get_weather",
                description="Get the weather",
                parameters={"type": "object", "properties": {}},
            )
        ]

        invocation = handler.invoke_remote_agent(
            "openai",
            request_model="gpt-4",
            server_address="api.openai.com",
            server_port=443,
        )
        invocation.input_messages = input_messages
        invocation.output_messages = output_messages
        invocation.tool_definitions = tool_definitions
        invocation.stop()

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertEqual(kwargs["inputs"], input_messages)
        self.assertEqual(kwargs["outputs"], output_messages)
        self.assertEqual(kwargs["tool_definitions"], tool_definitions)
        self.assertIsNotNone(kwargs["span"])
        self.assertIsNone(kwargs.get("log_record"))

    def test_remote_agent_hook_called_on_fail(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        invocation = handler.invoke_remote_agent("openai")
        invocation.fail(RuntimeError("remote agent crashed"))

        hook.on_completion.assert_called_once()
        kwargs = hook.on_completion.call_args.kwargs
        self.assertIsNotNone(kwargs["span"])

    def test_agent_hook_called_with_empty_messages_when_none_set(self):
        hook = MagicMock()
        handler = self._make_handler(hook)

        handler.invoke_local_agent().stop()
        handler.invoke_remote_agent("openai").stop()

        for call in hook.on_completion.call_args_list:
            self.assertEqual(call.kwargs["inputs"], [])
            self.assertEqual(call.kwargs["outputs"], [])
            self.assertEqual(call.kwargs["system_instruction"], [])
            self.assertIsNone(call.kwargs["tool_definitions"])

    def test_agent_hook_not_called_when_not_set(self):
        # No hook — stop should not raise
        handler = self._make_handler()
        handler.invoke_local_agent().stop()
        handler.invoke_remote_agent("openai").stop()

    def test_should_capture_content_false_by_default(self):
        for env_var, expected_content_capture in [
            ("", False),
            ("NO_CONTENT", False),
            ("SPAN_ONLY", True),
            ("EVENT_ONLY", True),
            ("SPAN_AND_EVENT", True),
        ]:
            with patch.dict(
                os.environ,
                {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: env_var},
            ):
                handler = self._make_handler()
                self.assertEqual(
                    handler.should_capture_content(), expected_content_capture
                )

    @patch.dict(
        os.environ,
        {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "NO_CONTENT"},
    )
    def test_programmatic_content_mode_overrides_environment(self):
        handler = self._make_handler(
            content_capturing_mode=ContentCapturingMode.SPAN_ONLY
        )

        self.assertTrue(handler.should_capture_content())

    @patch.dict(
        os.environ,
        {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "SPAN_ONLY"},
    )
    def test_programmatic_no_content_overrides_environment(self):
        handler = self._make_handler(
            content_capturing_mode=ContentCapturingMode.NO_CONTENT
        )

        self.assertFalse(handler.should_capture_content())

    @patch.dict(
        os.environ,
        {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: "no_content"},
    )
    def test_should_capture_content_true_when_real_hook_set(self):
        # A real (non-noop) hook forces content capture regardless of env vars
        hook = MagicMock()
        handler = self._make_handler(hook)
        self.assertTrue(handler.should_capture_content())

    @patch.dict(
        os.environ, {OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT: ""}
    )
    def test_should_capture_content_false_when_noop_hook(self):
        handler = self._make_handler(_NoOpCompletionHook())
        self.assertFalse(handler.should_capture_content())

    def test_programmatic_hook_exception_is_suppressed(self):
        hook = MagicMock()
        hook.on_completion.side_effect = RuntimeError("hook failure")
        handler = self._make_handler(hook)

        # Should not raise
        handler.inference("openai", request_model="gpt-4o").stop()
        hook.on_completion.assert_called_once()


class _RecordingContentHook(CompletionHook):
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.on_completion_called = False

    def on_content(
        self,
        *,
        attributes,
        span,
        event_attributes=None,
        operation_name=None,
    ) -> None:
        self.calls.append(
            {
                "attributes": dict(attributes),
                "span": span,
                "span_attrs_during_hook": (
                    dict(span.attributes) if span.is_recording() else None
                ),
                "event_attributes": (
                    dict(event_attributes)
                    if event_attributes is not None
                    else None
                ),
                "operation_name": operation_name,
                "current_span": get_current_span(),
            }
        )

    def on_completion(self, **kwargs) -> None:
        self.on_completion_called = True


class TestHandlerOnContentHook(TestCase):
    def setUp(self) -> None:
        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(
            SimpleSpanProcessor(self.span_exporter)
        )
        self.log_exporter = InMemoryLogRecordExporter()
        self.logger_provider = LoggerProvider()
        self.logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(self.log_exporter)
        )

    def _make_handler(
        self,
        hook=None,
        content_capturing_mode=ContentCapturingMode.NO_CONTENT,
        *,
        tracer_provider=None,
        logger_provider=None,
    ):
        return TelemetryHandler(
            tracer_provider=tracer_provider or self.tracer_provider,
            logger_provider=(
                self.logger_provider
                if logger_provider is None
                else logger_provider
            ),
            completion_hook=hook,
            content_capturing_mode=content_capturing_mode,
        )

    def test_inference_on_content_runs_after_non_content_and_before_content(
        self,
    ):
        hook = _RecordingContentHook()
        handler = self._make_handler(
            hook, content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT
        )
        inputs = [InputMessage(role="user", parts=[TextPart(content="hello")])]
        outputs = [
            OutputMessage(
                role="assistant",
                parts=[TextPart(content="hi")],
                finish_reason="stop",
            )
        ]
        system_instruction = [TextPart(content="be helpful")]
        tool_definitions = [
            FunctionToolDefinition(
                name="get_weather",
                description="Get the weather",
                parameters={"type": "object", "properties": {}},
            )
        ]

        invocation = handler.inference(
            "openai", request_model="gpt-4o", _attach_to_context=False
        )
        invocation.response_model_name = "gpt-4o-2024-08-06"
        invocation.input_messages = inputs
        invocation.output_messages = outputs
        invocation.system_instruction = system_instruction
        invocation.tool_definitions = tool_definitions
        invocation.prompt_variables = {"city": "Paris"}
        invocation.stop()

        self.assertFalse(hook.on_completion_called)
        self.assertEqual(len(hook.calls), 1)
        call = hook.calls[0]
        self.assertEqual(call["operation_name"], "chat")
        self.assertIs(call["current_span"], invocation.span)
        self.assertEqual(
            set(call["attributes"].keys()),
            {
                GenAI.GEN_AI_INPUT_MESSAGES,
                GenAI.GEN_AI_OUTPUT_MESSAGES,
                GenAI.GEN_AI_SYSTEM_INSTRUCTIONS,
                GenAI.GEN_AI_TOOL_DEFINITIONS,
            },
        )
        self.assertEqual(
            call["attributes"][GenAI.GEN_AI_INPUT_MESSAGES], inputs
        )
        self.assertEqual(
            call["attributes"][GenAI.GEN_AI_OUTPUT_MESSAGES], outputs
        )
        self.assertEqual(
            call["attributes"][GenAI.GEN_AI_SYSTEM_INSTRUCTIONS],
            system_instruction,
        )
        self.assertEqual(
            call["attributes"][GenAI.GEN_AI_TOOL_DEFINITIONS], tool_definitions
        )
        # Non-content attributes are already set; content attributes are not.
        span_during = call["span_attrs_during_hook"]
        self.assertEqual(span_during[GenAI.GEN_AI_REQUEST_MODEL], "gpt-4o")
        self.assertEqual(
            span_during[GenAI.GEN_AI_RESPONSE_MODEL], "gpt-4o-2024-08-06"
        )
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, span_during)
        self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, span_during)

        event_during = call["event_attributes"]
        self.assertEqual(
            event_during[GenAI.GEN_AI_RESPONSE_MODEL], "gpt-4o-2024-08-06"
        )
        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, event_during)

        # Finished span and event include both the 4 attributes and prompt_variables.
        finished_span = self.span_exporter.get_finished_spans()[0]
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, finished_span.attributes)
        self.assertEqual(
            finished_span.attributes["gen_ai.prompt.variables"],
            {"city": "Paris"},
        )
        finished_log = self.log_exporter.get_finished_logs()[0].log_record
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, finished_log.attributes)
        self.assertEqual(
            finished_log.attributes["gen_ai.prompt.variables"],
            {"city": "Paris"},
        )

    def test_inference_on_content_on_fail(self):
        hook = _RecordingContentHook()
        handler = self._make_handler(hook)

        invocation = handler.inference("openai", request_model="gpt-4o")
        invocation.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]
        invocation.fail(ValueError("boom"))

        self.assertEqual(len(hook.calls), 1)
        call = hook.calls[0]
        self.assertEqual(
            call["span_attrs_during_hook"][error_attributes.ERROR_TYPE],
            "ValueError",
        )
        self.assertEqual(
            list(call["attributes"].keys()), [GenAI.GEN_AI_INPUT_MESSAGES]
        )

    def test_event_attributes_none_when_logger_disabled(self):
        hook = _RecordingContentHook()
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            completion_hook=hook,
        )

        handler.inference("openai", request_model="gpt-4o").stop()

        self.assertEqual(len(hook.calls), 1)
        self.assertEqual(hook.calls[0]["attributes"], {})
        self.assertIsNone(hook.calls[0]["event_attributes"])

    def test_on_content_mutations_and_refs_across_capture_modes(self):
        class MutatingHook(CompletionHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                attributes[GenAI.GEN_AI_INPUT_MESSAGES] = [
                    InputMessage(
                        role="user", parts=[TextPart(content="[REDACTED]")]
                    )
                ]
                attributes.pop(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, None)
                attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] = None
                refs = {"gen_ai.input.messages_ref": "memory://abc.json"}
                span.set_attributes(refs)
                if event_attributes is not None:
                    event_attributes.update(refs)

        for mode, expect_span, expect_event in (
            (ContentCapturingMode.NO_CONTENT, False, False),
            (ContentCapturingMode.SPAN_ONLY, True, False),
            (ContentCapturingMode.EVENT_ONLY, False, True),
            (ContentCapturingMode.SPAN_AND_EVENT, True, True),
        ):
            with self.subTest(mode=mode):
                self.span_exporter.clear()
                self.log_exporter.clear()
                handler = self._make_handler(
                    MutatingHook(), content_capturing_mode=mode
                )
                inv = handler.inference("openai", request_model="gpt-4o")
                inv.input_messages = [
                    InputMessage(
                        role="user", parts=[TextPart(content="secret")]
                    )
                ]
                inv.output_messages = [
                    OutputMessage(
                        role="assistant",
                        parts=[TextPart(content="reply")],
                        finish_reason="stop",
                    )
                ]
                inv.system_instruction = [TextPart(content="system prompt")]
                inv.stop()

                span_attrs = self.span_exporter.get_finished_spans()[
                    0
                ].attributes
                event_attrs = self.log_exporter.get_finished_logs()[
                    0
                ].log_record.attributes
                self.assertEqual(
                    span_attrs["gen_ai.input.messages_ref"],
                    "memory://abc.json",
                )
                self.assertEqual(
                    event_attrs["gen_ai.input.messages_ref"],
                    "memory://abc.json",
                )
                for attrs, expected in (
                    (span_attrs, expect_span),
                    (event_attrs, expect_event),
                ):
                    self.assertNotIn(GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, attrs)
                    self.assertNotIn(GenAI.GEN_AI_OUTPUT_MESSAGES, attrs)
                    if expected:
                        self.assertEqual(
                            attrs[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"][0][
                                "content"
                            ],
                            "[REDACTED]",
                        )
                    else:
                        self.assertNotIn(GenAI.GEN_AI_INPUT_MESSAGES, attrs)

    def test_on_content_called_when_span_not_recording(self):
        hook = _RecordingContentHook()
        unsampled_provider = TracerProvider(sampler=ALWAYS_OFF)
        handler = self._make_handler(hook, tracer_provider=unsampled_provider)

        inv = handler.inference("openai", request_model="gpt-4o")
        inv.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="hello")])
        ]
        inv.stop()

        self.assertEqual(len(hook.calls), 1)
        self.assertFalse(hook.calls[0]["span"].is_recording())
        self.assertIn(GenAI.GEN_AI_INPUT_MESSAGES, hook.calls[0]["attributes"])
        self.assertIsNotNone(hook.calls[0]["event_attributes"])

    def test_on_content_across_span_only_invocation_types(self):
        class RedactingOutputHook(_RecordingContentHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                super().on_content(
                    attributes=attributes,
                    span=span,
                    event_attributes=event_attributes,
                    operation_name=operation_name,
                )
                if GenAI.GEN_AI_OUTPUT_MESSAGES in attributes:
                    attributes[GenAI.GEN_AI_OUTPUT_MESSAGES] = [
                        OutputMessage(
                            role="assistant",
                            parts=[TextPart(content="[MASKED]")],
                            finish_reason="stop",
                        )
                    ]

        cases = [
            (
                "realtime_inference",
                lambda h: h.realtime_inference(
                    "openai", request_model="gpt-4o"
                ),
                True,
            ),
            (
                "fetch_response",
                lambda h: h.fetch_response("openai", response_id="resp_1"),
                False,
            ),
            (
                "invoke_agent",
                lambda h: h.invoke_local_agent(agent_name="local"),
                True,
            ),
            (
                "invoke_agent",
                lambda h: h.invoke_remote_agent("openai", agent_name="remote"),
                True,
            ),
            (
                "invoke_workflow",
                lambda h: h.workflow(name="wf"),
                True,
            ),
        ]
        for expected_op, factory, supports_input in cases:
            for fail in (False, True):
                with self.subTest(op=expected_op, fail=fail):
                    self.span_exporter.clear()
                    hook = RedactingOutputHook()
                    handler = self._make_handler(
                        hook,
                        content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
                    )
                    inv = factory(handler)
                    if supports_input:
                        inv.input_messages = [
                            InputMessage(
                                role="user", parts=[TextPart(content="in")]
                            )
                        ]
                    inv.output_messages = [
                        OutputMessage(
                            role="assistant",
                            parts=[TextPart(content="out")],
                            finish_reason="stop",
                        )
                    ]
                    if fail:
                        inv.fail(RuntimeError("boom"))
                    else:
                        inv.stop()

                    self.assertFalse(hook.on_completion_called)
                    self.assertEqual(len(hook.calls), 1)
                    call = hook.calls[0]
                    self.assertEqual(call["operation_name"], expected_op)
                    self.assertIsNone(call["event_attributes"])
                    expected_keys = {GenAI.GEN_AI_OUTPUT_MESSAGES}
                    if supports_input:
                        expected_keys.add(GenAI.GEN_AI_INPUT_MESSAGES)
                    self.assertEqual(
                        set(call["attributes"].keys()), expected_keys
                    )
                    self.assertNotIn(
                        GenAI.GEN_AI_OUTPUT_MESSAGES,
                        call["span_attrs_during_hook"],
                    )
                    span_attrs = self.span_exporter.get_finished_spans()[
                        0
                    ].attributes
                    self.assertEqual(
                        span_attrs[GenAI.GEN_AI_OUTPUT_MESSAGES][0]["parts"][
                            0
                        ]["content"],
                        "[MASKED]",
                    )

    def test_on_content_on_suppressed_inference_and_fetch_response(self):
        class RefStampingHook(_RecordingContentHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                super().on_content(
                    attributes=attributes,
                    span=span,
                    event_attributes=event_attributes,
                    operation_name=operation_name,
                )
                span.set_attribute(
                    "gen_ai.output.messages_ref", "memory://out.json"
                )

        tracer = self.tracer_provider.get_tracer(__name__)
        for ctx_key, data, make_inv, expected_op in (
            (
                CLIENT_INFERENCE_CONTEXT_KEY,
                InferenceData(upload_completion=True),
                lambda h, ctx: h.inference("openai", context=ctx),
                "chat",
            ),
            (
                CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
                FetchResponseData(upload_completion=True),
                lambda h, ctx: h.fetch_response(
                    "openai", response_id="resp_1", context=ctx
                ),
                "fetch_response",
            ),
        ):
            with self.subTest(op=expected_op):
                self.span_exporter.clear()
                hook = RefStampingHook()
                handler = self._make_handler(hook)
                with tracer.start_as_current_span("outer") as outer_span:
                    ctx = set_value(
                        ctx_key, data, context=set_span_in_context(outer_span)
                    )
                    inv = make_inv(handler, ctx)
                    inv.output_messages = [
                        OutputMessage(
                            role="assistant",
                            parts=[TextPart(content="out")],
                            finish_reason="stop",
                        )
                    ]
                    inv.stop()

                self.assertFalse(hook.on_completion_called)
                self.assertEqual(len(hook.calls), 1)
                self.assertEqual(hook.calls[0]["operation_name"], expected_op)
                self.assertIsNone(hook.calls[0]["event_attributes"])
                self.assertEqual(
                    self.span_exporter.get_finished_spans()[0].attributes[
                        "gen_ai.output.messages_ref"
                    ],
                    "memory://out.json",
                )

    def test_legacy_on_completion_span_redaction_not_overwritten(self):
        class LegacyRedactingHook(CompletionHook):
            def on_completion(self, *, span=None, **kwargs) -> None:
                if span is not None:
                    span.set_attribute(
                        GenAI.GEN_AI_INPUT_MESSAGES, "[REDACTED]"
                    )

        handler = self._make_handler(
            LegacyRedactingHook(),
            content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
        )
        inv = handler.inference("openai", request_model="gpt-4o")
        inv.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="secret")])
        ]
        inv.stop()

        span_attrs = self.span_exporter.get_finished_spans()[0].attributes
        self.assertEqual(span_attrs[GenAI.GEN_AI_INPUT_MESSAGES], "[REDACTED]")

    def test_enabled_dynamic_context_gating(self):
        gate_key = create_key("test.capture.enabled")

        class ContextGatedHook(_RecordingContentHook):
            def enabled(self, *, operation_name=None, context=None) -> bool:
                return bool(get_value(gate_key, context=context))

        hook = ContextGatedHook()
        handler = self._make_handler(hook)

        self.assertFalse(handler.should_capture_content())
        disabled_inv = handler.inference("openai", _attach_to_context=False)
        self.assertFalse(disabled_inv.should_capture_content)
        disabled_inv.stop()
        self.assertEqual(len(hook.calls), 0)

        enabled_ctx = set_value(gate_key, True)
        token = attach(enabled_ctx)
        try:
            self.assertTrue(handler.should_capture_content())
        finally:
            detach(token)

        enabled_inv = handler.inference(
            "openai", context=enabled_ctx, _attach_to_context=False
        )
        self.assertTrue(enabled_inv.should_capture_content)
        enabled_inv.stop()
        self.assertEqual(len(hook.calls), 1)

    def test_enabled_operation_name_gating_and_inline_capture(self):
        class ChatOnlyHook(_RecordingContentHook):
            def enabled(self, *, operation_name=None, context=None) -> bool:
                return operation_name == "chat"

        hook = ChatOnlyHook()
        handler_no_content = self._make_handler(hook)
        chat_inv = handler_no_content.inference("openai")
        self.assertTrue(chat_inv.should_capture_content)
        chat_inv.stop()

        wf_inv = handler_no_content.workflow("wf")
        self.assertFalse(wf_inv.should_capture_content)
        wf_inv.stop()

        handler_event_only = self._make_handler(
            hook, content_capturing_mode=ContentCapturingMode.EVENT_ONLY
        )
        rt_inv = handler_event_only.realtime_inference("openai")
        self.assertFalse(rt_inv.should_capture_content)
        rt_inv.stop()

        # Disabled hook does not suppress SPAN_ONLY inline capture, and is not invoked.
        handler_span_only = self._make_handler(
            hook, content_capturing_mode=ContentCapturingMode.SPAN_ONLY
        )
        self.span_exporter.clear()
        wf_span_inv = handler_span_only.workflow("wf-span")
        self.assertTrue(wf_span_inv.should_capture_content)
        wf_span_inv.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="kept")])
        ]
        wf_span_inv.stop()

        self.assertEqual(len(hook.calls), 1)
        self.assertEqual(hook.calls[0]["operation_name"], "chat")
        span_attrs = self.span_exporter.get_finished_spans()[0].attributes
        self.assertEqual(
            span_attrs[GenAI.GEN_AI_INPUT_MESSAGES][0]["parts"][0]["content"],
            "kept",
        )

    def test_enabled_gates_legacy_on_completion_subclass(self):
        calls = 0

        class DisabledLegacyHook(CompletionHook):
            def enabled(self, *, operation_name=None, context=None) -> bool:
                return False

            def on_completion(self, **kwargs) -> None:
                nonlocal calls
                calls += 1

        handler = self._make_handler(
            DisabledLegacyHook(),
            content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
        )
        handler.inference("openai").stop()
        self.assertEqual(calls, 0)

    def test_enabled_and_on_content_exceptions_are_suppressed(self):
        class FailingEnabledHook(_RecordingContentHook):
            def enabled(self, *, operation_name=None, context=None) -> bool:
                raise RuntimeError("enabled failure")

        class FailingContentHook(CompletionHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                raise RuntimeError("on_content failure")

        enabled_hook = FailingEnabledHook()
        handler1 = self._make_handler(enabled_hook)
        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            self.assertFalse(handler1.should_capture_content())
        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            handler1.inference("openai").stop()
        self.assertEqual(len(enabled_hook.calls), 0)

        handler2 = self._make_handler(
            FailingContentHook(),
            content_capturing_mode=ContentCapturingMode.SPAN_ONLY,
        )
        self.span_exporter.clear()
        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            inv = handler2.inference("openai")
            inv.input_messages = [
                InputMessage(role="user", parts=[TextPart(content="hello")])
            ]
            inv.stop()
        self.assertIn(
            GenAI.GEN_AI_INPUT_MESSAGES,
            self.span_exporter.get_finished_spans()[0].attributes,
        )

    def test_wrapped_noop_hook_does_not_enable_content_capture(self):
        handler = self._make_handler(
            _SafeCompletionHook(_NoOpCompletionHook())
        )
        self.assertFalse(handler.should_capture_content())
        inv = handler.inference("openai")
        self.assertFalse(inv.should_capture_content)
        inv.stop()

    def test_self_attributes_precedence_preserved_with_on_content(self):
        hook = _RecordingContentHook()
        handler = self._make_handler(
            hook, content_capturing_mode=ContentCapturingMode.SPAN_AND_EVENT
        )
        inv = handler.inference("openai")
        inv.input_messages = [
            InputMessage(role="user", parts=[TextPart(content="from field")])
        ]
        inv.attributes[GenAI.GEN_AI_INPUT_MESSAGES] = "caller-override"
        inv.stop()

        self.assertEqual(
            self.span_exporter.get_finished_spans()[0].attributes[
                GenAI.GEN_AI_INPUT_MESSAGES
            ],
            "caller-override",
        )
        self.assertEqual(
            self.log_exporter.get_finished_logs()[0].log_record.attributes[
                GenAI.GEN_AI_INPUT_MESSAGES
            ],
            "caller-override",
        )
