# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from google.genai.types import (
    Candidate,
    Content,
    FinishReason,
    GenerateContentConfig,
    GenerateContentResponseUsageMetadata,
    MediaModality,
    ModalityTokenCount,
    Part,
)

from opentelemetry import context as context_api
from opentelemetry import trace
from opentelemetry.instrumentation.google_genai import (
    GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes

from .base import TestCase


class StreamingTestCase(TestCase):
    # The "setUp" function is defined by "unittest.TestCase" and thus
    # this name must be used. Uncertain why pylint doesn't seem to
    # recognize that this is a unit test class for which this is inherited.
    def setUp(self):  # pylint: disable=invalid-name
        super().setUp()
        if self.__class__ == StreamingTestCase:
            raise unittest.SkipTest("Skipping testcase base.")

    def generate_content(self, *args, **kwargs):
        raise NotImplementedError("Must implement 'generate_content'.")

    def generate_content_stream_closed_early(self, *args, **kwargs):
        raise NotImplementedError(
            "Must implement 'generate_content_stream_closed_early'."
        )

    @property
    def expected_function_name(self):
        raise NotImplementedError("Must implement 'expected_function_name'.")

    def test_tuple_contents(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash",
            contents=("Hello", "world"),
            config={"automatic_function_calling": {"disable": True}},
        )
        for _ in response:
            pass
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": (
                        {"content": "Hello", "type": "text"},
                        {"content": "world", "type": "text"},
                    ),
                },
            ),
        )

    def test_empty_tuple_contents_mimics_sdk_error(self):
        with self.assertRaises(ValueError):
            response = self.generate_content(
                model="gemini-2.0-flash", contents=()
            )
            for _ in response:
                pass

    def test_tuple_system_instruction(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash",
            contents="Hello",
            config=GenerateContentConfig(system_instruction=("Be polite",)),
        )
        for _ in response:
            pass
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS],
            ({"content": "Be polite", "type": "text"},),
        )

    def test_mixed_tuple_contents(self):
        self.configure_valid_response(text="Yep, it works!")
        from google.genai.types import Part

        response = self.generate_content(
            model="gemini-2.0-flash",
            contents=("Hello", Part.from_text(text="world")),
            config={"automatic_function_calling": {"disable": True}},
        )
        for _ in response:
            pass
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": (
                        {"content": "Hello", "type": "text"},
                        {"content": "world", "type": "text"},
                    ),
                },
            ),
        )

    def test_instrumentation_does_not_break_core_functionality(self):
        self.configure_valid_response(text="Yep, it works!")
        responses = self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.assertEqual(len(responses), 1)
        response = responses[0]
        self.assertEqual(response.text, "Yep, it works!")

    def test_generated_span_has_extra_genai_attributes(self):
        self.configure_valid_response(text="Yep, it works!")
        tok = context_api.attach(
            context_api.set_value(
                GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY,
                {"extra_attribute_key": "extra_attribute_value"},
            )
        )
        try:
            self.generate_content(
                model="gemini-2.0-flash", contents="Does this work?"
            )
            self.otel.assert_has_span_named(
                "generate_content gemini-2.0-flash"
            )
            span = self.otel.get_span_named(
                "generate_content gemini-2.0-flash"
            )
            self.assertEqual(
                span.attributes["extra_attribute_key"], "extra_attribute_value"
            )
        finally:
            context_api.detach(tok)

    def _assert_contents_leave_no_open_invocation(self, contents):
        self.configure_valid_response(text="Yep, it works!")
        self.generate_content(
            model="gemini-2.0-flash",
            contents=contents,
            config={"automatic_function_calling": {"disable": True}},
        )
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        self.assertFalse(trace.get_current_span().get_span_context().is_valid)

    def test_malformed_contents_do_not_leave_the_invocation_open(self):
        # Content capture converted `contents` before the SDK saw them, and
        # that conversion raised on None.
        self._assert_contents_leave_no_open_invocation(None)

    def test_empty_contents_do_not_leave_the_invocation_open(self):
        self._assert_contents_leave_no_open_invocation([])

    def test_handles_multiple_responses(self):
        self.configure_valid_response(text="First response")
        self.configure_valid_response(text="Second response")
        responses = self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0].text, "First response")
        self.assertEqual(responses[1].text, "Second response")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_merges_streamed_chunks_into_one_output_message(self):
        self.configure_valid_response(text="Hello")
        self.configure_valid_response(text=", world")
        self.generate_content(model="gemini-2.0-flash", contents="Hi")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "Hello, world", "type": "text"},),
                    "finish_reason": "",
                },
            ),
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_reports_streamed_thought_parts_as_reasoning(self):
        self.configure_valid_response(part=Part(text="Let me ", thought=True))
        self.configure_valid_response(part=Part(text="think.", thought=True))
        self.configure_valid_response(text="It is sunny.")
        self.generate_content(model="gemini-2.0-flash", contents="Hi")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": (
                        {"content": "Let me think.", "type": "reasoning"},
                        {"content": "It is sunny.", "type": "text"},
                    ),
                    "finish_reason": "",
                },
            ),
        )

    def test_includes_token_counts_in_span_not_aggregated_from_responses(self):
        # Tokens should not be aggregated in streaming. Cumulative counts are returned on each response.
        self.configure_valid_response(
            input_tokens=3, output_tokens=5, response_id="qwerty17"
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=5, response_id="qwerty18"
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=5, response_id="qwerty19"
        )

        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.response.id"], "qwerty19")
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 3)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 5)

    def test_thinking_tokens_are_not_aggregated_without_candidates_count(self):
        # A stream that ends while still thinking (e.g. MAX_TOKENS) reports
        # cumulative thoughts_token_count with no candidates_token_count.
        self.configure_valid_response(
            input_tokens=3, output_tokens=None, thinking_tokens=40
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=None, thinking_tokens=80
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=None, thinking_tokens=100
        )

        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 100)
        self.assertEqual(
            span.attributes["gen_ai.usage.reasoning.output_tokens"], 100
        )

    def test_thinking_tokens_added_to_last_candidates_count(self):
        # The common shape: thought-only chunks, then chunks that carry both
        # counts. output_tokens is candidates + thoughts from the last chunk.
        self.configure_valid_response(
            input_tokens=3, output_tokens=None, thinking_tokens=40
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=5, thinking_tokens=100
        )
        self.configure_valid_response(
            input_tokens=3, output_tokens=12, thinking_tokens=100
        )

        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 112)
        self.assertEqual(
            span.attributes["gen_ai.usage.reasoning.output_tokens"], 100
        )

    def test_modality_token_counts_are_replaced_not_merged(self):
        # Cumulative counts are returned on each response, so the last
        # breakdown wins outright and a modality that drops out of it must not
        # survive from an earlier chunk.
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_tokens_details=[
                    ModalityTokenCount(
                        modality=MediaModality.TEXT, token_count=10
                    ),
                    ModalityTokenCount(
                        modality=MediaModality.AUDIO, token_count=90
                    ),
                ],
            ),
            response_id="qwerty17",
        )
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_tokens_details=[
                    ModalityTokenCount(
                        modality=MediaModality.TEXT, token_count=12
                    ),
                ],
            ),
            response_id="qwerty18",
        )

        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.response.id"], "qwerty18")
        self.assertEqual(span.attributes["gen_ai.usage.text.input_tokens"], 12)
        self.assertNotIn("gen_ai.usage.audio.input_tokens", span.attributes)

    def test_modality_token_counts_survive_a_chunk_without_a_breakdown(self):
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_tokens_details=[
                    ModalityTokenCount(
                        modality=MediaModality.AUDIO, token_count=90
                    ),
                ],
            ),
            response_id="qwerty17",
        )
        self.configure_valid_response(response_id="qwerty18")

        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.response.id"], "qwerty18")
        self.assertEqual(
            span.attributes["gen_ai.usage.audio.input_tokens"], 90
        )

    def test_records_streaming_timing_metrics(self):
        self.configure_valid_response(text="First response")
        self.configure_valid_response(text="Second response")

        self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )

        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )

    def test_log_has_extra_genai_attributes(self):
        self.configure_valid_response(text="Yep, it works!")
        tok = context_api.attach(
            context_api.set_value(
                GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY,
                {"extra_attribute_key": "extra_attribute_value"},
            )
        )
        try:
            self.generate_content(
                model="gemini-2.0-flash",
                contents="Does this work?",
            )
            self.otel.assert_has_event_named(
                "gen_ai.client.inference.operation.details"
            )
            event = self.otel.get_event_named(
                "gen_ai.client.inference.operation.details"
            )
            assert (
                event.attributes["extra_attribute_key"]
                == "extra_attribute_value"
            )
        finally:
            context_api.detach(tok)

    def _configure_mixed_early_close_responses(self):
        self.configure_valid_response(
            candidates=[
                Candidate(
                    index=0,
                    content=Content(parts=[Part(text="done")], role="model"),
                    finish_reason=FinishReason.STOP,
                ),
                Candidate(
                    index=1,
                    content=Content(
                        parts=[Part(text="partial")], role="model"
                    ),
                ),
            ]
        )
        self.configure_valid_response(
            candidates=[
                Candidate(
                    index=1,
                    content=Content(parts=[Part(text=" rest")], role="model"),
                    finish_reason=FinishReason.STOP,
                ),
            ]
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_early_close_records_interrupted_with_content_capture(self):
        self._configure_mixed_early_close_responses()
        self.generate_content_stream_closed_early(
            model="gemini-2.0-flash", contents="Hi"
        )
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertNotIn("error.type", span.attributes)
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS],
            ("stop", "interrupted"),
        )
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "done", "type": "text"},),
                    "finish_reason": "stop",
                },
                {
                    "role": "assistant",
                    "parts": ({"content": "partial", "type": "text"},),
                    "finish_reason": "",
                },
            ),
        )

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    )
    def test_early_close_records_interrupted_without_content_capture(self):
        self._configure_mixed_early_close_responses()
        with patch(
            "opentelemetry.instrumentation.google_genai.generate_content._merge_streamed_candidates",
            side_effect=AssertionError(
                "must not merge candidate content when capture is disabled"
            ),
        ):
            self.generate_content_stream_closed_early(
                model="gemini-2.0-flash", contents="Hi"
            )
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertNotIn("error.type", span.attributes)
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_FINISH_REASONS],
            ("stop", "interrupted"),
        )
        self.assertNotIn(
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES, span.attributes
        )
