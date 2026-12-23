# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from google.genai import types as genai_types
from google.genai.types import (
    ExecutableCode,
    GenerateContentConfig,
    GenerateContentResponseUsageMetadata,
    Language,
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

    def test_streaming_excludes_metadata_chunks_from_ttfc_and_tpoc(self):
        self.configure_valid_response(part=Part(text=""))
        self.configure_valid_response(
            part=Part(thought=True, thought_signature=b"sig-only")
        )
        self.configure_valid_response(text="First")
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=3, candidates_token_count=1
            ),
            candidates=[],
        )
        self.configure_valid_response(text=" second")

        # start=100.0; 5 chunks at 100.1..100.5 -> qualifying outputs at idx 2
        # (100.3) and idx 4 (100.5); stop=101.0.
        # Disable AFC: older google-genai indexes candidates[0] when empty.
        clock = iter([100.0, 100.1, 100.2, 100.3, 100.4, 100.5, 101.0])
        with patch("timeit.default_timer", side_effect=clock):
            self.generate_content(
                model="gemini-2.0-flash",
                contents="Hi",
                config={"automatic_function_calling": {"disable": True}},
            )

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertIs(span.attributes["gen_ai.request.stream"], True)
        self.assertAlmostEqual(
            span.attributes["gen_ai.response.time_to_first_chunk"],
            0.3,
            places=6,
        )
        (ttfc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )[0].data.data_points
        self.assertEqual(ttfc.count, 1)
        self.assertAlmostEqual(ttfc.sum, 0.3, places=6)
        (tpoc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )[0].data.data_points
        self.assertEqual(tpoc.count, 1)
        self.assertAlmostEqual(tpoc.sum, 0.2, places=6)

    def test_streaming_metadata_only_omits_ttfc_and_tpoc(self):
        self.configure_valid_response(part=Part(text=""))
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=3, candidates_token_count=0
            ),
            candidates=[],
        )

        # Disable AFC: older google-genai indexes candidates[0] when empty.
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Hi",
            config={"automatic_function_calling": {"disable": True}},
        )

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertIs(span.attributes["gen_ai.request.stream"], True)
        self.assertNotIn(
            "gen_ai.response.time_to_first_chunk", span.attributes
        )
        self.assertEqual(
            self.otel.get_metrics_data_named(
                "gen_ai.client.inference.time_to_first_chunk"
            ),
            [],
        )
        self.assertEqual(
            self.otel.get_metrics_data_named(
                "gen_ai.client.inference.time_per_output_chunk"
            ),
            [],
        )

    def test_streaming_server_tool_call_counts_as_output(self):
        tool_call_cls = getattr(genai_types, "ToolCall", None)
        tool_type_enum = getattr(genai_types, "ToolType", None)
        if tool_call_cls is None or tool_type_enum is None:
            self.skipTest("google.genai.types.ToolCall not available")

        self.configure_valid_response(part=Part(text=""))
        self.configure_valid_response(
            part=Part(
                tool_call=tool_call_cls(
                    id="tc-0",
                    tool_type=tool_type_enum.TOOL_TYPE_UNSPECIFIED,
                )
            )
        )
        self.configure_valid_response(
            part=Part(
                tool_call=tool_call_cls(
                    id="tc-1",
                    tool_type=tool_type_enum.GOOGLE_SEARCH_WEB,
                    args={"queries": ["otel"]},
                )
            )
        )
        self.configure_valid_response(text="Found it")

        # start=100.0; 4 chunks at 100.1..100.4 -> qualifying outputs at idx 2
        # (100.3) and idx 3 (100.4); stop=101.0.
        clock = iter([100.0, 100.1, 100.2, 100.3, 100.4, 101.0])
        with patch("timeit.default_timer", side_effect=clock):
            self.generate_content(model="gemini-2.0-flash", contents="Hi")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertAlmostEqual(
            span.attributes["gen_ai.response.time_to_first_chunk"],
            0.3,
            places=6,
        )
        (ttfc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )[0].data.data_points
        self.assertEqual(ttfc.count, 1)
        self.assertAlmostEqual(ttfc.sum, 0.3, places=6)
        (tpoc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )[0].data.data_points
        self.assertEqual(tpoc.count, 1)
        self.assertAlmostEqual(tpoc.sum, 0.1, places=6)

    def test_streaming_executable_code_language_counts_as_output(self):
        self.configure_valid_response(
            part=Part(
                executable_code=ExecutableCode(
                    language=Language.LANGUAGE_UNSPECIFIED,
                    code="",
                )
            )
        )
        self.configure_valid_response(
            part=Part(
                executable_code=ExecutableCode(
                    language=Language.LANGUAGE_UNSPECIFIED,
                )
            )
        )
        self.configure_valid_response(
            part=Part(
                executable_code=ExecutableCode(
                    language=Language.PYTHON,
                    code="",
                )
            )
        )
        self.configure_valid_response(
            part=Part(
                executable_code=ExecutableCode(
                    language=Language.LANGUAGE_UNSPECIFIED,
                    code="print(1)",
                )
            )
        )

        # start=100.0; 4 chunks at 100.1..100.4 -> qualifying outputs at idx 2
        # (100.3, specified language with empty code) and idx 3 (100.4, code);
        # idx 0 and idx 1 (LANGUAGE_UNSPECIFIED without code) are excluded;
        # stop=101.0.
        clock = iter([100.0, 100.1, 100.2, 100.3, 100.4, 101.0])
        with patch("timeit.default_timer", side_effect=clock):
            self.generate_content(model="gemini-2.0-flash", contents="Hi")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertAlmostEqual(
            span.attributes["gen_ai.response.time_to_first_chunk"],
            0.3,
            places=6,
        )
        (ttfc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )[0].data.data_points
        self.assertEqual(ttfc.count, 1)
        self.assertAlmostEqual(ttfc.sum, 0.3, places=6)
        (tpoc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )[0].data.data_points
        self.assertEqual(tpoc.count, 1)
        self.assertAlmostEqual(tpoc.sum, 0.1, places=6)

    def test_streaming_executable_code_unspecified_language_only_omits_ttfc_and_tpoc(
        self,
    ):
        self.configure_valid_response(
            part=Part(
                executable_code=ExecutableCode(
                    language=Language.LANGUAGE_UNSPECIFIED,
                    code="",
                )
            )
        )

        self.generate_content(model="gemini-2.0-flash", contents="Hi")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertIs(span.attributes["gen_ai.request.stream"], True)
        self.assertNotIn(
            "gen_ai.response.time_to_first_chunk", span.attributes
        )
        self.assertEqual(
            self.otel.get_metrics_data_named(
                "gen_ai.client.inference.time_to_first_chunk"
            ),
            [],
        )
        self.assertEqual(
            self.otel.get_metrics_data_named(
                "gen_ai.client.inference.time_per_output_chunk"
            ),
            [],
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
