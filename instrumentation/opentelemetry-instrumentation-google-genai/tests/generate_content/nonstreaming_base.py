# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import AsyncMock, create_autospec, patch

import pytest
from google.genai import errors as genai_errors
from google.genai.types import (
    FunctionDeclarationDict,
    GenerateContentConfig,
    GenerateContentResponseUsageMetadata,
    GoogleMaps,
    MediaModality,
    ModalityTokenCount,
    Part,
    ToolDict,
)
from pydantic import BaseModel, Field

from opentelemetry import context as context_api
from opentelemetry.instrumentation.google_genai import (
    GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY,
)
from opentelemetry.instrumentation.google_genai.allowlist_util import AllowList
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes

from .base import TestCase

_HAS_SERVICE_TIER = "service_tier" in GenerateContentConfig.model_fields
_HAS_RESPONSE_SERVICE_TIER = (
    "service_tier" in GenerateContentResponseUsageMetadata.model_fields
)

_is_mcp_imported = False
McpClientSession = McpTool = McpListToolsResult = None
try:
    from mcp import ClientSession as McpClientSession
    from mcp import ListToolsResult as McpListToolsResult
    from mcp import Tool as McpTool

    _is_mcp_imported = True
except ImportError:
    pass
# pylint: disable=too-many-public-methods

GEN_AI_TOOL_DEFINITIONS = getattr(
    gen_ai_attributes, "GEN_AI_TOOL_DEFINITIONS", "gen_ai.tool.definitions"
)


def _mock_callable_tool():
    """Description of some tool."""
    return "result"


def _mock_mcp_client_session() -> McpClientSession:
    mock_session = create_autospec(spec=McpClientSession, instance=True)

    mock_tool_obj = McpTool(
        name="mcp_tool",
        description="Tool from session",
        inputSchema={
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        },
    )
    mock_result = create_autospec(McpListToolsResult, instance=True)
    mock_result.tools = [mock_tool_obj]

    mock_session.list_tools = AsyncMock(return_value=mock_result)

    return mock_session


def _mock_mcp_tool():
    return McpTool(
        name="mcp_tool",
        description="A standalone mcp tool",
        inputSchema={
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        },
    )


def _mock_tool_dict() -> ToolDict:
    return ToolDict(
        function_declarations=[
            FunctionDeclarationDict(
                name="mock_tool",
                description="Description of mock tool.",
            ),
        ],
        google_maps=GoogleMaps(),
    )


class ExampleResponseSchema(BaseModel):
    name: str = Field(description="A Destination's Name")


class NonStreamingTestCase(TestCase):
    # The "setUp" function is defined by "unittest.TestCase" and thus
    # this name must be used. Uncertain why pylint doesn't seem to
    # recognize that this is a unit test class for which this is inherited.
    def setUp(self):  # pylint: disable=invalid-name
        super().setUp()
        if self.__class__ == NonStreamingTestCase:
            raise unittest.SkipTest("Skipping testcase base.")
        self.tools = [
            _mock_callable_tool,
            _mock_tool_dict(),
        ]
        if _is_mcp_imported:
            self.tools.append(_mock_mcp_client_session())
            self.tools.append(_mock_mcp_tool())
        self.base_tools_definition = (
            {
                "name": "_mock_callable_tool",
                "description": "Description of some tool.",
                "type": "function",
            },
            {
                "name": "mock_tool",
                "description": "Description of mock tool.",
                "type": "function",
            },
            {
                "name": "google_maps",
                "type": "google_maps",
            },
        )
        if _is_mcp_imported:
            self.mcp_tools_with_content = (
                (
                    {
                        "name": "mcp_tool",
                        "description": "A standalone mcp tool",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                        },
                        "type": "function",
                    },
                ),
                (
                    {
                        "name": "mcp_tool",
                        "description": "Tool from session",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                        },
                        "type": "function",
                    },
                    {
                        "name": "mcp_tool",
                        "description": "A standalone mcp tool",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                        },
                        "type": "function",
                    },
                ),
            )

    def generate_content(self, *args, **kwargs):
        raise NotImplementedError("Must implement 'generate_content'.")

    @property
    def expected_function_name(self):
        raise NotImplementedError("Must implement 'expected_function_name'.")

    def _generate_and_get_span(self, config):
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input prompt",
            config=config,
        )
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        return self.otel.get_span_named("generate_content gemini-2.0-flash")

    def _assert_contents_do_not_fail_the_call(self, contents):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash", contents=contents
        )
        self.assertEqual(response.text, "Yep, it works!")
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")

    def test_malformed_contents_do_not_fail_the_call(self):
        # Content capture converted `contents` before the SDK saw them, and
        # that conversion raised on None.
        self._assert_contents_do_not_fail_the_call(None)

    def test_empty_contents_do_not_fail_the_call(self):
        self._assert_contents_do_not_fail_the_call([])

    def test_instrumentation_does_not_break_core_functionality(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.assertEqual(response.text, "Yep, it works!")

    def test_unparsable_config_dict_reaches_the_engine(self):
        # The SDK itself rejects a config dict it cannot parse, so the
        # instrumented wrapper must forward the caller's dict unchanged
        # instead of substituting an empty config. Running from the shared
        # base covers all four instrumented call sites.
        self.configure_valid_response(text="Yep, it works!")
        config = {"not_a_real_field": 1}
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input prompt",
            config=config,
        )
        calls = [
            engine.call_args
            for engine in (
                self.mock_generate_content,
                self.mock_generate_content_stream,
            )
            if engine.call_args is not None
        ]
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0].kwargs["config"], config)

    def test_tuple_contents(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash", contents=("Hello", "world")
        )
        self.assertEqual(response.text, "Yep, it works!")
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
        # Even with capture enabled, passing () should fail gracefully like [] does.
        with self.assertRaises(ValueError):
            self.generate_content(model="gemini-2.0-flash", contents=())

    def test_tuple_system_instruction(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash",
            contents="Hello",
            config=GenerateContentConfig(system_instruction=("Be polite",)),
        )
        self.assertEqual(response.text, "Yep, it works!")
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
        )
        self.assertEqual(response.text, "Yep, it works!")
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

    def test_generates_span(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.assertEqual(response.text, "Yep, it works!")
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")

    def test_model_reflected_into_span_name(self):
        self.configure_valid_response(text="Yep, it works!")
        response = self.generate_content(
            model="gemini-1.5-flash", contents="Does this work?"
        )
        self.assertEqual(response.text, "Yep, it works!")
        self.otel.assert_has_span_named("generate_content gemini-1.5-flash")

    def test_generated_span_has_minimal_genai_attributes(self):
        self.configure_valid_response(text="Yep, it works!")
        self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gemini")
        self.assertEqual(
            span.attributes["gen_ai.operation.name"], "generate_content"
        )
        self.assertEqual(
            span.attributes["server.address"],
            "generativelanguage.googleapis.com",
        )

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

    def test_span_and_event_still_written_when_response_is_exception(self):
        self.configure_exception(ValueError("Uh oh!"))
        with pytest.raises(ValueError):
            self.generate_content(
                model="gemini-2.0-flash", contents="Does this work?"
            )
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        assert (
            span.attributes["error.type"]
            == event.attributes["error.type"]
            == "ValueError"
        )

    def test_error_type_uses_google_genai_code_not_class_name(self):
        # google.genai collapses all 4xx into ClientError; the HTTP status code
        # (e.g. 429) must surface as error.type instead of the class name.
        self.configure_exception(
            genai_errors.ClientError(
                429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
            )
        )
        with pytest.raises(genai_errors.ClientError):
            self.generate_content(
                model="gemini-2.0-flash", contents="Does this work?"
            )
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        assert (
            span.attributes["error.type"]
            == event.attributes["error.type"]
            == "429"
        )

    def test_generated_span_has_vertex_ai_system_when_configured(self):
        self.set_use_vertex(True)
        self.configure_valid_response(text="Yep, it works!")
        self.generate_content(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "vertex_ai")
        self.assertEqual(
            span.attributes["gen_ai.operation.name"], "generate_content"
        )

    def test_generated_span_counts_tokens(self):
        self.configure_valid_response(
            input_tokens=123,
            output_tokens=456,
            cached_tokens=50,
            thinking_tokens=17,
        )
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 123)
        self.assertEqual(
            span.attributes["gen_ai.usage.output_tokens"], 456 + 17
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.cache_read.input_tokens"], 50
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.reasoning.output_tokens"], 17
        )

    def test_generated_span_counts_modality_tokens(self):
        usage_metadata = GenerateContentResponseUsageMetadata(
            prompt_tokens_details=[
                ModalityTokenCount(
                    modality=MediaModality.TEXT, token_count=11
                ),
                ModalityTokenCount(
                    modality=MediaModality.AUDIO, token_count=22
                ),
            ],
            candidates_tokens_details=[
                ModalityTokenCount(
                    modality=MediaModality.AUDIO, token_count=33
                ),
                ModalityTokenCount(
                    modality=MediaModality.IMAGE, token_count=44
                ),
            ],
            cache_tokens_details=[
                ModalityTokenCount(
                    modality=MediaModality.TEXT, token_count=55
                ),
                ModalityTokenCount(
                    modality=MediaModality.IMAGE, token_count=66
                ),
            ],
        )
        self.configure_valid_response(usage_metadata=usage_metadata)
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        for attribute, value in (
            ("gen_ai.usage.text.input_tokens", 11),
            ("gen_ai.usage.audio.input_tokens", 22),
            ("gen_ai.usage.audio.output_tokens", 33),
            ("gen_ai.usage.image.output_tokens", 44),
            ("gen_ai.usage.text.cache_read.input_tokens", 55),
            ("gen_ai.usage.image.cache_read.input_tokens", 66),
        ):
            self.assertIsInstance(span.attributes[attribute], int)
            self.assertEqual(span.attributes[attribute], value)
        for attribute in (
            "gen_ai.usage.image.input_tokens",
            "gen_ai.usage.text.output_tokens",
            "gen_ai.usage.audio.cache_read.input_tokens",
        ):
            self.assertNotIn(attribute, span.attributes)

    def test_generated_span_skips_unmapped_modality_tokens(self):
        usage_metadata = GenerateContentResponseUsageMetadata(
            prompt_tokens_details=[
                ModalityTokenCount(
                    modality=MediaModality.VIDEO, token_count=7
                ),
                ModalityTokenCount(modality=MediaModality.TEXT),
            ],
        )
        self.configure_valid_response(usage_metadata=usage_metadata)
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        for attribute in (
            "gen_ai.usage.text.input_tokens",
            "gen_ai.usage.image.input_tokens",
            "gen_ai.usage.audio.input_tokens",
        ):
            self.assertNotIn(attribute, span.attributes)

    def test_generated_span_omits_modality_tokens_when_absent(self):
        self.configure_valid_response(input_tokens=1, output_tokens=2)
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        for attribute in (
            "gen_ai.usage.text.input_tokens",
            "gen_ai.usage.image.input_tokens",
            "gen_ai.usage.audio.input_tokens",
            "gen_ai.usage.text.output_tokens",
            "gen_ai.usage.image.output_tokens",
            "gen_ai.usage.audio.output_tokens",
            "gen_ai.usage.text.cache_read.input_tokens",
            "gen_ai.usage.image.cache_read.input_tokens",
            "gen_ai.usage.audio.cache_read.input_tokens",
        ):
            self.assertNotIn(attribute, span.attributes)

    def test_generated_span_records_response_model(self):
        self.configure_valid_response(model_version="gemini-2.0-flash-001")
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes["gen_ai.response.model"], "gemini-2.0-flash-001"
        )
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            event.attributes["gen_ai.response.model"], "gemini-2.0-flash-001"
        )

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
        },
    )
    def test_log_event_no_content_capture(self):
        self.configure_valid_response(
            text="Some response content",
            cached_tokens=50,
            thinking_tokens=17,
        )
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input",
            config=GenerateContentConfig(
                system_instruction="System instruction",
                response_schema=ExampleResponseSchema,
                tools=self.tools,
            ),
        )
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertNotIn(
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES, event.attributes
        )
        self.assertNotIn(
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES, event.attributes
        )
        self.assertNotIn(
            gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS, event.attributes
        )
        self.assertNotIn(GEN_AI_TOOL_DEFINITIONS, event.attributes)

    @patch.dict(
        "os.environ",
        {
            "OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_INCLUDES": "gcp.gen_ai.operation.config.response_schema",
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
        },
    )
    def test_log_event_with_content_capture(self):
        self.configure_valid_response(
            text="Some response content",
            cached_tokens=50,
            thinking_tokens=17,
            response_id="qwerty17",
        )
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input",
            config=GenerateContentConfig(
                system_instruction="System instruction",
                response_schema=ExampleResponseSchema,
                tools=self.tools,
            ),
        )
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            event.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID], "qwerty17"
        )
        self.assertEqual(
            event.attributes["gen_ai.usage.cache_read.input_tokens"],
            50,
        )
        self.assertEqual(
            event.attributes["gen_ai.usage.reasoning.output_tokens"],
            17,
        )
        self.assertEqual(
            event.attributes["gen_ai.usage.output_tokens"],
            17,
        )
        assert (
            event.attributes["gcp.gen_ai.operation.config.response_schema"]
            == "<class 'tests.generate_content.nonstreaming_base.ExampleResponseSchema'>"
        )
        self.assertEqual(
            event.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": ({"content": "Some input", "type": "text"},),
                },
            ),
        )
        self.assertEqual(
            event.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": (
                        {"content": "Some response content", "type": "text"},
                    ),
                    "finish_reason": "",
                },
            ),
        )
        self.assertEqual(
            event.attributes[gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS],
            ({"content": "System instruction", "type": "text"},),
        )
        if _is_mcp_imported:
            self.assertIn(
                event.attributes[GEN_AI_TOOL_DEFINITIONS],
                [
                    self.base_tools_definition + mcp_var
                    for mcp_var in self.mcp_tools_with_content
                ],
            )
        else:
            self.assertEqual(
                event.attributes[GEN_AI_TOOL_DEFINITIONS],
                self.base_tools_definition,
            )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT"},
    )
    def test_span_attributes_no_content_capture(self):
        self.configure_valid_response(
            text="Some response content",
            cached_tokens=50,
            thinking_tokens=19,
            response_id="qwerty17",
        )
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input",
            config=GenerateContentConfig(
                system_instruction="System instruction",
                response_schema=ExampleResponseSchema,
                tools=self.tools,
            ),
        )
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gemini")
        self.assertEqual(
            span.attributes["gen_ai.usage.cache_read.input_tokens"],
            50,
        )
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_ID], "qwerty17"
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.reasoning.output_tokens"],
            19,
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.output_tokens"],
            19,
        )
        for attribute in (
            gen_ai_attributes.GEN_AI_INPUT_MESSAGES,
            gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES,
            gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS,
        ):
            self.assertNotIn(attribute, span.attributes)
        self.assertNotIn(GEN_AI_TOOL_DEFINITIONS, span.attributes)

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_span_attributes_with_content_capture(self):
        self.configure_valid_response(
            text="Some response content",
            cached_tokens=50,
            thinking_tokens=19,
        )
        self.generate_content(
            model="gemini-2.0-flash",
            contents="Some input",
            config=GenerateContentConfig(
                system_instruction="System instruction",
                response_schema=ExampleResponseSchema,
                tools=self.tools,
            ),
        )
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gemini")
        self.assertEqual(
            span.attributes["gen_ai.usage.cache_read.input_tokens"],
            50,
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.reasoning.output_tokens"],
            19,
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.output_tokens"],
            19,
        )
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": ({"content": "Some input", "type": "text"},),
                },
            ),
        )
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": (
                        {"content": "Some response content", "type": "text"},
                    ),
                    "finish_reason": "",
                },
            ),
        )
        self.assertEqual(
            span.attributes[gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS],
            ({"content": "System instruction", "type": "text"},),
        )
        if _is_mcp_imported:
            self.assertIn(
                span.attributes[GEN_AI_TOOL_DEFINITIONS],
                [
                    self.base_tools_definition + mcp_var
                    for mcp_var in self.mcp_tools_with_content
                ],
            )
        else:
            self.assertEqual(
                span.attributes[GEN_AI_TOOL_DEFINITIONS],
                self.base_tools_definition,
            )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_reports_thought_parts_as_reasoning(self):
        self.configure_valid_response(
            parts=[
                Part(text="Let me think.", thought=True),
                Part(text="It is sunny."),
            ]
        )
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

    def test_records_metrics_data(self):
        self.configure_valid_response()
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.operation.input_tokens"
        )
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.operation.output_tokens"
        )
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.duration"
        )

    def test_output_token_metric_includes_reasoning_tokens(self):
        # candidates_token_count excludes thoughts, so the output token metric
        # must add reasoning tokens on top - and stay consistent with the span.
        self.configure_valid_response(
            input_tokens=123,
            output_tokens=456,
            thinking_tokens=17,
        )
        self.generate_content(model="gemini-2.0-flash", contents="Some input")

        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes["gen_ai.usage.output_tokens"], 456 + 17
        )

        (token_metric,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.operation.output_tokens"
        )
        output_points = token_metric.data.data_points
        self.assertEqual(len(output_points), 1)
        self.assertEqual(output_points[0].sum, 456 + 17)

    @unittest.skipUnless(_HAS_SERVICE_TIER, "SDK predates service_tier")
    def test_records_request_service_tier(self):
        self.set_instrumentor_constructor_kwarg(
            "generate_content_config_key_allowlist", AllowList(includes=["*"])
        )
        self.configure_valid_response()
        span = self._generate_and_get_span(config={"service_tier": "flex"})
        self.assertEqual(
            span.attributes["gen_ai.request.service_tier"], "flex"
        )
        self.assertNotIn(
            "gcp.gen_ai.operation.config.service_tier", span.attributes
        )

    def test_omits_request_service_tier_when_not_requested(self):
        self.configure_valid_response()
        span = self._generate_and_get_span(config=None)
        self.assertNotIn("gen_ai.request.service_tier", span.attributes)
        self.assertNotIn("gen_ai.response.service_tier", span.attributes)

    @unittest.skipUnless(
        _HAS_RESPONSE_SERVICE_TIER, "SDK predates usage_metadata.service_tier"
    )
    def test_records_response_service_tier(self):
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                service_tier="priority", traffic_type="ON_DEMAND"
            )
        )
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes["gen_ai.response.service_tier"], "priority"
        )
        self._assert_metrics_response_service_tier("priority")

    def test_records_traffic_type_as_response_service_tier(self):
        self.configure_valid_response(
            usage_metadata=GenerateContentResponseUsageMetadata(
                traffic_type="ON_DEMAND"
            )
        )
        self.generate_content(model="gemini-2.0-flash", contents="Some input")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertEqual(
            span.attributes["gen_ai.response.service_tier"], "ON_DEMAND"
        )
        self._assert_metrics_response_service_tier("ON_DEMAND")

    def _assert_metrics_response_service_tier(self, expected):
        for name in (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.duration",
        ):
            metrics = self.otel.get_metrics_data_named(name)
            self.assertTrue(metrics)
            for metric in metrics:
                for point in metric.data.data_points:
                    self.assertEqual(
                        point.attributes["gen_ai.response.service_tier"],
                        expected,
                    )
