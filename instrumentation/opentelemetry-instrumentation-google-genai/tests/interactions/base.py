# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import unittest
import unittest.mock
from typing import Any
from unittest.mock import patch

import google.genai
from google.genai.types import HttpOptions

try:
    import httpx2 as _httpx  # type: ignore[import-not-found]
except ImportError:
    import httpx as _httpx

try:
    try:
        from google.genai._interactions.resources.interactions import (
            AsyncInteractionsResource,
            InteractionsResource,
        )
    except ImportError:
        # In version 2.9 of google-genai these were moved.
        from google.genai._gaos.interactions import (
            AsyncInteractions as AsyncInteractionsResource,
        )
        from google.genai._gaos.interactions import (
            Interactions as InteractionsResource,
        )
    _HAS_INTERACTIONS = True
except ImportError:
    _HAS_INTERACTIONS = False

    # Placeholders to prevent compilation errors
    class AsyncInteractionsResource:
        create = None

    class InteractionsResource:
        create = None


from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from ..common.base import TestCase as CommonTestCaseBase
from .util import (
    create_mock_completed_event,
    create_mock_content_event,
    create_mock_interaction,
    create_mock_step_event,
)


class TestCase(CommonTestCaseBase):
    def setUp(self) -> None:
        super().setUp()
        if not _HAS_INTERACTIONS:
            raise unittest.SkipTest(
                "Interactions are not supported in this version of google-genai"
            )
        if self.__class__ == TestCase:
            raise unittest.SkipTest("Skipping testcase base.")
        self._create_mock = None
        self._original_create = InteractionsResource.create
        self._original_async_create = AsyncInteractionsResource.create
        self._interactions: list[Any] = []
        self._interaction_index = 0

    @property
    def mock_create(self) -> unittest.mock.MagicMock:
        if self._create_mock is None:
            self._create_and_install_mocks()
        assert self._create_mock is not None
        return self._create_mock

    def configure_valid_interaction(self, **kwargs: Any) -> None:
        self._create_and_install_mocks()
        interaction = create_mock_interaction(**kwargs)
        self._interactions.append(interaction)

    def configure_exception(self, e: BaseException) -> None:
        self._create_and_install_mocks(e)

    def _create_and_install_mocks(
        self, e: BaseException | None = None
    ) -> None:
        if self._create_mock is not None:
            return
        self.reset_client()
        self.reset_instrumentation()
        self._create_mock = self._create_mock_impl(e)
        self._install_mocks()

    def _create_mock_impl(
        self, e: BaseException | None = None
    ) -> unittest.mock.MagicMock:
        mock = unittest.mock.MagicMock()

        def _default_impl(*args: Any, **kwargs: Any) -> Any:
            if not self._interactions:
                result = create_mock_interaction()
            else:
                index = self._interaction_index % len(self._interactions)
                result = self._interactions[index]
                self._interaction_index += 1

            if kwargs.get("stream"):
                content_event = create_mock_content_event()
                completed_event = create_mock_completed_event(result)
                return [content_event, completed_event]
            return result

        mock.side_effect = e or _default_impl
        return mock

    def _install_mocks(self) -> None:
        def _sync_create_wrapped(*args: Any, **kwargs: Any) -> Any:
            assert self._create_mock is not None
            return self._create_mock(*args, **kwargs)

        async def _async_create_wrapped(*args: Any, **kwargs: Any) -> Any:
            assert self._create_mock is not None
            res = self._create_mock(*args, **kwargs)
            if kwargs.get("stream"):

                async def _async_generator() -> Any:
                    for item in res:
                        yield item

                return _async_generator()
            return res

        InteractionsResource.create = _sync_create_wrapped
        AsyncInteractionsResource.create = _async_create_wrapped

    def tearDown(self) -> None:
        super().tearDown()
        InteractionsResource.create = self._original_create
        AsyncInteractionsResource.create = self._original_async_create

    # Abstract methods to be overridden by subclasses
    def run_interaction(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError()

    def run_streaming_interaction(
        self, *args: Any, **kwargs: Any
    ) -> list[Any]:
        raise NotImplementedError()

    # The actual collapsed test cases:
    def test_instrumentation_does_not_break_core_functionality(self) -> None:
        self.configure_valid_interaction(
            interaction_id="test-id",
            output_text="Yep, it works!",
        )
        response = self.run_interaction(
            model="gemini-2.5-flash", input="Does this work?"
        )
        self.assertEqual(response.id, "test-id")
        self.assertEqual(response.steps[1].content[0].text, "Yep, it works!")

    def test_generates_span(self) -> None:
        self.configure_valid_interaction()
        self.run_interaction(model="gemini-2.5-flash", input="Does this work?")
        self.otel.assert_has_span_named("chat gemini-2.5-flash")

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_malformed_input_does_not_leave_the_invocation_open(self) -> None:
        self.configure_valid_interaction()
        # A list where the step type should be a string made input
        # extraction raise after the invocation started.
        self.run_interaction(
            model="gemini-2.5-flash",
            input=["Hi", {"type": ["function_call"]}],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": ({"content": "Hi", "type": "text"},),
                },
            ),
        )
        self.assertFalse(trace.get_current_span().get_span_context().is_valid)

    def test_model_reflected_into_span_name(self) -> None:
        self.configure_valid_interaction()
        self.run_interaction(model="gemini-1.5-flash", input="Does this work?")
        self.otel.assert_has_span_named("chat gemini-1.5-flash")

    def test_generated_span_has_minimal_genai_attributes(self) -> None:
        self.configure_valid_interaction()
        self.run_interaction(model="gemini-2.5-flash", input="Does this work?")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gemini")
        self.assertEqual(span.attributes["gen_ai.operation.name"], "chat")
        self.assertEqual(
            span.attributes["server.address"],
            "generativelanguage.googleapis.com",
        )

    def test_generated_span_has_response_id(self) -> None:
        self.configure_valid_interaction(interaction_id="interaction-123")
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Follow-up question",
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes["gen_ai.response.id"], "interaction-123"
        )
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            event.attributes["gen_ai.response.id"], "interaction-123"
        )

    def test_span_and_event_still_written_when_response_is_exception(
        self,
    ) -> None:
        self.configure_exception(ValueError("Uh oh!"))
        with self.assertRaises(ValueError):
            self.run_interaction(
                model="gemini-2.5-flash", input="Does this work?"
            )
        self.otel.assert_has_span_named("chat gemini-2.5-flash")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(span.attributes["error.type"], "ValueError")
        self.assertEqual(event.attributes["error.type"], "ValueError")

    def test_streaming_request_exception_records_error(self) -> None:
        self.configure_exception(ValueError("stream request failed"))
        with self.assertRaises(ValueError):
            self.run_streaming_interaction(
                model="gemini-2.5-flash",
                input="Does this work?",
                stream=True,
            )
        self.otel.assert_has_span_named("chat gemini-2.5-flash")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(span.attributes["error.type"], "ValueError")
        self.assertEqual(event.attributes["error.type"], "ValueError")

    def test_cancelled_request_records_error(self) -> None:
        self.configure_exception(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            self.run_interaction(
                model="gemini-2.5-flash", input="Does this work?"
            )
        self.otel.assert_has_span_named("chat gemini-2.5-flash")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            span.attributes["error.type"],
            "asyncio.exceptions.CancelledError",
        )
        self.assertEqual(
            event.attributes["error.type"],
            "asyncio.exceptions.CancelledError",
        )

    def test_cancelled_streaming_request_records_error(self) -> None:
        self.configure_exception(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            self.run_streaming_interaction(
                model="gemini-2.5-flash",
                input="Does this work?",
                stream=True,
            )
        self.otel.assert_has_span_named("chat gemini-2.5-flash")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.otel.assert_has_event_named(
            "gen_ai.client.inference.operation.details"
        )
        event = self.otel.get_event_named(
            "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            span.attributes["error.type"],
            "asyncio.exceptions.CancelledError",
        )
        self.assertEqual(
            event.attributes["error.type"],
            "asyncio.exceptions.CancelledError",
        )

    def test_generated_span_has_vertex_ai_system_when_configured(self) -> None:
        self.set_use_vertex(True)
        self.configure_valid_interaction()
        self.run_interaction(model="gemini-2.5-flash", input="Does this work?")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "vertex_ai")
        self.assertEqual(span.attributes["gen_ai.operation.name"], "chat")

    def test_generated_span_counts_tokens(self) -> None:
        self.configure_valid_interaction(
            input_tokens=15,
            output_tokens=25,
        )
        self.run_interaction(model="gemini-2.5-flash", input="Some input")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 15)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 25)

    def test_generated_span_counts_modality_tokens(self) -> None:
        self.configure_valid_interaction(
            input_tokens=15,
            output_tokens=25,
            input_tokens_by_modality=[
                {"modality": "text", "tokens": 10},
                {"modality": "image", "tokens": 5},
            ],
            output_tokens_by_modality=[
                {"modality": "text", "tokens": 20},
                {"modality": "audio", "tokens": 5},
            ],
            cached_tokens_by_modality=[
                {"modality": "text", "tokens": 3},
            ],
        )
        self.run_interaction(model="gemini-2.5-flash", input="Some input")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 15)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 25)
        self.assertEqual(span.attributes["gen_ai.usage.text.input_tokens"], 10)
        self.assertEqual(span.attributes["gen_ai.usage.image.input_tokens"], 5)
        self.assertEqual(
            span.attributes["gen_ai.usage.text.output_tokens"], 20
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.audio.output_tokens"], 5
        )
        self.assertEqual(
            span.attributes["gen_ai.usage.text.cache_read.input_tokens"], 3
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_span_attributes_with_content_capture(self) -> None:
        self.configure_valid_interaction(
            input_text="Hello interactions!",
            output_text="Response from interactions!",
        )
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Hello interactions!",
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES],
            (
                {
                    "role": "user",
                    "parts": (
                        {"content": "Hello interactions!", "type": "text"},
                    ),
                },
            ),
        )
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": (
                        {
                            "content": "Response from interactions!",
                            "type": "text",
                        },
                    ),
                },
            ),
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT"},
    )
    def test_span_attributes_no_content_capture(self) -> None:
        self.configure_valid_interaction(
            input_text="Hello interactions!",
            output_text="Response from interactions!",
        )
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Hello interactions!",
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        for attribute in (
            GenAIAttributes.GEN_AI_INPUT_MESSAGES,
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES,
        ):
            self.assertNotIn(attribute, span.attributes)

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
            # A configured completion hook turns content capture back on.
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    )
    def test_records_finish_reason_from_status(self) -> None:
        self.configure_valid_interaction(status="requires_action")
        self.run_interaction(model="gemini-2.5-flash", input="Use a tool")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("tool_calls",)
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_output_message_omits_finish_reason(self) -> None:
        self.configure_valid_interaction(
            output_text="Calling a tool.", status="requires_action"
        )
        self.run_interaction(model="gemini-2.5-flash", input="Use a tool")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "Calling a tool.", "type": "text"},),
                },
            ),
        )
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("tool_calls",)
        )

    def test_omits_finish_reason_while_in_progress(self) -> None:
        # A background interaction returns before the generation finishes.
        self.configure_valid_interaction(status="in_progress")
        self.run_interaction(model="gemini-2.5-flash", input="Run later")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertNotIn("gen_ai.response.finish_reasons", span.attributes)

    def test_agent_records_finish_reason_from_status(self) -> None:
        self.configure_valid_interaction()
        self.run_interaction(agent="my_agent", input="Does this work?")
        span = self.otel.get_span_named("invoke_agent my_agent")
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("stop",)
        )

    def test_streaming_generates_span(self) -> None:
        interaction = create_mock_interaction(
            interaction_id="stream-id-1",
            model_name="gemini-2.5-flash",
            output_text="Streaming response!",
            input_tokens=5,
            output_tokens=8,
        )
        stream_events = [
            create_mock_step_event("step.start", 0, step_type="model_output"),
            create_mock_step_event("step.delta", 0, text="Streaming "),
            create_mock_step_event("step.delta", 0, text="response!"),
            create_mock_step_event("step.stop", 0),
            create_mock_completed_event(interaction),
        ]
        self.mock_create.side_effect = lambda *args, **kwargs: stream_events
        events = self.run_streaming_interaction(
            model="gemini-2.5-flash",
            input="Streaming test",
            stream=True,
        )
        self.assertEqual(len(events), 5)
        self.assertEqual(events[-1].interaction.id, "stream-id-1")

        self.otel.assert_has_span_named("chat gemini-2.5-flash")
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 5)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 8)
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )
        self.otel.assert_has_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )

    def configure_sse_response(self, events: list[dict[str, Any]]) -> None:
        self.reset_client()
        self.reset_instrumentation()
        self._lazy_init()
        body = "".join(
            f"event: {ev['event_type']}\ndata: {json.dumps(ev)}\n\n"
            for ev in events
        ).encode()

        def _handler(_request: Any) -> Any:
            return _httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body,
            )

        sync_http = _httpx.Client(transport=_httpx.MockTransport(_handler))
        async_http = _httpx.AsyncClient(
            transport=_httpx.MockTransport(_handler)
        )
        self.addCleanup(sync_http.close)
        self._client = google.genai.Client(
            vertexai=False,
            api_key=self._api_key,
            http_options=HttpOptions(
                httpx_client=sync_http,
                httpx_async_client=async_http,
            ),
        )

    def test_streaming_excludes_metadata_events_from_ttfc_and_tpoc(
        self,
    ) -> None:
        events: list[dict[str, Any]] = [
            {
                "event_type": "interaction.created",
                "interaction": {
                    "id": "stream-meta-1",
                    "model": "gemini-2.5-flash",
                    "status": "in_progress",
                },
            },
            {
                "event_type": "interaction.status_update",
                "interaction_id": "stream-meta-1",
                "status": "in_progress",
            },
            {
                "event_type": "step.start",
                "index": 0,
                "step": {"type": "thought"},
            },
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {
                    "type": "thought_signature",
                    "signature": "sig-only",
                },
            },
            {
                "event_type": "step.start",
                "index": 1,
                "step": {
                    "type": "code_execution_call",
                    "id": "ce-1",
                    "arguments": {},
                },
            },
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {
                    "type": "code_execution_call",
                    "arguments": {"language": "python"},
                },
            },
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {
                    "type": "code_execution_call",
                    "arguments": {"code": "print(1)", "language": "python"},
                },
            },
            {
                "event_type": "step.start",
                "index": 2,
                "step": {
                    "type": "google_search_call",
                    "id": "gs-1",
                    "arguments": {"queries": []},
                },
            },
            {
                "event_type": "step.delta",
                "index": 2,
                "delta": {
                    "type": "google_search_call",
                    "arguments": {"queries": ["otel"]},
                },
            },
            {
                "event_type": "step.start",
                "index": 3,
                "step": {
                    "type": "url_context_call",
                    "id": "uc-1",
                    "arguments": {"urls": []},
                },
            },
            {
                "event_type": "step.start",
                "index": 4,
                "step": {"type": "model_output"},
            },
            {
                "event_type": "step.delta",
                "index": 4,
                "delta": {"type": "text", "text": "Hello"},
            },
            {
                "event_type": "step.delta",
                "index": 4,
                "delta": {
                    "type": "text_annotation_delta",
                    "annotations": [],
                },
            },
            {
                "event_type": "step.delta",
                "index": 4,
                "delta": {"type": "text", "text": " world"},
            },
            {"event_type": "step.stop", "index": 4},
            {
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "stream-meta-1",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "usage": {
                        "total_input_tokens": 5,
                        "total_output_tokens": 8,
                    },
                },
            },
        ]
        self.configure_sse_response(events)
        # start=100.0; 16 events at +0.1 each -> qualifying outputs at idx 5
        # (100.6, code_execution language), idx 6 (100.7, code), idx 8 (100.9),
        # idx 11 (101.2), and idx 13 (101.4); stop=102.0.
        clock = iter([100.0 + 0.1 * i for i in range(17)] + [102.0])
        with patch("timeit.default_timer", side_effect=clock):
            received = self.run_streaming_interaction(
                model="gemini-2.5-flash", input="Hi", stream=True
            )
        self.assertEqual(len(received), len(events))

        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertIs(span.attributes["gen_ai.request.stream"], True)
        self.assertAlmostEqual(
            span.attributes["gen_ai.response.time_to_first_chunk"],
            0.6,
            places=6,
        )
        (ttfc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )[0].data.data_points
        self.assertEqual(ttfc.count, 1)
        self.assertAlmostEqual(ttfc.sum, 0.6, places=6)
        (tpoc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )[0].data.data_points
        # Gaps: 0.1 (100.7 - 100.6), 0.2 (100.9 - 100.7), 0.3 (101.2 - 100.9),
        # 0.2 (101.4 - 101.2).
        self.assertEqual(tpoc.count, 4)
        self.assertAlmostEqual(tpoc.sum, 0.8, places=6)

    def test_streaming_metadata_only_omits_ttfc_and_tpoc(self) -> None:
        events: list[dict[str, Any]] = [
            {
                "event_type": "interaction.created",
                "interaction": {
                    "id": "stream-empty-1",
                    "model": "gemini-2.5-flash",
                    "status": "in_progress",
                },
            },
            {
                "event_type": "step.start",
                "index": 0,
                "step": {
                    "type": "code_execution_call",
                    "id": "ce-empty",
                    "arguments": {},
                },
            },
            {
                "event_type": "step.start",
                "index": 1,
                "step": {
                    "type": "google_search_call",
                    "id": "gs-empty",
                    "arguments": {"queries": []},
                },
            },
            {
                "event_type": "step.start",
                "index": 2,
                "step": {
                    "type": "url_context_call",
                    "id": "uc-empty",
                    "arguments": {"urls": []},
                },
            },
            {
                "event_type": "step.start",
                "index": 3,
                "step": {"type": "model_output"},
            },
            {
                "event_type": "step.delta",
                "index": 3,
                "delta": {"type": "text", "text": ""},
            },
            {"event_type": "step.stop", "index": 3},
            {
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "stream-empty-1",
                    "model": "gemini-2.5-flash",
                    "status": "completed",
                    "usage": {
                        "total_input_tokens": 5,
                        "total_output_tokens": 0,
                    },
                },
            },
        ]
        self.configure_sse_response(events)
        received = self.run_streaming_interaction(
            model="gemini-2.5-flash", input="Hi", stream=True
        )
        self.assertEqual(len(received), len(events))

        span = self.otel.get_span_named("chat gemini-2.5-flash")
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

    def test_streaming_tool_search_call_excludes_empty_sdk_arguments(
        self,
    ) -> None:
        try:
            from google.genai._gaos.types.interactions import (
                ToolSearchCallStepArguments,
            )
        except ImportError:
            ToolSearchCallStepArguments = None

        if ToolSearchCallStepArguments is not None:
            events: list[dict[str, Any]] = [
                {
                    "event_type": "interaction.created",
                    "interaction": {
                        "id": "stream-ts-1",
                        "model": "gemini-2.5-flash",
                        "status": "in_progress",
                    },
                },
                {
                    "event_type": "step.start",
                    "index": 0,
                    "step": {
                        "type": "tool_search_call",
                        "id": "ts-1",
                        "arguments": {},
                    },
                },
                {
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {
                        "type": "tool_search_call",
                        "arguments": {"function_names": []},
                    },
                },
                {
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {
                        "type": "tool_search_call",
                        "arguments": {"function_names": ["lookup"]},
                    },
                },
                {
                    "event_type": "step.start",
                    "index": 1,
                    "step": {
                        "type": "tool_search_call",
                        "id": "ts-2",
                        "arguments": {"function_names": []},
                    },
                },
                {
                    "event_type": "step.start",
                    "index": 2,
                    "step": {
                        "type": "tool_search_call",
                        "id": "ts-3",
                        "arguments": {"function_names": ["search"]},
                    },
                },
                {
                    "event_type": "interaction.completed",
                    "interaction": {
                        "id": "stream-ts-1",
                        "model": "gemini-2.5-flash",
                        "status": "completed",
                    },
                },
            ]
            self.configure_sse_response(events)
        else:
            # Older SDK versions (including 2.8.0 and 3.0.0) predate
            # ToolSearchCallStepArguments, so feed a real SDK-parsed Pydantic
            # argument model through the tool_search_call path to exercise the
            # model-before-Iterable check.
            try:
                from google.genai._gaos.types.interactions import (
                    GoogleSearchCallArguments,
                )
            except ImportError:
                from google.genai._interactions.types.google_search_call_arguments import (
                    GoogleSearchCallArguments,
                )

            interaction = create_mock_interaction(
                interaction_id="stream-ts-1",
                model_name="gemini-2.5-flash",
                output_text="",
                input_tokens=5,
                output_tokens=2,
            )
            stream_events = [
                create_mock_step_event("interaction.created"),
                create_mock_step_event(
                    "step.start",
                    0,
                    step={
                        "type": "tool_search_call",
                        "id": "ts-1",
                        "arguments": GoogleSearchCallArguments.model_validate(
                            {}
                        ),
                    },
                ),
                create_mock_step_event(
                    "step.delta",
                    0,
                    delta={
                        "type": "tool_search_call",
                        "arguments": GoogleSearchCallArguments.model_validate(
                            {"queries": []}
                        ),
                    },
                ),
                create_mock_step_event(
                    "step.delta",
                    0,
                    delta={
                        "type": "tool_search_call",
                        "arguments": GoogleSearchCallArguments.model_validate(
                            {"queries": ["lookup"]}
                        ),
                    },
                ),
                create_mock_step_event(
                    "step.start",
                    1,
                    step={
                        "type": "tool_search_call",
                        "id": "ts-2",
                        "arguments": GoogleSearchCallArguments.model_validate(
                            {"queries": []}
                        ),
                    },
                ),
                create_mock_step_event(
                    "step.start",
                    2,
                    step={
                        "type": "tool_search_call",
                        "id": "ts-3",
                        "arguments": GoogleSearchCallArguments.model_validate(
                            {"queries": ["search"]}
                        ),
                    },
                ),
                create_mock_completed_event(interaction),
            ]
            self.mock_create.side_effect = lambda *args, **kwargs: (
                stream_events
            )

        # start=100.0; 7 events at +0.1 each -> qualifying outputs at idx 3
        # (100.4) and idx 5 (100.6); stop=102.0.
        clock = iter([100.0 + 0.1 * i for i in range(8)] + [102.0])
        with patch("timeit.default_timer", side_effect=clock):
            received = self.run_streaming_interaction(
                model="gemini-2.5-flash", input="Hi", stream=True
            )
        self.assertEqual(len(received), 7)
        if ToolSearchCallStepArguments is not None:
            self.assertIsInstance(
                received[1].step.arguments, ToolSearchCallStepArguments
            )
            self.assertIsInstance(
                received[2].delta.arguments, ToolSearchCallStepArguments
            )

        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertAlmostEqual(
            span.attributes["gen_ai.response.time_to_first_chunk"],
            0.4,
            places=6,
        )
        (ttfc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_to_first_chunk"
        )[0].data.data_points
        self.assertEqual(ttfc.count, 1)
        self.assertAlmostEqual(ttfc.sum, 0.4, places=6)
        (tpoc,) = self.otel.get_metrics_data_named(
            "gen_ai.client.inference.time_per_output_chunk"
        )[0].data.data_points
        self.assertEqual(tpoc.count, 1)
        self.assertAlmostEqual(tpoc.sum, 0.2, places=6)

    def test_generates_agent_span(self) -> None:
        self.configure_valid_interaction()
        self.run_interaction(agent="my_agent", input="Does this work?")
        self.otel.assert_has_span_named("invoke_agent my_agent")
        span = self.otel.get_span_named("invoke_agent my_agent")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gemini")
        self.assertEqual(
            span.attributes["gen_ai.operation.name"], "invoke_agent"
        )
        self.assertEqual(span.attributes["gen_ai.agent.name"], "my_agent")
        self.assertEqual(
            span.attributes["server.address"],
            "generativelanguage.googleapis.com",
        )
        self.assertNotIn(
            GenAIAttributes.GEN_AI_REQUEST_STREAM, span.attributes
        )

    def test_streaming_generates_agent_span(self) -> None:
        self.configure_valid_interaction(
            interaction_id="stream-id-2",
            output_text="Streaming response!",
            input_tokens=5,
            output_tokens=8,
        )
        events = self.run_streaming_interaction(
            agent="my_agent",
            input="Streaming test",
            stream=True,
        )
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1].interaction.id, "stream-id-2")

        self.otel.assert_has_span_named("invoke_agent my_agent")
        span = self.otel.get_span_named("invoke_agent my_agent")
        self.assertIs(
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], True
        )
        self.assertIsInstance(
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
        )
        self.assertEqual(span.attributes["gen_ai.usage.input_tokens"], 5)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 8)

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
            # A configured completion hook turns content capture back on.
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    )
    def test_streaming_records_finish_reason_from_status(self) -> None:
        self.configure_valid_interaction()
        self._interactions[-1].status = "requires_action"
        self.run_streaming_interaction(
            model="gemini-2.5-flash", input="Streaming test", stream=True
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertNotIn(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, span.attributes
        )
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("tool_calls",)
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_streaming_output_message_omits_finish_reason(self) -> None:
        self.configure_valid_interaction(output_text="Calling a tool.")
        self._interactions[-1].status = "requires_action"
        self.run_streaming_interaction(
            model="gemini-2.5-flash", input="Streaming test", stream=True
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "Calling a tool.", "type": "text"},),
                },
            ),
        )
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("tool_calls",)
        )

    def test_streaming_agent_records_finish_reason_from_status(self) -> None:
        self.configure_valid_interaction()
        self._interactions[-1].status = "completed"
        self.run_streaming_interaction(
            agent="my_agent", input="Streaming test", stream=True
        )
        span = self.otel.get_span_named("invoke_agent my_agent")
        self.assertIs(
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], True
        )
        self.assertIsInstance(
            span.attributes[GenAIAttributes.GEN_AI_REQUEST_STREAM], bool
        )
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("stop",)
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    )
    def test_streaming_without_completion_records_received_output(
        self,
    ) -> None:
        self.mock_create.side_effect = lambda *args, **kwargs: [
            create_mock_step_event("step.start", 0, step_type="model_output"),
            create_mock_step_event("step.delta", 0, text="Partial "),
            create_mock_step_event("step.delta", 0, text="answer."),
        ]
        self.run_streaming_interaction(
            model="gemini-2.5-flash",
            input="Streaming test",
            stream=True,
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        # No completion event arrived, so there is no finish reason to report.
        self.assertEqual(
            span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES],
            (
                {
                    "role": "assistant",
                    "parts": ({"content": "Partial answer.", "type": "text"},),
                },
            ),
        )

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY",
            # A configured completion hook turns content capture back on.
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    )
    def test_streaming_survives_content_accumulation_error(self) -> None:
        # e.g. pydantic refusing to serialize deeply nested tool arguments.
        failing_step = unittest.mock.MagicMock()
        failing_step.model_dump.side_effect = ValueError("depth exceeded")
        # Like a real completion event: metadata only, no steps or text.
        interaction = create_mock_interaction(
            output_text="", input_tokens=5, output_tokens=8
        )
        interaction.steps = None
        events = [
            create_mock_step_event("step.start", 0, step_type="model_output"),
            create_mock_step_event("step.delta", 0, text="before failure"),
            create_mock_step_event("step.start", 1, step=failing_step),
            create_mock_step_event("step.delta", 0, text="after failure"),
            create_mock_completed_event(interaction),
        ]
        self.mock_create.side_effect = lambda *args, **kwargs: events
        received = self.run_streaming_interaction(
            model="gemini-2.5-flash", input="Streaming test", stream=True
        )
        self.assertEqual(received, events)
        [span] = self.otel.get_finished_spans()
        self.assertEqual(span.status.status_code, trace.StatusCode.UNSET)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 8)
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("stop",)
        )
        # Neither the text before the failure nor after it is reported as a
        # complete response, and no empty message stands in for it.
        self.assertNotIn(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, span.attributes
        )

    @patch.dict(
        "os.environ",
        {
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY",
            "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK": "",
        },
    )
    def test_streaming_survives_content_rebuild_error(self) -> None:
        interaction = create_mock_interaction(
            output_text="", input_tokens=5, output_tokens=8
        )
        interaction.steps = None
        interaction.status = "requires_action"
        events = [
            create_mock_step_event(
                "step.start",
                0,
                step={"type": "function_call", "id": "call-1", "name": "f"},
            ),
            create_mock_step_event(
                "step.delta",
                0,
                delta={"type": "arguments_delta", "arguments": '{"a": 1}'},
            ),
            create_mock_completed_event(interaction),
        ]
        self.mock_create.side_effect = lambda *args, **kwargs: events
        # e.g. json.loads hitting the recursion limit on deeply nested
        # arguments.
        with patch(
            "opentelemetry.instrumentation.google_genai.interactions._maybe_json",
            side_effect=RecursionError("maximum recursion depth exceeded"),
        ):
            received = self.run_streaming_interaction(
                model="gemini-2.5-flash", input="Streaming test", stream=True
            )
        self.assertEqual(received, events)
        [span] = self.otel.get_finished_spans()
        self.assertEqual(span.status.status_code, trace.StatusCode.UNSET)
        self.assertEqual(span.attributes["gen_ai.usage.output_tokens"], 8)
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("tool_calls",)
        )
        self.assertNotIn(
            GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, span.attributes
        )

    def test_interaction_with_non_dict_tools_ignored(self) -> None:
        # SDK will reject this currently, so we just ignore it..
        def my_tool(x: int) -> int:
            """A mock tool function."""
            return x

        self.configure_valid_interaction()
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Test tool",
            tools=[my_tool],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertNotIn("gen_ai.tool.definitions", span.attributes)

    def test_interaction_with_mcp_server_tool_records_definitions(
        self,
    ) -> None:
        self.configure_valid_interaction()
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Test mcp server tool",
            tools=[
                {
                    "type": "mcp_server",
                    "name": "weather_server",
                    "url": "https://api.example.com/mcp",
                }
            ],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes["gen_ai.tool.definitions"],
            ({"name": "weather_server", "type": "mcp_server"},),
        )

    def test_interaction_with_dict_tools_records_tool_definitions(
        self,
    ) -> None:
        self.configure_valid_interaction()
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Test dict tool",
            tools=[
                {
                    "type": "function",
                    "name": "dict_tool",
                    "description": "Dict tool desc",
                }
            ],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes["gen_ai.tool.definitions"],
            (
                {
                    "name": "dict_tool",
                    "description": "Dict tool desc",
                    "type": "function",
                },
            ),
        )

    @patch.dict(
        "os.environ",
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT"},
    )
    def test_tool_definitions_omitted_without_content_capture(
        self,
    ) -> None:
        self.configure_valid_interaction()
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Test dict tool",
            tools=[
                {
                    "type": "function",
                    "name": "dict_tool",
                    "description": "Dict tool desc",
                }
            ],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertNotIn("gen_ai.tool.definitions", span.attributes)

    def test_interaction_with_builtin_tools_records_definitions(
        self,
    ) -> None:
        self.configure_valid_interaction()
        self.run_interaction(
            model="gemini-2.5-flash",
            input="Test builtin tools",
            tools=[{"type": "google_search"}, {"type": "code_execution"}],
        )
        span = self.otel.get_span_named("chat gemini-2.5-flash")
        self.assertEqual(
            span.attributes["gen_ai.tool.definitions"],
            (
                {"name": "google_search", "type": "google_search"},
                {"name": "code_execution", "type": "code_execution"},
            ),
        )
