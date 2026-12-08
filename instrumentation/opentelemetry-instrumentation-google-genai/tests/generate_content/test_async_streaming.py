# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from opentelemetry.trace import StatusCode

from .base import TestCase
from .nonstreaming_base import NonStreamingTestCase
from .streaming_base import StreamingTestCase


class AsyncStreamingMixin:
    @property
    def expected_function_name(self):
        return "google.genai.AsyncModels.generate_content_stream"

    async def _generate_content_stream_helper(self, *args, **kwargs):
        result = []
        async for (
            response
        ) in await self.client.aio.models.generate_content_stream(  # pylint: disable=missing-kwoa
            *args, **kwargs
        ):
            result.append(response)
        return result

    def generate_content_stream(self, *args, **kwargs):
        return asyncio.run(
            self._generate_content_stream_helper(*args, **kwargs)
        )


class TestGenerateContentAsyncStreamingWithSingleResult(
    AsyncStreamingMixin, NonStreamingTestCase
):
    def generate_content(self, *args, **kwargs):
        responses = self.generate_content_stream(*args, **kwargs)
        self.assertEqual(len(responses), 1)
        return responses[0]


class TestGenerateContentAsyncStreamingWithStreamedResults(
    AsyncStreamingMixin, StreamingTestCase
):
    def generate_content(self, *args, **kwargs):
        return self.generate_content_stream(*args, **kwargs)


class TestGenerateContentAsyncStreamingAbandoned(TestCase):
    """The SDK hands back an async generator, which has ``aclose``, not ``close``."""

    def test_aclose_finalizes_span_successfully(self):
        self.configure_valid_response(text="First response")
        self.configure_valid_response(text="Second response")

        async def _run():
            stream = await self.client.aio.models.generate_content_stream(
                model="gemini-2.0-flash", contents="Does this work?"
            )
            async for _ in stream:
                break
            await stream.aclose()

        asyncio.run(_run())

        self.otel.assert_has_span_named("generate_content gemini-2.0-flash")
        span = self.otel.get_span_named("generate_content gemini-2.0-flash")
        self.assertNotEqual(span.status.status_code, StatusCode.ERROR)
        self.assertNotIn("error.type", span.attributes)

    def test_early_close_without_finish_reason_records_interrupted(self):
        from google.genai.types import (
            Candidate,
            Content,
            FinishReason,
            GenerateContentResponse,
            Part,
        )

        from opentelemetry.instrumentation.google_genai.generate_content import (
            AsyncGenerateContentStreamWrapper,
            GenerateContentStreamWrapper,
        )
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.util.genai.handler import TelemetryHandler

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        handler = TelemetryHandler(tracer_provider=provider)

        def _sync_gen():
            yield GenerateContentResponse(
                candidates=[
                    Candidate(
                        index=0,
                        content=Content(parts=[Part(text="done")]),
                        finish_reason=FinishReason.STOP,
                    ),
                    Candidate(
                        index=1,
                        content=Content(parts=[Part(text="partial")]),
                    ),
                ]
            )

        inv_sync = handler.inference(
            "gcp.gemini",
            request_model="gemini-2.0-flash",
            _attach_to_context=False,
        )
        sync_wrapper = GenerateContentStreamWrapper(
            _sync_gen(), inv_sync, handler
        )
        next(sync_wrapper)
        sync_wrapper.close()

        async def _run_async():
            async def _async_gen():
                yield GenerateContentResponse(
                    candidates=[
                        Candidate(
                            index=0,
                            content=Content(parts=[Part(text="partial")]),
                        )
                    ]
                )

            inv_async = handler.inference(
                "gcp.gemini",
                request_model="gemini-2.0-flash",
                _attach_to_context=False,
            )
            async_wrapper = AsyncGenerateContentStreamWrapper(
                _async_gen(), inv_async, handler
            )
            await anext(async_wrapper)
            await async_wrapper.aclose()

        asyncio.run(_run_async())

        spans = exporter.get_finished_spans()
        self.assertEqual(
            [s.attributes["gen_ai.response.finish_reasons"] for s in spans],
            [("stop", "interrupted"), ("interrupted",)],
        )
