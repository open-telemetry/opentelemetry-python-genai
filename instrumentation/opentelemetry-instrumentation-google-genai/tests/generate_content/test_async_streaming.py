# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
from contextlib import nullcontext

from opentelemetry import context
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

    async def _generate_content_stream_closed_early_helper(
        self, *args, **kwargs
    ):
        stream = await self.client.aio.models.generate_content_stream(  # pylint: disable=missing-kwoa
            *args, **kwargs
        )
        first = await anext(aiter(stream))
        await stream.aclose()
        return first

    def generate_content_stream_closed_early(self, *args, **kwargs):
        return asyncio.run(
            self._generate_content_stream_closed_early_helper(*args, **kwargs)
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
        self.assertEqual(
            span.attributes["gen_ai.response.finish_reasons"], ("interrupted",)
        )

    def _drop_mid_iteration(self, caller_error):
        self.configure_valid_response(text="First response")
        self.configure_valid_response(text="Second response")
        error = ValueError("boom")

        async def _run():
            before = context.get_current()
            stream = await self.client.aio.models.generate_content_stream(
                model="gemini-2.0-flash", contents="Does this work?"
            )
            with (
                self.assertRaises(ValueError)
                if caller_error
                else nullcontext()
            ) as raised:
                async for _ in stream:
                    if caller_error:
                        raise error
                    break
            if caller_error:
                self.assertIs(raised.exception, error)
            del stream
            gc.collect()
            self.assertIs(context.get_current(), before)

        asyncio.run(_run())

        (span,) = self.otel.get_finished_spans()
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.attributes["error.type"], "_OTHER")

    def test_caller_error_then_drop_ends_span_as_abandoned(self):
        self._drop_mid_iteration(caller_error=True)

    def test_break_then_drop_ends_span_as_abandoned(self):
        self._drop_mid_iteration(caller_error=False)
