# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import gc
from contextlib import nullcontext

from opentelemetry import context
from opentelemetry.trace import StatusCode

from .base import TestCase
from .nonstreaming_base import NonStreamingTestCase
from .streaming_base import StreamingTestCase


class StreamingMixin:
    @property
    def expected_function_name(self):
        return "google.genai.Models.generate_content_stream"

    def generate_content_stream(self, *args, **kwargs):
        result = []
        for response in self.client.models.generate_content_stream(  # pylint: disable=missing-kwoa
            *args, **kwargs
        ):
            result.append(response)
        return result

    def generate_content_stream_closed_early(self, *args, **kwargs):
        stream = self.client.models.generate_content_stream(  # pylint: disable=missing-kwoa
            *args, **kwargs
        )
        first = next(iter(stream))
        stream.close()
        return first


class TestGenerateContentStreamingWithSingleResult(
    StreamingMixin, NonStreamingTestCase
):
    def generate_content(self, *args, **kwargs):
        responses = self.generate_content_stream(*args, **kwargs)
        self.assertEqual(len(responses), 1)
        return responses[0]


class TestGenerateContentStreamingWithStreamedResults(
    StreamingMixin, StreamingTestCase
):
    def generate_content(self, *args, **kwargs):
        return self.generate_content_stream(*args, **kwargs)


class TestGenerateContentStreamingAbandoned(TestCase):
    def _drop_mid_iteration(self, caller_error):
        self.configure_valid_response(text="First response")
        self.configure_valid_response(text="Second response")
        error = ValueError("boom")
        before = context.get_current()
        stream = self.client.models.generate_content_stream(
            model="gemini-2.0-flash", contents="Does this work?"
        )
        with (
            self.assertRaises(ValueError) if caller_error else nullcontext()
        ) as raised:
            for _ in stream:
                if caller_error:
                    raise error
                break
        if caller_error:
            self.assertIs(raised.exception, error)
        del stream
        gc.collect()
        self.assertIs(context.get_current(), before)

        (span,) = self.otel.get_finished_spans()
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.attributes["error.type"], "_OTHER")

    def test_caller_error_then_drop_ends_span_as_abandoned(self):
        self._drop_mid_iteration(caller_error=True)

    def test_break_then_drop_ends_span_as_abandoned(self):
        self._drop_mid_iteration(caller_error=False)
