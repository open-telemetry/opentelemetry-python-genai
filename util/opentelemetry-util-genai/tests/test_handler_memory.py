# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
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
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util.genai._memory_invocation import (
    VALID_MEMORY_OPERATION_NAMES,
    SuppressedMemoryInvocation,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import MemoryInvocation
from opentelemetry.util.genai.types import ContentCapturingMode


class TelemetryHandlerMemoryTest(unittest.TestCase):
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
        self.log_exporter = InMemoryLogRecordExporter()
        self.logger_provider = LoggerProvider()
        self.logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(self.log_exporter)
        )
        self.handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
            logger_provider=self.logger_provider,
        )

    def tearDown(self) -> None:
        self.span_exporter.clear()
        self.log_exporter.clear()

    def test_all_valid_memory_operations(self) -> None:
        for op in sorted(VALID_MEMORY_OPERATION_NAMES):
            with self.subTest(operation_name=op):
                self.span_exporter.clear()
                inv = self.handler.memory(op, store_id="store-1")
                self.assertIsInstance(inv, MemoryInvocation)
                inv.stop()

                spans = self.span_exporter.get_finished_spans()
                self.assertEqual(len(spans), 1)
                span = spans[0]
                self.assertEqual(span.name, op)
                self.assertEqual(span.kind, SpanKind.CLIENT)
                self.assertEqual(
                    span.attributes[GenAI.GEN_AI_OPERATION_NAME], op
                )
                self.assertEqual(
                    span.attributes["gen_ai.memory.store.id"], "store-1"
                )

    def test_invalid_operation_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.memory("invalid_op")

    def test_memory_attributes_and_omits_none(self) -> None:
        with self.handler.memory(
            "search_memory",
            store_id="mem-store-42",
            provider="mem0",
            server_address="api.mem0.ai",
            server_port=443,
        ) as inv:
            inv.record_id = "rec-9"
            inv.record_count = 3

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        attrs = spans[0].attributes
        self.assertEqual(attrs["gen_ai.memory.store.id"], "mem-store-42")
        self.assertEqual(attrs["gen_ai.memory.record.id"], "rec-9")
        self.assertEqual(attrs["gen_ai.memory.record.count"], 3)
        self.assertEqual(attrs[GenAI.GEN_AI_PROVIDER_NAME], "mem0")
        self.assertEqual(
            attrs[server_attributes.SERVER_ADDRESS], "api.mem0.ai"
        )
        self.assertEqual(attrs[server_attributes.SERVER_PORT], 443)
        self.assertNotIn("gen_ai.memory.query.text", attrs)
        self.assertNotIn("gen_ai.memory.records", attrs)

        self.span_exporter.clear()
        inv_minimal = self.handler.memory("create_memory_store")
        inv_minimal.stop()
        minimal_attrs = self.span_exporter.get_finished_spans()[0].attributes
        self.assertNotIn("gen_ai.memory.store.id", minimal_attrs)
        self.assertNotIn("gen_ai.memory.record.id", minimal_attrs)
        self.assertNotIn("gen_ai.memory.record.count", minimal_attrs)
        self.assertNotIn(GenAI.GEN_AI_PROVIDER_NAME, minimal_attrs)

    def test_content_capture_gating(self) -> None:
        records = [{"id": "rec-1", "memory": "likes coffee"}]
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.SPAN_ONLY,
        ):
            handler = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            inv = handler.memory(
                "search_memory",
                query_text="coffee preferences",
                records=records,
            )
            inv.stop()

        attrs = self.span_exporter.get_finished_spans()[0].attributes
        self.assertEqual(
            attrs["gen_ai.memory.query.text"], "coffee preferences"
        )
        self.assertIn("gen_ai.memory.records", attrs)

        self.span_exporter.clear()
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.NO_CONTENT,
        ):
            handler2 = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            inv2 = handler2.memory(
                "search_memory",
                query_text="coffee preferences",
                records=records,
            )
            inv2.stop()

        attrs2 = self.span_exporter.get_finished_spans()[0].attributes
        self.assertNotIn("gen_ai.memory.query.text", attrs2)
        self.assertNotIn("gen_ai.memory.records", attrs2)

    def test_failure_sets_error_type_event_and_duration_metric(self) -> None:
        with self.assertRaises(RuntimeError):
            with self.handler.memory(
                "create_memory",
                store_id="store-1",
                provider="mem0",
            ):
                raise RuntimeError("boom")

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        span = spans[0]
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(
            span.attributes[error_attributes.ERROR_TYPE], "RuntimeError"
        )

        log_records = self.log_exporter.get_finished_logs()
        event_names = [r.log_record.event_name for r in log_records]
        self.assertIn("gen_ai.client.operation.exception", event_names)

        metrics_data = self.metric_reader.get_metrics_data()
        metric_names = [
            metric.name
            for rm in metrics_data.resource_metrics
            for sm in rm.scope_metrics
            for metric in sm.metrics
        ]
        self.assertIn("gen_ai.client.operation.duration", metric_names)

    def test_nested_memory_invocation_is_suppressed(self) -> None:
        with self.handler.memory(
            "search_memory", store_id="outer-store"
        ) as outer:
            with self.handler.memory(
                "search_memory",
                record_count=5,
            ) as inner:
                self.assertIsInstance(inner, SuppressedMemoryInvocation)

        self.assertEqual(outer.record_count, 5)

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0].attributes["gen_ai.memory.store.id"], "outer-store"
        )
        self.assertEqual(spans[0].attributes["gen_ai.memory.record.count"], 5)
