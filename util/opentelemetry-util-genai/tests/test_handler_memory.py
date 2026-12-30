# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import unittest
from collections import UserList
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
    SuppressedMemoryInvocation,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import MemoryInvocation
from opentelemetry.util.genai.types import ContentCapturingMode, MemoryRecord

_EXPECTED_MEMORY_OPERATIONS = (
    "create_memory_store",
    "delete_memory_store",
    "search_memory",
    "create_memory",
    "update_memory",
    "upsert_memory",
    "delete_memory",
)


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
        for op in sorted(_EXPECTED_MEMORY_OPERATIONS):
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

    def test_unrecognized_operation_name_does_not_raise(self) -> None:
        with self.handler.memory("invalid_op", store_id="store-1") as inv:
            self.assertIsInstance(inv, MemoryInvocation)

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0].attributes[GenAI.GEN_AI_OPERATION_NAME], "invalid_op"
        )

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
        records = [
            MemoryRecord(
                id="rec-1",
                content="likes coffee",
                metadata={"source": "chat"},
                score=0.95,
            )
        ]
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
        serialized = attrs["gen_ai.memory.records"]
        self.assertEqual(len(serialized), 1)
        self.assertEqual(
            dict(serialized[0]),
            {
                "id": "rec-1",
                "content": "likes coffee",
                "metadata": {"source": "chat"},
                "score": 0.95,
            },
        )
        self.assertIsInstance(serialized[0]["id"], str)
        self.assertIsInstance(serialized[0]["score"], float)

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
        duration_metrics = [
            metric
            for rm in metrics_data.resource_metrics
            for sm in rm.scope_metrics
            for metric in sm.metrics
            if metric.name == "gen_ai.client.operation.duration"
        ]
        self.assertEqual(len(duration_metrics), 1)
        data_points = list(duration_metrics[0].data.data_points)
        self.assertEqual(len(data_points), 1)
        self.assertEqual(data_points[0].count, 1)
        self.assertEqual(
            dict(data_points[0].attributes),
            {
                GenAI.GEN_AI_OPERATION_NAME: "create_memory",
                GenAI.GEN_AI_PROVIDER_NAME: "mem0",
                error_attributes.ERROR_TYPE: "RuntimeError",
            },
        )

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

    def test_nested_memory_content_gating_and_precedence(self) -> None:
        inner_records = [MemoryRecord(id="inner-1", content="inner memory")]
        outer_records = [MemoryRecord(id="outer-1", content="outer memory")]

        # 1. Context capture_content=True + SPAN_ONLY publishes inner query/records.
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.SPAN_ONLY,
        ):
            handler_span = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            with handler_span.memory("search_memory", store_id="outer-store"):
                with handler_span.memory(
                    "search_memory",
                    query_text="inner query",
                    records=inner_records,
                ) as inner:
                    self.assertIsInstance(inner, SuppressedMemoryInvocation)
                    self.assertTrue(inner._capture_content_to_context)

        attrs = self.span_exporter.get_finished_spans()[0].attributes
        self.assertEqual(attrs["gen_ai.memory.query.text"], "inner query")
        self.assertEqual(
            [dict(r) for r in attrs["gen_ai.memory.records"]],
            [{"id": "inner-1", "content": "inner memory"}],
        )

        # 2. Inner NO_CONTENT suppresses publication to context even if outer is SPAN_ONLY.
        self.span_exporter.clear()
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.SPAN_ONLY,
        ):
            handler_outer_span = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.NO_CONTENT,
        ):
            handler_inner_none = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
        with handler_outer_span.memory(
            "search_memory", store_id="outer-store"
        ):
            with handler_inner_none.memory(
                "search_memory",
                query_text="secret query",
                records=inner_records,
            ) as inner2:
                self.assertIsInstance(inner2, SuppressedMemoryInvocation)
                self.assertFalse(inner2._capture_content_to_context)

        attrs_suppressed = self.span_exporter.get_finished_spans()[
            0
        ].attributes
        self.assertNotIn("gen_ai.memory.query.text", attrs_suppressed)
        self.assertNotIn("gen_ai.memory.records", attrs_suppressed)

        # 3. Outer NO_CONTENT + inner SPAN_ONLY does not emit content on outer span.
        self.span_exporter.clear()
        with handler_inner_none.memory(
            "search_memory", store_id="outer-store"
        ):
            with handler_outer_span.memory(
                "search_memory",
                query_text="inner query",
                records=inner_records,
            ) as inner3:
                self.assertIsInstance(inner3, SuppressedMemoryInvocation)
                self.assertFalse(inner3._capture_content_to_context)

        attrs_outer_none = self.span_exporter.get_finished_spans()[
            0
        ].attributes
        self.assertNotIn("gen_ai.memory.query.text", attrs_outer_none)
        self.assertNotIn("gen_ai.memory.records", attrs_outer_none)

        # 4. Outer-content precedence: outer query/records are preserved over inner.
        self.span_exporter.clear()
        with handler_outer_span.memory(
            "search_memory",
            store_id="outer-store",
            query_text="outer query",
            records=outer_records,
        ) as outer4:
            with handler_outer_span.memory(
                "search_memory",
                query_text="inner query",
                records=inner_records,
            ):
                pass
        self.assertEqual(outer4.query_text, "outer query")

        attrs_prec = self.span_exporter.get_finished_spans()[0].attributes
        self.assertEqual(attrs_prec["gen_ai.memory.query.text"], "outer query")
        self.assertEqual(
            [dict(r) for r in attrs_prec["gen_ai.memory.records"]],
            [{"id": "outer-1", "content": "outer memory"}],
        )

        # 5. Outer SPAN_ONLY + inner EVENT_ONLY does not leak inner content to outer span.
        self.span_exporter.clear()
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.EVENT_ONLY,
        ):
            handler_inner_event = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
        with handler_outer_span.memory(
            "search_memory", store_id="outer-store"
        ):
            with handler_inner_event.memory(
                "search_memory",
                query_text="secret event-only query",
                records=inner_records,
            ) as inner5:
                self.assertIsInstance(inner5, SuppressedMemoryInvocation)
                self.assertFalse(inner5._capture_content_to_context)

        attrs_event_inner = self.span_exporter.get_finished_spans()[
            0
        ].attributes
        self.assertNotIn("gen_ai.memory.query.text", attrs_event_inner)
        self.assertNotIn("gen_ai.memory.records", attrs_event_inner)

        # 6. Outer EVENT_ONLY + inner SPAN_ONLY does not emit content on outer span.
        self.span_exporter.clear()
        with handler_inner_event.memory(
            "search_memory", store_id="outer-store"
        ):
            with handler_outer_span.memory(
                "search_memory",
                query_text="inner span-only query",
                records=inner_records,
            ) as inner6:
                self.assertIsInstance(inner6, SuppressedMemoryInvocation)
                self.assertFalse(inner6._capture_content_to_context)

        attrs_event_outer = self.span_exporter.get_finished_spans()[
            0
        ].attributes
        self.assertNotIn("gen_ai.memory.query.text", attrs_event_outer)
        self.assertNotIn("gen_ai.memory.records", attrs_event_outer)

    def test_non_list_record_sequence_serializes_as_array(self) -> None:
        records = UserList([MemoryRecord(id="rec-1", content="likes coffee")])
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=ContentCapturingMode.SPAN_ONLY,
        ):
            handler = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
            )
            inv = handler.memory("search_memory", records=records)
            inv.stop()

        attrs = self.span_exporter.get_finished_spans()[0].attributes
        serialized = attrs["gen_ai.memory.records"]
        self.assertIsInstance(serialized, tuple)
        self.assertEqual(
            [dict(r) for r in serialized],
            [{"id": "rec-1", "content": "likes coffee"}],
        )
