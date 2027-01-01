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
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.trace import SpanKind, StatusCode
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

    def _make_handler(
        self, mode: ContentCapturingMode, *, sampled: bool = True
    ) -> TelemetryHandler:
        tracer_provider = (
            self.tracer_provider
            if sampled
            else TracerProvider(sampler=ALWAYS_OFF)
        )
        with patch(
            "opentelemetry.util.genai.handler.get_content_capturing_mode",
            return_value=mode,
        ):
            return TelemetryHandler(
                tracer_provider=tracer_provider,
                meter_provider=self.meter_provider,
                logger_provider=self.logger_provider,
            )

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

    def test_should_capture_content_across_modes(self) -> None:
        cases = (
            (ContentCapturingMode.NO_CONTENT, False),
            (ContentCapturingMode.EVENT_ONLY, False),
            (ContentCapturingMode.SPAN_ONLY, True),
            (ContentCapturingMode.SPAN_AND_EVENT, True),
        )
        for mode, expected in cases:
            with self.subTest(mode=mode):
                handler = self._make_handler(mode)
                with handler.memory("search_memory") as inv:
                    self.assertEqual(inv.should_capture_content, expected)

    def test_content_capture_span_only(self) -> None:
        records = [
            MemoryRecord(
                id="rec-1",
                content="likes coffee",
                metadata={"source": "chat"},
                score=0.95,
            )
        ]
        handler = self._make_handler(ContentCapturingMode.SPAN_ONLY)
        with handler.memory("search_memory") as inv:
            self.assertTrue(inv.should_capture_content)
            inv.query_text = "coffee preferences"
            inv.records = records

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

    def test_content_capture_no_content_and_event_only_omit_span_content(
        self,
    ) -> None:
        records = [MemoryRecord(id="rec-1", content="likes coffee")]
        for mode in (
            ContentCapturingMode.NO_CONTENT,
            ContentCapturingMode.EVENT_ONLY,
        ):
            with self.subTest(mode=mode):
                self.span_exporter.clear()
                handler = self._make_handler(mode)
                with handler.memory("search_memory") as inv:
                    self.assertFalse(inv.should_capture_content)
                    inv.query_text = "coffee preferences"
                    inv.records = records

                attrs = self.span_exporter.get_finished_spans()[0].attributes
                self.assertNotIn("gen_ai.memory.query.text", attrs)
                self.assertNotIn("gen_ai.memory.records", attrs)

    def test_unsampled_non_recording_span_skips_content_and_records_metrics(
        self,
    ) -> None:
        handler = self._make_handler(
            ContentCapturingMode.SPAN_ONLY, sampled=False
        )
        with handler.memory("search_memory", provider="mem0") as inv:
            self.assertFalse(inv.span.is_recording())
            self.assertFalse(inv.should_capture_content)
            inv.query_text = "coffee preferences"
            inv.records = [MemoryRecord(id="rec-1", content="likes coffee")]

        self.assertEqual(self.span_exporter.get_finished_spans(), ())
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

    def test_non_finite_score_is_omitted_from_memory_record(self) -> None:
        handler = self._make_handler(ContentCapturingMode.SPAN_ONLY)
        with handler.memory("search_memory") as inv:
            inv.records = [
                MemoryRecord(
                    id="rec-nan",
                    content="likes tea",
                    metadata={"source": "chat"},
                    score=float("nan"),
                )
            ]

        attrs = self.span_exporter.get_finished_spans()[0].attributes
        serialized = attrs["gen_ai.memory.records"]
        self.assertEqual(
            [dict(r) for r in serialized],
            [
                {
                    "id": "rec-nan",
                    "content": "likes tea",
                    "metadata": {"source": "chat"},
                }
            ],
        )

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

    def test_nested_memory_invocations_are_not_suppressed(self) -> None:
        with self.handler.memory(
            "upsert_memory", store_id="outer-store", provider="mem0"
        ) as outer:
            self.assertIsInstance(outer, MemoryInvocation)
            with self.handler.memory(
                "search_memory", store_id="outer-store", provider="mem0"
            ) as search_inv:
                self.assertIsInstance(search_inv, MemoryInvocation)
                search_inv.record_count = 3
            with self.handler.memory(
                "create_memory",
                store_id="outer-store",
                record_id="rec-new",
                provider="mem0",
            ) as create_inv:
                self.assertIsInstance(create_inv, MemoryInvocation)
                create_inv.record_count = 1
            outer.record_count = 1

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 3)
        search_span, create_span, upsert_span = spans

        self.assertEqual(search_span.name, "search_memory")
        self.assertEqual(
            search_span.attributes["gen_ai.operation.name"], "search_memory"
        )
        self.assertEqual(
            search_span.attributes["gen_ai.memory.record.count"], 3
        )
        self.assertEqual(
            search_span.parent.span_id, upsert_span.context.span_id
        )

        self.assertEqual(create_span.name, "create_memory")
        self.assertEqual(
            create_span.attributes["gen_ai.operation.name"], "create_memory"
        )
        self.assertEqual(
            create_span.attributes["gen_ai.memory.record.id"], "rec-new"
        )
        self.assertEqual(
            create_span.attributes["gen_ai.memory.record.count"], 1
        )
        self.assertEqual(
            create_span.parent.span_id, upsert_span.context.span_id
        )

        self.assertEqual(upsert_span.name, "upsert_memory")
        self.assertEqual(
            upsert_span.attributes["gen_ai.operation.name"], "upsert_memory"
        )
        self.assertEqual(
            upsert_span.attributes["gen_ai.memory.record.count"], 1
        )
        self.assertNotIn("gen_ai.memory.record.id", upsert_span.attributes)

        metrics_data = self.metric_reader.get_metrics_data()
        duration_metrics = [
            metric
            for rm in metrics_data.resource_metrics
            for sm in rm.scope_metrics
            for metric in sm.metrics
            if metric.name == "gen_ai.client.operation.duration"
        ]
        self.assertEqual(len(duration_metrics), 1)
        recorded_ops = {
            dict(dp.attributes)[GenAI.GEN_AI_OPERATION_NAME]: dp.count
            for dp in duration_metrics[0].data.data_points
        }
        self.assertEqual(
            recorded_ops,
            {"search_memory": 1, "create_memory": 1, "upsert_memory": 1},
        )

    def test_nested_memory_content_capture_is_independent(self) -> None:
        handler = self._make_handler(ContentCapturingMode.SPAN_ONLY)
        with handler.memory("upsert_memory", store_id="outer-store") as outer:
            outer.query_text = "outer query"
            outer.records = [
                MemoryRecord(id="outer-1", content="outer memory")
            ]
            with handler.memory(
                "search_memory", store_id="outer-store"
            ) as inner:
                inner.query_text = "inner query"
                inner.records = [
                    MemoryRecord(id="inner-1", content="inner memory")
                ]

        spans = self.span_exporter.get_finished_spans()
        self.assertEqual(len(spans), 2)
        inner_span, outer_span = spans
        self.assertEqual(
            inner_span.attributes["gen_ai.memory.query.text"], "inner query"
        )
        self.assertEqual(
            [dict(r) for r in inner_span.attributes["gen_ai.memory.records"]],
            [{"id": "inner-1", "content": "inner memory"}],
        )
        self.assertEqual(
            outer_span.attributes["gen_ai.memory.query.text"], "outer query"
        )
        self.assertEqual(
            [dict(r) for r in outer_span.attributes["gen_ai.memory.records"]],
            [{"id": "outer-1", "content": "outer memory"}],
        )

    def test_non_list_record_sequence_serializes_as_array(self) -> None:
        records = UserList([MemoryRecord(id="rec-1", content="likes coffee")])
        handler = self._make_handler(ContentCapturingMode.SPAN_ONLY)
        with handler.memory("search_memory") as inv:
            inv.records = records

        attrs = self.span_exporter.get_finished_spans()[0].attributes
        serialized = attrs["gen_ai.memory.records"]
        self.assertIsInstance(serialized, tuple)
        self.assertEqual(
            [dict(r) for r in serialized],
            [{"id": "rec-1", "content": "likes coffee"}],
        )
