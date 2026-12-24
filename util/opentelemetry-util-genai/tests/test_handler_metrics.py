# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from unittest.mock import patch

from opentelemetry.sdk.metrics.export import (
    HistogramDataPoint,
    NumberDataPoint,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test.test_base import TestBase
from opentelemetry.util.genai.handler import _SCHEMA_URL, TelemetryHandler
from opentelemetry.util.genai.types import Error
from opentelemetry.util.types import AttributeValue

SCOPE = "opentelemetry.util.genai.handler"


class TelemetryHandlerMetricsTest(TestBase):
    def test_inference_token_counters_split_known_modalities_and_remainder(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        invocation.input_tokens = 300
        invocation.text_input_tokens = 100
        invocation.audio_input_tokens = 50
        invocation.output_tokens = 80
        invocation.text_output_tokens = 60
        invocation.cache_read_input_tokens = 90
        invocation.text_cache_read_input_tokens = 40
        invocation.cache_write_input_tokens = 20
        invocation.thinking_tokens = 10
        invocation.stop()

        metrics = {metric.name: metric for metric in self.get_sorted_metrics()}
        expected = {
            "input_tokens": {"text": 100, "audio": 50, "unknown": 150},
            "output_tokens": {"text": 60, "unknown": 20},
            "cache_read.input_tokens": {"text": 40, "unknown": 50},
            "cache_write.input_tokens": {"unknown": 20},
        }
        for suffix, counts in expected.items():
            metric = metrics[f"gen_ai.client.inference.usage.{suffix}"]
            self.assertTrue(metric.data.is_monotonic)
            self.assertEqual(metric.unit, "{token}")
            self.assertEqual(
                {
                    point.attributes["gen_ai.token.modality"]: point.value
                    for point in metric.data.data_points
                },
                counts,
            )
        (reasoning,) = metrics[
            "gen_ai.client.inference.usage.reasoning.output_tokens"
        ].data.data_points
        self.assertEqual(reasoning.value, 10)
        self.assertNotIn("gen_ai.token.modality", reasoning.attributes)
        for direction, total in (("input", 300), ("output", 80)):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ].data.data_points
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, total)
            self.assertNotIn("gen_ai.token.modality", point.attributes)
        self.assertNotIn("gen_ai.client.token.usage", metrics)
        for metric in metrics.values():
            for point in metric.data.data_points:
                self.assertNotIn("gen_ai.token.type", point.attributes)

    def test_missing_token_usage_records_zero_histograms_without_counters(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        handler.inference("prov").fail(ValueError("failed"))
        handler.embedding("prov").stop()

        metrics = self._harvest_metrics()
        token_histograms = (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
            "gen_ai.client.embeddings.operation.input_tokens",
        )
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.inference.duration",
                "gen_ai.client.embeddings.duration",
                *token_histograms,
            },
        )
        for name in token_histograms:
            (point,) = metrics[name]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, 0)
        self.assertEqual(
            metrics["gen_ai.client.inference.operation.input_tokens"][
                0
            ].attributes["error.type"],
            "ValueError",
        )

    def test_zero_usage_does_not_create_counter_series(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov")
        invocation.input_tokens = 0
        invocation.output_tokens = 0
        invocation.text_input_tokens = 0
        invocation.image_input_tokens = 0
        invocation.audio_output_tokens = 0
        invocation.cache_read_input_tokens = 0
        invocation.cache_write_input_tokens = 0
        invocation.thinking_tokens = 0
        invocation.stop()

        metrics = self._harvest_metrics()
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.inference.duration",
                "gen_ai.client.inference.operation.input_tokens",
                "gen_ai.client.inference.operation.output_tokens",
            },
        )
        for direction in ("input", "output"):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, 0)

    def test_known_modalities_without_a_total_do_not_invent_unknown_usage(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov")
        invocation.image_input_tokens = 12
        invocation.audio_input_tokens = 8
        invocation.text_input_tokens = -3
        invocation.text_output_tokens = -2
        invocation.audio_output_tokens = 7
        invocation.image_cache_read_input_tokens = 4
        invocation.audio_cache_read_input_tokens = 2
        invocation.stop()

        metrics = self._harvest_metrics()
        for suffix, expected in (
            ("input_tokens", {"image": 12, "audio": 8}),
            ("output_tokens", {"audio": 7}),
            ("cache_read.input_tokens", {"image": 4, "audio": 2}),
        ):
            self.assertEqual(
                {
                    point.attributes["gen_ai.token.modality"]: point.value
                    for point in metrics[
                        f"gen_ai.client.inference.usage.{suffix}"
                    ]
                },
                expected,
            )
        for direction, expected_total in (("input", 20), ("output", 7)):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, expected_total)

    def test_modality_counts_exceeding_totals_use_only_aggregate(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        for model, total in (("positive", 5), ("zero", 0)):
            invocation = handler.inference("prov", request_model=model)
            invocation.input_tokens = total
            invocation.text_input_tokens = 6
            invocation.output_tokens = total
            invocation.text_output_tokens = 6
            invocation.cache_read_input_tokens = total
            invocation.text_cache_read_input_tokens = 6
            invocation.stop()
        metrics = self._harvest_metrics()
        for suffix in (
            "input_tokens",
            "output_tokens",
            "cache_read.input_tokens",
        ):
            with self.subTest(counter=suffix):
                (point,) = metrics[f"gen_ai.client.inference.usage.{suffix}"]
                self.assertEqual(point.value, 5)
                self.assertEqual(
                    point.attributes["gen_ai.token.modality"], "unknown"
                )
                self.assertEqual(
                    point.attributes[GenAI.GEN_AI_REQUEST_MODEL], "positive"
                )
        for direction in ("input", "output"):
            with self.subTest(histogram=direction):
                points = metrics[
                    f"gen_ai.client.inference.operation.{direction}_tokens"
                ]
                self.assertEqual(len(points), 2)
                self.assertEqual(
                    {
                        point.attributes[GenAI.GEN_AI_REQUEST_MODEL]: (
                            point.count,
                            point.sum,
                        )
                        for point in points
                    },
                    {"positive": (1, 5), "zero": (1, 0)},
                )

    def test_non_inference_operations_do_not_emit_token_metrics(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with handler.invoke_remote_agent("prov", agent_name="agent") as remote:
            remote.input_tokens = 10
            remote.output_tokens = 20
        with handler.invoke_local_agent(agent_name="agent") as local:
            local.input_tokens = 10
            local.output_tokens = 20
        handler.tool("tool").stop()
        handler.retrieval(provider="prov").stop()
        handler.fetch_response("prov", response_id="response").stop()

        self.assertEqual(
            set(self._harvest_metrics()),
            {
                "gen_ai.client.operation.duration",
                "gen_ai.client.invoke_agent.duration",
                "gen_ai.execute_tool.duration",
                "gen_ai.invoke_agent.duration",
                "gen_ai.retrieval.duration",
            },
        )

    def test_inference_stop_records_duration_and_tokens(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        # Patch default_timer during start to ensure monotonic_start_s
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.input_tokens = 5
        invocation.output_tokens = 7

        # Simulate 2 seconds of elapsed monotonic time (seconds)
        with patch(
            "timeit.default_timer",
            return_value=1002.0,
        ):
            invocation.stop()

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()
        self.assertIn("gen_ai.client.inference.duration", metrics)
        self.assertNotIn("gen_ai.client.operation.duration", metrics)
        duration_points = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_OPERATION_NAME],
            GenAI.GenAiOperationNameValues.CHAT.value,
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_REQUEST_MODEL], "model"
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_PROVIDER_NAME], "prov"
        )
        self.assertAlmostEqual(duration_point.sum, 2.0, places=3)

        for direction, expected in (("input", 5), ("output", 7)):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, expected)
            (usage,) = metrics[
                f"gen_ai.client.inference.usage.{direction}_tokens"
            ]
            self.assertEqual(usage.value, expected)
            self.assertEqual(
                usage.attributes["gen_ai.token.modality"], "unknown"
            )

    def test_histogram_bucket_boundaries(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with handler.fetch_response("openai", response_id="resp-1"):
            pass
        with handler.embedding(
            "openai", request_model="text-embedding-3-small"
        ):
            pass
        with handler.inference("openai", request_model="gpt-4o") as inference:
            inference.record_stream_chunk()
            inference.record_stream_chunk()
        with handler.tool("get_weather"):
            pass
        with handler.retrieval(data_source_id="kb-1"):
            pass

        expected_bounds = (
            0.01,
            0.025,
            0.05,
            0.1,
            0.25,
            0.5,
            1,
            2.5,
            5,
            10,
            30,
            60,
        )
        metrics = self._harvest_metrics()
        for name in (
            "gen_ai.client.operation.duration",
            "gen_ai.client.inference.duration",
            "gen_ai.client.embeddings.duration",
            "gen_ai.client.inference.time_to_first_chunk",
            "gen_ai.client.inference.time_per_output_chunk",
            "gen_ai.execute_tool.duration",
            "gen_ai.retrieval.duration",
        ):
            self.assertIn(name, metrics)
            self.assertEqual(
                tuple(metrics[name][0].explicit_bounds),
                expected_bounds,
                msg=f"Unexpected bucket boundaries for {name}",
            )

        expected_token_bounds = (
            1,
            4,
            16,
            64,
            256,
            1024,
            4096,
            16384,
            65536,
            262144,
            1048576,
            4194304,
            16777216,
            67108864,
        )
        for name in (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
            "gen_ai.client.embeddings.operation.input_tokens",
        ):
            self.assertIn(name, metrics)
            (point,) = metrics[name]
            self.assertEqual(
                tuple(point.explicit_bounds),
                expected_token_bounds,
                msg=f"Unexpected bucket boundaries for {name}",
            )

    def test_inference_stop_records_duration_and_tokens_with_additional_attributes(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )

        invocation = handler.inference(
            "prov",
            request_model="model",
            server_address="custom.server.com",
            server_port=42,
        )
        invocation.input_tokens = 5
        invocation.output_tokens = 7
        invocation.metric_attributes = {
            "custom.attribute": "custom_value",
        }
        invocation.attributes = {"should not be on metrics": "value"}
        invocation.stop()

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()
        self.assertIn("gen_ai.client.inference.duration", metrics)
        points = [
            point
            for metric_points in metrics.values()
            for point in metric_points
        ]

        for point in points:
            self.assertEqual(
                point.attributes["server.address"], "custom.server.com"
            )
            self.assertEqual(point.attributes["server.port"], 42)
            self.assertEqual(
                point.attributes["custom.attribute"], "custom_value"
            )
            self.assertIsNone(point.attributes.get("should not be on metrics"))

    def test_inference_fail_records_error_and_available_tokens(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=2000.0):
            invocation = handler.inference("", request_model="err-model")
        invocation.input_tokens = 11
        with patch("timeit.default_timer", return_value=2001.0):
            invocation.fail(Error(message="boom", type="ValueError"))

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.inference.duration",
                "gen_ai.client.inference.operation.input_tokens",
                "gen_ai.client.inference.operation.output_tokens",
                "gen_ai.client.inference.usage.input_tokens",
            },
        )
        (duration,) = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(duration.count, 1)
        self.assertAlmostEqual(duration.sum, 1.0, places=3)
        self.assertEqual(duration.attributes["error.type"], "ValueError")
        self.assertEqual(
            duration.attributes[GenAI.GEN_AI_REQUEST_MODEL], "err-model"
        )
        for direction, count in (("input", 11), ("output", 0)):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, count)
        (usage,) = metrics["gen_ai.client.inference.usage.input_tokens"]
        self.assertEqual(usage.value, 11)
        self.assertEqual(usage.attributes["error.type"], "ValueError")

    def test_inference_fail_error_type_uses_supplied_resolver(self) -> None:
        # An instrumentor-supplied error_type_resolver derives error.type from
        # the raw exception (e.g. surfacing a provider's canonical status).
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference(
            "",
            request_model="err-model",
            error_type_resolver=lambda exc: "429",
        )
        invocation.fail(ValueError("boom"))

        metrics = self._harvest_metrics()
        duration_points = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(len(duration_points), 1)
        self.assertEqual(
            duration_points[0].attributes.get("error.type"),
            "429",
        )

    def test_inference_fail_error_type_falls_back_when_resolver_returns_none(
        self,
    ) -> None:
        # Resolver returning None falls back to the exception class name.
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference(
            "",
            request_model="err-model",
            error_type_resolver=lambda exc: None,
        )
        invocation.fail(ValueError("boom"))

        metrics = self._harvest_metrics()
        duration_points = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(
            duration_points[0].attributes.get("error.type"),
            "ValueError",
        )

    def test_streaming_records_ttfc_and_per_output_chunk(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.response_model_name = "model-2025"

        # First chunk 0.35s after start -> TTFC. Later chunks -> inter-chunk
        # gaps of 0.05, 0.08, 0.12.
        for chunk_at in (1000.35, 1000.40, 1000.48, 1000.60):
            invocation._on_stream_chunk(chunk_at)

        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()

        metrics = self._harvest_metrics()

        self.assertIn("gen_ai.client.inference.time_to_first_chunk", metrics)
        ttfc_points = metrics["gen_ai.client.inference.time_to_first_chunk"]
        self.assertEqual(len(ttfc_points), 1)
        ttfc_point = ttfc_points[0]
        self.assertEqual(ttfc_point.count, 1)
        self.assertAlmostEqual(ttfc_point.sum, 0.35, places=6)
        self.assertEqual(
            ttfc_point.attributes[GenAI.GEN_AI_RESPONSE_MODEL], "model-2025"
        )
        self.assertEqual(
            ttfc_point.attributes[GenAI.GEN_AI_REQUEST_MODEL], "model"
        )
        self.assertEqual(
            ttfc_point.attributes[GenAI.GEN_AI_PROVIDER_NAME], "prov"
        )

        self.assertIn("gen_ai.client.inference.time_per_output_chunk", metrics)
        chunk_points = metrics["gen_ai.client.inference.time_per_output_chunk"]
        self.assertEqual(len(chunk_points), 1)
        chunk_point = chunk_points[0]
        # One data point per inter-chunk gap (3 gaps for 4 chunks).
        self.assertEqual(chunk_point.count, 3)
        self.assertAlmostEqual(chunk_point.sum, 0.25, places=6)
        self.assertEqual(
            chunk_point.attributes[GenAI.GEN_AI_RESPONSE_MODEL], "model-2025"
        )

    def test_inference_metrics_record_response_service_tier(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        invocation.request_service_tier = "auto"
        invocation.response_service_tier = "default"
        invocation.input_tokens = 5
        invocation.output_tokens = 7
        invocation.stop()

        metrics = self._harvest_metrics()
        for name in (
            "gen_ai.client.inference.duration",
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
            "gen_ai.client.inference.usage.input_tokens",
            "gen_ai.client.inference.usage.output_tokens",
        ):
            (point,) = metrics[name]
            self.assertEqual(
                point.attributes["gen_ai.response.service_tier"], "default"
            )
            self.assertNotIn("gen_ai.request.service_tier", point.attributes)

    def test_inference_fail_records_service_tier(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        invocation.request_service_tier = "auto"
        invocation.response_service_tier = "default"
        invocation.fail(ValueError("boom"))

        (span,) = self.get_finished_spans()
        self.assertEqual(span.attributes["error.type"], "ValueError")
        self.assertEqual(
            span.attributes["gen_ai.request.service_tier"], "auto"
        )
        self.assertEqual(
            span.attributes["gen_ai.response.service_tier"], "default"
        )
        (point,) = self._harvest_metrics()["gen_ai.client.inference.duration"]
        self.assertEqual(point.attributes["error.type"], "ValueError")
        self.assertEqual(
            point.attributes["gen_ai.response.service_tier"], "default"
        )

    def test_inference_fail_omits_unknown_response_service_tier(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        invocation.request_service_tier = "auto"
        invocation.fail(ValueError("boom"))

        (span,) = self.get_finished_spans()
        self.assertEqual(
            span.attributes["gen_ai.request.service_tier"], "auto"
        )
        self.assertNotIn("gen_ai.response.service_tier", span.attributes)
        (point,) = self._harvest_metrics()["gen_ai.client.inference.duration"]
        self.assertNotIn("gen_ai.response.service_tier", point.attributes)

    def test_streaming_metrics_use_service_tier_known_at_first_chunk(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.response_service_tier = "default"
        invocation._on_stream_chunk(1000.1)
        invocation.response_service_tier = "priority"
        invocation._on_stream_chunk(1000.2)
        invocation.stop()

        metrics = self._harvest_metrics()
        (ttfc,) = metrics["gen_ai.client.inference.time_to_first_chunk"]
        (per_chunk,) = metrics["gen_ai.client.inference.time_per_output_chunk"]
        for point in (ttfc, per_chunk):
            self.assertEqual(
                point.attributes["gen_ai.response.service_tier"], "default"
            )
        (duration,) = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(
            duration.attributes["gen_ai.response.service_tier"], "priority"
        )

    def test_streaming_metrics_omit_service_tier_set_after_first_chunk(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation._on_stream_chunk(1000.1)
        invocation.response_service_tier = "default"
        invocation._on_stream_chunk(1000.2)
        invocation.stop()

        metrics = self._harvest_metrics()
        (ttfc,) = metrics["gen_ai.client.inference.time_to_first_chunk"]
        (per_chunk,) = metrics["gen_ai.client.inference.time_per_output_chunk"]
        for point in (ttfc, per_chunk):
            self.assertNotIn("gen_ai.response.service_tier", point.attributes)
        (duration,) = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(
            duration.attributes["gen_ai.response.service_tier"], "default"
        )

    def _assert_no_usage_attributes(
        self, attrs: Mapping[str, AttributeValue] | None
    ) -> None:
        assert attrs is not None
        self.assertEqual(
            [key for key in attrs if key.startswith("gen_ai.usage.")], []
        )

    def _assert_cached_inference_metrics(
        self,
        metrics: Mapping[str, Sequence[HistogramDataPoint | NumberDataPoint]],
        *,
        expected_points: int = 1,
        expected_duration: float | None = None,
        error_type: str | None = None,
        extra_metrics: set[str] | None = None,
    ) -> None:
        expected_names = {
            "gen_ai.client.inference.duration",
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
        } | (extra_metrics or set())
        self.assertEqual(set(metrics), expected_names)

        duration_points = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(len(duration_points), expected_points)
        for point in duration_points:
            assert isinstance(point, HistogramDataPoint)
            assert point.attributes is not None
            self.assertEqual(point.count, 1)
            if expected_duration is not None:
                self.assertAlmostEqual(point.sum, expected_duration, places=6)
            self.assertIs(point.attributes["gen_ai.response.cached"], True)
            if error_type is not None:
                self.assertEqual(point.attributes["error.type"], error_type)

        for direction in ("input", "output"):
            points = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(len(points), expected_points)
            for point in points:
                assert isinstance(point, HistogramDataPoint)
                assert point.attributes is not None
                self.assertEqual(point.count, 1)
                self.assertEqual(point.sum, 0)
                self.assertIs(point.attributes["gen_ai.response.cached"], True)
                if error_type is not None:
                    self.assertEqual(
                        point.attributes["error.type"], error_type
                    )

    def test_inference_response_cached_records_histograms_and_omits_usage(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.response_model_name = "model-v1"
        invocation.response_id = "resp-123"
        invocation.input_tokens = 30
        invocation.text_input_tokens = 10
        invocation.image_input_tokens = 8
        invocation.audio_input_tokens = 6
        invocation.output_tokens = 20
        invocation.text_output_tokens = 7
        invocation.image_output_tokens = 5
        invocation.audio_output_tokens = 4
        invocation.cache_read_input_tokens = 12
        invocation.text_cache_read_input_tokens = 4
        invocation.image_cache_read_input_tokens = 3
        invocation.audio_cache_read_input_tokens = 2
        invocation.cache_write_input_tokens = 5
        invocation.thinking_tokens = 3
        invocation.response_cached = True
        self.assertIs(invocation.response_cached, True)

        with patch("timeit.default_timer", return_value=1000.25):
            invocation.stop()

        (span,) = self.get_finished_spans()
        attrs = span.attributes
        self.assertIs(attrs["gen_ai.response.cached"], True)
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_MODEL], "model-v1")
        self.assertEqual(attrs[GenAI.GEN_AI_RESPONSE_ID], "resp-123")
        self._assert_no_usage_attributes(attrs)
        self._assert_cached_inference_metrics(
            self._harvest_metrics(), expected_duration=0.25
        )

    def test_inference_response_cached_with_modality_only_and_zero_tokens(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        modality_only = handler.inference(
            "prov", request_model="modality-only"
        )
        modality_only.text_input_tokens = 10
        modality_only.text_output_tokens = 6
        modality_only.text_cache_read_input_tokens = 3
        modality_only.response_cached = True
        modality_only.stop()

        zero_tokens = handler.inference("prov", request_model="zero-tokens")
        zero_tokens.input_tokens = 0
        zero_tokens.output_tokens = 0
        zero_tokens.response_cached = True
        zero_tokens.stop()

        spans = self.get_finished_spans()
        self.assertEqual(len(spans), 2)
        for span in spans:
            self.assertIs(span.attributes["gen_ai.response.cached"], True)
            self._assert_no_usage_attributes(span.attributes)

        self._assert_cached_inference_metrics(
            self._harvest_metrics(), expected_points=2
        )

    def test_inference_response_cached_false_and_unset_omit_attribute(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        for model, set_false in (
            ("model-unset", False),
            ("model-false", True),
        ):
            invocation = handler.inference("prov", request_model=model)
            self.assertIs(invocation.response_cached, False)
            invocation.input_tokens = 5
            invocation.output_tokens = 7
            if set_false:
                invocation.response_cached = False
                self.assertIs(invocation.response_cached, False)
            invocation.record_stream_chunk()
            invocation.record_stream_chunk()
            invocation.stop()

        spans = self.get_finished_spans()
        self.assertEqual(len(spans), 2)
        for span in spans:
            self.assertNotIn("gen_ai.response.cached", span.attributes)
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_USAGE_INPUT_TOKENS], 5
            )
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_USAGE_OUTPUT_TOKENS], 7
            )

        metrics = self._harvest_metrics()
        for name in (
            "gen_ai.client.inference.duration",
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
            "gen_ai.client.inference.usage.input_tokens",
            "gen_ai.client.inference.usage.output_tokens",
            "gen_ai.client.inference.time_to_first_chunk",
            "gen_ai.client.inference.time_per_output_chunk",
        ):
            points = metrics[name]
            self.assertEqual(len(points), 2)
            for point in points:
                self.assertNotIn("gen_ai.response.cached", point.attributes)
        for direction, expected in (("input", 5), ("output", 7)):
            for point in metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]:
                self.assertEqual(point.sum, expected)
            for usage in metrics[
                f"gen_ai.client.inference.usage.{direction}_tokens"
            ]:
                self.assertEqual(usage.value, expected)

    def test_inference_response_cached_fail_records_error_and_omits_usage(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.input_tokens = 12
        invocation.output_tokens = 4
        invocation.cache_read_input_tokens = 3
        invocation.cache_write_input_tokens = 2
        invocation.thinking_tokens = 1
        invocation.response_cached = True

        with patch("timeit.default_timer", return_value=1000.5):
            invocation.fail(ValueError("boom"))

        (span,) = self.get_finished_spans()
        self.assertEqual(span.attributes["error.type"], "ValueError")
        self.assertIs(span.attributes["gen_ai.response.cached"], True)
        self._assert_no_usage_attributes(span.attributes)
        self._assert_cached_inference_metrics(
            self._harvest_metrics(),
            expected_duration=0.5,
            error_type="ValueError",
        )

    def test_inference_response_cached_streaming_omits_timing_metrics(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.response_cached = True
        with patch(
            "timeit.default_timer",
            side_effect=iter([1000.05, 1000.08, 1000.12]),
        ):
            for _ in range(3):
                invocation.record_stream_chunk()
        invocation.input_tokens = 8
        invocation.output_tokens = 4
        with patch("timeit.default_timer", return_value=1000.2):
            invocation.stop()

        (span,) = self.get_finished_spans()
        self.assertIs(span.attributes["gen_ai.response.cached"], True)
        self.assertIs(span.attributes[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertAlmostEqual(
            span.attributes[GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK],
            0.05,
            places=6,
        )
        self._assert_no_usage_attributes(span.attributes)
        self._assert_cached_inference_metrics(
            self._harvest_metrics(), expected_duration=0.2
        )

    def test_inference_response_cached_set_after_first_chunk_skips_later_chunks(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        with patch("timeit.default_timer", return_value=1000.1):
            invocation.record_stream_chunk()
        invocation.response_cached = True
        with patch("timeit.default_timer", return_value=1000.2):
            invocation.record_stream_chunk()
        invocation.input_tokens = 6
        invocation.output_tokens = 3
        with patch("timeit.default_timer", return_value=1000.3):
            invocation.stop()

        metrics = self._harvest_metrics()
        self._assert_cached_inference_metrics(
            metrics,
            expected_duration=0.3,
            extra_metrics={"gen_ai.client.inference.time_to_first_chunk"},
        )
        (ttfc,) = metrics["gen_ai.client.inference.time_to_first_chunk"]
        self.assertEqual(ttfc.count, 1)
        self.assertNotIn("gen_ai.response.cached", ttfc.attributes)

    def test_inference_response_cached_records_metrics_when_unsampled(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=TracerProvider(sampler=ALWAYS_OFF),
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        self.assertFalse(invocation.span.is_recording())
        invocation.input_tokens = 10
        invocation.output_tokens = 5
        invocation.response_cached = True
        invocation.record_stream_chunk()
        invocation.stop()

        self._assert_cached_inference_metrics(self._harvest_metrics())

    def test_streaming_records_ttfc_span_attribute(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")

        # First chunk 0.42s after the start (1000.0) yields TTFC = 0.42.
        invocation._on_stream_chunk(1000.42)

        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()

        (span,) = self.get_finished_spans()
        self.assertAlmostEqual(
            span.attributes[GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK],
            0.42,
            places=6,
        )

    def test_streamed_request_sets_stream_span_attribute(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        # Set by the stream wrapper when the invocation is streamed.
        invocation._request_stream = True
        invocation.stop()

        (span,) = self.get_finished_spans()
        self.assertIs(span.attributes[GenAI.GEN_AI_REQUEST_STREAM], True)

    def test_non_streamed_request_omits_stream_span_attribute(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.inference("prov", request_model="model")
        invocation.stop()

        (span,) = self.get_finished_spans()
        self.assertNotIn(GenAI.GEN_AI_REQUEST_STREAM, span.attributes)

    def test_record_stream_chunk_marks_stream_and_records_timing(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.response_model_name = "model-2025"

        # The public entry point timestamps each chunk itself: first chunk
        # 0.35s after start -> TTFC, then gaps of 0.05, 0.08, 0.12.
        with patch(
            "timeit.default_timer",
            side_effect=iter([1000.35, 1000.40, 1000.48, 1000.60]),
        ):
            for _ in range(4):
                invocation.record_stream_chunk()

        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()

        metrics = self._harvest_metrics()

        ttfc_points = metrics["gen_ai.client.inference.time_to_first_chunk"]
        self.assertEqual(len(ttfc_points), 1)
        self.assertEqual(ttfc_points[0].count, 1)
        self.assertAlmostEqual(ttfc_points[0].sum, 0.35, places=6)
        self.assertEqual(
            ttfc_points[0].attributes[GenAI.GEN_AI_RESPONSE_MODEL],
            "model-2025",
        )

        chunk_points = metrics["gen_ai.client.inference.time_per_output_chunk"]
        self.assertEqual(len(chunk_points), 1)
        self.assertEqual(chunk_points[0].count, 3)
        self.assertAlmostEqual(chunk_points[0].sum, 0.25, places=6)

        (span,) = self.get_finished_spans()
        self.assertIs(span.attributes[GenAI.GEN_AI_REQUEST_STREAM], True)
        self.assertAlmostEqual(
            span.attributes[GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK],
            0.35,
            places=6,
        )

    def test_record_stream_chunk_single_chunk_records_no_gap(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")

        with patch("timeit.default_timer", return_value=1000.5):
            invocation.record_stream_chunk()
        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()

        metrics = self._harvest_metrics()
        self.assertIn("gen_ai.client.inference.time_to_first_chunk", metrics)
        # A single chunk has no predecessor, so there is no gap to record.
        self.assertNotIn(
            "gen_ai.client.inference.time_per_output_chunk", metrics
        )

        (span,) = self.get_finished_spans()
        self.assertIs(span.attributes[GenAI.GEN_AI_REQUEST_STREAM], True)

    def test_record_stream_chunk_is_noop_for_non_inference_operations(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        factories = {
            "local_agent": lambda: handler.invoke_local_agent(
                agent_name="agent"
            ),
            "remote_agent": lambda: handler.invoke_remote_agent(
                "prov", agent_name="agent"
            ),
            "workflow": lambda: handler.workflow("flow"),
            "tool": lambda: handler.tool("tool"),
            "fetch_response": lambda: handler.fetch_response(
                "prov", response_id="resp-1"
            ),
        }
        for name, factory in factories.items():
            with self.subTest(name):
                invocation = factory()
                invocation.record_stream_chunk()
                invocation.record_stream_chunk()
                invocation.stop()

        metrics = self._harvest_metrics()
        self.assertNotIn(
            "gen_ai.client.inference.time_to_first_chunk", metrics
        )
        self.assertNotIn(
            "gen_ai.client.inference.time_per_output_chunk", metrics
        )
        for span in self.get_finished_spans():
            self.assertNotIn(GenAI.GEN_AI_REQUEST_STREAM, span.attributes)

    def test_no_streaming_timing_metrics_without_chunks(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()

        metrics = self._harvest_metrics()
        self.assertNotIn(
            "gen_ai.client.inference.time_to_first_chunk", metrics
        )
        self.assertNotIn(
            "gen_ai.client.inference.time_per_output_chunk", metrics
        )
        (span,) = self.get_finished_spans()
        self.assertNotIn(
            GenAI.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK, span.attributes
        )

    def _harvest_metrics(
        self,
    ) -> dict[str, list[Any]]:
        """Returns (metrics_by_name, resource_metrics).

        metrics_by_name maps metric name to list of data points.
        resource_metrics is the raw ResourceMetrics list for scope-level
        assertions (e.g. schema_url).
        """
        metrics = self.get_sorted_metrics()
        metrics_by_name: dict[str, list[Any]] = {}
        for metric in metrics or []:
            points = metric.data.data_points or []
            metrics_by_name.setdefault(metric.name, []).extend(points)
        return metrics_by_name

    def _assert_metric_scope_schema_urls(
        self, expected_schema_url: str
    ) -> None:
        for (
            resource_metric
        ) in self.memory_metrics_reader.get_metrics_data().resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                if scope_metric.scope.name != SCOPE:
                    continue
                self.assertEqual(
                    scope_metric.scope.schema_url, expected_schema_url
                )

    def test_stop_embedding_records_duration_and_tokens(self) -> None:
        """Verify embedding invocations record duration and input token metrics."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        # Patch default_timer during start to ensure monotonic_start_s
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.embedding(
                "embed-prov", request_model="embed-model"
            )
        invocation.input_tokens = 100

        # Simulate 1.5 seconds of elapsed monotonic time
        with patch("timeit.default_timer", return_value=1001.5):
            invocation.stop()

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()

        # Duration should be recorded
        self.assertIn("gen_ai.client.embeddings.duration", metrics)
        self.assertNotIn("gen_ai.client.operation.duration", metrics)
        duration_points = metrics["gen_ai.client.embeddings.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_OPERATION_NAME],
            GenAI.GenAiOperationNameValues.EMBEDDINGS.value,
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_REQUEST_MODEL],
            "embed-model",
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_PROVIDER_NAME], "embed-prov"
        )
        self.assertAlmostEqual(duration_point.sum, 1.5, places=3)

        (token_point,) = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(token_point.count, 1)
        self.assertEqual(token_point.sum, 100)
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.embeddings.duration",
                "gen_ai.client.embeddings.operation.input_tokens",
            },
        )

    def test_stop_embedding_records_duration_with_additional_attributes(
        self,
    ) -> None:
        """Verify embedding metrics include server and custom attributes."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.embedding(
            "embed-prov",
            request_model="embed-model",
            server_address="embed.server.com",
            server_port=8080,
        )
        invocation.metric_attributes = {"custom.embed.attr": "embed_value"}
        invocation.response_model_name = "embed-response-model"
        invocation.stop()

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()

        self.assertIn("gen_ai.client.embeddings.duration", metrics)
        duration_points = metrics["gen_ai.client.embeddings.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            duration_point.attributes["server.address"], "embed.server.com"
        )
        self.assertEqual(duration_point.attributes["server.port"], 8080)
        self.assertEqual(
            duration_point.attributes["custom.embed.attr"], "embed_value"
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_RESPONSE_MODEL],
            "embed-response-model",
        )

    def test_fail_embedding_records_error_and_duration(self) -> None:
        """Verify embedding failure records error type and duration."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=3000.0):
            invocation = handler.embedding(
                "embed-prov", request_model="embed-err-model"
            )

        error = Error(message="embedding failed", type="RuntimeError")
        with patch("timeit.default_timer", return_value=3002.5):
            invocation.fail(error)

        self._assert_metric_scope_schema_urls(_SCHEMA_URL)
        metrics = self._harvest_metrics()

        self.assertIn("gen_ai.client.embeddings.duration", metrics)
        duration_points = metrics["gen_ai.client.embeddings.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            duration_point.attributes.get("error.type"), "RuntimeError"
        )
        self.assertEqual(
            duration_point.attributes.get(GenAI.GEN_AI_REQUEST_MODEL),
            "embed-err-model",
        )
        self.assertAlmostEqual(duration_point.sum, 2.5, places=3)

        (token_point,) = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(token_point.sum, 0)
        self.assertEqual(token_point.attributes["error.type"], "RuntimeError")

    def test_stop_embedding_without_tokens(self) -> None:
        """Embedding calls without usage record a zero-token observation."""
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.embedding(
            "embed-prov", request_model="embed-model"
        )
        # input_tokens is not set
        invocation.stop()

        metrics = self._harvest_metrics()

        # Duration should be recorded
        self.assertIn("gen_ai.client.embeddings.duration", metrics)
        self.assertNotIn("gen_ai.client.operation.duration", metrics)

        (token_point,) = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(token_point.count, 1)
        self.assertEqual(token_point.sum, 0)

    def test_embedding_response_cached_records_histograms_and_omits_usage(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        for model, tokens in (("embed-pos", 100), ("embed-zero", 0)):
            with patch("timeit.default_timer", return_value=1000.0):
                invocation = handler.embedding(
                    "embed-prov", request_model=model
                )
            invocation.response_model_name = f"{model}-v1"
            invocation.dimension_count = 1536
            invocation.input_tokens = tokens
            invocation.response_cached = True
            self.assertIs(invocation.response_cached, True)
            with patch("timeit.default_timer", return_value=1000.1):
                invocation.stop()

        spans = self.get_finished_spans()
        self.assertEqual(len(spans), 2)
        for span in spans:
            model = span.attributes[GenAI.GEN_AI_REQUEST_MODEL]
            self.assertIs(span.attributes["gen_ai.response.cached"], True)
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_RESPONSE_MODEL], f"{model}-v1"
            )
            self.assertEqual(
                span.attributes[GenAI.GEN_AI_EMBEDDINGS_DIMENSION_COUNT], 1536
            )
            self.assertNotIn(GenAI.GEN_AI_USAGE_INPUT_TOKENS, span.attributes)

        metrics = self._harvest_metrics()
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.embeddings.duration",
                "gen_ai.client.embeddings.operation.input_tokens",
            },
        )
        duration_points = metrics["gen_ai.client.embeddings.duration"]
        self.assertEqual(len(duration_points), 2)
        for point in duration_points:
            self.assertEqual(point.count, 1)
            self.assertAlmostEqual(point.sum, 0.1, places=6)
            self.assertIs(point.attributes["gen_ai.response.cached"], True)

        token_points = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(len(token_points), 2)
        for point in token_points:
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, 0)
            self.assertIs(point.attributes["gen_ai.response.cached"], True)

    def test_embedding_response_cached_false_and_unset_omit_attribute(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        cases = (
            ("embed-unset", None, 25),
            ("embed-false", False, 25),
            ("embed-false-zero", False, 0),
        )
        for model, cached, tokens in cases:
            invocation = handler.embedding("embed-prov", request_model=model)
            self.assertIs(invocation.response_cached, False)
            invocation.input_tokens = tokens
            if cached is not None:
                invocation.response_cached = cached
                self.assertIs(invocation.response_cached, False)
            invocation.stop()

        spans = self.get_finished_spans()
        self.assertEqual(len(spans), len(cases))
        spans_by_model = {
            span.attributes[GenAI.GEN_AI_REQUEST_MODEL]: span for span in spans
        }
        for model, _, tokens in cases:
            attrs = spans_by_model[model].attributes
            self.assertNotIn("gen_ai.response.cached", attrs)
            self.assertEqual(attrs[GenAI.GEN_AI_USAGE_INPUT_TOKENS], tokens)

        metrics = self._harvest_metrics()
        for name in (
            "gen_ai.client.embeddings.duration",
            "gen_ai.client.embeddings.operation.input_tokens",
        ):
            self.assertEqual(len(metrics[name]), len(cases))
            for point in metrics[name]:
                self.assertNotIn("gen_ai.response.cached", point.attributes)
        tokens_by_model = {
            point.attributes[GenAI.GEN_AI_REQUEST_MODEL]: point.sum
            for point in metrics[
                "gen_ai.client.embeddings.operation.input_tokens"
            ]
        }
        self.assertEqual(
            tokens_by_model, {model: tokens for model, _, tokens in cases}
        )

    def test_embedding_response_cached_fail_records_error_and_omits_usage(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=2000.0):
            invocation = handler.embedding(
                "embed-prov", request_model="embed-model"
            )
        invocation.input_tokens = 42
        invocation.response_cached = True
        with patch("timeit.default_timer", return_value=2000.4):
            invocation.fail(RuntimeError("boom"))

        (span,) = self.get_finished_spans()
        self.assertEqual(span.attributes["error.type"], "RuntimeError")
        self.assertIs(span.attributes["gen_ai.response.cached"], True)
        self.assertNotIn(GenAI.GEN_AI_USAGE_INPUT_TOKENS, span.attributes)

        metrics = self._harvest_metrics()
        (duration,) = metrics["gen_ai.client.embeddings.duration"]
        self.assertAlmostEqual(duration.sum, 0.4, places=6)
        self.assertEqual(duration.attributes["error.type"], "RuntimeError")
        self.assertIs(duration.attributes["gen_ai.response.cached"], True)

        (token_point,) = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(token_point.count, 1)
        self.assertEqual(token_point.sum, 0)
        self.assertEqual(token_point.attributes["error.type"], "RuntimeError")
        self.assertIs(token_point.attributes["gen_ai.response.cached"], True)

    def test_embedding_response_cached_records_metrics_when_unsampled(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=TracerProvider(sampler=ALWAYS_OFF),
            meter_provider=self.meter_provider,
        )
        invocation = handler.embedding(
            "embed-prov", request_model="embed-model"
        )
        self.assertFalse(invocation.span.is_recording())
        invocation.input_tokens = 25
        invocation.response_cached = True
        invocation.stop()

        metrics = self._harvest_metrics()
        self.assertEqual(
            set(metrics),
            {
                "gen_ai.client.embeddings.duration",
                "gen_ai.client.embeddings.operation.input_tokens",
            },
        )
        (duration,) = metrics["gen_ai.client.embeddings.duration"]
        self.assertEqual(duration.count, 1)
        self.assertIs(duration.attributes["gen_ai.response.cached"], True)
        (token_point,) = metrics[
            "gen_ai.client.embeddings.operation.input_tokens"
        ]
        self.assertEqual(token_point.count, 1)
        self.assertEqual(token_point.sum, 0)
        self.assertIs(token_point.attributes["gen_ai.response.cached"], True)


class TelemetryHandlerToolMetricsTest(TestBase):
    def _harvest_metrics(self) -> dict[str, list[Any]]:
        metrics = self.get_sorted_metrics()
        metrics_by_name: dict[str, list[Any]] = {}
        for metric in metrics or []:
            points = metric.data.data_points or []
            metrics_by_name.setdefault(metric.name, []).extend(points)
        return metrics_by_name

    def test_stop_tool_records_duration(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.tool("get_weather", tool_type="function")
        invocation.metric_attributes = {"custom.key": "custom_value"}

        with patch("timeit.default_timer", return_value=1002.5):
            invocation.stop()

        metrics = self._harvest_metrics()
        self.assertEqual(set(metrics), {"gen_ai.execute_tool.duration"})
        duration_points = metrics["gen_ai.execute_tool.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_TOOL_NAME],
            "get_weather",
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_TOOL_TYPE],
            "function",
        )
        self.assertEqual(
            duration_point.attributes["custom.key"], "custom_value"
        )
        self.assertAlmostEqual(duration_point.sum, 2.5, places=3)

    def test_fail_tool_records_duration_with_error(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=500.0):
            invocation = handler.tool("failing_tool")

        error = Error(message="Tool execution failed", type="RuntimeError")
        with patch("timeit.default_timer", return_value=501.5):
            invocation.fail(error)

        metrics = self._harvest_metrics()
        self.assertEqual(set(metrics), {"gen_ai.execute_tool.duration"})
        duration_points = metrics["gen_ai.execute_tool.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            duration_point.attributes["error.type"], "RuntimeError"
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_TOOL_NAME],
            "failing_tool",
        )
        self.assertAlmostEqual(duration_point.sum, 1.5, places=3)

    def test_stop_tool_records_agent_name(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        handler.tool("get_weather", agent_name="weather_agent").stop()

        metrics = self._harvest_metrics()
        duration_points = metrics["gen_ai.execute_tool.duration"]
        self.assertEqual(len(duration_points), 1)
        self.assertEqual(
            duration_points[0].attributes[GenAI.GEN_AI_AGENT_NAME],
            "weather_agent",
        )


class TelemetryHandlerRetrievalMetricsTest(TestBase):
    def _harvest_metrics(self) -> dict[str, list[Any]]:
        metrics = self.get_sorted_metrics()
        metrics_by_name: dict[str, list[Any]] = {}
        for metric in metrics or []:
            points = metric.data.data_points or []
            metrics_by_name.setdefault(metric.name, []).extend(points)
        return metrics_by_name

    def test_stop_retrieval_records_duration(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.retrieval(
                provider="pinecone", request_model="text-embedding-ada-002"
            )

        with patch("timeit.default_timer", return_value=1001.5):
            invocation.stop()

        metrics = self._harvest_metrics()
        self.assertEqual(set(metrics), {"gen_ai.retrieval.duration"})
        duration_points = metrics["gen_ai.retrieval.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            dict(duration_point.attributes),
            {
                GenAI.GEN_AI_OPERATION_NAME: (
                    GenAI.GenAiOperationNameValues.RETRIEVAL.value
                )
            },
        )
        self.assertAlmostEqual(duration_point.sum, 1.5, places=3)

    def test_stop_retrieval_excludes_data_source_id_from_metrics(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.retrieval(
            data_source_id="DS_HIGH_CARDINALITY", provider="weaviate"
        )
        invocation.stop()

        metrics = self._harvest_metrics()
        self.assertIn("gen_ai.retrieval.duration", metrics)
        duration_points = metrics["gen_ai.retrieval.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertNotIn(
            GenAI.GEN_AI_DATA_SOURCE_ID, duration_point.attributes
        )
        self.assertNotIn(GenAI.GEN_AI_PROVIDER_NAME, duration_point.attributes)

    def test_stop_retrieval_records_duration_with_additional_attributes(
        self,
    ) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        invocation = handler.retrieval(
            provider="pinecone",
            server_address="db.example.com",
            server_port=443,
        )
        invocation.metric_attributes = {"custom.retrieval.attr": "val"}
        invocation.attributes = {"should not be on metrics": "value"}
        invocation.stop()

        metrics = self._harvest_metrics()
        self.assertIn("gen_ai.retrieval.duration", metrics)
        duration_points = metrics["gen_ai.retrieval.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertNotIn("server.address", duration_point.attributes)
        self.assertNotIn("server.port", duration_point.attributes)
        self.assertNotIn(GenAI.GEN_AI_PROVIDER_NAME, duration_point.attributes)
        self.assertEqual(
            duration_point.attributes["custom.retrieval.attr"], "val"
        )
        self.assertIsNone(
            duration_point.attributes.get("should not be on metrics")
        )

    def test_fail_retrieval_records_duration_with_error(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=2000.0):
            invocation = handler.retrieval(provider="pinecone")

        error = Error(message="retrieval failed", type="ConnectionError")
        with patch("timeit.default_timer", return_value=2003.0):
            invocation.fail(error)

        metrics = self._harvest_metrics()
        self.assertEqual(set(metrics), {"gen_ai.retrieval.duration"})
        duration_points = metrics["gen_ai.retrieval.duration"]
        self.assertEqual(len(duration_points), 1)
        duration_point = duration_points[0]

        self.assertEqual(
            duration_point.attributes["error.type"], "ConnectionError"
        )
        self.assertEqual(
            duration_point.attributes[GenAI.GEN_AI_OPERATION_NAME],
            GenAI.GenAiOperationNameValues.RETRIEVAL.value,
        )
        self.assertAlmostEqual(duration_point.sum, 3.0, places=3)

    def test_finishing_twice_records_metrics_once(self) -> None:
        # stop()/fail() must be idempotent: the OTel SDK ignores a second
        # span.end(), but metrics have no such guard, so a repeated finish
        # would double-count duration and tokens.
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        with patch("timeit.default_timer", return_value=1000.0):
            invocation = handler.inference("prov", request_model="model")
        invocation.input_tokens = 5
        invocation.output_tokens = 7

        with patch("timeit.default_timer", return_value=1002.0):
            invocation.stop()
            invocation.stop()
            invocation.fail(Error(message="late", type=RuntimeError))

        metrics = self._harvest_metrics()
        duration_points = metrics["gen_ai.client.inference.duration"]
        self.assertEqual(len(duration_points), 1)
        self.assertAlmostEqual(duration_points[0].sum, 2.0, places=3)
        self.assertNotIn("error.type", duration_points[0].attributes)

        for direction, expected in (("input", 5), ("output", 7)):
            (point,) = metrics[
                f"gen_ai.client.inference.operation.{direction}_tokens"
            ]
            self.assertEqual(point.count, 1)
            self.assertEqual(point.sum, expected)
            (usage,) = metrics[
                f"gen_ai.client.inference.usage.{direction}_tokens"
            ]
            self.assertEqual(usage.value, expected)
