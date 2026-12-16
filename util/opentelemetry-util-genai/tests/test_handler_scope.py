# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

from opentelemetry.test.test_base import TestBase
from opentelemetry.util.genai.handler import (
    TelemetryHandler,
)
from opentelemetry.util.genai.version import __version__

_SCHEMA_URL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"
_UTIL_SCOPE = "opentelemetry.util.genai.handler"
_VERSIONS_ENV = Path(__file__).parents[3] / "versions.env"


class TelemetryHandlerScopeTest(TestBase):
    def _emit(self, handler: TelemetryHandler) -> None:
        with handler.inference("prov", request_model="model"):
            pass

    def test_instrumentation_scope_is_used_for_all_signals(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "EVENT_ONLY",
            },
        ):
            handler = TelemetryHandler(
                tracer_provider=self.tracer_provider,
                meter_provider=self.meter_provider,
                logger_provider=self.logger_provider,
                instrumentation_scope_name="opentelemetry.instrumentation.genai.example",
                instrumentation_scope_version="4.2b0",
            )
            self._emit(handler)

        span = self.memory_exporter.get_finished_spans()[0]
        self.assertEqual(
            span.instrumentation_scope.name,
            "opentelemetry.instrumentation.genai.example",
        )
        self.assertEqual(span.instrumentation_scope.version, "4.2b0")
        self.assertEqual(span.instrumentation_scope.schema_url, _SCHEMA_URL)

        scopes = [
            scope_metric.scope
            for resource_metric in self.memory_metrics_reader.get_metrics_data().resource_metrics
            for scope_metric in resource_metric.scope_metrics
        ]
        self.assertEqual(len(scopes), 1)
        self.assertEqual(
            scopes[0].name, "opentelemetry.instrumentation.genai.example"
        )
        self.assertEqual(scopes[0].version, "4.2b0")
        self.assertEqual(scopes[0].schema_url, _SCHEMA_URL)

        log_scope = self.get_finished_logs()[0].instrumentation_scope
        self.assertEqual(
            log_scope.name, "opentelemetry.instrumentation.genai.example"
        )
        self.assertEqual(log_scope.version, "4.2b0")
        self.assertEqual(log_scope.schema_url, _SCHEMA_URL)

    def test_defaults_to_util_scope(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
        )
        self._emit(handler)

        span = self.memory_exporter.get_finished_spans()[0]
        self.assertEqual(span.instrumentation_scope.name, _UTIL_SCOPE)
        self.assertEqual(span.instrumentation_scope.version, __version__)

    def test_version_without_name_falls_back_to_util_scope(self) -> None:
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            instrumentation_scope_version="4.2b0",
        )
        self._emit(handler)

        span = self.memory_exporter.get_finished_spans()[0]
        self.assertEqual(span.instrumentation_scope.name, _UTIL_SCOPE)
        self.assertEqual(span.instrumentation_scope.version, __version__)


def test_schema_url_matches_pinned_semconv_genai() -> None:
    # A semconv-genai release vX.Y.Z publishes semconv-genai-dev/X.Y.Z-dev.
    ref = re.search(
        r"^SEMCONV_GENAI_REF=v(\S+)$",
        _VERSIONS_ENV.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert ref is not None
    assert _SCHEMA_URL == (
        f"https://opentelemetry.io/schemas/semconv-genai-dev/{ref[1]}-dev"
    ), "Update _SCHEMA_URL in handler.py to match SEMCONV_GENAI_REF"
