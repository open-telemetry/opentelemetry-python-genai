# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Test configuration for DSPy instrumentation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest

from opentelemetry.context import Context
from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.test_util_genai.instrumentor import instrument
from opentelemetry.trace import Link, SpanKind, TraceState
from opentelemetry.util.types import Attributes, AttributeValue

pytest_plugins = ["opentelemetry.test_util_genai.fixtures"]


class _CapturingSampler(Sampler):
    def __init__(
        self, captured: list[tuple[str, dict[str, AttributeValue]]]
    ) -> None:
        self._captured = captured

    def should_sample(
        self,
        parent_context: Context | None,
        trace_id: int,
        name: str,
        kind: SpanKind | None = None,
        attributes: Attributes = None,
        links: Sequence[Link] | None = None,
        trace_state: TraceState | None = None,
    ) -> SamplingResult:
        self._captured.append((name, dict(attributes or {})))
        return SamplingResult(Decision.RECORD_AND_SAMPLE, attributes)

    def get_description(self) -> str:
        return "_CapturingSampler"


@pytest.fixture
def sampling_tracer_provider() -> Iterator[
    tuple[
        list[tuple[str, dict[str, AttributeValue]]],
        InMemorySpanExporter,
        TracerProvider,
    ]
]:
    """``TracerProvider`` that records sampling-time span names and attributes."""
    captured: list[tuple[str, dict[str, AttributeValue]]] = []
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=_CapturingSampler(captured))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield captured, exporter, provider
    provider.shutdown()
    exporter.clear()


@pytest.fixture
def instrument_dspy(
    tracer_provider: TracerProvider,
    logger_provider: LoggerProvider,
    meter_provider: MeterProvider,
) -> Iterator[DSPyInstrumentor]:
    """Instrument DSPy with the shared test providers."""
    with instrument(
        DSPyInstrumentor(),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    ) as instrumentor:
        yield instrumentor
