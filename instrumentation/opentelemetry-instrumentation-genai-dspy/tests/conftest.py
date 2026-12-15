# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Test configuration for DSPy instrumentation."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from genai_mock_server import app as mock_server_app
from genai_mock_server.openai import CHAT_BAD_REQUEST_ERROR
from werkzeug.serving import make_server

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


@dataclass
class MockServer:
    url: str = ""
    base_url: str = ""
    port: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, environ: dict[str, Any], start_response: Any) -> Any:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        raw = environ["wsgi.input"].read(size)
        environ["wsgi.input"] = io.BytesIO(raw)
        path = environ["PATH_INFO"]
        if environ["REQUEST_METHOD"] == "POST":
            body = json.loads(raw)
            self.requests.append({"path": path, "body": body})
            if (
                path == "/v1/responses" or path.endswith("/embeddings")
            ) and "[MOCK_BAD_REQUEST]" in raw.decode("utf-8", errors="ignore"):
                payload = json.dumps(CHAT_BAD_REQUEST_ERROR).encode("utf-8")
                start_response(
                    "400 Bad Request",
                    [
                        ("Content-Type", "application/json"),
                        ("Content-Length", str(len(payload))),
                    ],
                )
                return [payload]
        return mock_server_app(environ, start_response)


@contextmanager
def run_mock_server() -> Iterator[MockServer]:
    recorded = MockServer()
    server = make_server("127.0.0.1", 0, recorded, threaded=True)
    recorded.port = server.server_port
    recorded.base_url = f"http://127.0.0.1:{server.server_port}"
    recorded.url = f"{recorded.base_url}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.fixture
def mock_server() -> Iterator[MockServer]:
    with run_mock_server() as recorded:
        yield recorded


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
