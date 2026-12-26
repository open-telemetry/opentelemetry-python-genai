# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Test configuration for DSPy instrumentation."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from genai_mock_server import app as mock_server_app
from genai_mock_server.openai import CHAT_BAD_REQUEST_ERROR
from werkzeug.serving import make_server

from opentelemetry.instrumentation.genai.dspy import DSPyInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test_util_genai.instrumentor import instrument

pytest_plugins = ["opentelemetry.test_util_genai.fixtures"]


@dataclass
class MockServer:
    url: str = ""
    base_url: str = ""
    port: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)
    on_request: Callable[[dict[str, Any]], None] | None = None
    response_factory: (
        Callable[[dict[str, Any]], dict[str, Any] | None] | None
    ) = None

    def __call__(self, environ: dict[str, Any], start_response: Any) -> Any:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        raw = environ["wsgi.input"].read(size)
        environ["wsgi.input"] = io.BytesIO(raw)
        path = environ["PATH_INFO"]
        if environ["REQUEST_METHOD"] == "POST":
            body = json.loads(raw)
            record = {"path": path, "body": body}
            self.requests.append(record)
            if self.on_request is not None:
                self.on_request(record)
            if self.response_factory is not None:
                custom = self.response_factory(record)
                if custom is not None:
                    payload = json.dumps(custom).encode("utf-8")
                    start_response(
                        "200 OK",
                        [
                            ("Content-Type", "application/json"),
                            ("Content-Length", str(len(payload))),
                        ],
                    )
                    return [payload]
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
