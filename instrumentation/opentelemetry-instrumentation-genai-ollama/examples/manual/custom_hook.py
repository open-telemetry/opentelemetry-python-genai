# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# pylint: skip-file
"""Same as main.py, but instruments Ollama with a custom CompletionHook
that prints prompts and completions to stdout.

Run with: dotenv run -- python custom_hook.py
"""

import os
from typing import Protocol, cast

import ollama

from opentelemetry import logs, metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
    OTLPLogExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
    OTLPMetricExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.genai.ollama import OllamaInstrumentor
from opentelemetry.logs import LogRecord
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    ToolDefinition,
)


class PrintCompletionHook(CompletionHook):
    """Minimal CompletionHook that prints inputs/outputs to stdout.

    Real hooks typically forward content to external storage (object store,
    database, etc.) and record reference URIs on the span/log_record.
    """

    def on_completion(
        self,
        *,
        inputs: list[InputMessage],
        outputs: list[OutputMessage],
        system_instruction: list[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
        span: Span | None = None,
        log_record: LogRecord | None = None,
    ) -> None:
        print(f"[hook] inputs: {inputs}")
        print(f"[hook] outputs: {outputs}")


tracer_provider = TracerProvider()
tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(tracer_provider)

logger_provider = LoggerProvider()
logger_provider.add_log_record_processor(
    BatchLogRecordProcessor(OTLPLogExporter())
)
logs.set_logger_provider(logger_provider)

metrics.set_meter_provider(
    MeterProvider(
        metric_readers=[
            PeriodicExportingMetricReader(OTLPMetricExporter()),
        ]
    )
)

OllamaInstrumentor().instrument(completion_hook=PrintCompletionHook())


class _ChatClient(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
    ) -> ollama.ChatResponse: ...


def main():
    response = cast(_ChatClient, ollama).chat(
        model=os.getenv("CHAT_MODEL", "qwen2.5:0.5b"),
        messages=[
            {
                "role": "user",
                "content": "Write a short poem on OpenTelemetry.",
            },
        ],
    )
    print(response.message.content)


if __name__ == "__main__":
    main()
