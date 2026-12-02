# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# pylint: skip-file
"""Same as main.py, but instruments CrewAI with a custom CompletionHook
that prints agent inputs and outputs to stdout.

Run with: dotenv run -- python custom_hook.py
"""

import os

from crewai import Agent, Crew, Task
from crewai.tools import tool

# NOTE: OpenTelemetry Python Logs API is in beta
from opentelemetry import _logs, metrics, trace
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
    OTLPLogExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
    OTLPMetricExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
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
        span=None,
        log_record=None,
    ) -> None:
        print(f"[hook] inputs: {inputs}")
        print(f"[hook] outputs: {outputs}")


# configure tracing
trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter())
)

# configure logging
_logs.set_logger_provider(LoggerProvider())
_logs.get_logger_provider().add_log_record_processor(
    BatchLogRecordProcessor(OTLPLogExporter())
)

# configure metrics
metrics.set_meter_provider(
    MeterProvider(
        metric_readers=[
            PeriodicExportingMetricReader(
                OTLPMetricExporter(),
            ),
        ]
    )
)

CrewAIInstrumentor().instrument(completion_hook=PrintCompletionHook())
OpenAIInstrumentor().instrument()


@tool("add")
def add(left: int, right: int) -> int:
    """Add two integers."""
    return left + right


def main():
    agent = Agent(
        role="Calculator",
        goal="Answer arithmetic questions",
        backstory="You answer arithmetic questions using your tools.",
        llm=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        tools=[add],
    )
    task = Task(
        description="What is 17 + 25?",
        expected_output="The sum as a number.",
        agent=agent,
    )
    print(Crew(agents=[agent], tasks=[task]).kickoff())
    print(agent.kickoff("What is 3 + 4?").raw)


if __name__ == "__main__":
    main()
