# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Final

from opentelemetry.metrics import Counter, Histogram, Meter
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics

_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS: Final = [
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
]

_GEN_AI_CLIENT_TOKEN_USAGE_BUCKETS: Final = [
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
]

_GEN_AI_EXECUTE_TOOL_DURATION_BUCKETS: Final = (
    _GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS
)

_GEN_AI_CLIENT_INFERENCE_DURATION: Final = "gen_ai.client.inference.duration"
_GEN_AI_CLIENT_EMBEDDINGS_DURATION: Final = "gen_ai.client.embeddings.duration"
_GEN_AI_CLIENT_INVOKE_AGENT_DURATION: Final = (
    "gen_ai.client.invoke_agent.duration"
)
_GEN_AI_EXECUTE_TOOL_DURATION: Final = "gen_ai.execute_tool.duration"
_GEN_AI_RETRIEVAL_DURATION: Final = "gen_ai.retrieval.duration"
_GEN_AI_INVOKE_AGENT_DURATION: Final = "gen_ai.invoke_agent.duration"
_GEN_AI_INVOKE_AGENT_INFERENCE_CALLS: Final = (
    "gen_ai.invoke_agent.inference_calls"
)
_GEN_AI_INVOKE_AGENT_TOOL_CALLS: Final = "gen_ai.invoke_agent.tool_calls"
_GEN_AI_INVOKE_AGENT_CALLS_BUCKETS: Final = [1, 2, 4, 8, 16, 32, 64, 128]
_GEN_AI_INVOKE_AGENT_DURATION_BUCKETS: Final = [
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    30,
    60,
    120,
    300,
    600,
    1800,
    3600,
    7200,
    21600,
    43200,
    86400,
]


class _Instruments:
    """Pre-created metric instruments for GenAI telemetry."""

    def __init__(self, meter: Meter) -> None:
        self.operation_duration: Histogram = meter.create_histogram(
            name=gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION,
            description="Duration of GenAI client operation",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.inference_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_CLIENT_INFERENCE_DURATION,
            description="GenAI client inference operation duration.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.embeddings_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_CLIENT_EMBEDDINGS_DURATION,
            description="GenAI client embeddings operation duration.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.client_invoke_agent_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_CLIENT_INVOKE_AGENT_DURATION,
            description="GenAI client invoke agent operation duration.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_INVOKE_AGENT_DURATION_BUCKETS,
        )
        self.inference_input_tokens: Histogram = meter.create_histogram(
            name="gen_ai.client.inference.operation.input_tokens",
            description="The number of input (prompt) tokens used per inference operation.",
            unit="{token}",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_TOKEN_USAGE_BUCKETS,
        )
        self.inference_output_tokens: Histogram = meter.create_histogram(
            name="gen_ai.client.inference.operation.output_tokens",
            description="The number of output (completion) tokens used per inference operation.",
            unit="{token}",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_TOKEN_USAGE_BUCKETS,
        )
        self.embeddings_input_tokens: Histogram = meter.create_histogram(
            name="gen_ai.client.embeddings.operation.input_tokens",
            description="The number of input tokens used per embeddings operation.",
            unit="{token}",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_TOKEN_USAGE_BUCKETS,
        )
        self.inference_usage_input_tokens: Counter = meter.create_counter(
            name="gen_ai.client.inference.usage.input_tokens",
            description="The number of input (prompt) tokens used, including cached tokens.",
            unit="{token}",
        )
        self.inference_usage_output_tokens: Counter = meter.create_counter(
            name="gen_ai.client.inference.usage.output_tokens",
            description="The number of output (completion) tokens used, including reasoning tokens.",
            unit="{token}",
        )
        self.inference_usage_cache_read_input_tokens: Counter = meter.create_counter(
            name="gen_ai.client.inference.usage.cache_read.input_tokens",
            description="The number of input tokens served from a provider-managed cache.",
            unit="{token}",
        )
        self.inference_usage_cache_write_input_tokens: Counter = meter.create_counter(
            name="gen_ai.client.inference.usage.cache_write.input_tokens",
            description="The number of input tokens written to a provider-managed cache.",
            unit="{token}",
        )
        self.inference_usage_reasoning_output_tokens: Counter = meter.create_counter(
            name="gen_ai.client.inference.usage.reasoning.output_tokens",
            description="The number of output tokens used for reasoning (e.g. chain-of-thought, extended thinking).",
            unit="{token}",
        )
        self.time_to_first_chunk: Histogram = meter.create_histogram(
            name=gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK,
            description="Time to receive the first chunk, measured from when the client issues the generation request to when the first chunk is received in the response stream.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.time_per_output_chunk: Histogram = meter.create_histogram(
            name=gen_ai_metrics.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK,
            description="Time per output chunk, recorded for each chunk received after the first one, measured as the time elapsed from the end of the previous chunk to the end of the current chunk.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.execute_tool_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_EXECUTE_TOOL_DURATION,
            description="Measures the duration of a tool execution.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_EXECUTE_TOOL_DURATION_BUCKETS,
        )
        self.retrieval_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_RETRIEVAL_DURATION,
            description=(
                "The duration of a retrieval operation - an execution of a"
                " framework retrieval pipeline that returns documents relevant"
                " to a query."
            ),
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_CLIENT_OPERATION_DURATION_BUCKETS,
        )
        self.invoke_agent_duration: Histogram = meter.create_histogram(
            name=_GEN_AI_INVOKE_AGENT_DURATION,
            description="Measures the duration of an in-process agent or workflow invocation.",
            unit="s",
            explicit_bucket_boundaries_advisory=_GEN_AI_INVOKE_AGENT_DURATION_BUCKETS,
        )
        self.invoke_agent_inference_calls: Histogram = meter.create_histogram(
            name=_GEN_AI_INVOKE_AGENT_INFERENCE_CALLS,
            description=(
                "The number of inference (model) calls a GenAI agent makes"
                " during a single invocation."
            ),
            unit="{inference_call}",
            explicit_bucket_boundaries_advisory=_GEN_AI_INVOKE_AGENT_CALLS_BUCKETS,
        )
        self.invoke_agent_tool_calls: Histogram = meter.create_histogram(
            name=_GEN_AI_INVOKE_AGENT_TOOL_CALLS,
            description=(
                "The number of tool calls a GenAI agent makes during a single"
                " invocation."
            ),
            unit="{tool_call}",
            explicit_bucket_boundaries_advisory=_GEN_AI_INVOKE_AGENT_CALLS_BUCKETS,
        )


__all__ = ["_Instruments"]
