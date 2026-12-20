# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from typing import Final

GEN_AI_CLIENT_EMBEDDINGS_DURATION: Final[str] = (
    "gen_ai.client.embeddings.duration"
)
"""GenAI client embeddings operation duration."""

GEN_AI_CLIENT_EMBEDDINGS_OPERATION_INPUT_TOKENS: Final[str] = (
    "gen_ai.client.embeddings.operation.input_tokens"
)
"""The number of input tokens used per embeddings operation."""

GEN_AI_CLIENT_INFERENCE_DURATION: Final[str] = (
    "gen_ai.client.inference.duration"
)
"""GenAI client inference operation duration."""

GEN_AI_CLIENT_INFERENCE_OPERATION_INPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.operation.input_tokens"
)
"""The number of input (prompt) tokens used per inference operation."""

GEN_AI_CLIENT_INFERENCE_OPERATION_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.operation.output_tokens"
)
"""The number of output (completion) tokens used per inference operation."""

GEN_AI_CLIENT_INFERENCE_TIME_PER_OUTPUT_CHUNK: Final[str] = (
    "gen_ai.client.inference.time_per_output_chunk"
)
"""Time per output chunk, recorded for each chunk received after the first one, measured as the time elapsed from the end of the previous chunk to the end of the current chunk."""

GEN_AI_CLIENT_INFERENCE_TIME_TO_FIRST_CHUNK: Final[str] = (
    "gen_ai.client.inference.time_to_first_chunk"
)
"""Time from the start of a logical inference operation to the first chunk in its streaming response."""

GEN_AI_CLIENT_INFERENCE_USAGE_CACHE_READ_INPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.usage.cache_read.input_tokens"
)
"""The number of input tokens served from a provider-managed cache."""

GEN_AI_CLIENT_INFERENCE_USAGE_CACHE_WRITE_INPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.usage.cache_write.input_tokens"
)
"""The number of input tokens written to a provider-managed cache."""

GEN_AI_CLIENT_INFERENCE_USAGE_INPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.usage.input_tokens"
)
"""The number of input (prompt) tokens used, including cached tokens."""

GEN_AI_CLIENT_INFERENCE_USAGE_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.usage.output_tokens"
)
"""The number of output (completion) tokens used, including reasoning tokens."""

GEN_AI_CLIENT_INFERENCE_USAGE_REASONING_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.client.inference.usage.reasoning.output_tokens"
)
"""The number of output tokens used for reasoning (e.g. chain-of-thought, extended thinking)."""

GEN_AI_CLIENT_INVOKE_AGENT_DURATION: Final[str] = (
    "gen_ai.client.invoke_agent.duration"
)
"""GenAI client invoke agent operation duration."""

GEN_AI_CLIENT_OPERATION_DURATION: Final[str] = (
    "gen_ai.client.operation.duration"
)
"""GenAI operation duration."""

GEN_AI_EXECUTE_TOOL_DURATION: Final[str] = "gen_ai.execute_tool.duration"
"""The duration of a single tool execution."""

GEN_AI_INVOKE_AGENT_DURATION: Final[str] = "gen_ai.invoke_agent.duration"
"""The end-to-end duration of a single in-process agent, workflow, or framework entrypoint invocation, from the moment the invocation starts until it emits the last chunk of its final response or terminates with an error."""

GEN_AI_INVOKE_AGENT_INFERENCE_CALLS: Final[str] = (
    "gen_ai.invoke_agent.inference_calls"
)
"""The number of inference (model) calls a GenAI agent, workflow, or framework entrypoint makes during a single invocation."""

GEN_AI_INVOKE_AGENT_TOOL_CALLS: Final[str] = "gen_ai.invoke_agent.tool_calls"
"""The number of tool calls a GenAI agent, workflow, or framework entrypoint makes during a single invocation."""

GEN_AI_RETRIEVAL_DURATION: Final[str] = "gen_ai.retrieval.duration"
"""The duration of a retrieval operation - an execution of a framework retrieval pipeline that returns documents relevant to a query."""

GEN_AI_SERVER_REQUEST_DURATION: Final[str] = "gen_ai.server.request.duration"
"""Generative AI server request duration such as time-to-last byte or last output token."""

GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN: Final[str] = (
    "gen_ai.server.time_per_output_token"
)
"""Time per output token generated after the first token for successful responses."""

GEN_AI_SERVER_TIME_TO_FIRST_TOKEN: Final[str] = (
    "gen_ai.server.time_to_first_token"
)
"""Time to generate first token for successful responses."""

MCP_CLIENT_OPERATION_DURATION: Final[str] = "mcp.client.operation.duration"
"""The duration of the MCP request or notification as observed on the sender from the time it was sent until the response or ack is received."""

MCP_CLIENT_SESSION_DURATION: Final[str] = "mcp.client.session.duration"
"""The duration of the MCP session as observed on the MCP client."""

MCP_SERVER_OPERATION_DURATION: Final[str] = "mcp.server.operation.duration"
"""MCP request or notification duration as observed on the receiver from the time it was received until the result or ack is sent."""

MCP_SERVER_SESSION_DURATION: Final[str] = "mcp.server.session.duration"
"""The duration of the MCP session as observed on the MCP server."""

__all__ = [
    "GEN_AI_CLIENT_EMBEDDINGS_DURATION",
    "GEN_AI_CLIENT_EMBEDDINGS_OPERATION_INPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_DURATION",
    "GEN_AI_CLIENT_INFERENCE_OPERATION_INPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_OPERATION_OUTPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_TIME_PER_OUTPUT_CHUNK",
    "GEN_AI_CLIENT_INFERENCE_TIME_TO_FIRST_CHUNK",
    "GEN_AI_CLIENT_INFERENCE_USAGE_CACHE_READ_INPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_USAGE_CACHE_WRITE_INPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_USAGE_INPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_USAGE_OUTPUT_TOKENS",
    "GEN_AI_CLIENT_INFERENCE_USAGE_REASONING_OUTPUT_TOKENS",
    "GEN_AI_CLIENT_INVOKE_AGENT_DURATION",
    "GEN_AI_CLIENT_OPERATION_DURATION",
    "GEN_AI_EXECUTE_TOOL_DURATION",
    "GEN_AI_INVOKE_AGENT_DURATION",
    "GEN_AI_INVOKE_AGENT_INFERENCE_CALLS",
    "GEN_AI_INVOKE_AGENT_TOOL_CALLS",
    "GEN_AI_RETRIEVAL_DURATION",
    "GEN_AI_SERVER_REQUEST_DURATION",
    "GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN",
    "GEN_AI_SERVER_TIME_TO_FIRST_TOKEN",
    "MCP_CLIENT_OPERATION_DURATION",
    "MCP_CLIENT_SESSION_DURATION",
    "MCP_SERVER_OPERATION_DURATION",
    "MCP_SERVER_SESSION_DURATION",
]
