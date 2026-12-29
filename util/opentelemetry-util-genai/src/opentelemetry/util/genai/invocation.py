# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Public re-export of all GenAI invocation types.

Users can import everything from this single module:

    from opentelemetry.util.genai.invocation import (
        Error,
        GenAIInvocation,
        FetchResponseInvocation,
        InferenceInvocation,
        EmbeddingInvocation,
        RetrievalInvocation,
        ToolInvocation,
        WorkflowInvocation,
    )
"""

from opentelemetry.util.genai._agent_invocation import (
    AgentInvocation,
    LocalAgentInvocation,
    RemoteAgentInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai._agent_invocation_context import (
    has_active_agent_invocation,
    with_active_agent_invocation,
)
from opentelemetry.util.genai._embedding_invocation import (
    CLIENT_EMBEDDING_CONTEXT_KEY,
    EmbeddingData,
    EmbeddingInvocation,
)
from opentelemetry.util.genai._fetch_response_invocation import (
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
    FetchResponseData,
    FetchResponseInvocation,
)
from opentelemetry.util.genai._inference_invocation import (
    CLIENT_INFERENCE_CONTEXT_KEY,
    InferenceData,
    InferenceInvocation,
)
from opentelemetry.util.genai._invocation import (
    ContextData,
    ContextToken,
    Error,
    GenAIInvocation,
)
from opentelemetry.util.genai._memory_invocation import (
    CLIENT_MEMORY_CONTEXT_KEY,
    MemoryData,
    MemoryInvocation,
)
from opentelemetry.util.genai._realtime_invocation import (
    RealtimeInferenceInvocation,
    UserSpeechInvocation,
)
from opentelemetry.util.genai._retrieval_invocation import (
    CLIENT_RETRIEVAL_CONTEXT_KEY,
    RetrievalData,
    RetrievalInvocation,
)
from opentelemetry.util.genai._tool_invocation import (
    ToolInvocation,
)

__all__ = [
    "CLIENT_EMBEDDING_CONTEXT_KEY",
    "CLIENT_FETCH_RESPONSE_CONTEXT_KEY",
    "CLIENT_INFERENCE_CONTEXT_KEY",
    "CLIENT_MEMORY_CONTEXT_KEY",
    "CLIENT_RETRIEVAL_CONTEXT_KEY",
    "AgentInvocation",
    "ContextData",
    "ContextToken",
    "EmbeddingData",
    "EmbeddingInvocation",
    "Error",
    "FetchResponseData",
    "FetchResponseInvocation",
    "GenAIInvocation",
    "InferenceData",
    "InferenceInvocation",
    "LocalAgentInvocation",
    "MemoryData",
    "MemoryInvocation",
    "RealtimeInferenceInvocation",
    "RemoteAgentInvocation",
    "RetrievalData",
    "RetrievalInvocation",
    "ToolInvocation",
    "UserSpeechInvocation",
    "WorkflowInvocation",
    "has_active_agent_invocation",
    "with_active_agent_invocation",
]
