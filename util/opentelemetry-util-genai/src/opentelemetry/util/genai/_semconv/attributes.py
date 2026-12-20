# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# Code generated from OpenTelemetry GenAI semantic conventions. DO NOT EDIT.

from __future__ import annotations

from enum import Enum
from typing import Final

A2A_MESSAGE_ID: Final[str] = "a2a.message.id"
"""The unique identifier of the A2A message."""

A2A_MESSAGE_REFERENCE_TASK_IDS: Final[str] = "a2a.message.reference_task_ids"
"""Task IDs referenced by the A2A request message."""

A2A_METHOD_NAME: Final[str] = "a2a.method.name"
"""The name of the A2A request method."""

A2A_PROTOCOL_VERSION: Final[str] = "a2a.protocol.version"
"""The version of the A2A protocol used."""

A2A_TASK_ID: Final[str] = "a2a.task.id"
"""The unique identifier of an A2A task."""

A2A_TASK_STATE: Final[str] = "a2a.task.state"
"""The state of an A2A task."""

A2A_TENANT: Final[str] = "a2a.tenant"
"""The opaque routing identifier of the target [A2A tenant](https://github.com/a2aproject/A2A/blob/main/docs/topics/multi-tenancy.md)."""

AWS_BEDROCK_GUARDRAIL_ID: Final[str] = "aws.bedrock.guardrail.id"
"""The unique identifier of the AWS Bedrock Guardrail. A [guardrail](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html) helps safeguard and prevent unwanted behavior from model responses or user messages."""

AWS_BEDROCK_KNOWLEDGE_BASE_ID: Final[str] = "aws.bedrock.knowledge_base.id"
"""The unique identifier of the AWS Bedrock Knowledge base. A [knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html) is a bank of information that can be queried by models to generate more relevant responses and augment prompts."""

GEN_AI_AGENT_DESCRIPTION: Final[str] = "gen_ai.agent.description"
"""Free-form description of the GenAI agent provided by the application."""

GEN_AI_AGENT_ID: Final[str] = "gen_ai.agent.id"
"""The unique and stable identifier of the GenAI hosted agent resource."""

GEN_AI_AGENT_NAME: Final[str] = "gen_ai.agent.name"
"""Human-readable name of the GenAI agent or workflow provided by the application."""

GEN_AI_AGENT_VERSION: Final[str] = "gen_ai.agent.version"
"""The version of the GenAI agent."""

GEN_AI_CONVERSATION_COMPACTED: Final[str] = "gen_ai.conversation.compacted"
"""Indicates whether the effective conversation context used for this operation is a compacted view of a prior conversation."""

GEN_AI_CONVERSATION_ID: Final[str] = "gen_ai.conversation.id"
"""The unique identifier for a conversation (session, thread), used to store and correlate messages within this conversation."""

GEN_AI_DATA_SOURCE_ID: Final[str] = "gen_ai.data_source.id"
"""The data source identifier."""

GEN_AI_EMBEDDINGS_DIMENSION_COUNT: Final[str] = (
    "gen_ai.embeddings.dimension.count"
)
"""The number of dimensions the resulting output embeddings should have."""

GEN_AI_EVALUATION_EXPLANATION: Final[str] = "gen_ai.evaluation.explanation"
"""A free-form explanation for the assigned score provided by the evaluator."""

GEN_AI_EVALUATION_NAME: Final[str] = "gen_ai.evaluation.name"
"""The name of the evaluation metric used for the GenAI response."""

GEN_AI_EVALUATION_SCORE_LABEL: Final[str] = "gen_ai.evaluation.score.label"
"""Human readable label for evaluation."""

GEN_AI_EVALUATION_SCORE_VALUE: Final[str] = "gen_ai.evaluation.score.value"
"""The evaluation score returned by the evaluator."""

GEN_AI_INPUT_MESSAGES: Final[str] = "gen_ai.input.messages"
"""The chat history provided to the model as an input."""

GEN_AI_INPUT_MESSAGES_REF: Final[str] = "gen_ai.input.messages_ref"
"""An absolute URI identifying the input messages in external storage."""

GEN_AI_MAIN_AGENT_DESCRIPTION: Final[str] = "gen_ai.main_agent.description"
"""The free-form description of the top-level Generative AI agent in the process."""

GEN_AI_MAIN_AGENT_ID: Final[str] = "gen_ai.main_agent.id"
"""The unique and stable identifier of the top-level Generative AI agent in the process"""

GEN_AI_MAIN_AGENT_NAME: Final[str] = "gen_ai.main_agent.name"
"""The human-readable name of the top-level Generative AI agent in the process."""

GEN_AI_MEMORY_QUERY_TEXT: Final[str] = "gen_ai.memory.query.text"
"""The search query used to retrieve memories."""

GEN_AI_MEMORY_RECORD_COUNT: Final[str] = "gen_ai.memory.record.count"
"""The number of memory records relevant to the operation."""

GEN_AI_MEMORY_RECORD_ID: Final[str] = "gen_ai.memory.record.id"
"""The unique identifier of the memory record."""

GEN_AI_MEMORY_RECORDS: Final[str] = "gen_ai.memory.records"
"""The memory records stored or retrieved in a memory operation."""

GEN_AI_MEMORY_STORE_ID: Final[str] = "gen_ai.memory.store.id"
"""The unique identifier of the memory store."""

GEN_AI_OPERATION_NAME: Final[str] = "gen_ai.operation.name"
"""The name of the operation being performed."""

GEN_AI_OUTPUT_MESSAGES: Final[str] = "gen_ai.output.messages"
"""Messages returned by the model where each message represents a specific model response (choice, candidate)."""

GEN_AI_OUTPUT_MESSAGES_REF: Final[str] = "gen_ai.output.messages_ref"
"""An absolute URI identifying the output messages in external storage."""

GEN_AI_OUTPUT_TYPE: Final[str] = "gen_ai.output.type"
"""Represents the content type requested by the client."""

GEN_AI_PROMPT_NAME: Final[str] = "gen_ai.prompt.name"
"""The name of the prompt that uniquely identifies it."""

GEN_AI_PROMPT_VARIABLES: Final[str] = "gen_ai.prompt.variables"
"""Variables passed to the prompt template."""

GEN_AI_PROMPT_VERSION: Final[str] = "gen_ai.prompt.version"
"""The version of the prompt template used."""

GEN_AI_PROVIDER_NAME: Final[str] = "gen_ai.provider.name"
"""The Generative AI provider as identified by the client or server instrumentation."""

GEN_AI_REALTIME_SESSION_ID: Final[str] = "gen_ai.realtime_session.id"
"""The unique identifier for a realtime, bidirectional streaming session."""

GEN_AI_REQUEST_CHOICE_COUNT: Final[str] = "gen_ai.request.choice.count"
"""The target number of candidate completions to return."""

GEN_AI_REQUEST_ENCODING_FORMATS: Final[str] = "gen_ai.request.encoding_formats"
"""The encoding formats requested in an embeddings operation, if specified."""

GEN_AI_REQUEST_FREQUENCY_PENALTY: Final[str] = (
    "gen_ai.request.frequency_penalty"
)
"""The frequency penalty setting for the GenAI request."""

GEN_AI_REQUEST_MAX_TOKENS: Final[str] = "gen_ai.request.max_tokens"
"""The maximum number of tokens the model generates for a request."""

GEN_AI_REQUEST_MODEL: Final[str] = "gen_ai.request.model"
"""The name of the GenAI model a request is being made to."""

GEN_AI_REQUEST_PRESENCE_PENALTY: Final[str] = "gen_ai.request.presence_penalty"
"""The presence penalty setting for the GenAI request."""

GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID: Final[str] = (
    "gen_ai.request.previous_response.id"
)
"""The unique identifier of a previous response or interaction used to provide context for the current operation."""

GEN_AI_REQUEST_REASONING_LEVEL: Final[str] = "gen_ai.request.reasoning.level"
"""The reasoning or thinking effort level requested for a GenAI model."""

GEN_AI_REQUEST_SEED: Final[str] = "gen_ai.request.seed"
"""Requests with same seed value more likely to return same result."""

GEN_AI_REQUEST_STOP_SEQUENCES: Final[str] = "gen_ai.request.stop_sequences"
"""List of sequences that the model will use to stop generating further tokens."""

GEN_AI_REQUEST_STREAM: Final[str] = "gen_ai.request.stream"
"""Indicates whether the GenAI request was made in streaming mode."""

GEN_AI_REQUEST_STREAM_CURSOR: Final[str] = "gen_ai.request.stream_cursor"
"""The cursor identifying the last streamed event already received, used to resume a streamed response from that position."""

GEN_AI_REQUEST_TEMPERATURE: Final[str] = "gen_ai.request.temperature"
"""The temperature setting for the GenAI request."""

GEN_AI_REQUEST_TOP_K: Final[str] = "gen_ai.request.top_k"
"""The top-K sampling setting for the GenAI request: restricts token generation at each step to the K most likely next tokens."""

GEN_AI_REQUEST_TOP_P: Final[str] = "gen_ai.request.top_p"
"""The top_p sampling setting for the GenAI request."""

GEN_AI_RESPONSE_FINISH_REASONS: Final[str] = "gen_ai.response.finish_reasons"
"""Array of reasons the model stopped generating tokens, corresponding to each generation received."""

GEN_AI_RESPONSE_ID: Final[str] = "gen_ai.response.id"
"""The unique identifier for the completion."""

GEN_AI_RESPONSE_MODEL: Final[str] = "gen_ai.response.model"
"""The name of the model that generated the response."""

GEN_AI_RESPONSE_STATUS: Final[str] = "gen_ai.response.status"
"""The lifecycle status of a generated response, as reported by the provider when the response is fetched or polled."""

GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK: Final[str] = (
    "gen_ai.response.time_to_first_chunk"
)
"""Time from the start of a logical inference operation to the first chunk in its streaming response, in seconds."""

GEN_AI_RETRIEVAL_DOCUMENTS: Final[str] = "gen_ai.retrieval.documents"
"""The documents retrieved."""

GEN_AI_RETRIEVAL_QUERY_TEXT: Final[str] = "gen_ai.retrieval.query.text"
"""The query text used for retrieval."""

GEN_AI_RETRIEVAL_TOP_K: Final[str] = "gen_ai.retrieval.top_k"
"""The maximum number of documents the retriever was asked to return for the query (also known as `k`, `limit`, or `max_num_results`)."""

GEN_AI_SKILL_DESCRIPTION: Final[str] = "gen_ai.skill.description"
"""The [description of the Agent Skill](https://agentskills.io/specification#skill-md-format)."""

GEN_AI_SKILL_NAME: Final[str] = "gen_ai.skill.name"
"""The name of the [Agent Skill](https://agentskills.io/specification#skill-md-format)."""

GEN_AI_SKILL_RESOURCE_NAME: Final[str] = "gen_ai.skill.resource.name"
"""The skill-relative name of the resource (script, reference, or asset) being accessed or executed."""

GEN_AI_SKILL_SOURCE_URI: Final[str] = "gen_ai.skill.source.uri"
"""The source URI for loading the skill."""

GEN_AI_SYSTEM_INSTRUCTIONS: Final[str] = "gen_ai.system_instructions"
"""The system message or instructions provided to the GenAI model separately from the chat history."""

GEN_AI_SYSTEM_INSTRUCTIONS_REF: Final[str] = "gen_ai.system_instructions_ref"
"""An absolute URI identifying the system instructions in external storage."""

GEN_AI_TOKEN_MODALITY: Final[str] = "gen_ai.token.modality"
"""The modality of the tokens being counted."""

GEN_AI_TOOL_CALL_ARGUMENTS: Final[str] = "gen_ai.tool.call.arguments"
"""Parameters passed to the tool call."""

GEN_AI_TOOL_CALL_ID: Final[str] = "gen_ai.tool.call.id"
"""The tool call identifier supplied by the model or provider."""

GEN_AI_TOOL_CALL_RESULT: Final[str] = "gen_ai.tool.call.result"
"""The result returned by the tool call (if any and if execution was successful)."""

GEN_AI_TOOL_DEFINITIONS: Final[str] = "gen_ai.tool.definitions"
"""The list of tool definitions available to the GenAI agent or model."""

GEN_AI_TOOL_DEFINITIONS_REF: Final[str] = "gen_ai.tool.definitions_ref"
"""An absolute URI identifying the tool definitions in external storage."""

GEN_AI_TOOL_DESCRIPTION: Final[str] = "gen_ai.tool.description"
"""The tool description."""

GEN_AI_TOOL_NAME: Final[str] = "gen_ai.tool.name"
"""Name of the tool utilized by the agent."""

GEN_AI_TOOL_TYPE: Final[str] = "gen_ai.tool.type"
"""Type of the tool utilized by the agent"""

GEN_AI_TRANSFER_MODE: Final[str] = "gen_ai.transfer.mode"
"""Describes how control passes to the transfer target."""

GEN_AI_TRANSFER_TARGET_NAME: Final[str] = "gen_ai.transfer.target.name"
"""The human-readable name of the agent targeted by the transfer."""

GEN_AI_USAGE_AUDIO_CACHE_READ_INPUT_TOKENS: Final[str] = (
    "gen_ai.usage.audio.cache_read.input_tokens"
)
"""The number of audio input tokens served from a provider-managed cache."""

GEN_AI_USAGE_AUDIO_INPUT_TOKENS: Final[str] = "gen_ai.usage.audio.input_tokens"
"""The number of audio input tokens."""

GEN_AI_USAGE_AUDIO_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.usage.audio.output_tokens"
)
"""The number of audio output tokens."""

GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: Final[str] = (
    "gen_ai.usage.cache_read.input_tokens"
)
"""The number of input tokens served from a provider-managed cache."""

GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: Final[str] = (
    "gen_ai.usage.cache_write.input_tokens"
)
"""The number of input tokens written to a provider-managed cache."""

GEN_AI_USAGE_IMAGE_CACHE_READ_INPUT_TOKENS: Final[str] = (
    "gen_ai.usage.image.cache_read.input_tokens"
)
"""The number of image input tokens served from a provider-managed cache."""

GEN_AI_USAGE_IMAGE_INPUT_TOKENS: Final[str] = "gen_ai.usage.image.input_tokens"
"""The number of image input tokens."""

GEN_AI_USAGE_IMAGE_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.usage.image.output_tokens"
)
"""The number of image output tokens."""

GEN_AI_USAGE_INPUT_TOKENS: Final[str] = "gen_ai.usage.input_tokens"
"""The total number of input (prompt) tokens across all modalities."""

GEN_AI_USAGE_OUTPUT_TOKENS: Final[str] = "gen_ai.usage.output_tokens"
"""The total number of output (completion) tokens across all modalities."""

GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: Final[str] = (
    "gen_ai.usage.reasoning.output_tokens"
)
"""The number of output tokens used for reasoning (e.g. chain-of-thought, extended thinking)."""

GEN_AI_USAGE_TEXT_CACHE_READ_INPUT_TOKENS: Final[str] = (
    "gen_ai.usage.text.cache_read.input_tokens"
)
"""The number of text input tokens served from a provider-managed cache."""

GEN_AI_USAGE_TEXT_INPUT_TOKENS: Final[str] = "gen_ai.usage.text.input_tokens"
"""The number of text input tokens."""

GEN_AI_USAGE_TEXT_OUTPUT_TOKENS: Final[str] = "gen_ai.usage.text.output_tokens"
"""The number of text output tokens."""

MCP_METHOD_NAME: Final[str] = "mcp.method.name"
"""The name of the request or notification method."""

MCP_PROTOCOL_VERSION: Final[str] = "mcp.protocol.version"
"""The [version](https://modelcontextprotocol.io/specification/versioning) of the Model Context Protocol used."""

MCP_RESOURCE_URI: Final[str] = "mcp.resource.uri"
"""The value of the resource uri."""

MCP_SESSION_ID: Final[str] = "mcp.session.id"
"""Identifies [MCP session](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#session-management)."""

OPENAI_API_TYPE: Final[str] = "openai.api.type"
"""The type of OpenAI API being used."""

OPENAI_REQUEST_SERVICE_TIER: Final[str] = "openai.request.service_tier"
"""The service tier requested. May be a specific tier, default, or auto."""

OPENAI_RESPONSE_SERVICE_TIER: Final[str] = "openai.response.service_tier"
"""The service tier used for the response."""

OPENAI_RESPONSE_SYSTEM_FINGERPRINT: Final[str] = (
    "openai.response.system_fingerprint"
)
"""A fingerprint to track any eventual change in the Generative AI environment."""


class A2aMethodNameValues(str, Enum):
    """Known values for `a2a.method.name`."""

    SEND_MESSAGE = "SendMessage"
    """Request to send a message to an agent and receive a non-streaming response."""
    SEND_STREAMING_MESSAGE = "SendStreamingMessage"
    """Request to send a message to an agent and receive a streaming response."""
    GET_TASK = "GetTask"
    """Request to get the current state of a task."""
    CANCEL_TASK = "CancelTask"
    """Request to cancel a task."""
    SUBSCRIBE_TO_TASK = "SubscribeToTask"
    """Request to subscribe to task updates."""
    LIST_TASKS = "ListTasks"
    """Request to list tasks."""
    CREATE_TASK_PUSH_NOTIFICATION_CONFIG = "CreateTaskPushNotificationConfig"
    """Request to create or update a task push notification configuration."""
    GET_TASK_PUSH_NOTIFICATION_CONFIG = "GetTaskPushNotificationConfig"
    """Request to get a task push notification configuration."""
    LIST_TASK_PUSH_NOTIFICATION_CONFIGS = "ListTaskPushNotificationConfigs"
    """Request to list task push notification configurations."""
    DELETE_TASK_PUSH_NOTIFICATION_CONFIG = "DeleteTaskPushNotificationConfig"
    """Request to delete a task push notification configuration."""
    GET_EXTENDED_AGENT_CARD = "GetExtendedAgentCard"
    """Request to get the extended agent card."""


class A2aTaskStateValues(str, Enum):
    """Known values for `a2a.task.state`."""

    TASK_STATE_SUBMITTED = "TASK_STATE_SUBMITTED"
    """The task has been submitted."""
    TASK_STATE_WORKING = "TASK_STATE_WORKING"
    """The task is being processed."""
    TASK_STATE_INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
    """The task requires additional input."""
    TASK_STATE_COMPLETED = "TASK_STATE_COMPLETED"
    """The task completed successfully."""
    TASK_STATE_CANCELED = "TASK_STATE_CANCELED"
    """The task was canceled."""
    TASK_STATE_FAILED = "TASK_STATE_FAILED"
    """The task failed."""
    TASK_STATE_REJECTED = "TASK_STATE_REJECTED"
    """The task was rejected."""
    TASK_STATE_AUTH_REQUIRED = "TASK_STATE_AUTH_REQUIRED"
    """The task requires authentication."""
    TASK_STATE_UNSPECIFIED = "TASK_STATE_UNSPECIFIED"
    """The task state is unspecified."""


class GenAiOperationNameValues(str, Enum):
    """Known values for `gen_ai.operation.name`."""

    CHAT = "chat"
    """Chat completion operation such as [OpenAI Chat API](https://platform.openai.com/docs/api-reference/chat)"""
    GENERATE_CONTENT = "generate_content"
    """Multimodal content generation operation such as [Gemini Generate Content](https://ai.google.dev/api/generate-content)"""
    REALTIME_INFERENCE = "realtime_inference"
    """Server-side model generation within a realtime, bidirectional streaming session such as [OpenAI Realtime](https://platform.openai.com/docs/guides/realtime) or [Gemini Live](https://ai.google.dev/gemini-api/docs/live)."""
    USER_SPEECH = "user_speech"
    """Describes the process of recording user speech input."""
    TEXT_COMPLETION = "text_completion"
    """Text completions operation such as [OpenAI Completions API (Legacy)](https://platform.openai.com/docs/api-reference/completions)"""
    EMBEDDINGS = "embeddings"
    """Embeddings operation such as [OpenAI Create embeddings API](https://platform.openai.com/docs/api-reference/embeddings/create)"""
    RETRIEVAL = "retrieval"
    """Execution of a retrieval pipeline that returns documents relevant to a query"""
    FETCH_RESPONSE = "fetch_response"
    """Fetch a previously generated model response by its identifier, without performing inference, such as [OpenAI Get a model response](https://platform.openai.com/docs/api-reference/responses/get)"""
    CREATE_AGENT = "create_agent"
    """Create GenAI agent"""
    INVOKE_AGENT = "invoke_agent"
    """Invoke GenAI agent"""
    EXECUTE_TOOL = "execute_tool"
    """Execute a tool"""
    INVOKE_WORKFLOW = "invoke_workflow"
    """Invoke GenAI workflow"""
    INVOKE_RUNNER = "invoke_runner"
    """Invoke a framework runner that is not itself an agent or a workflow"""
    PLAN = "plan"
    """Agent planning or task decomposition phase"""
    SEARCH_MEMORY = "search_memory"
    """Search/query memories from a memory store"""
    CREATE_MEMORY = "create_memory"
    """Create new memory records"""
    UPDATE_MEMORY = "update_memory"
    """Update existing memory records"""
    UPSERT_MEMORY = "upsert_memory"
    """Create or update memory records without the caller choosing which"""
    DELETE_MEMORY = "delete_memory"
    """Delete memory records"""
    CREATE_MEMORY_STORE = "create_memory_store"
    """Create or initialize a memory store"""
    DELETE_MEMORY_STORE = "delete_memory_store"
    """Delete or deprovision a memory store"""


class GenAiOutputTypeValues(str, Enum):
    """Known values for `gen_ai.output.type`."""

    TEXT = "text"
    """Plain text"""
    JSON = "json"
    """JSON object with known or unknown schema"""
    IMAGE = "image"
    """Image"""
    SPEECH = "speech"
    """Speech"""


class GenAiProviderNameValues(str, Enum):
    """Known values for `gen_ai.provider.name`."""

    OPENAI = "openai"
    """[OpenAI](https://openai.com/)"""
    GCP_GEN_AI = "gcp.gen_ai"
    """Any Google generative AI endpoint"""
    GCP_VERTEX_AI = "gcp.vertex_ai"
    """[Vertex AI](https://cloud.google.com/vertex-ai)"""
    GCP_GEMINI = "gcp.gemini"
    """[Gemini](https://cloud.google.com/products/gemini)"""
    ANTHROPIC = "anthropic"
    """[Anthropic](https://www.anthropic.com/)"""
    COHERE = "cohere"
    """[Cohere](https://cohere.com/)"""
    AZURE_AI_INFERENCE = "azure.ai.inference"
    """Azure AI Inference"""
    AZURE_AI_OPENAI = "azure.ai.openai"
    """[Azure OpenAI](https://learn.microsoft.com/en-us/azure/ai-services/openai/overview)"""
    IBM_WATSONX_AI = "ibm.watsonx.ai"
    """[IBM Watsonx AI](https://www.ibm.com/products/watsonx-ai)"""
    AWS_BEDROCK = "aws.bedrock"
    """[AWS Bedrock](https://aws.amazon.com/bedrock)"""
    PERPLEXITY = "perplexity"
    """[Perplexity](https://www.perplexity.ai/)"""
    X_AI = "x_ai"
    """[xAI](https://x.ai/)"""
    DEEPSEEK = "deepseek"
    """[DeepSeek](https://www.deepseek.com/)"""
    GROQ = "groq"
    """[Groq](https://groq.com/)"""
    MISTRAL = "mistral"
    """[Mistral](https://mistral.ai/)"""
    MOONSHOT_AI = "moonshot_ai"
    """[Moonshot AI](https://www.moonshot.ai/)"""
    OLLAMA = "ollama"
    """[Ollama](https://ollama.com/)"""


class GenAiResponseStatusValues(str, Enum):
    """Known values for `gen_ai.response.status`."""

    QUEUED = "queued"
    """The response has been accepted by the provider but generation has not started yet."""
    IN_PROGRESS = "in_progress"
    """The response is still being generated, for example a background or streamed response that has not finished."""
    COMPLETED = "completed"
    """The response finished generating successfully."""
    INCOMPLETE = "incomplete"
    """The response stopped before generation completed, for example because a token limit or content filter was reached."""
    FAILED = "failed"
    """The response generation failed with an error."""
    CANCELLED = "cancelled"
    """The response generation was cancelled before it completed."""


class GenAiTokenModalityValues(str, Enum):
    """Known values for `gen_ai.token.modality`."""

    TEXT = "text"
    """Text tokens."""
    IMAGE = "image"
    """Image tokens."""
    AUDIO = "audio"
    """Audio tokens."""
    UNKNOWN = "unknown"
    """The modality is not known."""


class GenAiTransferModeValues(str, Enum):
    """Known values for `gen_ai.transfer.mode`."""

    RETURN_TO_CALLER = "return_to_caller"
    """The initiator waits for the target to finish and then resumes execution."""
    PASS_CONTROL = "pass_control"
    """The initiator does not wait for the target to finish. The target takes control of the remaining work."""


class McpMethodNameValues(str, Enum):
    """Known values for `mcp.method.name`."""

    NOTIFICATIONS_CANCELLED = "notifications/cancelled"
    """Notification cancelling a previously-issued request."""
    INITIALIZE = "initialize"
    """Request to initialize the MCP client."""
    NOTIFICATIONS_INITIALIZED = "notifications/initialized"
    """Notification indicating that the MCP client has been initialized."""
    NOTIFICATIONS_PROGRESS = "notifications/progress"
    """Notification indicating the progress for a long-running operation."""
    PING = "ping"
    """Request to check that the other party is still alive."""
    RESOURCES_LIST = "resources/list"
    """Request to list resources available on server."""
    RESOURCES_TEMPLATES_LIST = "resources/templates/list"
    """Request to list resource templates available on server."""
    RESOURCES_READ = "resources/read"
    """Request to read a resource."""
    NOTIFICATIONS_RESOURCES_LIST_CHANGED = (
        "notifications/resources/list_changed"
    )
    """Notification indicating that the list of resources has changed."""
    RESOURCES_SUBSCRIBE = "resources/subscribe"
    """Request to subscribe to a resource."""
    RESOURCES_UNSUBSCRIBE = "resources/unsubscribe"
    """Request to unsubscribe from resource updates."""
    NOTIFICATIONS_RESOURCES_UPDATED = "notifications/resources/updated"
    """Notification indicating that a resource has been updated."""
    PROMPTS_LIST = "prompts/list"
    """Request to list prompts available on server."""
    PROMPTS_GET = "prompts/get"
    """Request to get a prompt."""
    NOTIFICATIONS_PROMPTS_LIST_CHANGED = "notifications/prompts/list_changed"
    """Notification indicating that the list of prompts has changed."""
    TOOLS_LIST = "tools/list"
    """Request to list tools available on server."""
    TOOLS_CALL = "tools/call"
    """Request to call a tool."""
    NOTIFICATIONS_TOOLS_LIST_CHANGED = "notifications/tools/list_changed"
    """Notification indicating that the list of tools has changed."""
    LOGGING_SET_LEVEL = "logging/setLevel"
    """Request to set the logging level."""
    NOTIFICATIONS_MESSAGE = "notifications/message"
    """Notification indicating that a message has been received."""
    SAMPLING_CREATE_MESSAGE = "sampling/createMessage"
    """Request to create a sampling message."""
    COMPLETION_COMPLETE = "completion/complete"
    """Request to complete a prompt."""
    ROOTS_LIST = "roots/list"
    """Request to list roots available on server."""
    NOTIFICATIONS_ROOTS_LIST_CHANGED = "notifications/roots/list_changed"
    """Notification indicating that the list of roots has changed."""
    ELICITATION_CREATE = "elicitation/create"
    """Request from the server to elicit additional information from the user via the client"""


class OpenaiApiTypeValues(str, Enum):
    """Known values for `openai.api.type`."""

    CHAT_COMPLETIONS = "chat_completions"
    """The OpenAI [Chat Completions API](https://developers.openai.com/api/reference/chat-completions/overview)."""
    RESPONSES = "responses"
    """The OpenAI [Responses API](https://developers.openai.com/api/reference/responses/overview)."""


class OpenaiRequestServiceTierValues(str, Enum):
    """Known values for `openai.request.service_tier`."""

    AUTO = "auto"
    """The system will utilize scale tier credits until they are exhausted."""
    DEFAULT = "default"
    """The system will utilize the default scale tier."""


__all__ = [
    "A2A_MESSAGE_ID",
    "A2A_MESSAGE_REFERENCE_TASK_IDS",
    "A2A_METHOD_NAME",
    "A2A_PROTOCOL_VERSION",
    "A2A_TASK_ID",
    "A2A_TASK_STATE",
    "A2A_TENANT",
    "AWS_BEDROCK_GUARDRAIL_ID",
    "AWS_BEDROCK_KNOWLEDGE_BASE_ID",
    "GEN_AI_AGENT_DESCRIPTION",
    "GEN_AI_AGENT_ID",
    "GEN_AI_AGENT_NAME",
    "GEN_AI_AGENT_VERSION",
    "GEN_AI_CONVERSATION_COMPACTED",
    "GEN_AI_CONVERSATION_ID",
    "GEN_AI_DATA_SOURCE_ID",
    "GEN_AI_EMBEDDINGS_DIMENSION_COUNT",
    "GEN_AI_EVALUATION_EXPLANATION",
    "GEN_AI_EVALUATION_NAME",
    "GEN_AI_EVALUATION_SCORE_LABEL",
    "GEN_AI_EVALUATION_SCORE_VALUE",
    "GEN_AI_INPUT_MESSAGES",
    "GEN_AI_INPUT_MESSAGES_REF",
    "GEN_AI_MAIN_AGENT_DESCRIPTION",
    "GEN_AI_MAIN_AGENT_ID",
    "GEN_AI_MAIN_AGENT_NAME",
    "GEN_AI_MEMORY_QUERY_TEXT",
    "GEN_AI_MEMORY_RECORDS",
    "GEN_AI_MEMORY_RECORD_COUNT",
    "GEN_AI_MEMORY_RECORD_ID",
    "GEN_AI_MEMORY_STORE_ID",
    "GEN_AI_OPERATION_NAME",
    "GEN_AI_OUTPUT_MESSAGES",
    "GEN_AI_OUTPUT_MESSAGES_REF",
    "GEN_AI_OUTPUT_TYPE",
    "GEN_AI_PROMPT_NAME",
    "GEN_AI_PROMPT_VARIABLES",
    "GEN_AI_PROMPT_VERSION",
    "GEN_AI_PROVIDER_NAME",
    "GEN_AI_REALTIME_SESSION_ID",
    "GEN_AI_REQUEST_CHOICE_COUNT",
    "GEN_AI_REQUEST_ENCODING_FORMATS",
    "GEN_AI_REQUEST_FREQUENCY_PENALTY",
    "GEN_AI_REQUEST_MAX_TOKENS",
    "GEN_AI_REQUEST_MODEL",
    "GEN_AI_REQUEST_PRESENCE_PENALTY",
    "GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID",
    "GEN_AI_REQUEST_REASONING_LEVEL",
    "GEN_AI_REQUEST_SEED",
    "GEN_AI_REQUEST_STOP_SEQUENCES",
    "GEN_AI_REQUEST_STREAM",
    "GEN_AI_REQUEST_STREAM_CURSOR",
    "GEN_AI_REQUEST_TEMPERATURE",
    "GEN_AI_REQUEST_TOP_K",
    "GEN_AI_REQUEST_TOP_P",
    "GEN_AI_RESPONSE_FINISH_REASONS",
    "GEN_AI_RESPONSE_ID",
    "GEN_AI_RESPONSE_MODEL",
    "GEN_AI_RESPONSE_STATUS",
    "GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK",
    "GEN_AI_RETRIEVAL_DOCUMENTS",
    "GEN_AI_RETRIEVAL_QUERY_TEXT",
    "GEN_AI_RETRIEVAL_TOP_K",
    "GEN_AI_SKILL_DESCRIPTION",
    "GEN_AI_SKILL_NAME",
    "GEN_AI_SKILL_RESOURCE_NAME",
    "GEN_AI_SKILL_SOURCE_URI",
    "GEN_AI_SYSTEM_INSTRUCTIONS",
    "GEN_AI_SYSTEM_INSTRUCTIONS_REF",
    "GEN_AI_TOKEN_MODALITY",
    "GEN_AI_TOOL_CALL_ARGUMENTS",
    "GEN_AI_TOOL_CALL_ID",
    "GEN_AI_TOOL_CALL_RESULT",
    "GEN_AI_TOOL_DEFINITIONS",
    "GEN_AI_TOOL_DEFINITIONS_REF",
    "GEN_AI_TOOL_DESCRIPTION",
    "GEN_AI_TOOL_NAME",
    "GEN_AI_TOOL_TYPE",
    "GEN_AI_TRANSFER_MODE",
    "GEN_AI_TRANSFER_TARGET_NAME",
    "GEN_AI_USAGE_AUDIO_CACHE_READ_INPUT_TOKENS",
    "GEN_AI_USAGE_AUDIO_INPUT_TOKENS",
    "GEN_AI_USAGE_AUDIO_OUTPUT_TOKENS",
    "GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS",
    "GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS",
    "GEN_AI_USAGE_IMAGE_CACHE_READ_INPUT_TOKENS",
    "GEN_AI_USAGE_IMAGE_INPUT_TOKENS",
    "GEN_AI_USAGE_IMAGE_OUTPUT_TOKENS",
    "GEN_AI_USAGE_INPUT_TOKENS",
    "GEN_AI_USAGE_OUTPUT_TOKENS",
    "GEN_AI_USAGE_REASONING_OUTPUT_TOKENS",
    "GEN_AI_USAGE_TEXT_CACHE_READ_INPUT_TOKENS",
    "GEN_AI_USAGE_TEXT_INPUT_TOKENS",
    "GEN_AI_USAGE_TEXT_OUTPUT_TOKENS",
    "MCP_METHOD_NAME",
    "MCP_PROTOCOL_VERSION",
    "MCP_RESOURCE_URI",
    "MCP_SESSION_ID",
    "OPENAI_API_TYPE",
    "OPENAI_REQUEST_SERVICE_TIER",
    "OPENAI_RESPONSE_SERVICE_TIER",
    "OPENAI_RESPONSE_SYSTEM_FINGERPRINT",
    "A2aMethodNameValues",
    "A2aTaskStateValues",
    "GenAiOperationNameValues",
    "GenAiOutputTypeValues",
    "GenAiProviderNameValues",
    "GenAiResponseStatusValues",
    "GenAiTokenModalityValues",
    "GenAiTransferModeValues",
    "McpMethodNameValues",
    "OpenaiApiTypeValues",
    "OpenaiRequestServiceTierValues",
]
