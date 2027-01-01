# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    Generation,
    GenerationChunk,
    LLMResult,
)

from opentelemetry.instrumentation.genai.langchain.agent_context import (
    claim_agent,
)
from opentelemetry.instrumentation.genai.langchain.invocation_manager import (
    _InvocationManager,
    _is_agent,
    _PromptContext,
)
from opentelemetry.instrumentation.genai.langchain.lifecycle import (
    ATTR_CHECKPOINT_ID,
    ATTR_CHECKPOINT_PARENT_ID,
    ATTR_PAUSE_ID,
    ATTR_RESUMED_FROM_ID,
    ATTR_RESUMED_FROM_TYPE,
    EVENT_AGENT_CHECKPOINTED,
    EVENT_AGENT_PAUSED,
    EVENT_AGENT_RESUMED,
    RESUMED_FROM_TYPE_CHECKPOINT,
)
from opentelemetry.instrumentation.genai.langchain.operation_mapping import (
    LANGGRAPH_IDENTIFIER,
    OperationName,
    classify_chain_run,
    resolve_agent_name,
)
from opentelemetry.instrumentation.genai.langchain.utils import (
    _ai_message_parts,
    _first_string,
    _message_name,
    _normalize_role,
    extract_token_details,
    extract_token_usage,
    is_stream_end_marker,
    make_input_message,
    make_last_output_message,
    modality_tokens,
    normalize_output_tokens,
    normalize_provider,
    prepare_tool_definitions,
    raw_usage_matches_message_usage,
    raw_vertex_thoughts_tokens,
    resolve_response_model_and_id,
    response_fields_from_generation,
    response_id_fallback_from_generation,
    to_input_messages,
)
from opentelemetry.semconv.attributes.error_attributes import ErrorTypeValues
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import (
    Error,
    InputMessage,
    OutputMessage,
    RetrievalDocument,
    Role,
    TextPart,
)
from opentelemetry.util.genai.utils import (
    object_to_any_value,
    tool_arguments_to_any_value,
)
from opentelemetry.util.types import AnyValue

SUPPORTED_RAPI_RESPONSE_HEADERS = ("x-ms-served-model",)

# Conversation identifier in precedence order.
CONVERSATION_ID_METADATA_KEYS = (
    "thread_id",
    "session_id",
    "conversation_id",
)

_PROMPT_TEMPLATE_TYPES = {"ChatPromptTemplate", "PromptTemplate"}


def _prompt_template_type(runnable: Mapping[str, Any]) -> str | None:
    runnable_id = runnable.get("id")
    if not isinstance(runnable_id, Sequence) or isinstance(runnable_id, str):
        return None
    runnable_id = cast(Sequence[str], runnable_id)
    template_type = runnable_id[-1] if runnable_id else None
    if not isinstance(template_type, str):
        return None
    return template_type if template_type in _PROMPT_TEMPLATE_TYPES else None


def _string_sequence(value: object) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [
        item for item in cast(Sequence[object], value) if isinstance(item, str)
    ]


def _extract_prompt_context(
    runnable: Mapping[str, Any],
    inputs: object,
    metadata: Mapping[str, Any] | None,
    *,
    capture_variables: bool = True,
) -> _PromptContext | None:
    template_type = _prompt_template_type(runnable)
    if template_type is None:
        return None

    raw_template_kwargs = runnable.get("kwargs")
    if not isinstance(raw_template_kwargs, Mapping):
        template_kwargs: Mapping[str, object] = {}
    else:
        template_kwargs = cast(Mapping[str, object], raw_template_kwargs)

    name = (metadata or {}).get("prompt_name")
    if not isinstance(name, str):
        name = template_kwargs.get("name")
    if not isinstance(name, str):
        runnable_name = runnable.get("name")
        name = (
            runnable_name
            if isinstance(runnable_name, str)
            and runnable_name not in _PROMPT_TEMPLATE_TYPES
            else None
        )

    if not capture_variables:
        return _PromptContext(name=name, variables={})

    required_variables = _string_sequence(
        template_kwargs.get("input_variables")
    )
    declared_variables = set(required_variables)
    declared_variables.update(
        _string_sequence(template_kwargs.get("optional_variables"))
    )

    partial_variables = template_kwargs.get("partial_variables")
    if isinstance(partial_variables, Mapping):
        partial_variables = cast(Mapping[object, object], partial_variables)
        declared_variables.update(
            key for key in partial_variables if isinstance(key, str)
        )

    if isinstance(inputs, Mapping):
        runtime_variables: Mapping[str, object] = cast(
            Mapping[str, object], inputs
        )
    elif len(required_variables) == 1:
        runtime_variables = {required_variables[0]: inputs}
    else:
        runtime_variables = {}

    effective_variables: dict[str, object] = {}
    for source in (partial_variables, runtime_variables):
        if not isinstance(source, Mapping):
            continue
        source = cast(Mapping[object, object], source)
        for key, value in source.items():
            if not isinstance(key, str) or key not in declared_variables:
                continue
            serialized_value = (
                cast(Mapping[str, object], value)
                if isinstance(value, Mapping)
                else None
            )
            if (
                source is partial_variables
                and serialized_value is not None
                and serialized_value.get("lc") == 1
                and serialized_value.get("type") == "not_implemented"
            ):
                continue
            effective_variables[key] = value

    return _PromptContext(name=name, variables=effective_variables)


def _service_tier(source: Mapping[str, Any] | None) -> str | None:
    tier = source.get("service_tier") if source else None
    return tier if isinstance(tier, str) and tier else None


def _request_service_tier(params: Mapping[str, Any]) -> str | None:
    # The OpenAI SDK merges extra_body over the request body, so it wins.
    extra_body = params.get("extra_body")
    if isinstance(extra_body, Mapping) and "service_tier" in extra_body:
        return _service_tier(cast(Mapping[str, Any], extra_body))
    if "service_tier" in params:
        return _service_tier(params)
    # langchain-anthropic keeps constructor model_kwargs nested, under
    # per-call parameters.
    model_kwargs = params.get("model_kwargs")
    if isinstance(model_kwargs, Mapping):
        return _service_tier(cast(Mapping[str, Any], model_kwargs))
    return None


def _response_service_tier(source: Mapping[str, Any] | None) -> str | None:
    if not source:
        return None
    if tier := _service_tier(source):
        return tier
    # Anthropic reports the tier inside usage.
    usage = source.get("usage")
    if isinstance(usage, Mapping):
        if tier := _service_tier(cast(Mapping[str, Any], usage)):
            return tier
    # Bedrock Converse keeps the raw response: {"serviceTier": {"type": ...}}.
    bedrock_tier = source.get("serviceTier")
    if isinstance(bedrock_tier, Mapping):
        tier = cast(Mapping[str, Any], bedrock_tier).get("type")
        if isinstance(tier, str) and tier:
            return tier
    return None


def _conversation_id(metadata: dict[str, Any] | None) -> str | None:
    """Return the conversation id from a run's own metadata."""
    if not metadata:
        return None
    for key in CONVERSATION_ID_METADATA_KEYS:
        conversation_id = metadata.get(key)
        if conversation_id:
            return str(conversation_id)
    return None


def _extract_document_score(doc: Any) -> float | int | None:
    """Extract relevance score polymorphically from a Document or Mapping.

    Retrieval scores are grounded in standard LangChain retrievers:
    - Direct knowledge base and vector retrievers (e.g. AmazonKnowledgeBasesRetriever,
      TavilySearchAPIRetriever) attach confidence/similarity scores to
      ``doc.metadata["score"]``.
    - Contextual compression retrievers wrapping rerankers (e.g. CohereRerank via
      ContextualCompressionRetriever) populate ``doc.metadata["relevance_score"]``.
    - Custom or duck-typed documents may provide a top-level ``score`` (or
      ``relevance_score``) attribute or key.

    Non-finite floats (NaN, +/-Inf) and boolean values are filtered out to ensure
    valid RFC 8259 JSON serialization in gen_ai.retrieval.documents.
    """
    score: Any = None
    if isinstance(doc, Mapping):
        doc_map = cast(Mapping[str, Any], doc)
        score = doc_map.get("score")
        if score is None:
            score = doc_map.get("relevance_score")
        if score is None:
            metadata = doc_map.get("metadata")
            if isinstance(metadata, Mapping):
                meta_map = cast(Mapping[str, Any], metadata)
                score = meta_map.get("score")
                if score is None:
                    score = meta_map.get("relevance_score")
            elif metadata is not None:
                score = getattr(metadata, "score", None)
                if score is None:
                    score = getattr(metadata, "relevance_score", None)
    else:
        score = getattr(doc, "score", None)
        if score is None:
            score = getattr(doc, "relevance_score", None)
        if score is None:
            metadata = getattr(doc, "metadata", None)
            if isinstance(metadata, Mapping):
                meta_map = cast(Mapping[str, Any], metadata)
                score = meta_map.get("score")
                if score is None:
                    score = meta_map.get("relevance_score")
            elif metadata is not None:
                score = getattr(metadata, "score", None)
                if score is None:
                    score = getattr(metadata, "relevance_score", None)

    if (
        score is not None
        and not isinstance(score, bool)
        and isinstance(score, (int, float))
    ):
        if isinstance(score, float) and not math.isfinite(score):
            return None
        return score

    return None


def _record_reported_token_usage(
    invocation: InferenceInvocation,
    response: LLMResult,
    generation_info: dict[str, Any] | None,
) -> None:
    if (
        invocation.input_tokens is not None
        or invocation.output_tokens is not None
    ):
        return
    llm_output = response.llm_output or {}
    for usage in (
        llm_output.get("token_usage"),
        llm_output.get("usage"),
        generation_info.get("usage_metadata")
        if generation_info is not None
        else None,
    ):
        if not isinstance(usage, Mapping):
            continue
        usage_map = cast(Mapping[str, AnyValue], usage)
        input_tokens, output_tokens = extract_token_usage(
            usage_map,
            provider=invocation.provider,
        )
        if input_tokens is not None or output_tokens is not None:
            invocation.input_tokens = input_tokens
            invocation.output_tokens = output_tokens
            _apply_token_details(invocation, usage_map)
            return


def _generation_response_fields(
    response: LLMResult,
) -> tuple[str | None, str | None]:
    generation_model: str | None = None
    generation_response_id: str | None = None
    generation_response_id_fallback: str | None = None
    for generations in response.generations:
        for generation in generations:
            gen_model, gen_response_id = response_fields_from_generation(
                generation
            )
            generation_model = generation_model or gen_model
            generation_response_id = generation_response_id or gen_response_id
            if (
                generation_response_id is None
                and generation_response_id_fallback is None
            ):
                generation_response_id_fallback = (
                    response_id_fallback_from_generation(generation)
                )
            if (
                generation_model is not None
                and generation_response_id is not None
            ):
                return generation_model, generation_response_id
    return (
        generation_model,
        generation_response_id
        if generation_response_id is not None
        else generation_response_id_fallback,
    )


def _record_inference_result(
    invocation: InferenceInvocation,
    response: LLMResult,
    output_messages: list[OutputMessage],
    finish_reasons: list[str],
    *,
    served_model: str | None,
    service_tier: str | None,
) -> None:
    invocation.output_messages = output_messages
    if finish_reasons:
        invocation.finish_reasons = finish_reasons

    generation_model, generation_response_id = _generation_response_fields(
        response
    )
    response_model, response_id = resolve_response_model_and_id(
        llm_output=response.llm_output,
        served_model=served_model,
        generation_model=generation_model,
        generation_response_id=generation_response_id,
    )
    if response_model is not None:
        invocation.response_model_name = response_model
    if response_id is not None:
        invocation.response_id = response_id
    if service_tier is not None:
        invocation.response_service_tier = service_tier

    _record_reported_token_usage(invocation, response, None)


def _document_to_retrieval_document(doc: object) -> RetrievalDocument:
    """Extract only the standard document ID and relevance score."""
    if isinstance(doc, Mapping):
        doc_map = cast(Mapping[str, object], doc)
        doc_id = doc_map.get("id")
    else:
        doc_id = getattr(doc, "id", None)

    return RetrievalDocument(
        id=doc_id if isinstance(doc_id, str) else None,
        score=_extract_document_score(doc),
    )


def _apply_token_details(
    llm_invocation: InferenceInvocation,
    usage_metadata: Mapping[str, AnyValue],
) -> dict[str, int]:
    """Apply cache, reasoning, and modality token breakdowns to an invocation."""
    token_details = extract_token_details(usage_metadata)
    llm_invocation.cache_write_input_tokens = token_details.get(
        "cache_write_input_tokens"
    )
    llm_invocation.cache_read_input_tokens = token_details.get(
        "cache_read_input_tokens"
    )
    llm_invocation.thinking_tokens = token_details.get("reasoning_tokens")
    llm_invocation.set_input_tokens(
        modality_tokens(usage_metadata, "input_token_details") or ()
    )
    llm_invocation.set_output_tokens(
        modality_tokens(usage_metadata, "output_token_details") or ()
    )
    return token_details


class OpenTelemetryLangChainCallbackHandler(BaseCallbackHandler):
    """
    A callback handler for LangChain that uses OpenTelemetry to create spans for LLM calls and chains, tools etc,. in future.
    """

    def __init__(
        self,
        telemetry_handler: TelemetryHandler,
        *,
        invocation_manager: _InvocationManager | None = None,
    ) -> None:
        super().__init__()
        self._enabled = True
        self._telemetry_handler = telemetry_handler
        self._invocation_manager = (
            invocation_manager
            if invocation_manager is not None
            else _InvocationManager()
        )

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if not self._enabled:
            return
        serialized = serialized or {}
        parent_agent_name, ancestor_agent_names = self._find_agent_context(
            parent_run_id
        )
        # A claimed announcement is proof this run is a create_agent root, which
        # the callback metadata alone cannot establish for a nested agent.
        agent_announcement = claim_agent()
        declared_agent_name = (
            agent_announcement.name if agent_announcement else None
        )
        operation = classify_chain_run(
            serialized,
            metadata,
            kwargs,
            parent_run_id,
            declared_agent_name,
            agent_announcement is not None,
            ancestor_agent_names,
        )
        parent_context = self._invocation_manager.get_parent_context(
            parent_run_id
        )
        conversation_id = _conversation_id(metadata)
        capture_content = self._telemetry_handler.should_capture_content()
        if operation == OperationName.INVOKE_WORKFLOW:
            workflow_name = kwargs.get("name") or serialized.get("name")
            # LangGraph names graphs compiled without a `name` "LangGraph".
            if workflow_name == LANGGRAPH_IDENTIFIER:
                workflow_name = None
            workflow_name_override = (
                metadata.get("workflow_name") if metadata else None
            )
            workflow = self._telemetry_handler.workflow(
                name=workflow_name_override or workflow_name,
                context=parent_context,
                conversation_id=conversation_id,
                _attach_to_context=False,
            )
            if capture_content:
                workflow.input_messages = make_input_message(inputs)
            self._invocation_manager.add_invocation_state(
                run_id, parent_run_id, workflow
            )
            self._bind_langgraph_thread(run_id, metadata)
        elif operation == OperationName.INVOKE_AGENT:
            # agent name passed by the user
            suggested_agent_name = resolve_agent_name(
                serialized,
                metadata,
                kwargs,
                declared_agent_name,
                ancestor_agent_names,
                agent_announcement is not None,
            )
            # find if there is an agent already
            if suggested_agent_name:
                suggested_agent_name_lower = suggested_agent_name.lower()
                parent_agent_name_lower = (
                    parent_agent_name.lower() if parent_agent_name else None
                )
                # An announced create_agent root always opens its own layer. For
                # non-announced runs, suppress a repeated metadata name matching the
                # enclosing agent - that repetition is inherited config, not a new agent.
                if (
                    agent_announcement is not None
                    or suggested_agent_name_lower != parent_agent_name_lower
                ):
                    agent = self._telemetry_handler.invoke_local_agent(
                        agent_name=suggested_agent_name,
                        context=parent_context,
                        conversation_id=conversation_id,
                        _attach_to_context=False,
                    )
                    if capture_content:
                        agent.input_messages = make_input_message(inputs)

                    if metadata:
                        agent.agent_description = metadata.get(
                            "agent_description"
                        )

                    self._invocation_manager.add_invocation_state(
                        run_id,
                        parent_run_id,
                        agent,
                        agent_name=suggested_agent_name,
                    )
                else:
                    # We create invoke_agent span for the initial chain for agent. All follow-up chains invoked for agent invocation will not create agent span.
                    self._invocation_manager.add_invocation_state(
                        run_id,
                        parent_run_id,
                        None,
                    )
            elif agent_announcement is not None:
                agent = self._telemetry_handler.invoke_local_agent(
                    agent_name=None,
                    context=parent_context,
                    conversation_id=conversation_id,
                    _attach_to_context=False,
                )
                if capture_content:
                    agent.input_messages = make_input_message(inputs)
                self._invocation_manager.add_invocation_state(
                    run_id, parent_run_id, agent
                )
            else:
                # No agent name could be resolved; still register the run_id so that
                # parent-child traversal through _find_agent_context is not broken for
                # any children of this node.
                self._invocation_manager.add_invocation_state(
                    run_id,
                    parent_run_id,
                    None,
                )
        else:
            # For unclassified chains, we still want to track them in the invocation manager to maintain the parent-child relationships, even though we won't create spans for them.
            self._invocation_manager.add_invocation_state(
                run_id,
                parent_run_id,
                None,
            )

        invocation = self._invocation_manager.get_invocation(run_id)
        # Only create_agent/create_react_agent graphs report every model and tool call
        # through callbacks; other agents may call models directly, so their counts are unknown.
        if agent_announcement is not None and isinstance(
            invocation, LocalAgentInvocation
        ):
            invocation.inference_calls = 0
            invocation.tool_calls = 0

        if prompt_context := _extract_prompt_context(
            serialized,
            inputs,
            metadata,
            capture_variables=capture_content,
        ):
            self._invocation_manager.set_prompt_context(run_id, prompt_context)

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._invocation_manager.unbind_thread(run_id)
        self._invocation_manager.publish_prompt_context(run_id)
        invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if invocation is None or not isinstance(
            invocation, (WorkflowInvocation, LocalAgentInvocation)
        ):
            # If the invocation does not exist, we cannot set attributes or end it
            self._invocation_manager.delete_invocation_state(run_id)
            return

        if self._telemetry_handler.should_capture_content():
            invocation.output_messages = make_last_output_message(outputs)

        invocation.stop()
        self._invocation_manager.delete_invocation_state(run_id)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._invocation_manager.unbind_thread(run_id)
        invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if invocation is None or not isinstance(
            invocation, (WorkflowInvocation, LocalAgentInvocation)
        ):
            # If the invocation does not exist, we cannot set attributes or end it
            self._invocation_manager.delete_invocation_state(run_id)
            return

        invocation.fail(error)
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self._enabled:
            return
        llm_invocation = self._start_inference(
            serialized,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
            kwargs=kwargs,
        )

        # ``messages`` from on_chat_model_start is ``list[list[BaseMessage]]``
        # (one inner list per generation request). Flatten and let
        # :func:`to_input_messages` produce spec-conformant ``InputMessage`` s
        # with proper roles, tool-call requests, tool results, and reasoning.
        flattened: list[BaseMessage] = [msg for sub in messages for msg in sub]
        input_messages: list[InputMessage] = []
        if self._telemetry_handler.should_capture_content():
            input_messages = to_input_messages(flattened)
        llm_invocation.input_messages = input_messages

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self._enabled:
            return
        llm_invocation = self._start_inference(
            serialized,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
            kwargs=kwargs,
            operation_name=OperationName.TEXT_COMPLETION,
        )

        input_messages: list[InputMessage] = []
        if self._telemetry_handler.should_capture_content():
            input_messages = [
                InputMessage(
                    role=Role.USER.value, parts=[TextPart(content=prompt)]
                )
                for prompt in prompts
            ]
        llm_invocation.input_messages = input_messages

    def _start_inference(
        self,
        serialized: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
        operation_name: str | None = None,
    ) -> InferenceInvocation:
        if "invocation_params" in kwargs:
            params = (
                kwargs["invocation_params"].get("params")
                or kwargs["invocation_params"]
            )
        else:
            params = kwargs

        # Resolve request_model from common provider-specific keys.
        request_model: str | None = None
        for model_tag in (
            "model_name",  # ChatOpenAI / ChatAnthropic
            "model_id",  # ChatBedrock
            "model",  # ChatGoogleGenerativeAI / ChatVertexAI / ChatGroq / ChatMistralAI / ChatCohere / ChatOllama / ChatDeepSeek / ChatXAI
        ):
            if (model := (params or {}).get(model_tag)) is not None:
                request_model = str(model)
                break
            if (model := (metadata or {}).get(model_tag)) is not None:
                request_model = str(model)
                break

        if request_model is None and metadata:
            if model := metadata.get("ls_model_name"):
                request_model = str(model)

        if request_model is not None:
            request_model = request_model.removeprefix("models/")

        # Initialize variables with default values to avoid "possibly unbound" errors
        request_choice_count = None
        top_k = None
        top_p = None
        frequency_penalty = None
        presence_penalty = None
        stop_sequences = None
        seed = None
        temperature = None
        max_tokens = None
        request_service_tier = None

        if params is not None:
            request_choice_count = params.get("n")
            top_k = params.get("top_k")
            top_p = params.get("top_p")
            frequency_penalty = params.get("frequency_penalty")
            presence_penalty = params.get("presence_penalty")
            stop_sequences = params.get("stop")
            if stop_sequences is None:
                stop_sequences = params.get("stop_sequences")
            if stop_sequences is None:
                serialized_kwargs: dict[str, Any] = (
                    serialized.get("kwargs") or {}
                )
                stop_sequences = serialized_kwargs.get("stop_sequences")
            if isinstance(stop_sequences, str):
                stop_sequences = [stop_sequences]
            seed = params.get("seed")
            request_service_tier = _request_service_tier(params)
            temperature = params.get("temperature")
            max_tokens = params.get("max_completion_tokens")
            if max_tokens is None:
                max_tokens = params.get("max_tokens")
            if max_tokens is None:
                max_tokens = params.get("max_output_tokens")

        provider = normalize_provider(metadata) or "unknown"
        if metadata is not None:
            # Override with ChatBedrock values if present
            if "ls_temperature" in metadata:
                temperature = metadata.get("ls_temperature")
            if "ls_max_tokens" in metadata:
                max_tokens = metadata.get("ls_max_tokens")

        parent_context = self._invocation_manager.get_parent_context(
            parent_run_id
        )
        prompt_context = self._invocation_manager.consume_prompt_context(
            parent_run_id
        )
        llm_invocation = self._telemetry_handler.inference(
            provider,
            request_model=request_model,
            operation_name=operation_name,
            context=parent_context,
            conversation_id=_conversation_id(metadata),
            _attach_to_context=False,
        )
        if prompt_context is not None:
            llm_invocation.prompt_name = prompt_context.name
            llm_invocation.prompt_variables = prompt_context.variables
        llm_invocation.top_p = top_p
        llm_invocation.top_k = top_k
        llm_invocation.request_choice_count = request_choice_count
        llm_invocation.frequency_penalty = frequency_penalty
        llm_invocation.presence_penalty = presence_penalty
        llm_invocation.stop_sequences = stop_sequences
        llm_invocation.seed = seed
        llm_invocation.request_service_tier = request_service_tier
        llm_invocation.temperature = temperature
        llm_invocation.max_tokens = max_tokens
        if params is not None:
            tools = params.get("tools") or params.get("functions")
            if tools:
                tool_definitions = prepare_tool_definitions(tools)
                llm_invocation.tool_definitions = tool_definitions
        self._invocation_manager.add_invocation_state(
            run_id=run_id,
            parent_run_id=parent_run_id,
            invocation=llm_invocation,
        )
        self._invocation_manager.record_agent_call(parent_run_id)
        return llm_invocation

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if is_stream_end_marker(token, chunk):
            return

        llm_invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if not isinstance(llm_invocation, InferenceInvocation):
            return

        llm_invocation.record_stream_chunk()

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        llm_invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if llm_invocation is None or not isinstance(
            llm_invocation,
            InferenceInvocation,
        ):
            # If the invocation does not exist, we cannot set attributes or end it
            return

        if any(
            not isinstance(generation, ChatGeneration)
            for generations in response.generations
            for generation in generations
        ):
            self._record_text_completion(llm_invocation, response)
        else:
            self._record_response(llm_invocation, response)
        llm_invocation.stop()
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    def _record_response(
        self,
        llm_invocation: InferenceInvocation,
        response: LLMResult,
        missing_finish_reason: str = "error",
    ) -> None:
        output_messages: list[OutputMessage] = []
        finish_reasons: list[str] = []
        served_model: str | None = None
        response_service_tier = _response_service_tier(response.llm_output)
        for generation in getattr(response, "generations", []):
            for chat_generation in generation:
                message = chat_generation.message
                if message is None:
                    continue

                # Resolve finish_reason from generation_info or response
                # metadata. Modern langchain-aws (>= 0.2) emits ``stop_reason``
                # (snake_case); older versions used ``stopReason``.
                finish_reason: str | None = None
                generation_info = getattr(
                    chat_generation, "generation_info", None
                )
                if generation_info is not None:
                    # ChatOllama spells its stop reason `done_reason`;
                    # fall back to it so a successful run is not later
                    # recorded as `"error"`.
                    finish_reason = generation_info.get(
                        "finish_reason"
                    ) or generation_info.get("done_reason")
                if response_service_tier is None:
                    response_service_tier = _response_service_tier(
                        generation_info
                    ) or _response_service_tier(message.response_metadata)

                if chat_generation.message:
                    # Responses API (RAPI) may include the served model in the
                    # response headers, which accurately returns the served
                    # model name for the request.
                    if (
                        served_model is None
                        and chat_generation.message.response_metadata
                    ):
                        headers = (
                            chat_generation.message.response_metadata.get(
                                "headers"
                            )
                        )
                        if isinstance(headers, Mapping):
                            headers_map = cast(Mapping[Any, Any], headers)
                            for name, value in headers_map.items():
                                if (
                                    isinstance(name, str)
                                    and name.lower()
                                    in SUPPORTED_RAPI_RESPONSE_HEADERS
                                    and isinstance(value, str)
                                    and value.strip()
                                ):
                                    served_model = str(value)
                                    break

                    # Get finish reason if not found in generation_info above
                    if (
                        not finish_reason
                        and chat_generation.message.response_metadata
                    ):
                        finish_reason = (
                            chat_generation.message.response_metadata.get(
                                "finish_reason"
                            )
                            or chat_generation.message.response_metadata.get(
                                "stopReason"
                            )
                            or chat_generation.message.response_metadata.get(
                                "stop_reason"
                            )
                            or chat_generation.message.response_metadata.get(
                                "done_reason"
                            )
                        )
                    finish_reason = finish_reason or missing_finish_reason

                    name_str = _message_name(chat_generation.message)

                    # Build parts via ``_ai_message_parts`` so text, reasoning
                    # and tool calls are all preserved. Only decode content when
                    # capture is enabled; finish reason, usage, model and id are
                    # collected unconditionally below.
                    if self._telemetry_handler.should_capture_content():
                        message_parts = _ai_message_parts(
                            chat_generation.message
                        )
                        # Skip empty messages, consistent with
                        # ``to_output_messages``.
                        if message_parts:
                            output_message = OutputMessage(
                                role=_normalize_role(chat_generation.message)
                                or Role.ASSISTANT.value,
                                parts=message_parts,
                                finish_reason=finish_reason,
                                name=name_str,
                            )
                            output_messages.append(output_message)
                    finish_reasons.append(finish_reason)

                    # Get token usage if available
                    if chat_generation.message.usage_metadata:
                        usage_metadata = chat_generation.message.usage_metadata
                        input_tokens = usage_metadata.get("input_tokens", 0)
                        if not isinstance(input_tokens, int) or isinstance(
                            input_tokens, bool
                        ):
                            input_tokens = 0
                        llm_invocation.input_tokens = input_tokens

                        output_tokens = usage_metadata.get("output_tokens", 0)
                        if not isinstance(output_tokens, int) or isinstance(
                            output_tokens, bool
                        ):
                            output_tokens = 0

                        # Cache, reasoning, and modality token break-downs
                        token_details = _apply_token_details(
                            llm_invocation,
                            cast(Mapping[str, Any], usage_metadata),
                        )

                        raw_usage = (
                            generation_info.get("usage_metadata")
                            if generation_info is not None
                            else None
                        )
                        raw_usage_map = (
                            cast(Mapping[str, AnyValue], raw_usage)
                            if isinstance(raw_usage, Mapping)
                            else None
                        )
                        if (
                            raw_usage_map is not None
                            and not raw_usage_matches_message_usage(
                                usage_metadata,
                                raw_usage_map,
                                input_tokens,
                                output_tokens,
                            )
                        ):
                            raw_usage_map = None
                        llm_invocation.output_tokens = normalize_output_tokens(
                            output_tokens,
                            token_details.get("reasoning_tokens"),
                            raw_usage_map,
                            provider=llm_invocation.provider,
                        )
                        if (
                            llm_invocation.thinking_tokens is None
                            and raw_usage_map is not None
                        ):
                            llm_invocation.thinking_tokens = (
                                raw_vertex_thoughts_tokens(
                                    raw_usage_map,
                                    provider=llm_invocation.provider,
                                )
                            )
                    else:
                        _record_reported_token_usage(
                            llm_invocation, response, generation_info
                        )

        _record_inference_result(
            llm_invocation,
            response,
            output_messages,
            finish_reasons,
            served_model=served_model,
            service_tier=response_service_tier,
        )

    def _record_text_completion(
        self, invocation: InferenceInvocation, response: LLMResult
    ) -> None:
        capture_content = self._telemetry_handler.should_capture_content()
        output_messages: list[OutputMessage] = []
        finish_reasons: list[str] = []
        generation_count = 0
        for generations in response.generations:
            for generation in generations:
                generation_count += 1
                generation_info = generation.generation_info
                if generation_info is not None:
                    # Some LLMs (e.g. OllamaLLM) put the configured stop list
                    # in ``finish_reason`` and the actual reason in
                    # ``done_reason``.
                    finish_reason = _first_string(
                        generation_info.get("finish_reason"),
                        generation_info.get("done_reason"),
                    )
                    if finish_reason is not None:
                        finish_reasons.append(finish_reason)

                if capture_content and generation.text:
                    output_messages.append(
                        OutputMessage(
                            role=Role.ASSISTANT.value,
                            parts=[TextPart(content=generation.text)],
                        )
                    )

                _record_reported_token_usage(
                    invocation, response, generation_info
                )

        # A partial list would misalign reasons with their generations.
        if len(finish_reasons) != generation_count:
            finish_reasons = []
        _record_inference_result(
            invocation,
            response,
            output_messages,
            finish_reasons,
            served_model=None,
            service_tier=None,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        llm_invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if llm_invocation is None or not isinstance(
            llm_invocation,
            InferenceInvocation,
        ):
            # If the invocation does not exist, we cannot set attributes or end it
            return

        # langchain-core passes the partial result of a failed or closed stream
        # as chunks. Plain generations only carry the error's HTTP metadata.
        response = kwargs.get("response")
        if isinstance(response, LLMResult):
            streamed: list[list[Generation]] = [
                [g for g in gens if isinstance(g, ChatGenerationChunk)]
                for gens in response.generations
            ]
            if streamed := [gens for gens in streamed if gens]:
                self._record_response(
                    llm_invocation,
                    LLMResult(generations=streamed),
                    # The caller closed the stream before it finished.
                    missing_finish_reason="interrupted"
                    if isinstance(error, GeneratorExit)
                    else "error",
                )
        # LangChain reports a stream closed by the caller as an error.
        if isinstance(error, GeneratorExit):
            llm_invocation.stop()
        else:
            llm_invocation.fail(error)
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self._enabled:
            return
        self._invocation_manager.record_agent_call(
            parent_run_id, tool_call=True
        )
        name = "unknown"
        description = None
        if serialized is not None:
            name = serialized.get("name") or "unknown"
            description = serialized.get("description")

        agent_name, _ = self._find_agent_context(parent_run_id)
        parent_context = self._invocation_manager.get_parent_context(
            parent_run_id
        )

        tool_invocation = self._telemetry_handler.tool(
            name=name,
            tool_type="function",
            agent_name=agent_name,
            context=parent_context,
            _attach_to_context=False,
            conversation_id=_conversation_id(metadata),
        )
        tool_invocation.tool_description = description
        if tool_invocation.should_capture_content:
            tool_invocation.arguments = tool_arguments_to_any_value(
                inputs if inputs is not None else input_str
            )
        tool_call_id = kwargs.get("tool_call_id")
        if tool_call_id:
            tool_invocation.tool_call_id = tool_call_id
        self._invocation_manager.add_invocation_state(
            run_id, parent_run_id, tool_invocation
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **_kwargs: Any,
    ) -> None:
        tool_invocation = self._invocation_manager.get_invocation(run_id)
        if not isinstance(tool_invocation, ToolInvocation):
            return
        end_tool_call_id = getattr(output, "tool_call_id", None)
        if end_tool_call_id and not tool_invocation.tool_call_id:
            tool_invocation.tool_call_id = end_tool_call_id
        if tool_invocation.should_capture_content:
            tool_invocation.tool_result = object_to_any_value(
                getattr(output, "content", output)
            )
        if isinstance(output, ToolMessage) and output.status == "error":
            # ToolMessage carries no structured error code; keep message=None
            # so tool result content is not leaked when content capture is off.
            tool_invocation.fail(
                Error(type=ErrorTypeValues.OTHER.value, message=None)
            )
        else:
            tool_invocation.stop()
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **_: Any,
    ) -> None:
        tool_invocation = self._invocation_manager.get_invocation(run_id)
        if not isinstance(tool_invocation, ToolInvocation):
            return
        tool_invocation.fail(error)
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if not self._enabled:
            return
        meta = metadata or {}
        request_model = meta.get("ls_embedding_model") or None
        parent_context = self._invocation_manager.get_parent_context(
            parent_run_id
        )
        retrieval = self._telemetry_handler.retrieval(
            request_model=request_model,
            context=parent_context,
            _attach_to_context=False,
        )
        retrieval.query_text = query
        self._invocation_manager.add_invocation_state(
            run_id, parent_run_id, retrieval
        )

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if invocation is None or not isinstance(
            invocation, RetrievalInvocation
        ):
            self._invocation_manager.delete_invocation_state(run_id)
            return

        if self._telemetry_handler.should_capture_content():
            invocation.documents = [
                _document_to_retrieval_document(doc) for doc in documents
            ]
        invocation.stop()
        self._invocation_manager.delete_invocation_state(run_id)

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        invocation = self._invocation_manager.get_invocation(run_id=run_id)
        if invocation is None or not isinstance(
            invocation, RetrievalInvocation
        ):
            self._invocation_manager.delete_invocation_state(run_id)
            return

        invocation.fail(error)
        self._invocation_manager.delete_invocation_state(run_id=run_id)

    # ------------------------------------------------------------------
    # LangGraph durable-execution lifecycle.
    #
    # LangGraph dispatches ``on_interrupt``/``on_resume`` to the handlers in the
    # run's callback manager (see ``langgraph.callbacks``), so this handler
    # receives them through the callback manager it is already injected into.
    # The events are typed dataclasses in LangGraph, but they are read
    # structurally here so the instrumentation keeps no LangGraph import.
    # ------------------------------------------------------------------

    def on_interrupt(self, event: Any) -> None:
        """Emit one paused event per interrupt that suspended the graph."""
        workflow = self._find_nearest_workflow(getattr(event, "run_id", None))
        if workflow is None:
            return

        checkpoint_id = getattr(event, "checkpoint_id", None)
        for pause in getattr(event, "interrupts", ()) or ():
            pause_id = getattr(pause, "id", None)
            if not pause_id:
                continue
            attributes: dict[str, str] = {ATTR_PAUSE_ID: str(pause_id)}
            # ``gen_ai.agent.pause.reason`` is deliberately absent: LangGraph's
            # ``interrupt(value)`` carries an opaque application payload and
            # nothing that says who or what is expected to resolve the pause.
            if checkpoint_id:
                attributes[ATTR_CHECKPOINT_ID] = str(checkpoint_id)
            workflow.emit_event(
                EVENT_AGENT_PAUSED,
                attributes,
                body="Agent execution paused",
            )

    def on_resume(self, event: Any) -> None:
        """Emit a resumed event for a graph continuing from a checkpoint."""
        workflow = self._find_nearest_workflow(getattr(event, "run_id", None))
        checkpoint_id = getattr(event, "checkpoint_id", None)
        if workflow is None or not checkpoint_id:
            return

        workflow.emit_event(
            EVENT_AGENT_RESUMED,
            {
                ATTR_RESUMED_FROM_TYPE: RESUMED_FROM_TYPE_CHECKPOINT,
                ATTR_RESUMED_FROM_ID: str(checkpoint_id),
            },
            body="Agent execution resumed",
        )

    def checkpoint_written(
        self,
        thread_id: str,
        checkpoint_id: str,
        namespace: str = "",
        parent_checkpoint_id: str | None = None,
    ) -> None:
        """Emit a checkpointed event for one persisted checkpoint.

        Called by the wrapped checkpointer, which has no callback run id, so
        the live graph run is resolved through the LangGraph thread id and the
        checkpoint namespace the write was made under.
        """
        workflow = self._invocation_manager.get_thread_invocation(
            thread_id, namespace
        )
        if not isinstance(workflow, WorkflowInvocation):
            return

        attributes: dict[str, str] = {ATTR_CHECKPOINT_ID: checkpoint_id}
        if parent_checkpoint_id is not None:
            attributes[ATTR_CHECKPOINT_PARENT_ID] = parent_checkpoint_id
        workflow.emit_event(
            EVENT_AGENT_CHECKPOINTED,
            attributes,
            body="Agent execution checkpointed",
        )

    def _bind_langgraph_thread(
        self, run_id: UUID, metadata: dict[str, Any] | None
    ) -> None:
        if not metadata or metadata.get("ls_integration") != "langgraph":
            return
        thread_id = metadata.get("thread_id")
        if not thread_id:
            return
        # A top level graph run has no ``langgraph_checkpoint_ns`` and writes
        # its checkpoints under the root namespace. A nested graph run carries
        # the namespace its own checkpoints are written under.
        namespace = metadata.get("langgraph_checkpoint_ns") or ""
        self._invocation_manager.bind_thread(
            str(thread_id), run_id, str(namespace)
        )

    def _find_agent_context(
        self, run_id: UUID | None
    ) -> tuple[str | None, set[str]]:
        current = run_id
        visited: set[UUID] = set()
        nearest_agent_name: str | None = None
        found_nearest_agent = False
        ancestor_agent_names: set[str] = set()
        while current is not None and current not in visited:
            visited.add(current)
            entity = self._invocation_manager.get_invocation(current)
            if _is_agent(entity):
                agent_name = self._invocation_manager.get_agent_name(current)
                if not found_nearest_agent:
                    nearest_agent_name = agent_name
                    found_nearest_agent = True
                if agent_name:
                    ancestor_agent_names.add(agent_name.lower())
            current = self._invocation_manager.get_parent_run_id(current)
        return nearest_agent_name, ancestor_agent_names

    def _find_nearest_workflow(
        self, run_id: UUID | None
    ) -> WorkflowInvocation | None:
        current = run_id
        visited: set[UUID] = set()
        while current is not None and current not in visited:
            visited.add(current)
            entity = self._invocation_manager.get_invocation(current)
            if isinstance(entity, WorkflowInvocation):
                return entity
            current = self._invocation_manager.get_parent_run_id(current)
        return None
