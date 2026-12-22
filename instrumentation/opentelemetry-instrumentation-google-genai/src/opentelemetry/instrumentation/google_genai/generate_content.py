# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import json
import logging
import os
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
)
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, cast

from google.genai.models import AsyncModels, Models
from google.genai.models import t as transformers
from google.genai.types import (
    Candidate,
    Content,
    ContentListUnion,
    ContentListUnionDict,
    GenerateContentConfig,
    GenerateContentConfigOrDict,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    HttpOptions,
    ModalityTokenCount,
    Tool,
    ToolUnionDict,
    TrafficType,
)
from wrapt import wrap_function_wrapper

from opentelemetry import context as context_api
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
)
from opentelemetry.util.genai.stream import (
    AsyncStreamWrapper,
    SyncStreamWrapper,
)
from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    GenericToolDefinition,
    InputMessage,
    ModalityTokens,
    ToolDefinition,
)
from opentelemetry.util.types import AttributeValue

from ._error_type import resolve_error_type
from .allowlist_util import AllowList
from .client_info import get_client_info as _get_client_info
from .custom_semconv import GCP_GENAI_OPERATION_CONFIG
from .dict_util import flatten_dict
from .message import (
    to_input_messages,
    to_output_messages,
    to_system_instructions,
)
from .tool_call_wrapper import ToolStartHook, wrapped_tool

_logger = logging.getLogger(__name__)


def _normalize_to_list_if_tuple(value: Any) -> Any:
    # Match the Google GenAI SDK Pydantic model's sequence coercion.
    # The SDK automatically coerces tuples to lists during model instantiation,
    # but `transformers.t_contents` bypasses this and fails on tuples.
    # Normalizing defensively prevents `ValueError` cascades for valid tuple inputs.
    if isinstance(value, tuple):
        return list(value)
    return value


_is_mcp_imported = False
McpClientSession = McpTool = None
try:
    from mcp import ClientSession as McpClientSession
    from mcp import Tool as McpTool

    _is_mcp_imported = True
except ImportError:
    pass

GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY = context_api.create_key(
    "generate_content_extra_attributes_context_key"
)

_SYNC_MODEL_CALL_METHOD = (
    "_generate_content_with_continuation"
    if hasattr(Models, "_generate_content_with_continuation")
    else "_generate_content"
)
_SYNC_STREAM_MODEL_CALL_METHOD = (
    "_generate_content_stream_with_continuation"
    if hasattr(Models, "_generate_content_stream_with_continuation")
    else "_generate_content_stream"
)
_ASYNC_MODEL_CALL_METHOD = (
    "_generate_content_with_continuation"
    if hasattr(AsyncModels, "_generate_content_with_continuation")
    else "_generate_content"
)
_ASYNC_STREAM_MODEL_CALL_METHOD = (
    "_generate_content_stream_with_continuation"
    if hasattr(AsyncModels, "_generate_content_stream_with_continuation")
    else "_generate_content_stream"
)
_ASYNC_STREAM_INNER_IS_COROUTINE = inspect.iscoroutinefunction(
    getattr(AsyncModels, _ASYNC_STREAM_MODEL_CALL_METHOD)
)
_INNER_METHODS: tuple[tuple[type[Models | AsyncModels], str], ...] = (
    (Models, _SYNC_MODEL_CALL_METHOD),
    (Models, _SYNC_STREAM_MODEL_CALL_METHOD),
    (AsyncModels, _ASYNC_MODEL_CALL_METHOD),
    (AsyncModels, _ASYNC_STREAM_MODEL_CALL_METHOD),
)

_CONFIG_HAS_SERVICE_TIER = "service_tier" in GenerateContentConfig.model_fields
_USAGE_HAS_SERVICE_TIER = (
    "service_tier" in GenerateContentResponseUsageMetadata.model_fields
)
_SERVICE_TIER_HEADER = "x-gemini-service-tier"


class _MethodsSnapshot:
    def __init__(self) -> None:
        self._original_generate_content = Models.generate_content
        self._original_generate_content_code = Models.generate_content.__code__
        self._original_generate_content_stream = Models.generate_content_stream
        self._original_generate_content_stream_code = (
            Models.generate_content_stream.__code__
        )
        self._original_async_generate_content = AsyncModels.generate_content
        self._original_async_generate_content_code = (
            AsyncModels.generate_content.__code__
        )
        self._original_async_generate_content_stream = (
            AsyncModels.generate_content_stream
        )
        self._original_async_generate_content_stream_code = (
            AsyncModels.generate_content_stream.__code__
        )
        self._inner_methods = [
            (owner, name, getattr(owner, name))
            for owner, name in _INNER_METHODS
        ]

    @property
    def generate_content(self):
        return self._original_generate_content

    @property
    def generate_content_stream(self):
        return self._original_generate_content_stream

    @property
    def async_generate_content(self):
        return self._original_async_generate_content

    @property
    def async_generate_content_stream(self):
        return self._original_async_generate_content_stream

    def restore(self) -> None:
        self._original_generate_content.__code__ = (
            self._original_generate_content_code
        )
        self._original_generate_content_stream.__code__ = (
            self._original_generate_content_stream_code
        )
        self._original_async_generate_content.__code__ = (
            self._original_async_generate_content_code
        )
        self._original_async_generate_content_stream.__code__ = (
            self._original_async_generate_content_stream_code
        )

        Models.generate_content = self._original_generate_content
        Models.generate_content_stream = self._original_generate_content_stream
        AsyncModels.generate_content = self._original_async_generate_content
        AsyncModels.generate_content_stream = (
            self._original_async_generate_content_stream
        )
        for owner, name, original in self._inner_methods:
            setattr(owner, name, original)


# Magic incantation used by native Google ADK instrumentation to identify
# instrumented functions and suppress its own internal tracing when OTel is active.
def _set_co_filename(wrapped: object) -> None:
    wrapped.__wrapped__.__code__ = wrapped.__wrapped__.__code__.replace(
        co_filename=__file__.replace("\\", "/")
    )


def _guess_genai_system_from_env():
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "0").lower() in [
        "true",
        "1",
    ]:
        return gen_ai_attributes.GenAiSystemValues.VERTEX_AI.name.lower()
    return gen_ai_attributes.GenAiSystemValues.GEMINI.name.lower()


def _get_is_vertexai(models_object: Models | AsyncModels):
    # Since commit 8e561de04965bb8766db87ad8eea7c57c1040442 of "googleapis/python-genai",
    # it is possible to obtain the information using a documented property.
    if hasattr(models_object, "vertexai"):
        vertexai_attr = models_object.vertexai
        if vertexai_attr is not None:
            return vertexai_attr
    # For earlier revisions, it is necessary to deeply inspect the internals.
    if hasattr(models_object, "_api_client"):
        client = models_object._api_client
        if not client:
            return None
        if hasattr(client, "vertexai"):
            return client.vertexai
    return None


def _determine_genai_system(models_object: Models | AsyncModels):
    vertexai_attr = _get_is_vertexai(models_object)
    if vertexai_attr is None:
        return _guess_genai_system_from_env()
    if vertexai_attr:
        return gen_ai_attributes.GenAiSystemValues.VERTEX_AI.name.lower()
    return gen_ai_attributes.GenAiSystemValues.GEMINI.name.lower()


def _model_dump_to_tool_definition(tool: Any) -> ToolDefinition:
    model_dump = tool.model_dump(exclude_none=True)

    name = (
        model_dump.get("name")
        or getattr(tool, "name", None)
        or type(tool).__name__
    )
    description = model_dump.get("description") or getattr(
        tool, "description", None
    )
    parameters = model_dump.get("parameters") or model_dump.get("inputSchema")
    return FunctionToolDefinition(
        name=name,
        description=description,
        parameters=parameters,
    )


def _clean_parameters(params: Any) -> Any:
    """Converts parameter objects into plain dicts."""
    if params is None:
        return None
    if isinstance(params, dict):
        return params
    if hasattr(params, "to_dict"):
        return params.to_dict()
    if hasattr(params, "model_dump"):
        return params.model_dump(exclude_none=True)

    try:
        # Check if it's already a standard JSON type.
        json.dumps(params)
        return params

    except (TypeError, ValueError):
        return {
            "type": "object",
            "properties": {
                "serialization_error": {
                    "type": "string",
                    "description": f"Failed to serialize parameters: {type(params).__name__}",
                }
            },
        }


def _tool_to_tool_definition(tool: Tool) -> list[ToolDefinition]:
    definitions = []
    if tool.function_declarations:
        for fd in tool.function_declarations:
            parameters = getattr(fd, "parameters", None)
            if parameters is None:
                parameters = getattr(fd, "parameters_json_schema", None)
            definitions.append(
                FunctionToolDefinition(
                    name=getattr(fd, "name", type(fd).__name__),
                    description=getattr(fd, "description", None),
                    parameters=_clean_parameters(parameters),
                )
            )

    # Generic types
    if hasattr(tool, "model_dump"):
        exclude_fields = {"function_declarations"}
        fields = {
            k: v
            for k, v in tool.model_dump().items()
            if v is not None and k not in exclude_fields
        }

        for tool_type, _ in fields.items():
            definitions.append(
                GenericToolDefinition(
                    type=tool_type,
                    name=tool_type,
                )
            )

    return definitions


def _callable_tool_to_tool_definition(tool: Any) -> ToolDefinition:
    doc = getattr(tool, "__doc__", "") or ""
    return FunctionToolDefinition(
        name=getattr(tool, "__name__", type(tool).__name__),
        description=doc.strip(),
        parameters=None,
    )


def _mcp_tool_to_tool_definition(tool: McpTool) -> ToolDefinition:
    if hasattr(tool, "model_dump"):
        return _model_dump_to_tool_definition(tool)

    return FunctionToolDefinition(
        name=getattr(tool, "name", type(tool).__name__),
        description=getattr(tool, "description", None),
        parameters=getattr(tool, "input_schema", None),
    )


def _to_tool_definition_common(tool: ToolUnionDict) -> list[ToolDefinition]:
    if isinstance(tool, Tool):
        return _tool_to_tool_definition(tool)

    if callable(tool):
        return [_callable_tool_to_tool_definition(tool)]

    if _is_mcp_imported and isinstance(tool, McpTool):
        return [_mcp_tool_to_tool_definition(tool)]

    return [
        GenericToolDefinition(
            name="UnserializableTool",
            type=type(tool).__name__,
        )
    ]


def _to_tool_definition(tool: ToolUnionDict) -> list[ToolDefinition]:
    if _is_mcp_imported and isinstance(tool, McpClientSession):
        return []

    return _to_tool_definition_common(tool)


async def _to_tool_definition_async(
    tool: ToolUnionDict,
) -> list[ToolDefinition]:
    if _is_mcp_imported and isinstance(tool, McpClientSession):
        try:
            result = await tool.list_tools()
        except Exception:  # pylint: disable=broad-exception-caught
            _logger.debug("Failed to list MCP tools", exc_info=True)
            return []
        return [_model_dump_to_tool_definition(t) for t in result.tools]

    return _to_tool_definition_common(tool)


def _get_client_http_options(
    models: Models | AsyncModels,
) -> HttpOptions | None:
    # Private SDK fields with no public accessor; tolerate their removal.
    http_options = getattr(
        getattr(models, "_api_client", None), "_http_options", None
    )
    return http_options if isinstance(http_options, HttpOptions) else None


def _get_request_service_tier(
    config: GenerateContentConfig, client_http_options: HttpOptions | None
) -> str | None:
    # The SDK merges extra_body over the request body last, and a config-level
    # extra_body replaces the client-level one instead of merging with it.
    extra_body = (
        config.http_options.extra_body
        if config.http_options is not None
        else None
    )
    if extra_body is None and client_http_options is not None:
        extra_body = client_http_options.extra_body
    if extra_body is not None:
        for key in ("serviceTier", "service_tier"):
            if key in extra_body:
                tier = extra_body[key]
                return tier if isinstance(tier, str) else None
    if _CONFIG_HAS_SERVICE_TIER and config.service_tier is not None:
        return config.service_tier.value
    return None


def _get_response_service_tier(
    response: GenerateContentResponse,
) -> str | None:
    usage = response.usage_metadata
    if (
        _USAGE_HAS_SERVICE_TIER
        and usage is not None
        and usage.service_tier is not None
    ):
        return usage.service_tier.value
    if response.sdk_http_response is not None:
        for name, value in (response.sdk_http_response.headers or {}).items():
            if name.lower() == _SERVICE_TIER_HEADER:
                return value
    if (
        usage is not None
        and usage.traffic_type is not None
        and usage.traffic_type != TrafficType.TRAFFIC_TYPE_UNSPECIFIED
    ):
        return usage.traffic_type.value
    return None


def _apply_request_attributes(
    config: GenerateContentConfig,
    allow_list: AllowList,
    invocation: InferenceInvocation,
    client_http_options: HttpOptions | None,
) -> None:
    invocation.temperature = config.temperature
    invocation.top_p = config.top_p
    # The SDK types top_k as a float; gen_ai.request.top_k is an int.
    invocation.top_k = int(config.top_k) if config.top_k is not None else None
    invocation.request_choice_count = config.candidate_count
    invocation.max_tokens = config.max_output_tokens
    invocation.stop_sequences = config.stop_sequences
    invocation.frequency_penalty = config.frequency_penalty
    invocation.presence_penalty = config.presence_penalty
    invocation.seed = config.seed
    invocation.request_service_tier = _get_request_service_tier(
        config, client_http_options
    )
    if config.response_mime_type == "text/plain":
        invocation.output_type = "text"
    elif config.response_mime_type == "application/json":
        invocation.output_type = "json"
    else:
        invocation.output_type = config.response_mime_type
    attributes = flatten_dict(
        config.model_dump(exclude_none=True),
        # A custom prefix is used, because the names/structure of the
        # configuration is likely to be specific to Google Gen AI SDK.
        key_prefix=GCP_GENAI_OPERATION_CONFIG,
        # These are all captured above as semantic conventions.
        exclude_keys={
            f"{GCP_GENAI_OPERATION_CONFIG}.system_instruction",
            f"{GCP_GENAI_OPERATION_CONFIG}.temperature",
            f"{GCP_GENAI_OPERATION_CONFIG}.top_k",
            f"{GCP_GENAI_OPERATION_CONFIG}.top_p",
            f"{GCP_GENAI_OPERATION_CONFIG}.candidate_count",
            f"{GCP_GENAI_OPERATION_CONFIG}.max_output_tokens",
            f"{GCP_GENAI_OPERATION_CONFIG}.stop_sequences",
            f"{GCP_GENAI_OPERATION_CONFIG}.frequency_penalty",
            f"{GCP_GENAI_OPERATION_CONFIG}.presence_penalty",
            f"{GCP_GENAI_OPERATION_CONFIG}.seed",
            f"{GCP_GENAI_OPERATION_CONFIG}.response_mime_type",
            f"{GCP_GENAI_OPERATION_CONFIG}.service_tier",
        },
    )
    invocation.attributes.update(
        {k: v for k, v in attributes.items() if allow_list.allowed(k)}
    )


def _modality_tokens(
    response: GenerateContentResponse, path: str
) -> ModalityTokens | None:
    entries: list[ModalityTokenCount] | None = _get_response_property(
        response, path
    )
    if entries is None:
        return None
    return [(entry.modality or "", entry.token_count) for entry in entries]


def merge_modality_tokens(
    *groups: ModalityTokens | None,
) -> ModalityTokens | None:
    totals: dict[str, int | None] = {}
    present = False
    for group in groups:
        if group is None:
            continue
        present = True
        for modality, count in group:
            if modality not in totals:
                totals[modality] = count
            elif count is not None:
                prev = totals[modality]
                totals[modality] = count if prev is None else prev + count
    return list(totals.items()) if present else None


def _get_response_property(response: GenerateContentResponse, path: str):
    path_segments = path.split(".")
    current_context = response
    for path_segment in path_segments:
        if current_context is None:
            return None
        if isinstance(current_context, dict):
            current_context = current_context.get(path_segment)
        else:
            current_context = getattr(current_context, path_segment)
    return current_context


def _wrapped_config_with_tools(
    telemetry_handler: TelemetryHandler,
    config: GenerateContentConfigOrDict | None,
    *,
    on_tool_start: ToolStartHook | None = None,
) -> tuple[GenerateContentConfig, bool]:
    if config is None:
        return GenerateContentConfig(), False
    if isinstance(config, dict):
        try:
            config = GenerateContentConfig.model_validate(config)
        except Exception:
            _logger.debug(
                "Unable to parse GenerateContentConfig, passing the config "
                "through unchanged and skipping request config attributes."
            )
            return GenerateContentConfig(), False
    if not config.tools:
        return config, False
    wrapped_tools = [
        wrapped_tool(tool, telemetry_handler, on_tool_start=on_tool_start)
        for tool in config.tools
    ]
    return config.model_copy(update={"tools": wrapped_tools}), True


def _get_extra_generate_content_attributes() -> dict[str, AttributeValue]:
    attrs = context_api.get_value(
        GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY
    )
    return dict(attrs or {})


def _apply_response_attributes(
    response: GenerateContentResponse,
    finish_reasons: list[str],
    invocation: InferenceInvocation,
):
    if response.response_id:
        invocation.response_id = response.response_id
    if response.model_version:
        invocation.response_model_name = response.model_version
    for candidate in response.candidates or []:
        if candidate.finish_reason:
            finish_reasons.append(candidate.finish_reason.value.lower())
    invocation.finish_reasons = finish_reasons
    input_tokens = _get_response_property(
        response, "usage_metadata.prompt_token_count"
    )
    tool_use_tokens = _get_response_property(
        response, "usage_metadata.tool_use_prompt_token_count"
    )
    output_tokens = _get_response_property(
        response, "usage_metadata.candidates_token_count"
    )
    cached_tokens = _get_response_property(
        response, "usage_metadata.cached_content_token_count"
    )
    thinking_tokens = _get_response_property(
        response, "usage_metadata.thoughts_token_count"
    )
    if cached_tokens is not None and isinstance(cached_tokens, int):
        invocation.cache_read_input_tokens = cached_tokens
    if input_tokens is not None and isinstance(input_tokens, int):
        invocation.input_tokens = input_tokens
    if tool_use_tokens is not None and isinstance(tool_use_tokens, int):
        # prompt_token_count excludes built-in tool-use prompt tokens.
        prompt_tokens = input_tokens if isinstance(input_tokens, int) else 0
        invocation.input_tokens = prompt_tokens + tool_use_tokens
    if output_tokens is not None and isinstance(output_tokens, int):
        invocation.output_tokens = output_tokens
    if thinking_tokens is not None and isinstance(thinking_tokens, int):
        invocation.thinking_tokens = thinking_tokens
        # candidates_token_count excludes thoughts; output_tokens must be the
        # full output count including reasoning tokens.
        candidates_tokens = (
            output_tokens if isinstance(output_tokens, int) else 0
        )
        invocation.output_tokens = candidates_tokens + thinking_tokens
    service_tier = _get_response_service_tier(response)
    if service_tier is not None:
        invocation.response_service_tier = service_tier
    if response.usage_metadata is not None:
        invocation.set_input_tokens(
            merge_modality_tokens(
                _modality_tokens(
                    response, "usage_metadata.prompt_tokens_details"
                ),
                _modality_tokens(
                    response, "usage_metadata.tool_use_prompt_tokens_details"
                ),
            )
        )
        invocation.set_output_tokens(
            _modality_tokens(
                response, "usage_metadata.candidates_tokens_details"
            )
        )
        invocation.set_cache_read_input_tokens(
            _modality_tokens(response, "usage_metadata.cache_tokens_details")
        )


def _to_input_messages(
    contents: ContentListUnion | ContentListUnionDict | None,
) -> list[InputMessage]:
    contents = _normalize_to_list_if_tuple(contents)
    # t_contents rejects None and empty lists before the wrapped SDK call runs.
    if contents is None or (isinstance(contents, list) and not contents):
        return []
    return to_input_messages(contents=transformers.t_contents(contents))


def _maybe_get_tool_definitions(
    config: GenerateContentConfig,
) -> list[ToolDefinition]:
    return [
        de
        for tool in config.tools or []
        for de in _to_tool_definition(tool)
        if de
    ]


async def _maybe_get_tool_definitions_async(
    config: GenerateContentConfig,
) -> list[ToolDefinition]:
    return [
        de
        for tool in config.tools or []
        for de in await _to_tool_definition_async(tool)
        if de
    ]


def _create_turn_invocation(
    telemetry_handler: TelemetryHandler,
    instance: Models | AsyncModels,
    outer_state: _OuterCallState,
    model: str,
) -> InferenceInvocation:
    # google-genai < 3.0 breaks out of the turn-1 stream loop on a trailing
    # usage frame with empty parts instead of draining to StopIteration; end
    # that completed turn before starting the next turn.
    if outer_state.active_stream is not None:
        outer_state.active_stream._flush_output_messages()
    if outer_state.active_turn is not None:
        outer_state.active_turn.stop()
    outer_state.active_stream = None
    _, server_address = _get_client_info(instance)
    invocation = telemetry_handler.inference(
        provider=_determine_genai_system(instance),
        request_model=model,
        operation_name="generate_content",
        server_address=server_address,
        error_type_resolver=resolve_error_type,
        _attach_to_context=False,
    )
    outer_state.active_turn = invocation
    return invocation


def _populate_request_attributes(
    telemetry_handler: TelemetryHandler,
    allow_list: AllowList,
    invocation: InferenceInvocation,
    contents: ContentListUnion | ContentListUnionDict | None,
    wrapped_config: GenerateContentConfig,
    tool_definitions: list[ToolDefinition],
    extra_attributes: dict[str, AttributeValue],
    client_http_options: HttpOptions | None,
) -> None:
    invocation.attributes.update(extra_attributes)
    _apply_request_attributes(
        wrapped_config,
        allow_list,
        invocation,
        client_http_options,
    )
    if telemetry_handler.should_capture_content():
        invocation.tool_definitions = tool_definitions
        invocation.input_messages = _to_input_messages(contents)
        if wrapped_config.system_instruction:
            invocation.system_instruction = to_system_instructions(
                content=transformers.t_contents(
                    _normalize_to_list_if_tuple(
                        wrapped_config.system_instruction
                    )
                )[0]
            )


def _record_nonstream_response(
    response: GenerateContentResponse,
    invocation: InferenceInvocation,
    telemetry_handler: TelemetryHandler,
) -> GenerateContentResponse:
    finish_reasons: list[str] = []
    _apply_response_attributes(response, finish_reasons, invocation)
    if telemetry_handler.should_capture_content() and response.candidates:
        invocation.output_messages = to_output_messages(
            candidates=list(response.candidates)
        )
    return response


@dataclass
class _OuterCallState:
    instance: Models | AsyncModels
    wrapped_config: GenerateContentConfig
    tool_definitions: list[ToolDefinition]
    extra_attributes: dict[str, AttributeValue]
    started_model_call: bool = False
    active_turn: InferenceInvocation | None = None
    # Keeps the turn stream alive so it isn't collected (and ended as
    # abandoned) before the outer stream ends the turn.
    active_stream: (
        GenerateContentStreamWrapper | AsyncGenerateContentStreamWrapper | None
    ) = None

    @contextmanager
    def bind(self) -> Iterator[None]:
        token = _ACTIVE_OUTER_CALL.set(self)
        try:
            yield
        finally:
            _ACTIVE_OUTER_CALL.reset(token)

    @contextmanager
    def scope_call(
        self,
        telemetry_handler: TelemetryHandler,
        allow_list: AllowList,
        model: str,
        contents: ContentListUnion | ContentListUnionDict | None,
    ) -> Iterator[None]:
        with self.bind():
            try:
                yield
            except BaseException as error:
                if not self.started_model_call:
                    _fail_unstarted_outer_call(
                        telemetry_handler,
                        allow_list,
                        self,
                        model,
                        contents,
                        error,
                    )
                raise

    @contextmanager
    def enter_tool_execution(self) -> Iterator[None]:
        token = _ACTIVE_OUTER_CALL.set(None)
        try:
            yield
        finally:
            _ACTIVE_OUTER_CALL.reset(token)


_ACTIVE_OUTER_CALL: ContextVar[_OuterCallState | None] = ContextVar(
    "_active_generate_content_call", default=None
)


def _fail_unstarted_outer_call(
    telemetry_handler: TelemetryHandler,
    allow_list: AllowList,
    outer_state: _OuterCallState,
    model: str,
    contents: ContentListUnion | ContentListUnionDict | None,
    error: BaseException,
) -> None:
    invocation = _create_turn_invocation(
        telemetry_handler,
        outer_state.instance,
        outer_state,
        model,
    )
    try:
        _populate_request_attributes(
            telemetry_handler,
            allow_list,
            invocation,
            contents,
            outer_state.wrapped_config,
            outer_state.tool_definitions,
            outer_state.extra_attributes,
            _get_client_http_options(outer_state.instance),
        )
    except Exception:  # pylint: disable=broad-exception-caught
        _logger.debug(
            "Failed to populate request attributes on unstarted call",
            exc_info=True,
        )
    finally:
        invocation.fail(error)


def _prepare_outer_call_state(
    telemetry_handler: TelemetryHandler,
    instance: Models | AsyncModels,
    config: GenerateContentConfigOrDict | None,
    extra_attributes: dict[str, AttributeValue],
) -> tuple[_OuterCallState, GenerateContentConfig, bool]:
    outer_state = _OuterCallState(
        instance=instance,
        wrapped_config=GenerateContentConfig(),
        tool_definitions=[],
        extra_attributes=extra_attributes,
    )
    wrapped_config, has_wrapped_tools = _wrapped_config_with_tools(
        telemetry_handler,
        config,
        on_tool_start=outer_state.enter_tool_execution,
    )
    outer_state.wrapped_config = wrapped_config
    return outer_state, wrapped_config, has_wrapped_tools


def _merge_streamed_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Merge the per-chunk candidates of a stream into one candidate per index.

    Each streamed chunk carries a fragment of the response; adjacent text
    fragments of the same kind are joined so a streamed response is reported
    like the equivalent non-streamed one.
    """
    merged: dict[int, Candidate] = {}
    for candidate in candidates:
        index = candidate.index or 0
        target = merged.get(index)
        if target is None:
            target = merged[index] = Candidate(index=candidate.index)
        if candidate.finish_reason is not None:
            target.finish_reason = candidate.finish_reason
        if not candidate.content:
            continue
        if target.content is None:
            target.content = Content(parts=[])
        if candidate.content.role:
            target.content.role = candidate.content.role
        for part in candidate.content.parts or []:
            last = target.content.parts[-1] if target.content.parts else None
            if (
                last is not None
                and part.text is not None
                and last.text is not None
                and bool(part.thought) == bool(last.thought)
            ):
                last.text += part.text
            else:
                target.content.parts.append(part.model_copy())
    return [merged[index] for index in sorted(merged)]


class GenerateContentStreamWrapper(SyncStreamWrapper[GenerateContentResponse]):
    def __init__(
        self,
        stream: Iterable[GenerateContentResponse],
        invocation: InferenceInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        self._self_invocation = invocation
        self._self_telemetry_handler = telemetry_handler
        self._self_finish_reasons: list[str] = []
        self._self_candidates: list[Candidate] = []
        self._self_output_flushed = False

    def _process_chunk(self, chunk: GenerateContentResponse) -> None:
        _apply_response_attributes(
            chunk,
            self._self_finish_reasons,
            self._self_invocation,
        )
        if chunk.candidates:
            self._self_candidates.extend(chunk.candidates)

    def _flush_output_messages(self) -> None:
        if self._self_output_flushed:
            return
        self._self_output_flushed = True
        if (
            self._self_telemetry_handler.should_capture_content()
            and self._self_candidates
        ):
            self._self_invocation.output_messages = to_output_messages(
                candidates=_merge_streamed_candidates(self._self_candidates)
            )

    def _on_stream_end(self) -> None:
        self._flush_output_messages()
        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class AsyncGenerateContentStreamWrapper(
    AsyncStreamWrapper[GenerateContentResponse]
):
    def __init__(
        self,
        stream: AsyncIterable[GenerateContentResponse],
        invocation: InferenceInvocation,
        telemetry_handler: TelemetryHandler,
    ) -> None:
        super().__init__(stream, invocation=invocation)
        # _self_ is a naming convention used by the wrapt library to differentiate
        # between attributes on the wrapped function and the original function.
        self._self_invocation = invocation
        self._self_telemetry_handler = telemetry_handler
        self._self_finish_reasons: list[str] = []
        self._self_candidates: list[Candidate] = []
        self._self_output_flushed = False

    def _process_chunk(self, chunk: GenerateContentResponse) -> None:
        _apply_response_attributes(
            chunk,
            self._self_finish_reasons,
            self._self_invocation,
        )
        if chunk.candidates:
            self._self_candidates.extend(chunk.candidates)

    def _flush_output_messages(self) -> None:
        if self._self_output_flushed:
            return
        self._self_output_flushed = True
        if (
            self._self_telemetry_handler.should_capture_content()
            and self._self_candidates
        ):
            self._self_invocation.output_messages = to_output_messages(
                candidates=_merge_streamed_candidates(self._self_candidates)
            )

    def _on_stream_end(self) -> None:
        self._flush_output_messages()
        self._self_invocation.stop()

    def _on_stream_error(self, error: BaseException) -> None:
        self._self_invocation.fail(error)


class _OuterStreamMixin:
    _self_outer_state: _OuterCallState
    _self_telemetry_handler: TelemetryHandler
    _self_allow_list: AllowList
    _self_model: str
    _self_contents: ContentListUnion | ContentListUnionDict | None

    def _init_outer_stream(
        self,
        outer_state: _OuterCallState,
        telemetry_handler: TelemetryHandler,
        allow_list: AllowList,
        model: str,
        contents: ContentListUnion | ContentListUnionDict | None,
    ) -> None:
        self._self_outer_state = outer_state
        self._self_telemetry_handler = telemetry_handler
        self._self_allow_list = allow_list
        self._self_model = model
        self._self_contents = contents

    def _execution_context(self) -> AbstractContextManager[None]:
        return self._self_outer_state.bind()

    def _process_chunk(self, chunk: GenerateContentResponse) -> None:
        pass

    def _on_stream_end(self) -> None:
        active_stream = self._self_outer_state.active_stream
        if active_stream is not None:
            active_stream._flush_output_messages()
        active_turn = self._self_outer_state.active_turn
        if active_turn is not None:
            active_turn.stop()
        self._self_outer_state.active_stream = None

    def _on_stream_error(self, error: BaseException) -> None:
        active_turn = self._self_outer_state.active_turn
        if active_turn is not None:
            active_turn.fail(error)
        elif not self._self_outer_state.started_model_call:
            _fail_unstarted_outer_call(
                self._self_telemetry_handler,
                self._self_allow_list,
                self._self_outer_state,
                self._self_model,
                self._self_contents,
                error,
            )
        self._self_outer_state.active_stream = None


class _OuterGenerateContentStreamWrapper(
    _OuterStreamMixin,
    SyncStreamWrapper[GenerateContentResponse],
):
    def __init__(
        self,
        stream: Iterable[GenerateContentResponse],
        outer_state: _OuterCallState,
        telemetry_handler: TelemetryHandler,
        allow_list: AllowList,
        model: str,
        contents: ContentListUnion | ContentListUnionDict | None,
    ) -> None:
        super().__init__(stream, invocation=None)
        self._init_outer_stream(
            outer_state, telemetry_handler, allow_list, model, contents
        )

    def close(self) -> None:
        active_stream = cast(
            GenerateContentStreamWrapper | None,
            self._self_outer_state.active_stream,
        )
        self._self_outer_state.active_stream = None
        try:
            if active_stream is not None:
                active_stream.close()
        finally:
            super().close()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        if exc_val is not None:
            active_stream = cast(
                GenerateContentStreamWrapper | None,
                self._self_outer_state.active_stream,
            )
            self._self_outer_state.active_stream = None
            if active_stream is not None:
                try:
                    active_stream.__exit__(exc_type, exc_val, exc_tb)
                except Exception:  # pylint: disable=broad-exception-caught
                    _logger.debug(
                        "Failed to close active turn stream after caller error",
                        exc_info=True,
                    )
        return super().__exit__(exc_type, exc_val, exc_tb)


class _OuterAsyncGenerateContentStreamWrapper(
    _OuterStreamMixin,
    AsyncStreamWrapper[GenerateContentResponse],
):
    def __init__(
        self,
        stream: AsyncIterable[GenerateContentResponse],
        outer_state: _OuterCallState,
        telemetry_handler: TelemetryHandler,
        allow_list: AllowList,
        model: str,
        contents: ContentListUnion | ContentListUnionDict | None,
    ) -> None:
        super().__init__(stream, invocation=None)
        self._init_outer_stream(
            outer_state, telemetry_handler, allow_list, model, contents
        )

    async def _close_stream(self) -> None:
        # Closing the SDK's outer generator doesn't close the turn stream it's
        # suspended in.
        active_stream = cast(
            AsyncGenerateContentStreamWrapper | None,
            self._self_outer_state.active_stream,
        )
        self._self_outer_state.active_stream = None
        try:
            if active_stream is not None:
                await active_stream.aclose()
        finally:
            await super()._close_stream()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> Literal[False]:
        active_stream = cast(
            AsyncGenerateContentStreamWrapper | None,
            self._self_outer_state.active_stream,
        )
        self._self_outer_state.active_stream = None
        close_error: BaseException | None = None
        if active_stream is not None:
            try:
                await active_stream.__aexit__(exc_type, exc_val, exc_tb)
            except BaseException as err:  # pylint: disable=broad-exception-caught
                if exc_val is None:
                    close_error = err
                else:
                    _logger.debug(
                        "Failed to close active turn stream after caller error",
                        exc_info=True,
                    )
        if close_error is not None:
            await super().__aexit__(
                type(close_error), close_error, close_error.__traceback__
            )
            raise close_error
        return await super().__aexit__(exc_type, exc_val, exc_tb)


@contextmanager
def _start_turn(
    telemetry_handler: TelemetryHandler,
    allow_list: AllowList,
    instance: Models | AsyncModels,
    outer_state: _OuterCallState,
    model: str,
    contents: ContentListUnion | ContentListUnionDict | None,
    *,
    end_on_exit: bool,
) -> Iterator[InferenceInvocation]:
    outer_state.started_model_call = True
    invocation = _create_turn_invocation(
        telemetry_handler,
        instance,
        outer_state,
        model,
    )
    scope: AbstractContextManager[object] = (
        invocation if end_on_exit else invocation.activate()
    )
    with scope:
        _populate_request_attributes(
            telemetry_handler,
            allow_list,
            invocation,
            contents,
            outer_state.wrapped_config,
            outer_state.tool_definitions,
            outer_state.extra_attributes,
            _get_client_http_options(instance),
        )
        yield invocation


def _create_instrumented_inner_generate_content(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    def instrumented_inner_generate_content(
        wrapped: Callable[..., GenerateContentResponse],
        instance: Models,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> GenerateContentResponse:
        outer_state = _ACTIVE_OUTER_CALL.get()
        if outer_state is None or outer_state.instance is not instance:
            return wrapped(*args, **kwargs)

        def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> GenerateContentResponse:
            with _start_turn(
                telemetry_handler,
                generate_content_config_key_allowlist,
                instance,
                outer_state,
                model,
                contents,
                end_on_exit=True,
            ) as invocation:
                response = wrapped(
                    model=model,
                    contents=contents,
                    config=config,
                    *_args,
                    **_kwargs,
                )
                return _record_nonstream_response(
                    response, invocation, telemetry_handler
                )

        return _execute(*args, **kwargs)

    return instrumented_inner_generate_content


def _register_active_turn_stream(
    outer_state: _OuterCallState,
    invocation: InferenceInvocation,
    wrapper: GenerateContentStreamWrapper | AsyncGenerateContentStreamWrapper,
) -> None:
    outer_state.active_turn = invocation
    outer_state.active_stream = wrapper


def _create_instrumented_inner_generate_content_stream(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    def instrumented_inner_generate_content_stream(
        wrapped: Callable[..., Iterator[GenerateContentResponse]],
        instance: Models,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Iterator[GenerateContentResponse] | GenerateContentStreamWrapper:
        outer_state = _ACTIVE_OUTER_CALL.get()
        if outer_state is None or outer_state.instance is not instance:
            return wrapped(*args, **kwargs)

        def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> GenerateContentStreamWrapper:
            with _start_turn(
                telemetry_handler,
                generate_content_config_key_allowlist,
                instance,
                outer_state,
                model,
                contents,
                end_on_exit=False,
            ) as invocation:
                stream = wrapped(
                    model=model,
                    contents=contents,
                    config=config,
                    *_args,
                    **_kwargs,
                )
            wrapper = GenerateContentStreamWrapper(
                stream, invocation, telemetry_handler
            )
            _register_active_turn_stream(outer_state, invocation, wrapper)
            return wrapper

        return _execute(*args, **kwargs)

    return instrumented_inner_generate_content_stream


def _create_instrumented_inner_async_generate_content(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    async def instrumented_inner_async_generate_content(
        wrapped: Callable[..., Awaitable[GenerateContentResponse]],
        instance: AsyncModels,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> GenerateContentResponse:
        outer_state = _ACTIVE_OUTER_CALL.get()
        if outer_state is None or outer_state.instance is not instance:
            return await wrapped(*args, **kwargs)

        async def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> GenerateContentResponse:
            with _start_turn(
                telemetry_handler,
                generate_content_config_key_allowlist,
                instance,
                outer_state,
                model,
                contents,
                end_on_exit=True,
            ) as invocation:
                response = await wrapped(
                    model=model,
                    contents=contents,
                    config=config,
                    *_args,
                    **_kwargs,
                )
                return _record_nonstream_response(
                    response, invocation, telemetry_handler
                )

        return await _execute(*args, **kwargs)

    return instrumented_inner_async_generate_content


def _wrap_inner_async_stream(
    stream: AsyncIterable[GenerateContentResponse],
    invocation: InferenceInvocation,
    telemetry_handler: TelemetryHandler,
    outer_state: _OuterCallState,
) -> AsyncGenerateContentStreamWrapper:
    wrapper = AsyncGenerateContentStreamWrapper(
        stream, invocation, telemetry_handler
    )
    _register_active_turn_stream(outer_state, invocation, wrapper)
    return wrapper


def _create_instrumented_inner_async_generate_content_stream(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    if _ASYNC_STREAM_INNER_IS_COROUTINE:

        async def instrumented_inner_async_stream_coro(
            wrapped: Callable[
                ..., Awaitable[AsyncIterator[GenerateContentResponse]]
            ],
            instance: AsyncModels,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> (
            AsyncIterator[GenerateContentResponse]
            | AsyncGenerateContentStreamWrapper
        ):
            outer_state = _ACTIVE_OUTER_CALL.get()
            if outer_state is None or outer_state.instance is not instance:
                return await wrapped(*args, **kwargs)

            async def _execute(
                model: str,
                contents: ContentListUnion | ContentListUnionDict,
                config: GenerateContentConfigOrDict | None = None,
                *_args: Any,
                **_kwargs: Any,
            ) -> AsyncGenerateContentStreamWrapper:
                with _start_turn(
                    telemetry_handler,
                    generate_content_config_key_allowlist,
                    instance,
                    outer_state,
                    model,
                    contents,
                    end_on_exit=False,
                ) as invocation:
                    stream = await wrapped(
                        model=model,
                        contents=contents,
                        config=config,
                        *_args,
                        **_kwargs,
                    )
                return _wrap_inner_async_stream(
                    stream, invocation, telemetry_handler, outer_state
                )

            return await _execute(*args, **kwargs)

        return instrumented_inner_async_stream_coro

    def instrumented_inner_async_stream_gen(
        wrapped: Callable[..., AsyncIterator[GenerateContentResponse]],
        instance: AsyncModels,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> (
        AsyncIterator[GenerateContentResponse]
        | AsyncGenerateContentStreamWrapper
    ):
        outer_state = _ACTIVE_OUTER_CALL.get()
        if outer_state is None or outer_state.instance is not instance:
            return wrapped(*args, **kwargs)

        def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> AsyncGenerateContentStreamWrapper:
            with _start_turn(
                telemetry_handler,
                generate_content_config_key_allowlist,
                instance,
                outer_state,
                model,
                contents,
                end_on_exit=False,
            ) as invocation:
                stream = wrapped(
                    model=model,
                    contents=contents,
                    config=config,
                    *_args,
                    **_kwargs,
                )
            return _wrap_inner_async_stream(
                stream, invocation, telemetry_handler, outer_state
            )

        return _execute(*args, **kwargs)

    return instrumented_inner_async_stream_gen


def _create_instrumented_generate_content(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    def instrumented_generate_content(
        wrapped: Callable[..., GenerateContentResponse],
        instance: Models,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> GenerateContentResponse:
        def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> GenerateContentResponse:
            extra_attributes = _get_extra_generate_content_attributes()
            outer_state, wrapped_config, has_wrapped_tools = (
                _prepare_outer_call_state(
                    telemetry_handler, instance, config, extra_attributes
                )
            )
            if telemetry_handler.should_capture_content():
                outer_state.tool_definitions = _maybe_get_tool_definitions(
                    wrapped_config
                )
            with outer_state.scope_call(
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            ):
                return wrapped(
                    model=model,
                    contents=contents,
                    config=wrapped_config if has_wrapped_tools else config,
                    *_args,
                    **_kwargs,
                )

        return _execute(*args, **kwargs)

    return instrumented_generate_content


def _create_instrumented_generate_content_stream(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    def instrumented_generate_content_stream(
        wrapped: Callable[..., Iterable[GenerateContentResponse]],
        instance: Models,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> _OuterGenerateContentStreamWrapper:
        def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> _OuterGenerateContentStreamWrapper:
            extra_attributes = _get_extra_generate_content_attributes()
            outer_state, wrapped_config, has_wrapped_tools = (
                _prepare_outer_call_state(
                    telemetry_handler, instance, config, extra_attributes
                )
            )
            if telemetry_handler.should_capture_content():
                outer_state.tool_definitions = _maybe_get_tool_definitions(
                    wrapped_config
                )
            with outer_state.scope_call(
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            ):
                stream = wrapped(
                    model=model,
                    contents=contents,
                    config=wrapped_config if has_wrapped_tools else config,
                    *_args,
                    **_kwargs,
                )
            return _OuterGenerateContentStreamWrapper(
                stream,
                outer_state,
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            )

        return _execute(*args, **kwargs)

    return instrumented_generate_content_stream


def _create_instrumented_async_generate_content(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    async def instrumented_generate_content(
        wrapped: Callable[..., Awaitable[GenerateContentResponse]],
        instance: AsyncModels,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> GenerateContentResponse:
        async def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> GenerateContentResponse:
            extra_attributes = _get_extra_generate_content_attributes()
            outer_state, wrapped_config, has_wrapped_tools = (
                _prepare_outer_call_state(
                    telemetry_handler, instance, config, extra_attributes
                )
            )
            if telemetry_handler.should_capture_content():
                outer_state.tool_definitions = (
                    await _maybe_get_tool_definitions_async(wrapped_config)
                )
            with outer_state.scope_call(
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            ):
                return await wrapped(
                    model=model,
                    contents=contents,
                    config=wrapped_config if has_wrapped_tools else config,
                    *_args,
                    **_kwargs,
                )

        return await _execute(*args, **kwargs)

    return instrumented_generate_content


def _create_instrumented_async_generate_content_stream(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
):
    async def instrumented_generate_content_stream(
        wrapped: Callable[
            ..., Awaitable[AsyncIterable[GenerateContentResponse]]
        ],
        instance: AsyncModels,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> _OuterAsyncGenerateContentStreamWrapper:
        async def _execute(
            model: str,
            contents: ContentListUnion | ContentListUnionDict,
            config: GenerateContentConfigOrDict | None = None,
            *_args: Any,
            **_kwargs: Any,
        ) -> _OuterAsyncGenerateContentStreamWrapper:
            extra_attributes = _get_extra_generate_content_attributes()
            outer_state, wrapped_config, has_wrapped_tools = (
                _prepare_outer_call_state(
                    telemetry_handler, instance, config, extra_attributes
                )
            )
            # Awaited before the invocation starts: nothing would end its span
            # if the caller cancels here.
            if telemetry_handler.should_capture_content():
                outer_state.tool_definitions = (
                    await _maybe_get_tool_definitions_async(wrapped_config)
                )
            with outer_state.scope_call(
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            ):
                stream = await wrapped(
                    model=model,
                    contents=contents,
                    config=wrapped_config if has_wrapped_tools else config,
                    *_args,
                    **_kwargs,
                )
            return _OuterAsyncGenerateContentStreamWrapper(
                stream,
                outer_state,
                telemetry_handler,
                generate_content_config_key_allowlist,
                model,
                contents,
            )

        return await _execute(*args, **kwargs)

    return instrumented_generate_content_stream


def uninstrument_generate_content(snapshot: object) -> None:
    assert isinstance(snapshot, _MethodsSnapshot)
    snapshot.restore()


def instrument_generate_content(
    telemetry_handler: TelemetryHandler,
    generate_content_config_key_allowlist: AllowList,
) -> object:
    snapshot = _MethodsSnapshot()
    wrap_function_wrapper(
        Models,
        _SYNC_MODEL_CALL_METHOD,
        _create_instrumented_inner_generate_content(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrap_function_wrapper(
        Models,
        _SYNC_STREAM_MODEL_CALL_METHOD,
        _create_instrumented_inner_generate_content_stream(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrap_function_wrapper(
        AsyncModels,
        _ASYNC_MODEL_CALL_METHOD,
        _create_instrumented_inner_async_generate_content(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrap_function_wrapper(
        AsyncModels,
        _ASYNC_STREAM_MODEL_CALL_METHOD,
        _create_instrumented_inner_async_generate_content_stream(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrapped = wrap_function_wrapper(
        "google.genai.models",
        "Models.generate_content",
        _create_instrumented_generate_content(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrapped2 = wrap_function_wrapper(
        "google.genai.models",
        "Models.generate_content_stream",
        _create_instrumented_generate_content_stream(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrapped3 = wrap_function_wrapper(
        "google.genai.models",
        "AsyncModels.generate_content",
        _create_instrumented_async_generate_content(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    wrapped4 = wrap_function_wrapper(
        "google.genai.models",
        "AsyncModels.generate_content_stream",
        _create_instrumented_async_generate_content_stream(
            telemetry_handler,
            generate_content_config_key_allowlist,
        ),
    )
    _set_co_filename(wrapped)
    _set_co_filename(wrapped2)
    _set_co_filename(wrapped3)
    _set_co_filename(wrapped4)
    return snapshot
