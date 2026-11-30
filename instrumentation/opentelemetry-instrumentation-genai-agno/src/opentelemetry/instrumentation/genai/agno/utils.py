# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for Agno instrumentation."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from agno.knowledge.document.base import Document
    from agno.knowledge.embedder.base import Embedder
    from agno.metrics import RunMetrics
    from agno.workflow.types import WorkflowMetrics

    def _run_metrics_cls() -> type[RunMetrics]:
        """Return the agno class that carries token usage for a run."""
        ...

else:

    @cache
    def _run_metrics_cls() -> Any:
        """Return the agno class that carries token usage for a run.

        agno 3.0 moved ``agno.models.metrics.Metrics`` to
        ``agno.metrics.RunMetrics``, so read the class from the module the
        installed release ships. Deferred rather than imported at module scope
        so this module stays importable before agno is installed.
        """
        try:
            from agno.metrics import RunMetrics
        except ImportError:  # agno < 3.0
            from agno.models.metrics import Metrics as RunMetrics

        return RunMetrics


from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GenAiProviderNameValues,
)
from opentelemetry.util.genai.invocation import (
    LocalAgentInvocation,
    WorkflowInvocation,
)
from opentelemetry.util.genai.types import (
    FunctionToolDefinition,
    RetrievalDocument,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import (
    gen_ai_json_dumps,
    get_argument,
    object_to_any_value,
)


def safe_int(val: Any) -> int | None:
    """Safely convert a value to int or return None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


# agno reports cache reads and writes outside ``input_tokens`` for the
# Anthropic-shaped model classes: Anthropic itself, Bedrock, and the Vertex AI
# and Azure AI Foundry classes, which inherit the Anthropic ``_get_metrics``
# while carrying their own provider string. OpenAI, Azure and Gemini fold the
# cached part into ``input_tokens``, so adding it there would count the same
# tokens twice. A new provider that inherits the Anthropic accounting belongs
# in this set.
_CACHE_TOKENS_OUTSIDE_INPUT = frozenset(
    {"anthropic", "awsbedrock", "vertexai", "azurefoundry"}
)


def _normalize_provider(provider: str | None) -> str | None:
    """Reduce agno's provider string to the shape the lookup uses.

    agno sets ``provider`` on each model class ("Anthropic", "AwsBedrock"), and
    falls back to ``"{name} ({id})"`` when a model leaves it unset.
    """
    if not provider:
        return None
    name = provider.split(" (")[0]
    return "".join(ch for ch in name.lower() if ch.isalnum())


def total_input_tokens(
    input_tokens: int | None,
    cache_read_input_tokens: int | None,
    cache_write_input_tokens: int | None,
    provider: str | None = None,
) -> int | None:
    """Fold agno's cached prompt tokens into ``gen_ai.usage.input_tokens``.

    Whether the cached tokens belong in the sum depends on the provider: agno
    keeps them outside ``input_tokens`` for Anthropic, Bedrock, Vertex AI and
    Azure AI Foundry, and inside it for OpenAI, Azure and Gemini. An
    unrecognized or missing provider is left unsummed rather than guessed at.

    Returns ``None`` only when agno reported no counts at all. An explicit
    zero is a count: a fully cached prompt can arrive as 0 input alongside a
    non-zero output, and dropping the attribute there would hide it.
    ``record_token_usage`` is what suppresses a wholly empty metric set.
    """
    if (
        input_tokens is None
        and cache_read_input_tokens is None
        and cache_write_input_tokens is None
    ):
        return None
    total = input_tokens or 0
    if _normalize_provider(provider) in _CACHE_TOKENS_OUTSIDE_INPUT:
        total += (cache_read_input_tokens or 0) + (
            cache_write_input_tokens or 0
        )
    return total


def record_token_usage(
    invocation: LocalAgentInvocation | WorkflowInvocation,
    metrics: RunMetrics | WorkflowMetrics | None,
    provider: str | None = None,
    *,
    baseline: UsageBaseline | None = None,
) -> None:
    """Record agno run metrics as ``gen_ai.usage.*`` on an invocation.

    ``provider`` is agno's ``RunOutput.model_provider``; it decides whether the
    cached prompt tokens sit outside ``input_tokens``. When the metrics carry a
    per-model ``details`` breakdown, each entry is normalized with its own
    provider instead, because the aggregate sums every model in the run while
    ``model_provider`` names only the primary one. Workflow results carry a
    ``WorkflowMetrics`` with no token fields, and workflow invocations carry no
    ``input_tokens``, so both are left alone.

    ``baseline`` is the counters the run already reported when this span
    started. agno accumulates a resumed run into the same metrics object, so
    the result of a continuation carries the paused run's tokens too; passing
    the baseline records only what the continuation added.
    """
    if not isinstance(invocation, LocalAgentInvocation) or not isinstance(
        metrics, _run_metrics_cls()
    ):
        return
    if baseline is not None and not baseline.applies_to(metrics):
        # The result carries its own attempt's counts, not the running total,
        # so there is nothing of the earlier span's usage in it.
        baseline = None
    input_tokens = _run_input_tokens(metrics, provider, baseline)
    output_tokens = safe_int(metrics.output_tokens)
    if baseline is not None and output_tokens is not None:
        output_tokens = max(output_tokens - baseline.output_tokens, 0)
    if not any((input_tokens, output_tokens)):
        # All-zero metrics mean agno reported nothing, not that the run used
        # no tokens.
        return
    if input_tokens is not None:
        invocation.input_tokens = input_tokens
    if output_tokens is not None:
        invocation.output_tokens = output_tokens


def _run_input_tokens(
    metrics: RunMetrics,
    provider: str | None,
    baseline: UsageBaseline | None = None,
) -> int | None:
    """The run's input tokens, with cached prompt tokens folded in per model."""
    per_model = _per_model_input_tokens(
        getattr(metrics, "details", None), baseline
    )
    if per_model is not None:
        return per_model
    input_tokens = safe_int(metrics.input_tokens)
    cache_read = safe_int(metrics.cache_read_tokens)
    cache_write = safe_int(metrics.cache_write_tokens)
    if baseline is not None:
        input_tokens = _counted_since(input_tokens, baseline.input_tokens)
        cache_read = _counted_since(cache_read, baseline.cache_read_tokens)
        cache_write = _counted_since(cache_write, baseline.cache_write_tokens)
    return total_input_tokens(
        input_tokens,
        cache_read,
        cache_write,
        provider,
    )


def _counted_since(now: int | None, was: int) -> int | None:
    """A counter's value now less what it held at the baseline."""
    if now is None:
        return None
    return max(now - was, 0)


@dataclass(frozen=True)
class UsageBaseline:
    """The token counters a run had reported when a span started.

    A resumed run keeps accumulating into the same metrics object, so a
    continuation's result repeats the paused run's counts; subtracting this
    baseline is what keeps the second span from billing the same prompt twice.
    """

    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    models: tuple[tuple[str, str, int, int, int], ...] = ()
    source: Any = field(default=None, compare=False)

    def applies_to(self, metrics: Any) -> bool:
        """Whether ``metrics`` is the object this baseline was read from.

        agno accumulates a resumed run into the paused run's metrics, so a
        continuation's numbers are cumulative exactly when the object is the
        same one; a stream that reports a fresh per-attempt object is not.
        """
        return metrics is self.source

    def model_counters(
        self,
    ) -> dict[tuple[str, str], tuple[int, int, int]]:
        """Per-model counters, keyed the way ``details`` entries identify one."""
        return {
            (provider, model_id): (input_tokens, cache_read, cache_write)
            for provider, model_id, input_tokens, cache_read, cache_write in (
                self.models
            )
        }


def usage_baseline(metrics: Any) -> UsageBaseline | None:
    """Snapshot a run's counters, or ``None`` when there is nothing to offset."""
    if not isinstance(metrics, _run_metrics_cls()):
        return None
    models: list[tuple[str, str, int, int, int]] = []
    details = getattr(metrics, "details", None)
    if isinstance(details, dict):
        for entries in cast("dict[str, Any]", details).values():
            if not isinstance(entries, (list, tuple)):
                continue
            for entry in cast("Sequence[Any]", entries):
                models.append(
                    (
                        str(getattr(entry, "provider", "") or ""),
                        str(getattr(entry, "id", "") or ""),
                        safe_int(getattr(entry, "input_tokens", None)) or 0,
                        safe_int(getattr(entry, "cache_read_tokens", None))
                        or 0,
                        safe_int(getattr(entry, "cache_write_tokens", None))
                        or 0,
                    )
                )
    return UsageBaseline(
        source=metrics,
        input_tokens=safe_int(metrics.input_tokens) or 0,
        cache_read_tokens=safe_int(metrics.cache_read_tokens) or 0,
        cache_write_tokens=safe_int(metrics.cache_write_tokens) or 0,
        output_tokens=safe_int(metrics.output_tokens) or 0,
        models=tuple(models),
    )


def _per_model_input_tokens(
    details: Any, baseline: UsageBaseline | None = None
) -> int | None:
    """Sum each model's input tokens, normalizing with that model's provider.

    With ``baseline``, only the tokens a model added since the baseline run are
    counted: a continuation reports the paused run's counts plus its own, and
    the paused part was already recorded on the first span.
    """
    if not isinstance(details, dict):
        return None
    typed = cast("dict[str, Any]", details)
    if not typed:
        return None
    known = baseline.model_counters() if baseline is not None else {}
    total = 0
    counted = False
    for entries in typed.values():
        if not isinstance(entries, (list, tuple)):
            continue
        for entry in cast("Sequence[Any]", entries):
            input_tokens = safe_int(getattr(entry, "input_tokens", None))
            cache_read = safe_int(getattr(entry, "cache_read_tokens", None))
            cache_write = safe_int(getattr(entry, "cache_write_tokens", None))
            if input_tokens is None and cache_read is None:
                continue
            key = (
                str(getattr(entry, "provider", "") or ""),
                str(getattr(entry, "id", "") or ""),
            )
            was_input, was_read, was_write = known.get(key, (0, 0, 0))
            input_tokens = max((input_tokens or 0) - was_input, 0)
            cache_read = max((cache_read or 0) - was_read, 0)
            cache_write = max((cache_write or 0) - was_write, 0)
            counted = True
            total += input_tokens
            if (
                _normalize_provider(getattr(entry, "provider", None))
                in _CACHE_TOKENS_OUTSIDE_INPUT
            ):
                total += cache_read + cache_write
    return total if counted else None


def safe_float(val: Any) -> float | None:
    """Safely convert a value to float or return None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def format_retrieval_document(doc: Document) -> RetrievalDocument:
    """Format an Agno Document into a RetrievalDocument."""
    return RetrievalDocument(
        id=str(doc.id) if doc.id is not None else None,
        score=safe_float(doc.reranking_score),
    )


def format_content(val: object) -> str:
    """Format content into a string, converting structured objects to JSON."""
    if isinstance(val, str):
        return val
    any_value = object_to_any_value(val)
    if any_value is None:
        return str(val)
    return gen_ai_json_dumps(any_value, ensure_ascii=False)


def _get_property_value(obj: Any, property_name: str) -> Any:
    if isinstance(obj, dict):
        return cast(dict[str, Any], obj).get(property_name)

    return getattr(obj, property_name, None)


def _extract_desc(tool: Any) -> str | None:
    desc = _get_property_value(tool, "description")
    if not desc:
        entrypoint = _get_property_value(tool, "entrypoint")
        if entrypoint:
            desc = _get_property_value(entrypoint, "__doc__")
    return str(desc).strip() if desc else None


def prepare_tool_definitions(
    tools: Iterable[Any] | None,
) -> list[ToolDefinition] | None:
    """Extract tool definitions from Agno Agent tools."""
    if not tools:
        return None

    seen_names: set[str] = set()
    definitions: list[ToolDefinition] = []

    def _add_def(name: str, desc: str | None, params: Any) -> None:
        if not name or name in seen_names:
            return
        seen_names.add(name)
        definitions.append(
            FunctionToolDefinition(
                name=name,
                description=desc,
                parameters=params,
            )
        )

    for tool in tools:
        if isinstance(tool, dict):
            if (
                "type" in tool
                and _get_property_value(tool, "type") == "function"
                and isinstance(_get_property_value(tool, "function"), dict)
            ):
                func_dict = _get_property_value(tool, "function")
                _add_def(
                    str(_get_property_value(func_dict, "name") or ""),
                    str(_get_property_value(func_dict, "description"))
                    if _get_property_value(func_dict, "description")
                    is not None
                    else None,
                    _get_property_value(func_dict, "parameters"),
                )
            elif "name" in tool:
                _add_def(
                    str(_get_property_value(tool, "name") or ""),
                    str(_get_property_value(tool, "description"))
                    if _get_property_value(tool, "description") is not None
                    else None,
                    _get_property_value(tool, "parameters"),
                )
        elif hasattr(tool, "functions") or hasattr(tool, "get_functions"):
            try:
                funcs = None
                if hasattr(tool, "get_functions") and callable(
                    _get_property_value(tool, "get_functions")
                ):
                    funcs_fn = _get_property_value(tool, "get_functions")
                    if callable(funcs_fn):
                        funcs = funcs_fn()
                else:
                    funcs = _get_property_value(tool, "functions")
                if isinstance(funcs, dict):
                    sub_defs = prepare_tool_definitions(
                        list(cast(dict[str, Any], funcs).values())
                    )
                    if sub_defs:
                        for defn in sub_defs:
                            _add_def(
                                _get_property_value(defn, "name") or "",
                                _get_property_value(defn, "description"),
                                _get_property_value(defn, "parameters"),
                            )
            except Exception:
                pass
        elif hasattr(tool, "name") and hasattr(tool, "parameters"):
            name = _get_property_value(tool, "name") or ""
            desc = _extract_desc(tool)
            params = _get_property_value(tool, "parameters")
            _add_def(
                str(name),
                desc,
                params,
            )
        elif callable(tool):
            try:
                import agno.tools.function  # pylint: disable=import-outside-toplevel

                fn_cls = _get_property_value(agno.tools.function, "Function")
                func = fn_cls.from_callable(tool)
                name = _get_property_value(func, "name") or ""
                desc = _extract_desc(func)
                params = _get_property_value(func, "parameters")
                _add_def(
                    str(name),
                    desc,
                    params,
                )
            except Exception:
                name = _get_property_value(tool, "__name__") or str(tool)
                desc = _get_property_value(tool, "__doc__")
                _add_def(
                    str(name),
                    str(desc).strip() if desc is not None else None,
                    None,
                )

    return definitions or None


def extract_session_id(
    instance: Any = None,
    args: tuple[Any, ...] | None = None,
    kwargs: dict[str, Any] | None = None,
    run_response: Any = None,
    wrapped: Callable[..., Any] | None = None,
    *,
    is_continue: bool = False,
) -> str | None:
    """Extract session_id from call arguments, instance, or response."""
    if is_continue:
        if run_response is None:
            if wrapped is not None and (args or kwargs):
                run_response = get_argument(
                    "run_response", wrapped, args or (), kwargs or {}
                )
            elif kwargs:
                run_response = kwargs.get("run_response")

        if run_response is not None:
            if (
                session_id := getattr(run_response, "session_id", None)
            ) is not None:
                return str(session_id)
            if instance is not None and (
                (session_id := getattr(instance, "session_id", None))
                is not None
            ):
                return str(session_id)
            return None

    if wrapped is not None and (args or kwargs):
        session_id = get_argument(
            "session_id", wrapped, args or (), kwargs or {}
        )
        if session_id is not None:
            return str(session_id)
    else:
        if kwargs and (session_id := kwargs.get("session_id")) is not None:
            return str(session_id)
        if args and len(args) > 4 and args[4] is not None:
            return str(args[4])
    if instance is not None and (
        (session_id := getattr(instance, "session_id", None)) is not None
    ):
        return str(session_id)
    if run_response is not None and (
        (session_id := getattr(run_response, "session_id", None)) is not None
    ):
        return str(session_id)
    return None


_UNKNOWN_PROVIDER = "unknown"

# Mapping of known embedder class names to provider values.
_CLASS_NAME_TO_PROVIDER: dict[str, str] = {
    "OpenAIEmbedder": GenAiProviderNameValues.OPENAI.value,
    "AzureOpenAIEmbedder": GenAiProviderNameValues.AZURE_AI_OPENAI.value,
    "AwsBedrockEmbedder": GenAiProviderNameValues.AWS_BEDROCK.value,
    "CohereEmbedder": GenAiProviderNameValues.COHERE.value,
    "MistralEmbedder": GenAiProviderNameValues.MISTRAL_AI.value,
    "OllamaEmbedder": "ollama",
    "FireworksEmbedder": "fireworks",
    "TogetherEmbedder": "together",
    "VoyageAIEmbedder": "voyageai",
    "FastEmbedEmbedder": "fastembed",
    "SentenceTransformerEmbedder": "sentence_transformer",
    "HuggingfaceCustomEmbedder": "huggingface",
    "LangDBEmbedder": "langdb",
    "NebiusEmbedder": "nebius",
    "VLLMEmbedder": "vllm",
    "JinaEmbedder": "jina",
}


def resolve_embedder_provider(embedder: Embedder) -> str:
    """Resolve the ``gen_ai.provider.name`` value for an Agno embedder instance."""
    for cls in type(embedder).__mro__:
        name = cls.__name__
        if name in ("GeminiEmbedder", "GoogleEmbedder"):
            vertexai = (
                getattr(embedder, "vertexai", False)
                or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower()
                == "true"
            )
            return (
                GenAiProviderNameValues.GCP_VERTEX_AI.value
                if vertexai
                else GenAiProviderNameValues.GCP_GEMINI.value
            )
        if name in ("OpenAILikeEmbedder", "Embedder"):
            break
        if name in _CLASS_NAME_TO_PROVIDER:
            return _CLASS_NAME_TO_PROVIDER[name]
    return _UNKNOWN_PROVIDER
