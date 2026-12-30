# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import Field, dataclass, fields
from enum import Enum, StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    TypeAlias,
    Union,
    cast,
)

from opentelemetry.util.types import AnyValue

if TYPE_CHECKING:
    from opentelemetry.util.genai._inference_invocation import (  # pylint: disable=useless-import-alias
        LLMInvocation as LLMInvocation,  # noqa: PLC0414
    )
    from opentelemetry.util.genai._invocation import (  # pylint: disable=useless-import-alias
        GenAIInvocation as GenAIInvocation,  # noqa: PLC0414
    )


class ContentCapturingMode(Enum):
    # Do not capture content (default).
    NO_CONTENT = 0
    # Only capture content in spans.
    SPAN_ONLY = 1
    # Only capture content in events.
    EVENT_ONLY = 2
    # Capture content in both spans and events.
    SPAN_AND_EVENT = 3


def _convert_generic_parts(
    parts: Sequence[MessagePart],
) -> Sequence[AnyValue]:
    if not any(isinstance(part, GenericPart) for part in parts):
        return cast(Sequence[AnyValue], parts)

    from opentelemetry.util.genai.utils import (  # pylint: disable=import-outside-toplevel
        object_to_any_value,
    )

    # Generic extensions can use Mapping method names as data fields.
    converted_parts: list[AnyValue] = []
    for part in parts:
        if isinstance(part, GenericPart):
            converted = object_to_any_value(part)
            if converted is not None:
                converted_parts.append(converted)
        else:
            converted_parts.append(part)
    return converted_parts


class _AnyValueMapping(Mapping[str, AnyValue]):
    __dataclass_fields__: ClassVar[dict[str, Field[object]]]
    _SANITIZE: ClassVar[frozenset[str]] = frozenset()
    _KEEP_NONE: ClassVar[frozenset[str]] = frozenset()

    def __getitem__(self, key: str) -> AnyValue:
        if key not in self._present_fields():
            raise KeyError(key)
        value = getattr(self, key)
        if key not in self._SANITIZE:
            return value

        from opentelemetry.util.genai.utils import (  # pylint: disable=import-outside-toplevel
            object_to_any_value,
        )

        return object_to_any_value(value)

    def __iter__(self) -> Iterator[str]:
        return iter(self._present_fields())

    def __len__(self) -> int:
        return len(self._present_fields())

    def _present_fields(self) -> list[str]:
        return [
            field.name
            for field in fields(self)
            if getattr(self, field.name) is not None
            or field.name in self._KEEP_NONE
        ]

    def __bool__(self) -> bool:
        return True


@dataclass()
class GenericPart:
    """Represents an arbitrary message part with any type and properties.
    This allows for extensibility with custom message part types.

    This model is specified as part of semconv in `GenAI messages Python models - GenericPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.

    .. deprecated:: 1.3b0
        Semconv defines ``GenericPart`` so the schema accepts future and custom
        part types. Instrumentations should use a specific part type or drop
        the content.
    """

    type: str


@dataclass()
class ToolCallRequestPart(_AnyValueMapping):
    """Represents a tool call requested by the model (message part only).

    Use this for tool calls in message history. For execution tracking with spans
    and metrics, use ToolInvocation instead.

    This model is specified as part of semconv in `GenAI messages Python models - ToolCallRequestPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    _SANITIZE: ClassVar[frozenset[str]] = frozenset({"arguments"})

    arguments: Any
    name: str
    id: str | None
    type: Literal["tool_call"] = "tool_call"


@dataclass()
class ToolCallResponsePart(_AnyValueMapping):
    """Represents a tool call result sent to the model or a built-in tool call outcome and details

    This model is specified as part of semconv in `GenAI messages Python models - ToolCallResponsePart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    _SANITIZE: ClassVar[frozenset[str]] = frozenset({"response"})
    _KEEP_NONE: ClassVar[frozenset[str]] = frozenset({"response"})

    response: Any
    id: str | None
    type: Literal["tool_call_response"] = "tool_call_response"


@dataclass()
class ServerToolCallPart(_AnyValueMapping):
    """Represents a server-side tool call.

    Server tool calls are executed by the model provider on the server side rather
    than by the client application. Provider-specific tools (e.g., code_interpreter,
    web_search) can have well-defined schemas defined by the respective providers.

    This model is specified as part of semconv in `GenAI messages Python models - ServerToolCallPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    _SANITIZE: ClassVar[frozenset[str]] = frozenset({"server_tool_call"})

    name: str
    server_tool_call: Any
    id: str | None = None
    type: Literal["server_tool_call"] = "server_tool_call"


@dataclass()
class ServerToolCallResponsePart(_AnyValueMapping):
    """Represents a server-side tool call response.

    Contains the outcome and details of a server tool execution. Provider-specific
    tools (e.g., code_interpreter, web_search) can have well-defined response schemas
    defined by the respective providers.

    This model is specified as part of semconv in `GenAI messages Python models - ServerToolCallResponsePart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    _SANITIZE: ClassVar[frozenset[str]] = frozenset(
        {"server_tool_call_response"}
    )

    server_tool_call_response: Any
    id: str | None = None
    type: Literal["server_tool_call_response"] = "server_tool_call_response"


@dataclass()
class TextPart(_AnyValueMapping):
    """Represents text content sent to or received from the model

    This model is specified as part of semconv in `GenAI messages Python models - TextPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    content: str
    type: Literal["text"] = "text"


@dataclass()
class ReasoningPart(_AnyValueMapping):
    """Represents reasoning/thinking content received from the model

    This model is specified as part of semconv in `GenAI messages Python models - ReasoningPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    content: str
    type: Literal["reasoning"] = "reasoning"


@dataclass()
class TranscriptionPart(_AnyValueMapping):
    """Represents a text transcript of spoken audio, captured as a standalone part.

    This model is specified as part of semconv in `GenAI messages Python models - TranscriptionPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    content: str
    type: Literal["transcription"] = "transcription"


@dataclass()
class CompactionPart(_AnyValueMapping):
    """Represents a server-side context compaction event.

    A bare ``CompactionPart`` (only ``type`` set) is the common case: it
    records that the provider compacted the conversation without
    returning an unencrypted summary. Requiring a payload field would
    make providers that only return an opaque continuity value (e.g.
    Anthropic) impossible to represent correctly.

    This model is specified as part of semconv in `GenAI messages Python models - CompactionPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    id: str | None = None
    content: str | None = None
    type: Literal["compaction"] = "compaction"


class Modality(StrEnum):
    """Well-known content and token modalities.

    Based on the `GenAI messages Python models - Modality
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    Token setters record only ``TEXT``, ``IMAGE``, and ``AUDIO``; other
    modalities are ignored. Message parts accept all members and plain
    strings for provider-specific modalities.
    """

    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    DOCUMENT = "document"


ModalityTokens: TypeAlias = Iterable[tuple[Modality | str, int | None]]
"""A per-modality token breakdown, as ``(modality, token count)`` pairs.

The modality may be a plain string or an enum member carrying one as its
``value``, so a provider SDK's own enum can be passed straight through.
Token setters record only text, image, and audio; other modalities are ignored.
"""


@dataclass()
class BlobPart(_AnyValueMapping):
    """Represents binary data sent inline to the model

    ``content`` may be omitted (``None``) when an instrumentation observes an
    inline blob without capturing its payload bytes.

    This model is specified as part of semconv in `GenAI messages Python models - BlobPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    mime_type: str | None
    modality: Modality | str
    content: bytes | None = None
    type: Literal["blob"] = "blob"


@dataclass()
class FilePart(_AnyValueMapping):
    """Represents an external file referenced by file ID

    This model is specified as part of semconv in `GenAI messages Python models - FilePart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    mime_type: str | None
    modality: Modality | str
    file_id: str
    type: Literal["file"] = "file"


@dataclass()
class UriPart(_AnyValueMapping):
    """Represents an external file referenced by URI

    This model is specified as part of semconv in `GenAI messages Python models - UriPart
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    mime_type: str | None
    modality: Modality | str
    uri: str
    type: Literal["uri"] = "uri"


# Deprecated names for the message part classes, kept for backwards compatibility.
# Delete this block once the deprecation period ends.

ToolCallRequest = ToolCallRequestPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`ToolCallRequestPart`, kept for backwards compatibility.
"""

ToolCallResponse = ToolCallResponsePart
"""
.. deprecated:: 1.2b0
    Alias of :class:`ToolCallResponsePart`, kept for backwards compatibility.
"""

ServerToolCall = ServerToolCallPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`ServerToolCallPart`, kept for backwards compatibility.
"""

ServerToolCallResponse = ServerToolCallResponsePart
"""
.. deprecated:: 1.2b0
    Alias of :class:`ServerToolCallResponsePart`, kept for backwards compatibility.
"""

Text = TextPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`TextPart`, kept for backwards compatibility.
"""

Reasoning = ReasoningPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`ReasoningPart`, kept for backwards compatibility.
"""

Blob = BlobPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`BlobPart`, kept for backwards compatibility.
"""

File = FilePart
"""
.. deprecated:: 1.2b0
    Alias of :class:`FilePart`, kept for backwards compatibility.
"""

Uri = UriPart
"""
.. deprecated:: 1.2b0
    Alias of :class:`UriPart`, kept for backwards compatibility.
"""


@dataclass()
class FunctionToolDefinition(_AnyValueMapping):
    """Represents a function tool definition sent to the model"""

    _SANITIZE: ClassVar[frozenset[str]] = frozenset({"parameters"})

    name: str
    description: str | None
    parameters: Any
    type: Literal["function"] = "function"


@dataclass()
class GenericToolDefinition(_AnyValueMapping):
    """Represents a generic tool definition sent to the model"""

    name: str
    type: str


ToolDefinition = Union[FunctionToolDefinition, GenericToolDefinition]

MessagePart = Union[
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ServerToolCallPart,
    ServerToolCallResponsePart,
    BlobPart,
    FilePart,
    UriPart,
    ReasoningPart,
    TranscriptionPart,
    CompactionPart,
    GenericPart,  # Deprecated, kept for backwards compatibility.
]


FinishReason = Literal[
    "content_filter", "error", "length", "stop", "tool_call", "compaction"
]


# Semconv schemas: model/gen-ai/gen-ai-{input,output}-messages.json (pinned by SEMCONV_GENAI_REF).
class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# GenericPart is deprecated, kept for backwards compatibility.
SystemInstructionPart = Union[TextPart, GenericPart]


class _MessageMapping(_AnyValueMapping):
    parts: list[MessagePart]

    def __getitem__(self, key: str) -> AnyValue:
        if key == "parts":
            return _convert_generic_parts(self.parts)
        return super().__getitem__(key)


@dataclass()
class InputMessage(_MessageMapping):
    role: str
    parts: list[MessagePart]
    name: str | None = None


@dataclass()
class OutputMessage(_MessageMapping):
    role: str
    parts: list[MessagePart]
    finish_reason: str | FinishReason | None = None
    """Deprecated. Report finish reasons in ``gen_ai.response.finish_reasons`` instead."""
    name: str | None = None


@dataclass()
class RetrievalDocument(_AnyValueMapping):
    """Represents a document retrieved from a vector database or search system.

    Mirrors the `GenAI retrieval Python model - RetrievalDocument
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    id: str | None = None
    score: float | None = None


@dataclass()
class MemoryRecord(_AnyValueMapping):
    """Represents a single memory record stored in or retrieved from a memory store.

    Mirrors the `GenAI memory Python model - MemoryRecord
    <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py>`__.
    """

    _SANITIZE: ClassVar[frozenset[str]] = frozenset({"content", "metadata"})

    content: AnyValue = None
    id: str | None = None
    metadata: Mapping[str, AnyValue] | None = None
    score: float | None = None


# Callback an instrumentor may supply to derive the error.type attribute from a
# provider exception.
# Returns None to fall back to the exception's fully qualified type name.
ErrorTypeResolver: TypeAlias = Callable[[BaseException], "str | None"]


@dataclass
class Error:
    message: str | None
    type: str
    """The ``error.type`` attribute value. A short, low-cardinality string (an
    exception type name, an error code, etc.) — not necessarily a Python
    exception class."""
    exception: BaseException | None = None
    """The originating exception, when the error was produced from one; ``None``
    when built from an explicit ``type``/``message``."""

    @classmethod
    def from_exception(
        cls,
        exception: BaseException,
        type_resolver: ErrorTypeResolver | None = None,
    ) -> Error:
        """Build an ``Error`` from an exception, deriving ``type`` and ``message``."""
        from opentelemetry.util.genai.utils import (  # pylint: disable=import-outside-toplevel
            fq_exception_type,
        )

        error_type = type_resolver(exception) if type_resolver else None
        if error_type is None and hasattr(exception, "_gen_ai_error_type"):
            error_type = getattr(exception, "_gen_ai_error_type")
        return cls(
            message=str(exception),
            type=error_type or fq_exception_type(exception),
            exception=exception,
        )


def __getattr__(name: str) -> object:
    if name == "GenAIInvocation":
        import opentelemetry.util.genai.invocation as _inv  # pylint: disable=import-outside-toplevel

        return _inv.GenAIInvocation
    if name == "LLMInvocation":
        from opentelemetry.util.genai._inference_invocation import (  # pylint: disable=import-outside-toplevel
            LLMInvocation,
        )

        return LLMInvocation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
