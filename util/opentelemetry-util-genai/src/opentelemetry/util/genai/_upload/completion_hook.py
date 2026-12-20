# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import hashlib
import json
import logging
import posixpath
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from time import time
from typing import Any, Final, Literal
from uuid import uuid4

import fsspec

from opentelemetry.logs import LogRecord
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.trace import Span
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    InputMessage,
    MessagePart,
    OutputMessage,
    TextPart,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import (
    gen_ai_json_dump,
    object_to_any_value,
)

GEN_AI_INPUT_MESSAGES_REF: Final = (
    gen_ai_attributes.GEN_AI_INPUT_MESSAGES + "_ref"
)
GEN_AI_OUTPUT_MESSAGES_REF: Final = (
    gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES + "_ref"
)
GEN_AI_SYSTEM_INSTRUCTIONS_REF: Final = (
    gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS + "_ref"
)

# TODO: Migrate to gen_ai_attributes constant once available in semconv package
GEN_AI_TOOL_DEFINITIONS = "gen_ai.tool.definitions"
GEN_AI_TOOL_DEFINITIONS_REF: Final = GEN_AI_TOOL_DEFINITIONS + "_ref"

_MESSAGE_INDEX_KEY = "index"
_DEFAULT_MAX_QUEUE_SIZE = 20
_DEFAULT_FORMAT = "json"


Format = Literal["json", "jsonl"]
_FORMATS: tuple[Format, ...] = ("json", "jsonl")

_logger = logging.getLogger(__name__)


@dataclass
class Completion:
    inputs: list[InputMessage] | None
    outputs: list[OutputMessage] | None
    system_instruction: list[MessagePart] | None
    tool_definitions: list[ToolDefinition] | None


@dataclass
class CompletionRefs:
    inputs_ref: str
    outputs_ref: str
    system_instruction_ref: str
    tool_definitions_ref: str


JsonEncodeable = list[dict[str, Any]]

# mapping of upload path and whether the contents were hashed to the filename to function computing upload data dict
UploadData = dict[tuple[str, bool], Callable[[], JsonEncodeable]]


def is_message_part_list_hashable(
    message_parts: Sequence[MessagePart] | None,
) -> bool:
    return bool(message_parts) and all(
        isinstance(x, TextPart) for x in message_parts
    )


def hash_tool_definitions(
    tool_definitions: list[ToolDefinition] | None,
) -> str | None:
    if not tool_definitions:
        return None
    try:
        # Hash the same representation that gets uploaded, so two definitions
        # share a file name only if they produce the same file contents.
        tool_dicts = [
            converted
            for t in tool_definitions
            if isinstance(converted := object_to_any_value(t), dict)
        ]

        encoded_tools = json.dumps(
            tool_dicts,
            sort_keys=True,
        ).encode("utf-8")

        return hashlib.sha256(
            encoded_tools,
            usedforsecurity=False,
        ).hexdigest()

    except (TypeError, AttributeError):
        return None


class UploadCompletionHook(CompletionHook):
    """An completion hook using ``fsspec`` to upload to external storage

    This function can be used as the
    :func:`~opentelemetry.util.genai.completion_hook.load_completion_hook` implementation by
    setting :envvar:`OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK` to ``upload``.
    :envvar:`OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH` must be configured to specify the
    base path for uploads.

    Both the ``fsspec`` and ``opentelemetry-sdk`` packages should be installed, or a no-op
    implementation will be used instead. You can use ``opentelemetry-util-genai[upload]``
    as a requirement to achieve this.
    """

    def __init__(
        self,
        *,
        base_path: str,
        max_queue_size: int = _DEFAULT_MAX_QUEUE_SIZE,
        upload_format: Format = _DEFAULT_FORMAT,
        lru_cache_max_size: int = 1024,
    ) -> None:
        self._max_queue_size = max_queue_size
        # fsspec.url_to_fs is poorly typed (returns tuple[Any, Unknown]).
        self._fs, base_path = fsspec.url_to_fs(base_path)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        self._base_path = self._fs.unstrip_protocol(base_path)
        self.lru_dict: OrderedDict[str, bool] = OrderedDict()
        self.lru_cache_max_size = lru_cache_max_size
        self._lru_lock = threading.Lock()

        if upload_format not in _FORMATS:
            raise ValueError(
                f"Invalid {upload_format=}. Must be one of {_FORMATS}"
            )
        self._format = upload_format
        self._content_type = (
            "application/json"
            if self._format == "json"
            else "application/jsonl"
        )
        test_path = posixpath.join(
            self._base_path,
            f".one_off_test_to_see_if_upload_works.{self._format}",
        )
        try:
            with self._fs.open(
                test_path, "w", content_type=self._content_type
            ) as file:
                file.write("\n")
        except Exception as exception:  # pylint: disable=broad-exception-caught
            raise ValueError(
                f"Failed to write file to the following path, upload is not working: {test_path}.\n Got error: {exception}"
            )
        # Try to delete the file.. But we don't explicitly ask people to grant the GCS delete IAM permission in our
        # docs, so if delete fails just leave the file..
        try:
            self._fs.rm_file(test_path)
        except Exception:  # pylint: disable=broad-exception-caught
            pass

        # Use a ThreadPoolExecutor for its queueing and thread management. The semaphore
        # limits the number of queued tasks. If the queue is full, data will be dropped.
        self._executor = ThreadPoolExecutor(
            max_workers=min(self._max_queue_size, 64)
        )
        self._semaphore = threading.BoundedSemaphore(self._max_queue_size)

    def _lru_contains(self, path: str) -> bool:
        with self._lru_lock:
            if path in self.lru_dict:
                self.lru_dict.move_to_end(path)
                return True
            return False

    def _lru_add(self, path: str) -> None:
        with self._lru_lock:
            self.lru_dict[path] = True
            self.lru_dict.move_to_end(path)
            while len(self.lru_dict) > self.lru_cache_max_size:
                self.lru_dict.popitem(last=False)

    def _submit_all(self, upload_data: UploadData) -> None:
        def done(future: Future[None]) -> None:
            try:
                future.result()
            except Exception:  # pylint: disable=broad-except
                _logger.exception("uploader failed")
            finally:
                self._semaphore.release()

        for (
            path,
            contents_hashed_to_filename,
        ), json_encodeable in upload_data.items():
            if contents_hashed_to_filename and self._lru_contains(path):
                continue
            # could not acquire, drop data
            if not self._semaphore.acquire(blocking=False):  # pylint: disable=consider-using-with
                _logger.warning(
                    "upload queue is full, dropping upload %s",
                    path,
                )
                continue

            try:
                fut = self._executor.submit(
                    self._do_upload,
                    path,
                    contents_hashed_to_filename,
                    json_encodeable,
                )
                fut.add_done_callback(done)
            except RuntimeError:
                _logger.info(
                    "attempting to upload file after UploadCompletionHook.shutdown() was already called"
                )
                self._semaphore.release()

    def _calculate_ref_path(
        self,
        system_instruction: Sequence[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
    ) -> CompletionRefs:
        # TODO: experimental with using the trace_id and span_id, or fetching
        # gen_ai.response.id from the active span.
        system_instruction_hash = None
        if is_message_part_list_hashable(system_instruction):
            # Get a hash of the text.
            system_instruction_hash = hashlib.sha256(
                "\n".join(
                    x.content
                    for x in system_instruction
                    if isinstance(x, TextPart)
                ).encode("utf-8"),
                usedforsecurity=False,
            ).hexdigest()

        tool_definitions_hash = hash_tool_definitions(tool_definitions)

        uuid_str = str(uuid4())
        return CompletionRefs(
            inputs_ref=posixpath.join(
                self._base_path, f"{uuid_str}_inputs.{self._format}"
            ),
            outputs_ref=posixpath.join(
                self._base_path, f"{uuid_str}_outputs.{self._format}"
            ),
            system_instruction_ref=posixpath.join(
                self._base_path,
                f"{system_instruction_hash or uuid_str}_system_instruction.{self._format}",
            ),
            tool_definitions_ref=posixpath.join(
                self._base_path,
                f"{tool_definitions_hash or uuid_str}_tool.definitions.{self._format}",
            ),
        )

    def _file_exists(self, path: str) -> bool:
        if self._lru_contains(path):
            return True
        # https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.exists
        file_exists = self._fs.exists(path)
        # don't cache this because soon the file will exist..
        if not file_exists:
            return False
        self._lru_add(path)
        return True

    def _do_upload(
        self,
        path: str,
        contents_hashed_to_filename: bool,
        json_encodeable: Callable[[], JsonEncodeable],
    ) -> None:
        if contents_hashed_to_filename and self._file_exists(path):
            return
        if self._format == "json":
            # output as a single line with the json messages array
            message_lines = [json_encodeable()]
        else:
            # output as one line per message in the array
            message_lines = json_encodeable()
            # add an index for streaming readers of jsonl
            for message_idx, line in enumerate(message_lines):
                line[_MESSAGE_INDEX_KEY] = message_idx

        with self._fs.open(path, "w", content_type=self._content_type) as file:
            for message in message_lines:
                gen_ai_json_dump(message, file)
                file.write("\n")

        if contents_hashed_to_filename:
            self._lru_add(path)

    def on_completion(
        self,
        *,
        inputs: list[InputMessage],
        outputs: list[OutputMessage],
        system_instruction: list[MessagePart],
        tool_definitions: list[ToolDefinition] | None = None,
        span: Span | None = None,
        log_record: LogRecord | None = None,
        **kwargs: Any,
    ) -> None:
        if not any([inputs, outputs, system_instruction, tool_definitions]):
            return
        # An empty list will not be uploaded.
        completion = Completion(
            inputs=inputs or None,
            outputs=outputs or None,
            system_instruction=system_instruction or None,
            tool_definitions=tool_definitions or None,
        )
        # generate the paths to upload to
        ref_names = self._calculate_ref_path(
            system_instruction, tool_definitions
        )

        def to_dict(
            dataclass_list: list[InputMessage]
            | list[OutputMessage]
            | list[MessagePart]
            | list[ToolDefinition],
        ) -> JsonEncodeable:
            return [
                converted
                for dc in dataclass_list
                if isinstance(converted := object_to_any_value(dc), dict)
            ]

        references = [
            (ref_name, ref, ref_attr, contents_hashed_to_filename)
            for ref_name, ref, ref_attr, contents_hashed_to_filename in [
                (
                    ref_names.inputs_ref,
                    completion.inputs,
                    GEN_AI_INPUT_MESSAGES_REF,
                    False,
                ),
                (
                    ref_names.outputs_ref,
                    completion.outputs,
                    GEN_AI_OUTPUT_MESSAGES_REF,
                    False,
                ),
                (
                    ref_names.system_instruction_ref,
                    completion.system_instruction,
                    GEN_AI_SYSTEM_INSTRUCTIONS_REF,
                    is_message_part_list_hashable(
                        completion.system_instruction
                    ),
                ),
                (
                    ref_names.tool_definitions_ref,
                    completion.tool_definitions,
                    GEN_AI_TOOL_DEFINITIONS_REF,
                    bool(completion.tool_definitions),
                ),
            ]
            if ref  # Filter out empty input/output/sys instruction/tool defs
        ]
        self._submit_all(
            {
                (ref_name, contents_hashed_to_filename): partial(to_dict, ref)
                for ref_name, ref, _, contents_hashed_to_filename in references
            }
        )

        # stamp the refs on telemetry
        references = {ref_attr: name for name, _, ref_attr, _ in references}
        if span:
            span.set_attributes(references)
        if log_record:
            log_record.attributes = {
                **(log_record.attributes or {}),
                **references,
            }

    def shutdown(self, *, timeout_sec: float = 10.0) -> None:
        deadline = time() + timeout_sec

        # Wait for all tasks to finish to flush the queue
        with ExitStack() as stack:
            for _ in range(self._max_queue_size):
                remaining = deadline - time()
                if not self._semaphore.acquire(timeout=remaining):  # pylint: disable=consider-using-with
                    # Couldn't finish flushing all uploads before timeout
                    break

                stack.callback(self._semaphore.release)

            # Queue is flushed and blocked, start shutdown
            self._executor.shutdown(wait=False)
