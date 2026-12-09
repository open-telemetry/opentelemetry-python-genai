# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import hashlib
import logging
import mimetypes
import posixpath
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from contextlib import ExitStack
from dataclasses import replace
from time import time
from typing import Any, Literal, cast

import fsspec

from opentelemetry.logs import LogRecord
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.trace import INVALID_SPAN, Span
from opentelemetry.util.genai.completion_hook import CompletionHook
from opentelemetry.util.genai.types import (
    BlobPart,
    InputMessage,
    MessagePart,
    OutputMessage,
    ToolDefinition,
    UriPart,
    _convert_generic_parts,
)
from opentelemetry.util.genai.utils import (
    gen_ai_json_dumps,
    object_to_any_value,
)
from opentelemetry.util.types import AnyValue, AttributeValue

_MESSAGE_INDEX_KEY = "index"
_DEFAULT_MAX_QUEUE_SIZE = 20
_DEFAULT_MIN_SIZE_BYTES = 0
_DEFAULT_UPLOAD_PARTS = False
_DEFAULT_FORMAT = "json"
_DEFAULT_PART_CONTENT_TYPE = "application/octet-stream"
_DEFAULT_PART_EXTENSION = ".bin"
_PART_UPLOAD_ATTRIBUTES: tuple[str, ...] = (
    gen_ai_attributes.GEN_AI_INPUT_MESSAGES,
    gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES,
)


Format = Literal["json", "jsonl"]
_FORMATS: tuple[Format, ...] = ("json", "jsonl")

_logger = logging.getLogger(__name__)


def _is_empty_value(value: AnyValue) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, bytes, Sequence, Mapping)):
        return len(value) == 0
    return False


def _serialize_payload(value: object, upload_format: Format) -> bytes | None:
    converted = object_to_any_value(value)
    if _is_empty_value(converted):
        return None
    if (
        upload_format == "jsonl"
        and isinstance(converted, list)
        and all(isinstance(item, dict) for item in converted)
    ):
        # Include an index per line for streaming JSONL readers.
        lines = [
            gen_ai_json_dumps(
                {**cast("dict[str, AnyValue]", item), _MESSAGE_INDEX_KEY: idx},
                sort_keys=True,
            )
            for idx, item in enumerate(converted)
        ]
        return ("\n".join(lines) + "\n").encode("utf-8")
    return (gen_ai_json_dumps(converted, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _attribute_suffix(attr_key: str) -> str:
    return attr_key.removeprefix("gen_ai.").replace(".", "_")


def _hash_payload(payload: bytes) -> str:
    return hashlib.sha256(payload, usedforsecurity=False).hexdigest()


def _part_extension(mime_type: str | None) -> str:
    if not mime_type:
        return _DEFAULT_PART_EXTENSION
    media_type = mime_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return _DEFAULT_PART_EXTENSION
    return mimetypes.guess_extension(media_type) or _DEFAULT_PART_EXTENSION


class UploadCompletionHook(CompletionHook):
    """A completion hook using ``fsspec`` to upload to external storage.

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
        min_size_bytes: int = _DEFAULT_MIN_SIZE_BYTES,
        upload_parts: bool = _DEFAULT_UPLOAD_PARTS,
    ) -> None:
        self._max_queue_size = max_queue_size
        if min_size_bytes < 0:
            raise ValueError(f"Invalid {min_size_bytes=}. Must be >= 0")
        self._min_size_bytes = min_size_bytes
        self._upload_parts = upload_parts
        # fsspec.url_to_fs is poorly typed (returns tuple[Any, Unknown]).
        self._fs, base_path = fsspec.url_to_fs(base_path)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        self._base_path: str = self._fs.unstrip_protocol(base_path)
        self._cache_lock = threading.Lock()
        self.lru_dict: OrderedDict[str, bool] = OrderedDict()
        self.lru_cache_max_size = lru_cache_max_size
        self._in_flight: set[str] = set()
        self._exists_error_logged = False

        if upload_format not in _FORMATS:
            raise ValueError(
                f"Invalid {upload_format=}. Must be one of {_FORMATS}"
            )
        self._format: Format = upload_format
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
                test_path, "wb", content_type=self._content_type
            ) as file:
                file.write(b"\n")
        except Exception as exception:  # pylint: disable=broad-exception-caught
            raise ValueError(
                f"Failed to write file to the following path, upload is not working: {test_path}.\n Got error: {exception}"
            )
        # Try to delete the probe file; ignore failures since delete IAM
        # permissions are not required to use the upload hook.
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

    def _record_cached(self, path: str) -> None:
        if self.lru_cache_max_size <= 0:
            return
        with self._cache_lock:
            self.lru_dict[path] = True
            self.lru_dict.move_to_end(path)
            while len(self.lru_dict) > self.lru_cache_max_size:
                self.lru_dict.popitem(last=False)

    def _build_ref_path(self, attr_key: str, payload: bytes) -> str:
        digest = _hash_payload(payload)
        suffix = _attribute_suffix(attr_key)
        return posixpath.join(
            self._base_path, f"{digest}_{suffix}.{self._format}"
        )

    def _build_part_path(self, payload: bytes, mime_type: str | None) -> str:
        digest = _hash_payload(payload)
        ext = _part_extension(mime_type)
        # Keep part objects flat under _base_path so local fsspec filesystems
        # do not fail on missing subdirectories, and omit the attribute suffix
        # so identical blobs deduplicate across input and output messages.
        return posixpath.join(self._base_path, f"{digest}_part{ext}")

    def _submit_upload(
        self, path: str, payload: bytes, *, content_type: str
    ) -> bool:
        with self._cache_lock:
            if path in self.lru_dict:
                self.lru_dict.move_to_end(path)
                return True
            if path in self._in_flight:
                return True
            # Acquire non-blocking under the lock so concurrent identical
            # payloads coalesce into a single queued upload.
            acquired = self._semaphore.acquire(blocking=False)  # pylint: disable=consider-using-with
            if acquired:
                self._in_flight.add(path)

        if not acquired:
            _logger.warning(
                "upload queue is full, dropping upload %s",
                path,
            )
            return False

        def done(future: Future[None]) -> None:
            try:
                future.result()
            except Exception:  # pylint: disable=broad-except
                _logger.exception("uploader failed")
            finally:
                with self._cache_lock:
                    self._in_flight.discard(path)
                self._semaphore.release()

        try:
            fut = self._executor.submit(
                self._do_upload, path, payload, content_type
            )
            fut.add_done_callback(done)
        except RuntimeError:
            with self._cache_lock:
                self._in_flight.discard(path)
            self._semaphore.release()
            _logger.info(
                "attempting to upload file after UploadCompletionHook.shutdown() was already called"
            )
            return False
        return True

    def _file_exists(self, path: str) -> bool:
        with self._cache_lock:
            if path in self.lru_dict:
                self.lru_dict.move_to_end(path)
                return True
        try:
            # https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.exists
            file_exists = bool(self._fs.exists(path))
        except Exception as ex:  # pylint: disable=broad-except
            with self._cache_lock:
                should_warn = not self._exists_error_logged
                self._exists_error_logged = True
            log_fn = _logger.warning if should_warn else _logger.debug
            log_fn(
                "Failed to check if %s exists; proceeding with upload: %s",
                path,
                ex,
            )
            return False
        if not file_exists:
            return False
        self._record_cached(path)
        return True

    def _do_upload(self, path: str, payload: bytes, content_type: str) -> None:
        if self._file_exists(path):
            return
        with self._fs.open(path, "wb", content_type=content_type) as file:
            file.write(payload)
        self._record_cached(path)

    def _offload_blob_part(self, part: BlobPart) -> MessagePart:
        content = part.content
        if not content or len(content) < self._min_size_bytes:
            return part
        path = self._build_part_path(content, part.mime_type)
        content_type = (
            part.mime_type or ""
        ).strip() or _DEFAULT_PART_CONTENT_TYPE
        if not self._submit_upload(path, content, content_type=content_type):
            return part
        return UriPart(
            mime_type=part.mime_type,
            modality=part.modality,
            uri=path,
        )

    def _offload_message(
        self, message: InputMessage | OutputMessage
    ) -> InputMessage | OutputMessage:
        new_parts: list[MessagePart] | None = None
        for idx, part in enumerate(message.parts):
            if isinstance(part, BlobPart):
                replacement = self._offload_blob_part(part)
                if replacement is not part:
                    if new_parts is None:
                        new_parts = list(message.parts[:idx])
                    new_parts.append(replacement)
                    continue
            if new_parts is not None:
                new_parts.append(part)
        if new_parts is None:
            return message
        # Shallow-copy so caller-owned message and parts objects stay untouched.
        if isinstance(message, InputMessage):
            return replace(message, parts=new_parts)
        return replace(message, parts=new_parts)

    def _offload_parts(self, attributes: dict[str, AttributeValue]) -> None:
        for attr_key in _PART_UPLOAD_ATTRIBUTES:
            value = attributes.get(attr_key)
            if not isinstance(value, Sequence) or isinstance(
                value, (str, bytes)
            ):
                continue
            new_messages: list[AnyValue] | None = None
            for idx, message in enumerate(value):
                if isinstance(message, (InputMessage, OutputMessage)):
                    updated = self._offload_message(message)
                    if updated is not message:
                        if new_messages is None:
                            new_messages = list(value[:idx])
                        new_messages.append(updated)
                        continue
                if new_messages is not None:
                    new_messages.append(message)
            if new_messages is not None:
                attributes[attr_key] = new_messages

    def _upload_attributes(
        self, attributes: Mapping[str, object]
    ) -> dict[str, str]:
        references: dict[str, str] = {}
        for attr_key, value in attributes.items():
            try:
                payload = _serialize_payload(value, self._format)
            except Exception:  # pylint: disable=broad-except
                _logger.exception(
                    "Failed to serialize %s for upload; skipping",
                    attr_key,
                )
                continue
            if payload is None or len(payload) < self._min_size_bytes:
                continue
            path = self._build_ref_path(attr_key, payload)
            if self._submit_upload(
                path, payload, content_type=self._content_type
            ):
                references[f"{attr_key}_ref"] = path
        return references

    def on_content(
        self,
        *,
        attributes: dict[str, AttributeValue],
        span: Span,
        event_attributes: dict[str, AttributeValue] | None = None,
        operation_name: str | None = None,
    ) -> None:
        if not attributes:
            return
        if self._upload_parts:
            self._offload_parts(attributes)
        references = self._upload_attributes(attributes)
        if not references:
            return
        if span.is_recording():
            span.set_attributes(references)
        if event_attributes is not None:
            event_attributes.update(references)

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
        attributes: dict[str, AttributeValue] = {}
        if inputs:
            attributes[gen_ai_attributes.GEN_AI_INPUT_MESSAGES] = inputs
        if outputs:
            attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES] = outputs
        if system_instruction:
            attributes[gen_ai_attributes.GEN_AI_SYSTEM_INSTRUCTIONS] = (
                _convert_generic_parts(system_instruction)
            )
        if tool_definitions:
            attributes[gen_ai_attributes.GEN_AI_TOOL_DEFINITIONS] = (
                tool_definitions
            )
        if not attributes:
            return

        added_event_attributes: dict[str, AttributeValue] | None = (
            {} if log_record is not None else None
        )
        self.on_content(
            attributes=attributes,
            span=span if span is not None else INVALID_SPAN,
            event_attributes=added_event_attributes,
        )
        if log_record is not None and added_event_attributes:
            log_record.attributes = {
                **(log_record.attributes or {}),
                **added_event_attributes,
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
