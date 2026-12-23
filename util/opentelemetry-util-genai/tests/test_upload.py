# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0


# pylint: disable=no-name-in-module
import hashlib
import json
import logging
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from platform import python_implementation
from typing import Any
from unittest import TestCase, skipIf
from unittest.mock import ANY, MagicMock, patch

import fsspec

from opentelemetry.logs import LogRecord
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.test.test_base import TestBase
from opentelemetry.util.genai import types
from opentelemetry.util.genai._upload.completion_hook import (
    UploadCompletionHook,
    _serialize_payload,
)
from opentelemetry.util.genai.handler import TelemetryHandler

# Use MemoryFileSystem for testing
# https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.implementations.memory.MemoryFileSystem
BASE_PATH = "memory://"
MAXSIZE = 5
FAKE_INPUTS = [
    types.InputMessage(
        role="user",
        parts=[types.TextPart(content="What is the capital of France?")],
    ),
    types.InputMessage(
        role="assistant",
        parts=[
            types.ToolCallRequestPart(
                id="get_capital_0",
                name="get_capital",
                arguments={"city": "Paris"},
            )
        ],
    ),
    types.InputMessage(
        role="user",
        parts=[
            types.ToolCallResponsePart(
                id="get_capital_0", response={"capital": "Paris"}
            )
        ],
    ),
]
FAKE_OUTPUTS = [
    types.OutputMessage(
        role="assistant",
        parts=[types.TextPart(content="Paris")],
        finish_reason="stop",
    ),
]
FAKE_SYSTEM_INSTRUCTION = [
    types.TextPart(content="You are a helpful assistant.")
]

FAKE_TOOL_DEFINITIONS: list[types.ToolDefinition] = [
    types.FunctionToolDefinition(
        name="test_tool",
        description="does something",
        parameters=None,
        type="function",
    ),
]

EXPECTED_INPUTS_JSON = (
    '[{"parts":[{"content":"What is the capital of France?","type":"text"}],"role":"user"},'
    '{"parts":[{"arguments":{"city":"Paris"},"id":"get_capital_0","name":"get_capital","type":"tool_call"}],"role":"assistant"},'
    '{"parts":[{"id":"get_capital_0","response":{"capital":"Paris"},"type":"tool_call_response"}],"role":"user"}]\n'
)
EXPECTED_OUTPUTS_JSON = '[{"finish_reason":"stop","parts":[{"content":"Paris","type":"text"}],"role":"assistant"}]\n'
EXPECTED_SYSTEM_INSTRUCTION_JSON = (
    '[{"content":"You are a helpful assistant.","type":"text"}]\n'
)
EXPECTED_TOOL_DEFINITIONS_JSON = (
    '[{"description":"does something","name":"test_tool","type":"function"}]\n'
)


def _sha256_hex(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class ThreadSafeMagicMock(MagicMock):
    def __init__(self, *args, **kwargs) -> None:
        self.__dict__["_lock"] = threading.Lock()
        super().__init__(*args, **kwargs)

    def _increment_mock_call(self, /, *args, **kwargs):
        with self.__dict__["_lock"]:
            super()._increment_mock_call(*args, **kwargs)


class TestSerializePayload(TestCase):
    def test_empty_values_return_none(self) -> None:
        for value in (None, "", b"", [], {}, [object()]):
            with self.subTest(value=value):
                self.assertIsNone(_serialize_payload(value, "json"))
                self.assertIsNone(_serialize_payload(value, "jsonl"))

    def test_falsy_scalars_are_preserved(self) -> None:
        for value, expected in (
            (0, b"0\n"),
            (0.0, b"0.0\n"),
            (False, b"false\n"),
        ):
            with self.subTest(value=value):
                self.assertEqual(_serialize_payload(value, "json"), expected)
                self.assertEqual(_serialize_payload(value, "jsonl"), expected)

    def test_non_list_of_dict_shapes_in_json_and_jsonl(self) -> None:
        cases: list[tuple[object, bytes]] = [
            ("what is the weather?", b'"what is the weather?"\n'),
            ({"b": 1, "a": 2}, b'{"a":2,"b":1}\n'),
            (["x", "y"], b'["x","y"]\n'),
            ([{"a": 1}, "mixed"], b'[{"a":1},"mixed"]\n'),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_serialize_payload(value, "json"), expected)
                self.assertEqual(_serialize_payload(value, "jsonl"), expected)

    def test_dict_key_order_produces_identical_bytes(self) -> None:
        self.assertEqual(
            _serialize_payload({"b": {"y": 2, "x": 1}, "a": 0}, "json"),
            _serialize_payload({"a": 0, "b": {"x": 1, "y": 2}}, "json"),
        )


class TestUploadCompletionHook(TestCase):
    def setUp(self):
        self._fsspec_patcher = patch(
            "opentelemetry.util.genai._upload.completion_hook.fsspec"
        )
        mock_fsspec = self._fsspec_patcher.start()
        self.mock_fs = ThreadSafeMagicMock()
        mock_fsspec.url_to_fs.return_value = self.mock_fs, ""
        self.mock_fs.unstrip_protocol.return_value = BASE_PATH
        self.mock_fs.exists.return_value = False

        self.hook = UploadCompletionHook(
            base_path=BASE_PATH, max_queue_size=MAXSIZE, lru_cache_max_size=5
        )
        # 1 upload is done when creating the UploadHook to ensure upload works. Reset mock.
        self.mock_fs.reset_mock()

    def tearDown(self) -> None:
        self.hook.shutdown()
        self._fsspec_patcher.stop()

    @contextmanager
    def block_upload(self):
        unblock_upload = threading.Event()

        def blocked_upload(*args: Any, **kwargs: Any):
            unblock_upload.wait()
            return MagicMock()

        try:
            self.mock_fs.open.side_effect = blocked_upload
            yield
        finally:
            unblock_upload.set()

    def test_shutdown_no_items(self):
        self.hook.shutdown()

    @skipIf(
        python_implementation().lower() == "pypy",
        "fails randomly on pypy: https://github.com/open-telemetry/opentelemetry-python-contrib/issues/3812",
    )
    def test_upload_then_shutdown(self):
        self.hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
        )
        # all items should be consumed
        self.hook.shutdown()
        # TODO: https://github.com/open-telemetry/opentelemetry-python-contrib/issues/3812 fix flaky test that requires sleep.
        time.sleep(0.5)
        self.assertEqual(
            self.mock_fs.open.call_count,
            4,
            "should have uploaded 4 files",
        )

    def test_failed_upload_causes_initializer_to_throw(self):
        self.mock_fs.open.side_effect = ValueError("Failed for some reason!")
        with self.assertRaisesRegex(
            ValueError,
            "Failed to write file to the following path, upload is not working:",
        ):
            UploadCompletionHook(
                base_path=BASE_PATH,
                max_queue_size=MAXSIZE,
                lru_cache_max_size=5,
            )

    def test_lru_cache_works(self):
        record = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=[],
            log_record=record,
        )
        # Wait a bit for file upload to finish..
        time.sleep(0.5)
        self.assertIsNotNone(record.attributes)
        self.assertTrue(
            self.hook._file_exists(
                record.attributes["gen_ai.system_instructions_ref"]
            )
        )
        # LRU cache has a size of 5. So only AFTER 5 uploads should the original file be removed from the cache.
        for iteration in range(5):
            self.assertTrue(
                record.attributes["gen_ai.system_instructions_ref"]
                in self.hook.lru_dict
            )
            self.hook.on_completion(
                inputs=[],
                outputs=[],
                system_instruction=[types.TextPart(content=str(iteration))],
                tool_definitions=[],
            )
        self.hook.shutdown()
        self.assertFalse(
            record.attributes["gen_ai.system_instructions_ref"]
            in self.hook.lru_dict
        )

    def test_lru_cache_disabled_when_max_size_zero(self):
        hook = UploadCompletionHook(
            base_path=BASE_PATH, max_queue_size=MAXSIZE, lru_cache_max_size=0
        )
        self.addCleanup(hook.shutdown)
        self.mock_fs.reset_mock()

        hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=[],
        )
        hook.shutdown()
        self.assertEqual(len(hook.lru_dict), 0)
        self.assertEqual(self.mock_fs.exists.call_count, 1)

    def test_upload_when_inputs_outputs_empty(self):
        record = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=[],
            log_record=record,
        )
        # all items should be consumed
        self.hook.shutdown()

        self.assertEqual(
            self.mock_fs.open.call_count,
            1,
            "should have uploaded 1 file",
        )
        self.assertIsNotNone(record.attributes)
        for ref_key in [
            "gen_ai.input.messages_ref",
            "gen_ai.output.messages_ref",
            "gen_ai.system_instructions_ref",
        ]:
            if ref_key == "gen_ai.system_instructions_ref":
                self.assertIn(ref_key, record.attributes)
            else:
                self.assertNotIn(ref_key, record.attributes)

    def test_upload_blocked_drops_and_omits_ref(self):
        with self.block_upload():
            for idx in range(MAXSIZE):
                self.hook.on_completion(
                    inputs=[],
                    outputs=[],
                    system_instruction=[
                        types.TextPart(content=f"instruction-{idx}")
                    ],
                )

            self.assertLessEqual(
                self.mock_fs.open.call_count,
                MAXSIZE,
                f"uploader should only be called {MAXSIZE=} times",
            )

            dropped_record = LogRecord()
            with self.assertLogs(level=logging.WARNING) as logs:
                self.hook.on_completion(
                    inputs=[],
                    outputs=[],
                    system_instruction=[
                        types.TextPart(content="instruction-overflow")
                    ],
                    log_record=dropped_record,
                )

            self.assertIn(
                "upload queue is full, dropping upload", logs.output[0]
            )
            self.assertIsNone(dropped_record.attributes)

    def test_in_flight_duplicate_uploads_are_coalesced(self):
        records: list[LogRecord] = []
        with self.block_upload():
            for _ in range(MAXSIZE + 2):
                record = LogRecord()
                self.hook.on_completion(
                    inputs=FAKE_INPUTS,
                    outputs=[],
                    system_instruction=[],
                    log_record=record,
                )
                records.append(record)

        self.hook.shutdown()
        self.assertEqual(self.mock_fs.open.call_count, 1)
        refs = {
            record.attributes["gen_ai.input.messages_ref"]
            for record in records
            if record.attributes is not None
        }
        self.assertEqual(len(refs), 1)
        self.assertTrue(all(r.attributes is not None for r in records))

    def test_failed_upload_clears_in_flight_for_retry(self):
        first_failed = threading.Event()
        attempts = 0

        def fail_once(*args: Any, **kwargs: Any):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                first_failed.set()
                raise RuntimeError("transient error")
            return MagicMock()

        self.mock_fs.open.side_effect = fail_once

        with self.assertLogs(level=logging.ERROR):
            self.hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=[],
                system_instruction=[],
            )
            self.assertTrue(first_failed.wait(timeout=5))
            deadline = time.monotonic() + 5
            while self.hook._in_flight and time.monotonic() < deadline:
                time.sleep(0.01)

        self.assertEqual(len(self.hook.lru_dict), 0)
        self.assertEqual(len(self.hook._in_flight), 0)

        self.hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=[],
            system_instruction=[],
        )
        self.hook.shutdown()
        self.assertEqual(attempts, 2)
        self.assertEqual(len(self.hook.lru_dict), 1)

    def test_exists_failure_warns_once_and_proceeds_with_upload(self):
        self.mock_fs.exists.side_effect = PermissionError("write-only bucket")

        with self.assertLogs(
            "opentelemetry.util.genai._upload.completion_hook",
            level=logging.DEBUG,
        ) as logs:
            for idx in range(2):
                self.hook.on_completion(
                    inputs=[],
                    outputs=[],
                    system_instruction=[types.TextPart(content=f"item-{idx}")],
                )
            self.hook.shutdown()

        self.assertEqual(self.mock_fs.open.call_count, 2)
        warnings = [r for r in logs.records if r.levelno == logging.WARNING]
        debugs = [r for r in logs.records if r.levelno == logging.DEBUG]
        self.assertEqual(len(warnings), 1)
        self.assertIn("proceeding with upload", warnings[0].message)
        self.assertEqual(len(debugs), 1)

    def test_serialization_failure_skips_only_failing_attribute(self):
        bad_tool = types.FunctionToolDefinition(
            name="huge_int_tool",
            description=None,
            parameters={"n": 10**5000},
            type="function",
        )
        record = LogRecord()
        with self.assertLogs(level=logging.ERROR) as logs:
            self.hook.on_completion(
                inputs=[],
                outputs=[],
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=[bad_tool],
                log_record=record,
            )
            self.hook.shutdown()

        self.assertIn("gen_ai.tool.definitions", logs.output[0])
        self.assertIsNotNone(record.attributes)
        self.assertNotIn("gen_ai.tool.definitions_ref", record.attributes)
        self.assertIn("gen_ai.system_instructions_ref", record.attributes)
        self.assertEqual(self.mock_fs.open.call_count, 1)

    def test_invalid_min_size_bytes(self):
        with self.assertRaisesRegex(ValueError, "Invalid min_size_bytes"):
            UploadCompletionHook(base_path=BASE_PATH, min_size_bytes=-1)

    def test_min_size_bytes_skips_smaller_payloads(self):
        exact_size = len(EXPECTED_OUTPUTS_JSON.encode("utf-8"))
        hook = UploadCompletionHook(
            base_path=BASE_PATH,
            max_queue_size=MAXSIZE,
            min_size_bytes=exact_size,
        )
        self.addCleanup(hook.shutdown)
        self.mock_fs.reset_mock()

        record = LogRecord()
        hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=[],
            log_record=record,
        )
        hook.shutdown()

        self.assertIsNotNone(record.attributes)
        # FAKE_SYSTEM_INSTRUCTION is shorter than FAKE_OUTPUTS; FAKE_OUTPUTS matches exact_size.
        self.assertNotIn("gen_ai.system_instructions_ref", record.attributes)
        self.assertIn("gen_ai.output.messages_ref", record.attributes)
        self.assertIn("gen_ai.input.messages_ref", record.attributes)
        self.assertEqual(self.mock_fs.open.call_count, 2)

    def test_concurrent_uploads_are_thread_safe(self):
        hook = UploadCompletionHook(
            base_path=BASE_PATH, max_queue_size=16, lru_cache_max_size=4
        )
        self.addCleanup(hook.shutdown)
        errors: list[BaseException] = []

        def worker(thread_id: int) -> None:
            try:
                for idx in range(25):
                    hook.on_completion(
                        inputs=[],
                        outputs=[],
                        system_instruction=[
                            types.TextPart(
                                content=f"msg-{(thread_id + idx) % 8}"
                            )
                        ],
                    )
            except BaseException as exc:  # pylint: disable=broad-except
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            for future in futures:
                future.result()

        hook.shutdown()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(hook.lru_dict), 4)
        self.assertEqual(len(hook._in_flight), 0)

    def test_shutdown_timeout(self):
        with self.block_upload():
            self.hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=FAKE_OUTPUTS,
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=FAKE_TOOL_DEFINITIONS,
            )

            # shutdown should timeout and return even though there are still items in the queue
            self.hook.shutdown(timeout_sec=0.01)

    def test_failed_upload_logs(self):
        self.mock_fs.open.side_effect = RuntimeError("failed to upload")

        with self.assertLogs(level=logging.ERROR) as logs:
            self.hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=FAKE_OUTPUTS,
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=FAKE_TOOL_DEFINITIONS,
            )
            self.hook.shutdown()

        self.assertIn("uploader failed", logs.output[0])

    def test_invalid_upload_format(self):
        with self.assertRaisesRegex(ValueError, "Invalid upload_format"):
            UploadCompletionHook(base_path=BASE_PATH, upload_format="invalid")

    def test_upload_format_sets_content_type(self):
        for upload_format, expect_content_type in (
            ("json", "application/json"),
            ("jsonl", "application/jsonl"),
        ):
            hook = UploadCompletionHook(
                base_path=BASE_PATH, upload_format=upload_format
            )
            self.addCleanup(hook.shutdown)

            hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=FAKE_OUTPUTS,
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=FAKE_TOOL_DEFINITIONS,
            )
            hook.shutdown()

            self.mock_fs.open.assert_called_with(
                ANY, "wb", content_type=expect_content_type
            )

    def test_upload_after_shutdown_logs_and_omits_refs(self):
        self.hook.shutdown()
        record = LogRecord()
        with self.assertLogs(level=logging.INFO) as logs:
            self.hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=FAKE_OUTPUTS,
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=FAKE_TOOL_DEFINITIONS,
                log_record=record,
            )
        self.assertEqual(len(logs.output), 4)
        self.assertIn(
            "attempting to upload file after UploadCompletionHook.shutdown() was already called",
            logs.output[0],
        )
        self.assertIsNone(record.attributes)

    def test_threadpool_max_workers(self):
        for max_queue_size, expect_threadpool_workers in ((10, 10), (100, 64)):
            with patch(
                "opentelemetry.util.genai._upload.completion_hook.ThreadPoolExecutor"
            ) as mock:
                hook = UploadCompletionHook(
                    base_path=BASE_PATH, max_queue_size=max_queue_size
                )
                self.addCleanup(hook.shutdown)
                mock.assert_called_once_with(
                    max_workers=expect_threadpool_workers
                )


class TestUploadCompletionHookIntegration(TestBase):
    def setUp(self):
        super().setUp()
        fsspec.filesystem("memory").store.clear()
        self.hook = UploadCompletionHook(base_path=BASE_PATH)

    def tearDown(self):
        super().tearDown()
        self.hook.shutdown()
        fsspec.filesystem("memory").store.clear()

    def assert_fsspec_equal(self, path: str, value: str) -> None:
        with fsspec.open(path, "r") as file:
            self.assertEqual(file.read(), value)

    def test_system_instruction_is_hashed_to_avoid_reupload(self):
        expected_content = (
            '[{"content":"You are a helpful assistant.","type":"text"},'
            '{"content":"You will do your best.","type":"text"}]\n'
        )
        expected_file_name = f"memory://{_sha256_hex(expected_content)}_system_instructions.json"
        with fsspec.open(expected_file_name, "wb") as file:
            file.write(b"sentinel")

        system_instructions = [
            types.TextPart(content="You are a helpful assistant."),
            types.TextPart(content="You will do your best."),
        ]
        record = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=system_instructions,
            tool_definitions=[],
            log_record=record,
        )
        self.hook.shutdown()
        self.assertIsNotNone(record.attributes)
        self.assertEqual(
            record.attributes["gen_ai.system_instructions_ref"],
            expected_file_name,
        )
        self.assert_fsspec_equal(expected_file_name, "sentinel")

    def test_system_instruction_newline_does_not_collide(self):
        record_single = LogRecord()
        record_split = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[types.TextPart(content="a\nb")],
            log_record=record_single,
        )
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[
                types.TextPart(content="a"),
                types.TextPart(content="b"),
            ],
            log_record=record_split,
        )
        self.hook.shutdown()
        self.assertIsNotNone(record_single.attributes)
        self.assertIsNotNone(record_split.attributes)
        self.assertNotEqual(
            record_single.attributes["gen_ai.system_instructions_ref"],
            record_split.attributes["gen_ai.system_instructions_ref"],
        )

    def test_system_instruction_non_text_part_is_hashed(self):
        part: Any = {"type": "custom", "content": "extra"}
        record1 = LogRecord()
        record2 = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[part],
            log_record=record1,
        )
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[{"content": "extra", "type": "custom"}],
            log_record=record2,
        )
        self.hook.shutdown()
        self.assertIsNotNone(record1.attributes)
        self.assertIsNotNone(record2.attributes)
        self.assertEqual(
            record1.attributes["gen_ai.system_instructions_ref"],
            record2.attributes["gen_ai.system_instructions_ref"],
        )

    def test_inputs_and_outputs_are_hashed_to_avoid_reupload(self):
        expected_input_ref = (
            f"memory://{_sha256_hex(EXPECTED_INPUTS_JSON)}_input_messages.json"
        )
        expected_output_ref = f"memory://{_sha256_hex(EXPECTED_OUTPUTS_JSON)}_output_messages.json"
        with fsspec.open(expected_input_ref, "wb") as file:
            file.write(b"existing-in")
        with fsspec.open(expected_output_ref, "wb") as file:
            file.write(b"existing-out")

        record = LogRecord()
        self.hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=[],
            log_record=record,
        )
        self.hook.shutdown()

        self.assertIsNotNone(record.attributes)
        self.assertEqual(
            record.attributes["gen_ai.input.messages_ref"], expected_input_ref
        )
        self.assertEqual(
            record.attributes["gen_ai.output.messages_ref"],
            expected_output_ref,
        )
        self.assert_fsspec_equal(expected_input_ref, "existing-in")
        self.assert_fsspec_equal(expected_output_ref, "existing-out")

    def test_tool_definitions_is_hashed_to_avoid_reupload(self):
        expected_content = '[{"description":"does something","name":"some_tool","type":"function"}]\n'
        expected_file_name = (
            f"memory://{_sha256_hex(expected_content)}_tool_definitions.json"
        )
        with fsspec.open(expected_file_name, "wb") as file:
            file.write(b"sentinel")

        tool_definitions: list[types.ToolDefinition] = [
            types.FunctionToolDefinition(
                name="some_tool",
                description="does something",
                parameters=None,
                type="function",
            ),
        ]
        record = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[],
            tool_definitions=tool_definitions,
            log_record=record,
        )
        self.hook.shutdown()
        self.assertIsNotNone(record.attributes)
        self.assertEqual(
            record.attributes["gen_ai.tool.definitions_ref"],
            expected_file_name,
        )
        self.assert_fsspec_equal(expected_file_name, "sentinel")

    def test_tool_definitions_with_bytes_is_hashed(self):
        tool_definitions: list[types.ToolDefinition] = [
            types.FunctionToolDefinition(
                name="bytes_tool",
                description=None,
                parameters={"raw": b"hello"},
                type="function",
            ),
        ]
        record1 = LogRecord()
        record2 = LogRecord()
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[],
            tool_definitions=tool_definitions,
            log_record=record1,
        )
        self.hook.on_completion(
            inputs=[],
            outputs=[],
            system_instruction=[],
            tool_definitions=tool_definitions,
            log_record=record2,
        )
        self.hook.shutdown()
        expected_content = '[{"name":"bytes_tool","parameters":{"raw":"aGVsbG8="},"type":"function"}]\n'
        expected_ref = (
            f"memory://{_sha256_hex(expected_content)}_tool_definitions.json"
        )
        self.assertIsNotNone(record1.attributes)
        self.assertIsNotNone(record2.attributes)
        self.assertEqual(
            record1.attributes["gen_ai.tool.definitions_ref"], expected_ref
        )
        self.assertEqual(
            record2.attributes["gen_ai.tool.definitions_ref"], expected_ref
        )
        self.assert_fsspec_equal(expected_ref, expected_content)

    def test_tool_definitions_with_different_uploads_get_different_refs(self):
        def tool_definitions_ref(parameters: Any) -> str:
            record = LogRecord()
            self.hook.on_completion(
                inputs=[],
                outputs=[],
                system_instruction=[],
                tool_definitions=[
                    types.FunctionToolDefinition(
                        name="some_tool",
                        description=None,
                        parameters=parameters,
                        type="function",
                    ),
                ],
                log_record=record,
            )
            assert record.attributes is not None
            return record.attributes["gen_ai.tool.definitions_ref"]

        # json.dumps writes both keys as "1", but the upload drops the
        # mapping with a non-str key, so the two files differ.
        self.assertNotEqual(
            tool_definitions_ref({1: "x"}), tool_definitions_ref({"1": "x"})
        )
        self.hook.shutdown()

    def test_upload_completions(self):
        tracer = self.tracer_provider.get_tracer(__name__)
        log_record = LogRecord()

        with tracer.start_as_current_span("chat mymodel") as span:
            self.hook.on_completion(
                inputs=FAKE_INPUTS,
                outputs=FAKE_OUTPUTS,
                system_instruction=FAKE_SYSTEM_INSTRUCTION,
                tool_definitions=FAKE_TOOL_DEFINITIONS,
                span=span,
                log_record=log_record,
            )
        self.hook.shutdown()

        finished_spans = self.get_finished_spans()
        self.assertEqual(len(finished_spans), 1)
        span = finished_spans[0]

        for attributes in [span.attributes, log_record.attributes]:
            self.assertEqual(
                attributes["gen_ai.input.messages_ref"],
                f"memory://{_sha256_hex(EXPECTED_INPUTS_JSON)}_input_messages.json",
            )
            self.assertEqual(
                attributes["gen_ai.output.messages_ref"],
                f"memory://{_sha256_hex(EXPECTED_OUTPUTS_JSON)}_output_messages.json",
            )
            self.assertEqual(
                attributes["gen_ai.system_instructions_ref"],
                f"memory://{_sha256_hex(EXPECTED_SYSTEM_INSTRUCTION_JSON)}_system_instructions.json",
            )
            self.assertEqual(
                attributes["gen_ai.tool.definitions_ref"],
                f"memory://{_sha256_hex(EXPECTED_TOOL_DEFINITIONS_JSON)}_tool_definitions.json",
            )

        self.assert_fsspec_equal(
            span.attributes["gen_ai.input.messages_ref"],
            EXPECTED_INPUTS_JSON,
        )
        self.assert_fsspec_equal(
            span.attributes["gen_ai.output.messages_ref"],
            EXPECTED_OUTPUTS_JSON,
        )
        self.assert_fsspec_equal(
            span.attributes["gen_ai.system_instructions_ref"],
            EXPECTED_SYSTEM_INSTRUCTION_JSON,
        )
        self.assert_fsspec_equal(
            span.attributes["gen_ai.tool.definitions_ref"],
            EXPECTED_TOOL_DEFINITIONS_JSON,
        )

    def test_stamps_empty_log(self):
        log_record = LogRecord()
        self.hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
            log_record=log_record,
        )

        self.assertIn("gen_ai.input.messages_ref", log_record.attributes)
        self.assertIn("gen_ai.output.messages_ref", log_record.attributes)
        self.assertIn("gen_ai.system_instructions_ref", log_record.attributes)
        self.assertIn("gen_ai.tool.definitions_ref", log_record.attributes)

    def test_upload_bytes(self) -> None:
        log_record = LogRecord()
        self.hook.on_completion(
            inputs=[
                types.InputMessage(
                    role="user",
                    parts=[
                        types.TextPart(
                            content="What is the capital of France?"
                        ),
                        {"type": "generic_bytes", "bytes": b"hello"},
                    ],
                )
            ],
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
            log_record=log_record,
        )
        self.hook.shutdown()

        self.assert_fsspec_equal(
            log_record.attributes["gen_ai.input.messages_ref"],
            '[{"parts":[{"content":"What is the capital of France?","type":"text"},{"bytes":"aGVsbG8=","type":"generic_bytes"}],"role":"user"}]\n',
        )

    def test_upload_json(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, upload_format="json")
        self.addCleanup(hook.shutdown)
        log_record = LogRecord()

        hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
            log_record=log_record,
        )
        hook.shutdown()

        ref_uri: str = log_record.attributes["gen_ai.input.messages_ref"]
        self.assertEqual(
            ref_uri,
            f"memory://{_sha256_hex(EXPECTED_INPUTS_JSON)}_input_messages.json",
        )
        self.assert_fsspec_equal(ref_uri, EXPECTED_INPUTS_JSON)

    def test_upload_jsonlines(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, upload_format="jsonl")
        self.addCleanup(hook.shutdown)
        log_record = LogRecord()

        hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
            log_record=log_record,
        )
        hook.shutdown()

        expected_jsonl = """\
{"index":0,"parts":[{"content":"What is the capital of France?","type":"text"}],"role":"user"}
{"index":1,"parts":[{"arguments":{"city":"Paris"},"id":"get_capital_0","name":"get_capital","type":"tool_call"}],"role":"assistant"}
{"index":2,"parts":[{"id":"get_capital_0","response":{"capital":"Paris"},"type":"tool_call_response"}],"role":"user"}
"""
        ref_uri: str = log_record.attributes["gen_ai.input.messages_ref"]
        self.assertEqual(
            ref_uri,
            f"memory://{_sha256_hex(expected_jsonl)}_input_messages.jsonl",
        )
        self.assert_fsspec_equal(ref_uri, expected_jsonl)

    def test_upload_chained_filesystem_ref(self) -> None:
        """Using a chained filesystem like simplecache should refer to the final remote destination"""
        hook = UploadCompletionHook(
            base_path="simplecache::memory",
            upload_format="jsonl",
        )
        self.addCleanup(hook.shutdown)
        log_record = LogRecord()

        hook.on_completion(
            inputs=FAKE_INPUTS,
            outputs=FAKE_OUTPUTS,
            system_instruction=FAKE_SYSTEM_INSTRUCTION,
            tool_definitions=FAKE_TOOL_DEFINITIONS,
            log_record=log_record,
        )
        hook.shutdown()

        ref_uri: str = log_record.attributes["gen_ai.input.messages_ref"]
        self.assertTrue(
            ref_uri.startswith("memory://"),
            f"{ref_uri=} does not start with final destination uri memory://",
        )

    def test_upload_blob_part_without_content_omits_content_field(
        self,
    ) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, upload_format="json")
        self.addCleanup(hook.shutdown)
        log_record = LogRecord()

        hook.on_completion(
            inputs=[
                types.InputMessage(
                    role="user",
                    parts=[
                        types.BlobPart(
                            mime_type="video/mp4",
                            modality=types.Modality.VIDEO,
                        ),
                        types.BlobPart(
                            mime_type=None, modality=types.Modality.IMAGE
                        ),
                    ],
                )
            ],
            outputs=[
                types.OutputMessage(
                    role="assistant",
                    parts=[
                        types.BlobPart(
                            mime_type="image/png",
                            modality=types.Modality.IMAGE,
                        )
                    ],
                    finish_reason="stop",
                )
            ],
            system_instruction=[],
            tool_definitions=[],
            log_record=log_record,
        )
        hook.shutdown()

        self.assert_fsspec_equal(
            log_record.attributes["gen_ai.input.messages_ref"],
            '[{"parts":[{"mime_type":"video/mp4","modality":"video","type":"blob"},{"modality":"image","type":"blob"}],"role":"user"}]\n',
        )
        self.assert_fsspec_equal(
            log_record.attributes["gen_ai.output.messages_ref"],
            '[{"finish_reason":"stop","parts":[{"mime_type":"image/png","modality":"image","type":"blob"}],"role":"assistant"}]\n',
        )

    def test_concurrent_on_completion_lru_thread_safety(self) -> None:
        class YieldingOrderedDict(OrderedDict[str, bool]):
            def __contains__(self, key: object) -> bool:
                result = super().__contains__(key)
                if result:
                    time.sleep(0.001)
                return result

        hook = UploadCompletionHook(
            base_path=BASE_PATH,
            max_queue_size=32,
            lru_cache_max_size=2,
        )
        hook.lru_dict = YieldingOrderedDict()
        self.addCleanup(hook.shutdown)

        instructions = [
            [types.TextPart(content=f"system prompt {i}")] for i in range(6)
        ]
        errors: list[BaseException] = []
        records: list[LogRecord] = []
        records_lock = threading.Lock()
        barrier = threading.Barrier(8)

        def worker(worker_id: int) -> None:
            try:
                barrier.wait()
                for step in range(40):
                    record = LogRecord()
                    hook.on_completion(
                        inputs=[],
                        outputs=[],
                        system_instruction=instructions[
                            (worker_id + step) % len(instructions)
                        ],
                        tool_definitions=[],
                        log_record=record,
                    )
                    with records_lock:
                        records.append(record)
            except BaseException as exc:  # pylint: disable=broad-except
                errors.append(exc)

        with self.assertNoLogs(
            "opentelemetry.util.genai._upload.completion_hook",
            level=logging.ERROR,
        ):
            threads = [
                threading.Thread(target=worker, args=(i,)) for i in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            hook.shutdown()

        self.assertEqual(errors, [])
        self.assertEqual(len(records), 320)
        for record in records:
            self.assertIsNotNone(record.attributes)
            self.assertIn("gen_ai.system_instructions_ref", record.attributes)
        self.assertLessEqual(len(hook.lru_dict), hook.lru_cache_max_size)

    def test_on_content_uploads_generic_attributes_and_stamps_refs(
        self,
    ) -> None:
        tracer = self.tracer_provider.get_tracer(__name__)
        event_attributes: dict[str, Any] = {"existing": "value"}

        with tracer.start_as_current_span("op") as span:
            self.hook.on_content(attributes={}, span=span)
            self.hook.on_content(
                attributes={
                    "gen_ai.input.messages": FAKE_INPUTS,
                    "gen_ai.tool.call.arguments": {"city": "Paris"},
                    "gen_ai.retrieval.query.text": "capital of France",
                },
                span=span,
                event_attributes=event_attributes,
                operation_name="chat",
            )
        self.hook.shutdown()

        span_attrs = self.get_finished_spans()[0].attributes
        expected_args = '{"city":"Paris"}\n'
        expected_query = '"capital of France"\n'
        expected_refs = {
            "gen_ai.input.messages_ref": (
                f"memory://{_sha256_hex(EXPECTED_INPUTS_JSON)}_input_messages.json"
            ),
            "gen_ai.tool.call.arguments_ref": (
                f"memory://{_sha256_hex(expected_args)}_tool_call_arguments.json"
            ),
            "gen_ai.retrieval.query.text_ref": (
                f"memory://{_sha256_hex(expected_query)}_retrieval_query_text.json"
            ),
        }
        for key, uri in expected_refs.items():
            self.assertEqual(span_attrs[key], uri)
            self.assertEqual(event_attributes[key], uri)
        self.assertEqual(event_attributes["existing"], "value")
        self.assert_fsspec_equal(
            expected_refs["gen_ai.input.messages_ref"], EXPECTED_INPUTS_JSON
        )
        self.assert_fsspec_equal(
            expected_refs["gen_ai.tool.call.arguments_ref"], expected_args
        )
        self.assert_fsspec_equal(
            expected_refs["gen_ai.retrieval.query.text_ref"], expected_query
        )

    def test_on_content_skips_span_write_when_not_recording(self) -> None:
        span = MagicMock()
        span.is_recording.return_value = False
        event_attributes: dict[str, Any] = {}

        self.hook.on_content(
            attributes={"gen_ai.input.messages": FAKE_INPUTS},
            span=span,
            event_attributes=event_attributes,
        )
        self.hook.shutdown()

        span.set_attributes.assert_not_called()
        ref_uri = event_attributes["gen_ai.input.messages_ref"]
        self.assert_fsspec_equal(ref_uri, EXPECTED_INPUTS_JSON)

    def test_on_content_integration_with_telemetry_handler(self) -> None:
        log_exporter = InMemoryLogRecordExporter()
        logger_provider = LoggerProvider()
        logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(log_exporter)
        )
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=logger_provider,
            completion_hook=self.hook,
            content_capturing_mode=types.ContentCapturingMode.NO_CONTENT,
        )

        with patch.object(
            self.hook, "on_completion", wraps=self.hook.on_completion
        ) as on_completion_spy:
            inv = handler.inference("openai", request_model="gpt-4o")
            inv.input_messages = FAKE_INPUTS
            inv.stop()
            on_completion_spy.assert_not_called()

        self.hook.shutdown()
        expected_uri = (
            f"memory://{_sha256_hex(EXPECTED_INPUTS_JSON)}_input_messages.json"
        )
        span_attrs = self.get_finished_spans()[0].attributes
        event_attrs = log_exporter.get_finished_logs()[0].log_record.attributes
        self.assertEqual(span_attrs["gen_ai.input.messages_ref"], expected_uri)
        self.assertEqual(
            event_attrs["gen_ai.input.messages_ref"], expected_uri
        )
        self.assertNotIn("gen_ai.input.messages", span_attrs)
        self.assertNotIn("gen_ai.input.messages", event_attrs)
        self.assert_fsspec_equal(expected_uri, EXPECTED_INPUTS_JSON)

    def test_uploads_prompt_variables_tool_and_retrieval_via_handler(
        self,
    ) -> None:
        log_exporter = InMemoryLogRecordExporter()
        logger_provider = LoggerProvider()
        logger_provider.add_log_record_processor(
            SimpleLogRecordProcessor(log_exporter)
        )
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            logger_provider=logger_provider,
            completion_hook=self.hook,
            content_capturing_mode=types.ContentCapturingMode.NO_CONTENT,
        )

        inf = handler.inference("openai", request_model="gpt-4o")
        inf.prompt_variables = {"city": "Paris", "lang": "fr"}
        inf.stop()

        tool = handler.tool("count_items")
        tool.arguments = {"bucket": "a"}
        tool.tool_result = 0
        tool.stop()

        ret = handler.retrieval(data_source_id="ds-1")
        ret.query_text = "capital of France"
        ret.documents = [
            types.RetrievalDocument(id="d1", score=float("nan")),
            types.RetrievalDocument(id="d2", score=0.9),
        ]
        ret.stop()

        empty_ret = handler.retrieval(data_source_id="ds-2")
        empty_ret.documents = []
        empty_ret.stop()

        self.hook.shutdown()

        inf_span, tool_span, ret_span, empty_ret_span = (
            self.get_finished_spans()
        )
        inf_event = log_exporter.get_finished_logs()[0].log_record.attributes

        expected_vars = '{"city":"Paris","lang":"fr"}\n'
        vars_uri = (
            f"memory://{_sha256_hex(expected_vars)}_prompt_variables.json"
        )
        self.assertEqual(
            inf_span.attributes["gen_ai.prompt.variables_ref"], vars_uri
        )
        self.assertEqual(inf_event["gen_ai.prompt.variables_ref"], vars_uri)
        self.assertNotIn("gen_ai.prompt.variables", inf_span.attributes)
        self.assertNotIn("gen_ai.prompt.variables", inf_event)
        self.assert_fsspec_equal(vars_uri, expected_vars)

        expected_args = '{"bucket":"a"}\n'
        expected_result = "0\n"
        args_uri = (
            f"memory://{_sha256_hex(expected_args)}_tool_call_arguments.json"
        )
        result_uri = (
            f"memory://{_sha256_hex(expected_result)}_tool_call_result.json"
        )
        self.assertEqual(
            tool_span.attributes["gen_ai.tool.call.arguments_ref"], args_uri
        )
        self.assertEqual(
            tool_span.attributes["gen_ai.tool.call.result_ref"], result_uri
        )
        self.assertNotIn("gen_ai.tool.call.arguments", tool_span.attributes)
        self.assertNotIn("gen_ai.tool.call.result", tool_span.attributes)
        self.assert_fsspec_equal(args_uri, expected_args)
        self.assert_fsspec_equal(result_uri, expected_result)

        expected_query = '"capital of France"\n'
        expected_docs = '[{"id":"d1"},{"id":"d2","score":0.9}]\n'
        query_uri = (
            f"memory://{_sha256_hex(expected_query)}_retrieval_query_text.json"
        )
        docs_uri = (
            f"memory://{_sha256_hex(expected_docs)}_retrieval_documents.json"
        )
        self.assertEqual(
            ret_span.attributes["gen_ai.retrieval.query.text_ref"], query_uri
        )
        self.assertEqual(
            ret_span.attributes["gen_ai.retrieval.documents_ref"], docs_uri
        )
        self.assertNotIn("gen_ai.retrieval.query.text", ret_span.attributes)
        self.assertNotIn("gen_ai.retrieval.documents", ret_span.attributes)
        self.assert_fsspec_equal(query_uri, expected_query)
        self.assert_fsspec_equal(docs_uri, expected_docs)

        self.assertNotIn(
            "gen_ai.retrieval.documents_ref", empty_ret_span.attributes
        )

    def test_upload_parts_across_capture_modes_and_does_not_mutate_caller(
        self,
    ) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\nhello-png"
        pdf_bytes = b"%PDF-1.7 hello-pdf"
        png_uri = (
            f"memory://{hashlib.sha256(png_bytes, usedforsecurity=False).hexdigest()}"
            "_part.png"
        )
        pdf_uri = (
            f"memory://{hashlib.sha256(pdf_bytes, usedforsecurity=False).hexdigest()}"
            "_part.pdf"
        )

        for mode, expect_span, expect_event in (
            (types.ContentCapturingMode.NO_CONTENT, False, False),
            (types.ContentCapturingMode.SPAN_ONLY, True, False),
            (types.ContentCapturingMode.EVENT_ONLY, False, True),
            (types.ContentCapturingMode.SPAN_AND_EVENT, True, True),
        ):
            with self.subTest(mode=mode):
                self.memory_exporter.clear()
                fsspec.filesystem("memory").store.clear()
                hook = UploadCompletionHook(base_path=BASE_PATH)
                self.addCleanup(hook.shutdown)
                log_exporter = InMemoryLogRecordExporter()
                logger_provider = LoggerProvider()
                logger_provider.add_log_record_processor(
                    SimpleLogRecordProcessor(log_exporter)
                )
                handler = TelemetryHandler(
                    tracer_provider=self.tracer_provider,
                    logger_provider=logger_provider,
                    completion_hook=hook,
                    content_capturing_mode=mode,
                )

                in_blob = types.BlobPart(
                    mime_type="image/png",
                    modality=types.Modality.IMAGE,
                    content=png_bytes,
                )
                in_msg = types.InputMessage(
                    role="user",
                    name="alice",
                    parts=[types.TextPart(content="describe"), in_blob],
                )
                in_list = [in_msg]
                out_blob = types.BlobPart(
                    mime_type="application/pdf",
                    modality=types.Modality.DOCUMENT,
                    content=pdf_bytes,
                )
                out_msg = types.OutputMessage(
                    role="assistant",
                    finish_reason="stop",
                    name="bot",
                    parts=[out_blob],
                )
                out_list = [out_msg]

                inv = handler.inference("openai", request_model="gpt-4o")
                inv.input_messages = in_list
                inv.output_messages = out_list
                inv.stop()
                hook.shutdown()

                # Caller objects must remain untouched.
                self.assertIs(in_list[0], in_msg)
                self.assertIs(in_msg.parts[1], in_blob)
                self.assertIs(out_list[0], out_msg)
                self.assertIs(out_msg.parts[0], out_blob)

                # Raw binary bytes uploaded without base64 encoding.
                with fsspec.open(png_uri, "rb") as file:
                    self.assertEqual(file.read(), png_bytes)
                with fsspec.open(pdf_uri, "rb") as file:
                    self.assertEqual(file.read(), pdf_bytes)

                span_attrs = self.get_finished_spans()[0].attributes
                event_attrs = log_exporter.get_finished_logs()[
                    0
                ].log_record.attributes
                expected_in_part = {
                    "mime_type": "image/png",
                    "modality": "image",
                    "type": "uri",
                    "uri": png_uri,
                }
                expected_out_part = {
                    "mime_type": "application/pdf",
                    "modality": "document",
                    "type": "uri",
                    "uri": pdf_uri,
                }

                # Uploaded JSON references the UriParts and preserves message metadata.
                with fsspec.open(
                    span_attrs["gen_ai.input.messages_ref"],
                    "r",
                    encoding="utf-8",
                ) as file:
                    uploaded_in = json.load(file)
                self.assertEqual(uploaded_in[0]["name"], "alice")
                self.assertEqual(
                    uploaded_in[0]["parts"],
                    [
                        {"content": "describe", "type": "text"},
                        expected_in_part,
                    ],
                )
                with fsspec.open(
                    span_attrs["gen_ai.output.messages_ref"],
                    "r",
                    encoding="utf-8",
                ) as file:
                    uploaded_out = json.load(file)
                self.assertEqual(uploaded_out[0]["name"], "bot")
                self.assertEqual(uploaded_out[0]["finish_reason"], "stop")
                self.assertEqual(uploaded_out[0]["parts"], [expected_out_part])

                for attrs, expected in (
                    (span_attrs, expect_span),
                    (event_attrs, expect_event),
                ):
                    self.assertIn("gen_ai.input.messages_ref", attrs)
                    self.assertIn("gen_ai.output.messages_ref", attrs)
                    if expected:
                        self.assertEqual(
                            attrs["gen_ai.input.messages"][0]["parts"][1],
                            expected_in_part,
                        )
                        self.assertEqual(
                            attrs["gen_ai.output.messages"][0]["parts"][0],
                            expected_out_part,
                        )
                    else:
                        self.assertNotIn("gen_ai.input.messages", attrs)
                        self.assertNotIn("gen_ai.output.messages", attrs)

    def test_upload_parts_mime_extension_and_content_type(self) -> None:
        cases = (
            ("image/png; charset=binary", ".png", "image/png; charset=binary"),
            (
                "application/x-unknown-custom",
                ".bin",
                "application/x-unknown-custom",
            ),
            (None, ".bin", "application/octet-stream"),
            ("   ", ".bin", "application/octet-stream"),
        )
        for idx, (mime_type, expect_ext, expect_ct) in enumerate(cases):
            with self.subTest(mime_type=mime_type):
                fsspec.filesystem("memory").store.clear()
                hook = UploadCompletionHook(base_path=BASE_PATH)
                self.addCleanup(hook.shutdown)
                recorded_opens: dict[str, str | None] = {}
                orig_open = hook._fs.open

                def spy_open(path, mode="rb", **kwargs):
                    recorded_opens[path] = kwargs.get("content_type")
                    return orig_open(path, mode, **kwargs)

                payload = f"blob-{idx}".encode()
                digest = hashlib.sha256(
                    payload, usedforsecurity=False
                ).hexdigest()
                expected_uri = f"memory://{digest}_part{expect_ext}"
                attrs: dict[str, Any] = {
                    "gen_ai.input.messages": [
                        types.InputMessage(
                            role="user",
                            parts=[
                                types.BlobPart(
                                    mime_type=mime_type,
                                    modality=types.Modality.IMAGE,
                                    content=payload,
                                )
                            ],
                        )
                    ]
                }
                with patch.object(hook._fs, "open", side_effect=spy_open):
                    tracer = self.tracer_provider.get_tracer(__name__)
                    with tracer.start_as_current_span("chat") as span:
                        hook.on_content(attributes=attrs, span=span)
                    hook.shutdown()

                part = attrs["gen_ai.input.messages"][0].parts[0]
                self.assertIsInstance(part, types.UriPart)
                self.assertEqual(part.uri, expected_uri)
                self.assertEqual(part.mime_type, mime_type)
                self.assertEqual(part.modality, types.Modality.IMAGE)
                self.assertEqual(recorded_opens[expected_uri], expect_ct)

    def test_upload_parts_reuses_min_size_threshold(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, min_size_bytes=512)
        self.addCleanup(hook.shutdown)
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            completion_hook=hook,
            content_capturing_mode=types.ContentCapturingMode.SPAN_ONLY,
        )

        large_bytes = b"x" * 600
        small_bytes = b"tiny"
        large_uri = (
            f"memory://{hashlib.sha256(large_bytes, usedforsecurity=False).hexdigest()}"
            "_part.png"
        )

        inv = handler.inference("openai")
        inv.input_messages = [
            types.InputMessage(
                role="user",
                parts=[
                    types.BlobPart(
                        mime_type="image/png",
                        modality=types.Modality.IMAGE,
                        content=large_bytes,
                    ),
                    types.BlobPart(
                        mime_type="image/png",
                        modality=types.Modality.IMAGE,
                        content=small_bytes,
                    ),
                ],
            )
        ]
        inv.stop()
        hook.shutdown()

        # Large blob offloaded; small blob stays inline; resulting compact JSON
        # is under 512 bytes so the whole-attribute upload is skipped.
        with fsspec.open(large_uri, "rb") as file:
            self.assertEqual(file.read(), large_bytes)
        span_attrs = self.get_finished_spans()[0].attributes
        self.assertNotIn("gen_ai.input.messages_ref", span_attrs)
        parts = span_attrs["gen_ai.input.messages"][0]["parts"]
        self.assertEqual(parts[0]["type"], "uri")
        self.assertEqual(parts[0]["uri"], large_uri)
        self.assertEqual(parts[1]["type"], "blob")
        self.assertEqual(parts[1]["content"], small_bytes)

    def test_upload_parts_skips_empty_none_and_non_blob_parts(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH)
        self.addCleanup(hook.shutdown)
        messages = [
            types.InputMessage(
                role="user",
                parts=[
                    types.TextPart(content="hello"),
                    types.BlobPart(
                        mime_type="image/png",
                        modality=types.Modality.IMAGE,
                        content=b"",
                    ),
                    types.BlobPart(
                        mime_type="image/png",
                        modality=types.Modality.IMAGE,
                        content=None,
                    ),
                    types.UriPart(
                        mime_type="image/png",
                        modality=types.Modality.IMAGE,
                        uri="file:///tmp/local.png",
                    ),
                    types.FilePart(
                        mime_type="application/pdf",
                        modality=types.Modality.DOCUMENT,
                        file_id="file_123",
                    ),
                ],
            )
        ]
        sys_blob = types.BlobPart(
            mime_type="image/png",
            modality=types.Modality.IMAGE,
            content=b"system-bytes",
        )
        attrs: dict[str, Any] = {
            "gen_ai.input.messages": messages,
            "gen_ai.system_instructions": [sys_blob],
        }
        tracer = self.tracer_provider.get_tracer(__name__)
        with tracer.start_as_current_span("chat") as span:
            hook.on_content(attributes=attrs, span=span)
        hook.shutdown()

        # No replacements made, so original lists and objects are preserved.
        self.assertIs(attrs["gen_ai.input.messages"], messages)
        self.assertIs(attrs["gen_ai.system_instructions"][0], sys_blob)
        store_keys = list(fsspec.filesystem("memory").store.keys())
        self.assertFalse(any("_part." in k for k in store_keys))

    def test_upload_parts_deduplicates_across_output_and_input_turns(
        self,
    ) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH)
        self.addCleanup(hook.shutdown)
        img_bytes = b"\x89PNG\r\n\x1a\nshared-image"
        part_uri = (
            f"memory://{hashlib.sha256(img_bytes, usedforsecurity=False).hexdigest()}"
            "_part.png"
        )
        part_writes = 0
        orig_open = hook._fs.open

        def count_open(path, mode="rb", **kwargs):
            nonlocal part_writes
            if path == part_uri and "w" in mode:
                part_writes += 1
            return orig_open(path, mode, **kwargs)

        tracer = self.tracer_provider.get_tracer(__name__)
        with patch.object(hook._fs, "open", side_effect=count_open):
            attrs1: dict[str, Any] = {
                "gen_ai.output.messages": [
                    types.OutputMessage(
                        role="assistant",
                        parts=[
                            types.BlobPart(
                                mime_type="image/png",
                                modality=types.Modality.IMAGE,
                                content=img_bytes,
                            )
                        ],
                    )
                ]
            }
            attrs2: dict[str, Any] = {
                "gen_ai.input.messages": [
                    types.InputMessage(
                        role="user",
                        parts=[
                            types.TextPart(content="turn 2"),
                            types.BlobPart(
                                mime_type="image/png",
                                modality=types.Modality.IMAGE,
                                content=img_bytes,
                            ),
                        ],
                    )
                ]
            }
            with tracer.start_as_current_span("turn1") as span1:
                hook.on_content(attributes=attrs1, span=span1)
            with tracer.start_as_current_span("turn2") as span2:
                hook.on_content(attributes=attrs2, span=span2)
            hook.shutdown()

        self.assertEqual(part_writes, 1)
        self.assertEqual(
            attrs1["gen_ai.output.messages"][0].parts[0].uri, part_uri
        )
        self.assertEqual(
            attrs2["gen_ai.input.messages"][0].parts[1].uri, part_uri
        )

    def test_upload_parts_coalesces_concurrent_identical_blobs(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, max_queue_size=4)
        self.addCleanup(hook.shutdown)
        img_bytes = b"\x89PNG\r\n\x1a\nconcurrent-image"
        part_uri = (
            f"memory://{hashlib.sha256(img_bytes, usedforsecurity=False).hexdigest()}"
            "_part.png"
        )
        entered = threading.Event()
        release = threading.Event()
        part_writes = 0
        lock = threading.Lock()
        orig_open = hook._fs.open

        def blocking_open(path, mode="rb", **kwargs):
            nonlocal part_writes
            if path == part_uri and "w" in mode:
                with lock:
                    part_writes += 1
                entered.set()
                release.wait(timeout=5)
            return orig_open(path, mode, **kwargs)

        def make_attrs() -> dict[str, Any]:
            return {
                "gen_ai.input.messages": [
                    types.InputMessage(
                        role="user",
                        parts=[
                            types.BlobPart(
                                mime_type="image/png",
                                modality=types.Modality.IMAGE,
                                content=img_bytes,
                            )
                        ],
                    )
                ]
            }

        attrs1 = make_attrs()
        attrs2 = make_attrs()
        tracer = self.tracer_provider.get_tracer(__name__)
        with patch.object(hook._fs, "open", side_effect=blocking_open):
            try:
                with tracer.start_as_current_span("c1") as span1:
                    hook.on_content(attributes=attrs1, span=span1)
                self.assertTrue(entered.wait(timeout=5))
                with tracer.start_as_current_span("c2") as span2:
                    hook.on_content(attributes=attrs2, span=span2)
            finally:
                release.set()
            hook.shutdown()

        self.assertEqual(part_writes, 1)
        self.assertEqual(
            attrs1["gen_ai.input.messages"][0].parts[0].uri, part_uri
        )
        self.assertEqual(
            attrs2["gen_ai.input.messages"][0].parts[0].uri, part_uri
        )

    def test_upload_parts_keeps_blob_on_full_queue_and_after_shutdown(
        self,
    ) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH, max_queue_size=1)
        self.addCleanup(hook.shutdown)
        blob = types.BlobPart(
            mime_type="image/png",
            modality=types.Modality.IMAGE,
            content=b"\x89PNG\r\n\x1a\ndropped",
        )
        tracer = self.tracer_provider.get_tracer(__name__)

        # Exhaust semaphore so submission drops synchronously.
        self.assertTrue(hook._semaphore.acquire(blocking=False))
        try:
            attrs_full: dict[str, Any] = {
                "gen_ai.input.messages": [
                    types.InputMessage(role="user", parts=[blob])
                ]
            }
            with tracer.start_as_current_span("full") as span:
                hook.on_content(attributes=attrs_full, span=span)
        finally:
            hook._semaphore.release()
        self.assertIs(attrs_full["gen_ai.input.messages"][0].parts[0], blob)

        hook.shutdown()
        attrs_closed: dict[str, Any] = {
            "gen_ai.input.messages": [
                types.InputMessage(role="user", parts=[blob])
            ]
        }
        with tracer.start_as_current_span("closed") as span:
            hook.on_content(attributes=attrs_closed, span=span)
        self.assertIs(attrs_closed["gen_ai.input.messages"][0].parts[0], blob)

    def test_upload_parts_on_local_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hook = UploadCompletionHook(base_path=tmpdir)
            self.addCleanup(hook.shutdown)
            png_bytes = b"\x89PNG\r\n\x1a\nlocal-file"
            attrs: dict[str, Any] = {
                "gen_ai.input.messages": [
                    types.InputMessage(
                        role="user",
                        parts=[
                            types.BlobPart(
                                mime_type="image/png",
                                modality=types.Modality.IMAGE,
                                content=png_bytes,
                            )
                        ],
                    )
                ]
            }
            tracer = self.tracer_provider.get_tracer(__name__)
            with tracer.start_as_current_span("local") as span:
                hook.on_content(attributes=attrs, span=span)
            hook.shutdown()

            part = attrs["gen_ai.input.messages"][0].parts[0]
            self.assertIsInstance(part, types.UriPart)
            self.assertTrue(part.uri.endswith("_part.png"))
            with fsspec.open(part.uri, "rb") as file:
                self.assertEqual(file.read(), png_bytes)

    def test_upload_parts_via_legacy_on_completion(self) -> None:
        hook = UploadCompletionHook(base_path=BASE_PATH)
        self.addCleanup(hook.shutdown)
        png_bytes = b"\x89PNG\r\n\x1a\nlegacy"
        blob = types.BlobPart(
            mime_type="image/png",
            modality=types.Modality.IMAGE,
            content=png_bytes,
        )
        inputs = [types.InputMessage(role="user", parts=[blob])]
        log_record = LogRecord()

        hook.on_completion(
            inputs=inputs,
            outputs=[],
            system_instruction=[],
            log_record=log_record,
        )
        hook.shutdown()

        self.assertIs(inputs[0].parts[0], blob)
        with fsspec.open(
            log_record.attributes["gen_ai.input.messages_ref"],
            "r",
            encoding="utf-8",
        ) as file:
            uploaded = json.load(file)
        part_uri = uploaded[0]["parts"][0]["uri"]
        self.assertEqual(uploaded[0]["parts"][0]["type"], "uri")
        with fsspec.open(part_uri, "rb") as file:
            self.assertEqual(file.read(), png_bytes)
