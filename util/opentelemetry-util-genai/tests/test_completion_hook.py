# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from opentelemetry.context import Context
from opentelemetry.trace import INVALID_SPAN
from opentelemetry.util.genai._invocation import _uses_on_content
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
    _SafeCompletionHook,
    load_completion_hook,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
    OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK,
)


class FakeCompletionHook(CompletionHook):
    def on_completion(self, **kwargs: Any):
        pass


class FakeContentHook(CompletionHook):
    def on_content(
        self,
        *,
        attributes,
        span,
        event_attributes=None,
        operation_name=None,
    ) -> None:
        pass


class DuckTypedLegacyHook:
    def on_completion(self, **kwargs: Any) -> None:
        pass


class InvalidCompletionHook:
    pass


@dataclass
class FakeEntryPoint:
    name: str
    load: Callable[[], type[CompletionHook]]


class TestCompletionHook(TestCase):
    @patch.dict("os.environ", {}, clear=True)
    def test_load_completion_hook_noop(self):
        with self.assertNoLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

    @patch(
        "opentelemetry.util.genai.completion_hook.entry_points",
    )
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_custom(self, mock_entry_points: Mock):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: FakeCompletionHook)
        ]

        with self.assertNoLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            hook = load_completion_hook()
        self.assertIsInstance(hook, _SafeCompletionHook)
        self.assertIsInstance(hook._wrapped, FakeCompletionHook)

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "  my-hook  "},
        clear=True,
    )
    def test_load_completion_hook_strips_whitespace(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: FakeCompletionHook)
        ]

        hook = load_completion_hook()
        self.assertIsInstance(hook, _SafeCompletionHook)
        self.assertIsInstance(hook._wrapped, FakeCompletionHook)

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_invalid(self, mock_entry_points: Mock):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: InvalidCompletionHook)
        ]

        with self.assertLogs(level=logging.DEBUG) as logs:
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            "is not a valid CompletionHook. Using noop", logs.output[0]
        )

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_error(self, mock_entry_points: Mock):
        def load():
            raise RuntimeError("error")

        mock_entry_points.return_value = [FakeEntryPoint("my-hook", load)]

        self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_not_found(self, mock_entry_points: Mock):
        mock_entry_points.return_value = [
            FakeEntryPoint("other-hook", lambda: FakeCompletionHook)
        ]

        self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_not_found_warns(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("other-hook", lambda: FakeCompletionHook)
        ]

        with self.assertLogs(level=logging.WARNING) as logs:
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)
        self.assertIn("my-hook", logs.records[0].getMessage())
        self.assertIn(
            OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK,
            logs.records[0].getMessage(),
        )
        self.assertIn("other-hook", logs.records[0].getMessage())

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_invalid_warns(self, mock_entry_points: Mock):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: InvalidCompletionHook)
        ]

        with self.assertLogs(level=logging.WARNING) as logs:
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)
        self.assertIn(
            "is not a valid CompletionHook. Using noop",
            logs.records[0].getMessage(),
        )

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    def test_load_completion_hook_deprecated_fallback(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: FakeCompletionHook)
        ]

        for env in [
            {OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: "my-hook"},
            {
                OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "",
                OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: "my-hook",
            },
            {
                OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "   ",
                OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: " my-hook ",
            },
        ]:
            with (
                self.subTest(env=env),
                patch.dict("os.environ", env, clear=True),
                self.assertLogs(
                    "opentelemetry.util.genai.completion_hook",
                    level=logging.WARNING,
                ) as logs,
            ):
                hook = load_completion_hook()
            self.assertIsInstance(hook, _SafeCompletionHook)
            self.assertIsInstance(hook._wrapped, FakeCompletionHook)
            self.assertEqual(len(logs.records), 1)
            msg = logs.records[0].getMessage()
            self.assertIn(OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK, msg)
            self.assertIn("deprecated", msg)
            self.assertIn(OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK, msg)

    def test_load_completion_hook_deprecated_empty_does_not_warn(self):
        for empty in ("", "   "):
            with (
                self.subTest(empty=empty),
                patch.dict(
                    "os.environ",
                    {OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: empty},
                    clear=True,
                ),
                self.assertNoLogs(
                    "opentelemetry.util.genai.completion_hook",
                    level=logging.WARNING,
                ),
            ):
                self.assertIsInstance(
                    load_completion_hook(), _NoOpCompletionHook
                )

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_deprecated_not_found_warns(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("other-hook", lambda: FakeCompletionHook)
        ]

        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ) as logs:
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

        self.assertEqual(len(logs.records), 2)
        self.assertIn("deprecated", logs.records[0].getMessage())
        self.assertIn(
            OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
            logs.records[1].getMessage(),
        )

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {
            OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "new-hook",
            OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: "old-hook",
        },
        clear=True,
    )
    def test_load_completion_hook_new_envvar_takes_precedence(
        self, mock_entry_points: Mock
    ):
        class OldCompletionHook(CompletionHook):
            def on_completion(self, **kwargs: Any):
                pass

        mock_entry_points.return_value = [
            FakeEntryPoint("new-hook", lambda: FakeCompletionHook),
            FakeEntryPoint("old-hook", lambda: OldCompletionHook),
        ]

        with self.assertNoLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ):
            hook = load_completion_hook()
        self.assertIsInstance(hook, _SafeCompletionHook)
        self.assertIsInstance(hook._wrapped, FakeCompletionHook)

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {
            OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "missing-hook",
            OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK: "old-hook",
        },
        clear=True,
    )
    def test_load_completion_hook_missing_new_does_not_fallback(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("old-hook", lambda: FakeCompletionHook),
        ]

        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ) as logs:
            self.assertIsInstance(load_completion_hook(), _NoOpCompletionHook)

        self.assertEqual(len(logs.records), 1)
        self.assertIn("missing-hook", logs.records[0].getMessage())
        self.assertIn(
            OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK,
            logs.records[0].getMessage(),
        )

    def test_base_class_defaults(self):
        hook = CompletionHook()
        self.assertTrue(hook.enabled())
        self.assertTrue(hook.enabled(operation_name="chat", context=Context()))
        self.assertIsNone(hook.on_content(attributes={}, span=INVALID_SPAN))
        self.assertIsNone(
            hook.on_completion(inputs=[], outputs=[], system_instruction=[])
        )

    def test_noop_hook_enabled_returns_false(self):
        self.assertFalse(_NoOpCompletionHook().enabled())

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_on_content_subclass(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: FakeContentHook)
        ]

        hook = load_completion_hook()
        self.assertIsInstance(hook, _SafeCompletionHook)
        self.assertIsInstance(hook._wrapped, FakeContentHook)
        self.assertTrue(_uses_on_content(hook))

    @patch("opentelemetry.util.genai.completion_hook.entry_points")
    @patch.dict(
        "os.environ",
        {OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK: "my-hook"},
        clear=True,
    )
    def test_load_completion_hook_duck_typed_legacy(
        self, mock_entry_points: Mock
    ):
        mock_entry_points.return_value = [
            FakeEntryPoint("my-hook", lambda: DuckTypedLegacyHook)
        ]

        hook = load_completion_hook()
        self.assertIsInstance(hook, _SafeCompletionHook)
        self.assertIsInstance(hook._wrapped, DuckTypedLegacyHook)
        self.assertTrue(hook.enabled())
        self.assertFalse(_uses_on_content(hook))

    def test_uses_on_content_detection(self):
        self.assertTrue(_uses_on_content(FakeContentHook()))
        self.assertTrue(
            _uses_on_content(_SafeCompletionHook(FakeContentHook()))
        )
        for hook in (
            None,
            _NoOpCompletionHook(),
            _SafeCompletionHook(_NoOpCompletionHook()),
            CompletionHook(),
            FakeCompletionHook(),
            _SafeCompletionHook(FakeCompletionHook()),
            DuckTypedLegacyHook(),
            _SafeCompletionHook(DuckTypedLegacyHook()),
            MagicMock(),
            Mock(spec=CompletionHook),
            _SafeCompletionHook(Mock(spec=CompletionHook)),
        ):
            with self.subTest(hook=hook):
                self.assertFalse(_uses_on_content(hook))


class TestSafeCompletionHook(TestCase):
    def test_passes_arguments_to_wrapped_hook(self):
        wrapped = Mock(spec=CompletionHook)
        safe = _SafeCompletionHook(wrapped)

        kwargs = {
            "inputs": [],
            "outputs": [],
            "system_instruction": [],
            "span": None,
            "log_record": None,
        }
        safe.on_completion(**kwargs)

        self.assertEqual(wrapped.on_completion.call_count, 1)
        self.assertEqual(wrapped.on_completion.call_args.kwargs, kwargs)

    def test_swallows_exception_from_wrapped_hook(self):
        class RaisingCompletionHook(CompletionHook):
            def on_completion(self, **kwargs: Any) -> None:
                raise RuntimeError("boom")

        safe = _SafeCompletionHook(RaisingCompletionHook())

        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ) as logs:
            safe.on_completion(
                inputs=[],
                outputs=[],
                system_instruction=[],
            )

        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)
        self.assertIn("raised an exception", logs.records[0].getMessage())
        self.assertIsInstance(logs.records[0].exc_info[1], RuntimeError)

    def test_does_not_swallow_keyboard_interrupt(self):
        class InterruptingCompletionHook(CompletionHook):
            def on_completion(self, **kwargs: Any) -> None:
                raise KeyboardInterrupt

        safe = _SafeCompletionHook(InterruptingCompletionHook())

        with self.assertRaises(KeyboardInterrupt):
            safe.on_completion(
                inputs=[],
                outputs=[],
                system_instruction=[],
            )

    def test_passes_arguments_to_wrapped_enabled_and_on_content(self):
        wrapped = Mock(spec=CompletionHook)
        wrapped.enabled.return_value = False
        safe = _SafeCompletionHook(wrapped)
        ctx = Context()

        self.assertFalse(safe.enabled(operation_name="chat", context=ctx))
        wrapped.enabled.assert_called_once_with(
            operation_name="chat", context=ctx
        )

        attrs: dict[str, Any] = {"gen_ai.input.messages": []}
        event_attrs: dict[str, Any] = {}
        safe.on_content(
            attributes=attrs,
            span=INVALID_SPAN,
            event_attributes=event_attrs,
            operation_name="chat",
        )
        wrapped.on_content.assert_called_once_with(
            attributes=attrs,
            span=INVALID_SPAN,
            event_attributes=event_attrs,
            operation_name="chat",
        )

    def test_swallows_exception_from_enabled_and_returns_false(self):
        class RaisingEnabledHook(CompletionHook):
            def enabled(
                self,
                *,
                operation_name: str | None = None,
                context: Context | None = None,
            ) -> bool:
                raise RuntimeError("enabled boom")

        safe = _SafeCompletionHook(RaisingEnabledHook())

        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ) as logs:
            self.assertFalse(safe.enabled(operation_name="chat"))

        self.assertEqual(len(logs.records), 1)
        self.assertIsInstance(logs.records[0].exc_info[1], RuntimeError)

    def test_does_not_swallow_keyboard_interrupt_from_enabled(self):
        class InterruptingEnabledHook(CompletionHook):
            def enabled(
                self,
                *,
                operation_name: str | None = None,
                context: Context | None = None,
            ) -> bool:
                raise KeyboardInterrupt

        safe = _SafeCompletionHook(InterruptingEnabledHook())
        with self.assertRaises(KeyboardInterrupt):
            safe.enabled()

    def test_swallows_exception_from_on_content(self):
        class RaisingContentHook(CompletionHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                raise RuntimeError("content boom")

        safe = _SafeCompletionHook(RaisingContentHook())

        with self.assertLogs(
            "opentelemetry.util.genai.completion_hook", level=logging.WARNING
        ) as logs:
            safe.on_content(attributes={}, span=INVALID_SPAN)

        self.assertEqual(len(logs.records), 1)
        self.assertIsInstance(logs.records[0].exc_info[1], RuntimeError)

    def test_does_not_swallow_keyboard_interrupt_from_on_content(self):
        class InterruptingContentHook(CompletionHook):
            def on_content(
                self,
                *,
                attributes,
                span,
                event_attributes=None,
                operation_name=None,
            ) -> None:
                raise KeyboardInterrupt

        safe = _SafeCompletionHook(InterruptingContentHook())
        with self.assertRaises(KeyboardInterrupt):
            safe.on_content(attributes={}, span=INVALID_SPAN)

    def test_duck_typed_legacy_hook_enabled_and_on_content(self):
        calls: list[dict[str, Any]] = []

        class RecordingDuckHook:
            def on_completion(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        safe = _SafeCompletionHook(RecordingDuckHook())
        self.assertTrue(safe.enabled(operation_name="chat"))
        self.assertIsNone(safe.on_content(attributes={}, span=INVALID_SPAN))
        safe.on_completion(inputs=[], outputs=[], system_instruction=[])
        self.assertEqual(len(calls), 1)
