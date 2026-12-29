# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
Do *NOT* add changelog entries here!

This changelog is managed by towncrier and is compiled at release time.

See https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/CONTRIBUTING.md#changelog for details.
-->

<!-- changelog start -->

## Version 1.4b0 (2026-12-16)

### Added

- Add support for configuring content capture modes programmatically
  ([#840](https://github.com/open-telemetry/opentelemetry-python-genai/pull/840))
- Add instrumentation for the Claude Agent SDK: one `invoke_agent` span per
  `query()` call, with cache-inclusive token usage, the SDK session id as
  `gen_ai.conversation.id`, and optional message capture.
  ([#1060](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1060))
- Add Python 3.14 and 3.15 classifiers.
  ([#1173](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1173))

### Changed

- Renamed package to `opentelemetry-instrumentation-genai-claude-agent-sdk`
  (imports `opentelemetry.instrumentation.genai.claude_agent_sdk`).
  ([#60](https://github.com/open-telemetry/opentelemetry-python-genai/pull/60))
- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Update `opentelemetry-util-genai` dependency range to `>= 0.4b0.dev, <0.5b0`
  ([#4520](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4520))

### Removed

- Remove ``OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT`` environment variable.
  ``gen_ai.client.inference.operation.details`` events are now emitted by
  default whenever the logger is enabled and can be disabled via logger
  configuration, see
  https://github.com/open-telemetry/opentelemetry-python-genai/blob/main/examples/suppress-inference-event/README.rst
  for examples.
  ([#836](https://github.com/open-telemetry/opentelemetry-python-genai/pull/836))
- Drop support for Python 3.10.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))

### Fixed

- Emit telemetry under the
  `opentelemetry.instrumentation.genai.claude_agent_sdk` instrumentation scope
  instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
