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
- Add support for Python 3.15.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))

### Changed

- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Emit `gen_ai.client.inference.duration` instead of
  `gen_ai.client.operation.duration` for inference operations.
  ([#1267](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1267))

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

- Capture smolagents messages, content parts, task images, and stop sequences
  provided as tuples.
  ([#912](https://github.com/open-telemetry/opentelemetry-python-genai/pull/912))
- Restore the caller's context while a model or agent run stream is unconsumed,
  so caller work is not parented under the `chat` or `invoke_agent` span.
  ([#1006](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1006))

## Version 1.2b0 (2026-09-24)

### Added

- Add ``invoke_agent`` spans for streaming and non-streaming
  ``MultiStepAgent.run()`` calls.
  ([#403](https://github.com/open-telemetry/opentelemetry-python-genai/pull/403))

### Changed

- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#365](https://github.com/open-telemetry/opentelemetry-python-genai/pull/365))
- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))
- Record metric `gen_ai.invoke_agent.duration` instead of
  `gen_ai.client.operation.duration`.
  ([#616](https://github.com/open-telemetry/opentelemetry-python-genai/pull/616))

### Fixed

- Emit telemetry under the `opentelemetry.instrumentation.genai.smolagents`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Coerce top_k request parameter to integer.
  ([#707](https://github.com/open-telemetry/opentelemetry-python-genai/pull/707))

## Version 1.1b0 (2026-08-20)

### Added

- Add skeleton and boilerplate for smolagents instrumentation package
  (``opentelemetry-instrumentation-genai-smolagents``).
  ([#349](https://github.com/open-telemetry/opentelemetry-python-genai/pull/349))
- Add ``chat`` instrumentation for the in-process smolagents model classes
  (``TransformersModel``, ``VLLMModel``, ``MLXModel``).
  ([#352](https://github.com/open-telemetry/opentelemetry-python-genai/pull/352))
