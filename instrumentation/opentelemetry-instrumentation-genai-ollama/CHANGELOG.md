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
- Initial Ollama instrumentation emitting `chat` and `embeddings` telemetry for
  `Client`, `AsyncClient`, and the module-level `ollama.chat` and
  `ollama.embed` functions.
  ([#1012](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1012))

### Changed

- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Emit `gen_ai.client.inference.duration` instead of
  `gen_ai.client.operation.duration` for inference operations.
  ([#1267](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1267))

### Fixed

- Avoid retaining streamed message content when content capture is disabled.
  ([#1091](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1091))
