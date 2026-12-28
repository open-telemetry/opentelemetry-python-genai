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
- Rename the emitted `gen_ai.provider.name` value for Mistral from `mistral_ai`
  to `mistral` per `open-telemetry/semantic-conventions-genai#506`.
  ([#1206](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1206))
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

- Do not consume generator ``messages``, ``tools``, ``tool_calls`` or message
  ``content`` before the SDK call, and capture ``image_url``, ``input_audio``,
  ``file`` and ``refusal`` content parts.
  ([#843](https://github.com/open-telemetry/opentelemetry-python-genai/pull/843))
- The inference span is no longer current in the caller's context while a
  streamed completion is unconsumed.
  ([#890](https://github.com/open-telemetry/opentelemetry-python-genai/pull/890))
- Pin `typing-extensions` in the oldest test requirements so tests resolve the
  declared `portkey-ai` lower bound.
  ([#991](https://github.com/open-telemetry/opentelemetry-python-genai/pull/991))

## Version 1.3b0 (2026-10-23)

### Fixed

- Stop request extraction from raising on sampling or token parameters of the
  wrong type or outside float range, such as `temperature="high"`,
  `temperature=10**400` or `max_tokens=float("inf")`; those values are left off
  the span.
  ([#866](https://github.com/open-telemetry/opentelemetry-python-genai/pull/866))

## Version 1.2b0 (2026-09-24)

### Added

- Add Portkey AI instrumentation
  ([#465](https://github.com/open-telemetry/opentelemetry-python-genai/pull/465))
- Add inference and streaming span instrumentation for Portkey
  ([#466](https://github.com/open-telemetry/opentelemetry-python-genai/pull/466))
- Record cache-write, cache-read, reasoning, and explicit text, image, and
  audio token usage for chat and prompt completions, including streamed
  responses.
  ([#751](https://github.com/open-telemetry/opentelemetry-python-genai/pull/751))

### Changed

- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))
- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#575](https://github.com/open-telemetry/opentelemetry-python-genai/pull/575))

### Fixed

- Emit telemetry under the `opentelemetry.instrumentation.genai.portkey`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Record failed Portkey invocations when cancellation raises a `BaseException`.
  ([#656](https://github.com/open-telemetry/opentelemetry-python-genai/pull/656))
- Coerce top_k request parameter to integer.
  ([#707](https://github.com/open-telemetry/opentelemetry-python-genai/pull/707))
