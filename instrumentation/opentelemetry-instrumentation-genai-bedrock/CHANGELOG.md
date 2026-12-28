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
- Record `gen_ai.request.stream = true` on Bedrock `invoke_agent` and
  `invoke_inline_agent` (`invoke_agent`) spans.
  ([#1198](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1198))

### Changed

- BREAKING: Record Bedrock Converse prompt variables via
  `invocation.prompt_variables` as the structured `gen_ai.prompt.variables`
  attribute respecting content-capture mode.
  ([#1110](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1110))
- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Emit `gen_ai.client.invoke_agent.duration` instead of
  `gen_ai.client.operation.duration` (and stop emitting
  `gen_ai.client.token.usage`) for remote `invoke_agent` and
  `invoke_inline_agent` calls.
  ([#1265](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1265))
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

- Record request parameters and input messages for `invoke_model` and
  `invoke_model_with_response_stream` calls whose `body` is a seekable
  file-like object, from the reads the SDK performs on it.
  ([#871](https://github.com/open-telemetry/opentelemetry-python-genai/pull/871))
- Respect content capture mode for Bedrock Converse prompt variables when a
  completion hook is configured.
  ([#941](https://github.com/open-telemetry/opentelemetry-python-genai/pull/941))
- Include cached tokens in `gen_ai.usage.input_tokens` for Bedrock Converse and
  ConverseStream.
  ([#1018](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1018))
- Include cache read and cache write tokens in `gen_ai.usage.input_tokens` for
  InvokeModel and InvokeModelWithResponseStream.
  ([#1058](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1058))
- Capture Mistral and OpenAI stop sequences in Bedrock InvokeModel request
  telemetry.
  ([#1076](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1076))
- Capture Nova top-p, top-k, max tokens and stop sequences in Bedrock
  InvokeModel request telemetry.
  ([#1077](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1077))
- Record `gen_ai.request.temperature` and `gen_ai.request.top_p` from Converse
  requests as doubles, as the semantic conventions define, also when the value
  is a whole number such as `1`.
  ([#1153](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1153))

## Version 1.3b0 (2026-10-23)

### Added

- Add support for Bedrock Agent Runtime (retrieve_and_generate and
  retrieve_and_generate_stream) in synchronous and asynchronous calls.
  ([#733](https://github.com/open-telemetry/opentelemetry-python-genai/pull/733))
- Add instrumentation for ``bedrock-agent-runtime.invoke_inline_agent``.
  ([#736](https://github.com/open-telemetry/opentelemetry-python-genai/pull/736))
- Add support for Bedrock Embeddings (Amazon Titan, Cohere, etc.) and Bedrock
  Agent Runtime (invoke_agent and retrieve) in synchronous and asynchronous
  calls.
  ([#776](https://github.com/open-telemetry/opentelemetry-python-genai/pull/776))

### Changed

- Drop unmapped content blocks and non-text system instruction parts instead of
  recording them as type-only `GenericPart`.
  ([#936](https://github.com/open-telemetry/opentelemetry-python-genai/pull/936))

### Fixed

- Stop request extraction from raising on a Converse `document` block whose
  `format` is not a string.
  ([#866](https://github.com/open-telemetry/opentelemetry-python-genai/pull/866))
- Capture Bedrock Converse request messages provided as tuples.
  ([#870](https://github.com/open-telemetry/opentelemetry-python-genai/pull/870))
- Stop recording an empty reasoning part for redacted Converse reasoning
  content.
  ([#932](https://github.com/open-telemetry/opentelemetry-python-genai/pull/932))

## Version 1.2b0 (2026-09-24)

### Added

- Add the initial Amazon Bedrock instrumentation package setup.
  ([#359](https://github.com/open-telemetry/opentelemetry-python-genai/pull/359))
- Add instrumentation for ``Converse`` and ``ConverseStream``.
  ([#488](https://github.com/open-telemetry/opentelemetry-python-genai/pull/488))
- Add instrumentation for ``InvokeModel`` and ``InvokeModelWithResponseStream``
  ([#514](https://github.com/open-telemetry/opentelemetry-python-genai/pull/514))
- Add async client support for Amazon Bedrock (aiobotocore / aioboto3).
  ([#721](https://github.com/open-telemetry/opentelemetry-python-genai/pull/721))

### Changed

- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))

### Fixed

- Emit telemetry under the `opentelemetry.instrumentation.genai.bedrock`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Record failed Bedrock invocations when cancellation raises a `BaseException`.
  ([#656](https://github.com/open-telemetry/opentelemetry-python-genai/pull/656))
- Coerce top_k request parameter to integer.
  ([#707](https://github.com/open-telemetry/opentelemetry-python-genai/pull/707))
