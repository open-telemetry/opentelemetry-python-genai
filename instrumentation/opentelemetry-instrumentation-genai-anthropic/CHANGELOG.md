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
- Record file-backed base64 image and document sources as `BlobPart` without
  `content` (without reading the file or stream) instead of dropping the part.
  ([#1201](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1201))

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

- Report caller-abandoned Anthropic streams as incomplete instead of finalizing
  placeholder tool use data.
  ([#838](https://github.com/open-telemetry/opentelemetry-python-genai/pull/838))
- Fix beta message tests against anthropic 2.3.0, which no longer sends the
  `beta` query parameter.
  ([#890](https://github.com/open-telemetry/opentelemetry-python-genai/pull/890),
  [#991](https://github.com/open-telemetry/opentelemetry-python-genai/pull/991))
- Run `MessageStream` text and final-message helpers and raw-response body
  iteration inside the inference span, restoring the caller's context between
  chunks.
  ([#943](https://github.com/open-telemetry/opentelemetry-python-genai/pull/943))
- Fix `NOT_GIVEN` / `omit` sentinels being recorded as request attribute
  values.
  ([#1057](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1057))
- End the `messages.stream()` inference span once `text_stream`,
  `until_done()`, `get_final_message()` or `get_final_text()` has read the full
  response, so a later caller exception no longer marks it as failed.
  ([#1188](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1188))
- Stop tracing `with_raw_response` and `with_streaming_response` calls after
  `uninstrument()`, and trace them with the current providers after a later
  `instrument()`.
  ([#1220](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1220))

## Version 1.3b0 (2026-10-23)

### Added

- Capture reasoning token counts `gen_ai.usage.reasoning.output_tokens` on
  messages
  ([#779](https://github.com/open-telemetry/opentelemetry-python-genai/pull/779))
- Add instrumentation for `beta.messages` (`create`, `stream`, and `parse`).
  ([#781](https://github.com/open-telemetry/opentelemetry-python-genai/pull/781))
- Support anthropic 2.x
  ([#966](https://github.com/open-telemetry/opentelemetry-python-genai/pull/966))

### Changed

- Drop file-backed and iterator document content instead of recording it as a
  type-only `GenericPart`.
  ([#936](https://github.com/open-telemetry/opentelemetry-python-genai/pull/936))

### Fixed

- Preserve available Anthropic partial response content when a stream fails.
  ([#793](https://github.com/open-telemetry/opentelemetry-python-genai/pull/793))
- Stop request extraction from raising on a `system` list that holds plain
  strings.
  ([#866](https://github.com/open-telemetry/opentelemetry-python-genai/pull/866))
- Capture one-shot message, content, system, and tool iterators lazily as the
  Anthropic SDK consumes them.
  ([#873](https://github.com/open-telemetry/opentelemetry-python-genai/pull/873))

## Version 1.2b0 (2026-09-24)

### Added

- Capture Anthropic image and document inputs as GenAI ``BlobPart``,
  ``UriPart``, ``FilePart``, and ``GenericPart`` message parts
  ([#589](https://github.com/open-telemetry/opentelemetry-python-genai/pull/589))

### Changed

- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#365](https://github.com/open-telemetry/opentelemetry-python-genai/pull/365))

### Fixed

- preserve caller exceptions when closing Anthropic streaming responses
  ([#397](https://github.com/open-telemetry/opentelemetry-python-genai/pull/397))
- Capture Anthropic sampling parameters passed through ``extra_body``.
  ([#480](https://github.com/open-telemetry/opentelemetry-python-genai/pull/480))
- Emit telemetry under the `opentelemetry.instrumentation.genai.anthropic`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Record ``gen_ai.tool.definitions`` from the ``tools`` request parameter.
  ([#652](https://github.com/open-telemetry/opentelemetry-python-genai/pull/652))
- Record response telemetry on ``messages.stream()`` when the stream is
  consumed through ``text_stream``, ``get_final_message()``,
  ``get_final_text()`` or ``until_done()``, which previously produced a span
  with request attributes only.
  ([#654](https://github.com/open-telemetry/opentelemetry-python-genai/pull/654))
- Record failed Anthropic invocations when cancellation raises a
  `BaseException`.
  ([#656](https://github.com/open-telemetry/opentelemetry-python-genai/pull/656))
- Fix streaming message accumulation with ``anthropic>=1.5.0`` and gracefully
  suppress future accumulation on signature mismatches.
  ([#672](https://github.com/open-telemetry/opentelemetry-python-genai/pull/672))
- Represent Anthropic server tool calls and results with server tool message
  parts.
  ([#699](https://github.com/open-telemetry/opentelemetry-python-genai/pull/699))

## Version 1.1b1 (2026-08-21)

### Changed

- Support Anthropic 1.x, which uses ``httpx2`` as its HTTP client.
  ([#435](https://github.com/open-telemetry/opentelemetry-python-genai/pull/435))

## Version 1.1b0 (2026-08-20)

### Added

- Emit streaming timing metrics (time-to-first-chunk and time-per-output-chunk)
  for streaming messages.
  ([#269](https://github.com/open-telemetry/opentelemetry-python-genai/pull/269))
- Forward the configured ``CompletionHook``
  (``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK`` or the
  ``instrument(completion_hook=...)`` argument) to the telemetry handler.
  ([#302](https://github.com/open-telemetry/opentelemetry-python-genai/pull/302))

### Fixed

- Stop raising ``AttributeError`` into the caller when ``Messages.create`` is
  invoked through ``with_raw_response``; the raw response is returned untouched
  and telemetry is extracted from the parsed message. Streaming
  ``with_raw_response``/``with_streaming_response`` results are now wrapped in
  a deferred proxy so the span is finalized when the parsed stream is drained
  instead of being ended prematurely with no response attributes.
  ([#381](https://github.com/open-telemetry/opentelemetry-python-genai/pull/381))

## Version 1.0b0 (2026-07-09)

### Added

- instrument async Anthropic messages.create calls
  ([#96](https://github.com/open-telemetry/opentelemetry-python-genai/pull/96))
- Add Anthropic instrumentation for Messages.parse, AsyncMessages.parse, and
  AsyncMessages.stream.
  ([#191](https://github.com/open-telemetry/opentelemetry-python-genai/pull/191))
- Add async Anthropic message stream wrappers and manager wrappers, with
  wrapper tests
  ([#4346](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4346))
    - `AsyncMessagesStreamWrapper` for async message stream telemetry
    - `AsyncMessagesStreamManagerWrapper` for async `Messages.stream()`
  telemetry
- Add instrumentation for Anthropic `Messages.stream()` helper method
  ([#4499](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4499))
- Add sync streaming support for `Messages.create(stream=True)` and
  `Messages.stream()`
  ([#4155](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4155))
    - `StreamWrapper` for handling `Messages.create(stream=True)` telemetry
    - `MessageStreamManagerWrapper` for handling `Messages.stream()` telemetry
    - `MessageWrapper` for non-streaming response telemetry extraction
- Implement sync `Messages.create` instrumentation with GenAI semantic
  convention attributes
  ([#4034](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4034))
    - Captures request attributes: `gen_ai.request.model`,
  `gen_ai.request.max_tokens`, `gen_ai.request.temperature`,
  `gen_ai.request.top_p`, `gen_ai.request.top_k`,
  `gen_ai.request.stop_sequences`
    - Captures response attributes: `gen_ai.response.id`,
  `gen_ai.response.model`, `gen_ai.response.finish_reasons`,
  `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`
    - Error handling with `error.type` attribute
    - Minimum supported anthropic version is 0.16.0 (SDK uses modern
  `anthropic.resources.messages` module structure introduced in this version)
- Initial implementation of Anthropic instrumentation
  ([#3978](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3978))

### Changed

- Renamed package to `opentelemetry-instrumentation-genai-anthropic` (imports
  `opentelemetry.instrumentation.genai.anthropic`).
  ([#60](https://github.com/open-telemetry/opentelemetry-python-genai/pull/60))
- Use shared GenAI stream wrappers for Messages API streams.
  ([#92](https://github.com/open-telemetry/opentelemetry-python-genai/pull/92))
- Update `opentelemetry-util-genai` dependency range to `>= 0.4b0.dev, <0.5b0`
  ([#4520](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4520))

### Fixed

- Emit gen_ai.provider.name instead of deprecated gen_ai.system for Anthropic
  spans
  ([#111](https://github.com/open-telemetry/opentelemetry-python-genai/pull/111))
- Fix compatibility with wrapt 2.x by using positional arguments in
  `wrap_function_wrapper()` calls
  ([#4445](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4445))
