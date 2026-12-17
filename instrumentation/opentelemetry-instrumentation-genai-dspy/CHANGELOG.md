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

- Instrument dspy.Embedder to emit GenAI embeddings spans.
  ([#796](https://github.com/open-telemetry/opentelemetry-python-genai/pull/796))
- Add support for configuring content capture modes programmatically
  ([#840](https://github.com/open-telemetry/opentelemetry-python-genai/pull/840))
- Add support for Python 3.15.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))
- Capture modality token usage breakdowns and additional cache/reasoning token
  fields on `InferenceInvocation`.
  ([#1043](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1043))
- Add support for DSPy 3.5.
  ([#1174](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1174))

### Changed

- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46`.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Record omitted inline audio and video payloads as `BlobPart` without
  `content` instead of deprecated `GenericPart`.
  ([#1201](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1201))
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

## Version 1.3b0 (2026-10-23)

### Added

- Add instrumentation for ``dspy.LM``.
  ([#683](https://github.com/open-telemetry/opentelemetry-python-genai/pull/683))
- Extend DSPy retrieval instrumentation to cover `dspy.ColBERTv2`,
  `dspy.Embeddings`, `EmbeddingsWithScores`, and `dspy.Retrieve` subclasses
  overriding `forward()`.
  ([#780](https://github.com/open-telemetry/opentelemetry-python-genai/pull/780))

### Changed

- Record non-string tool call results as JSON strings, and convert objects
  through `model_dump` or `__dict__`. Previously primitives were recorded as-is
  and objects through `str()`, e.g. a result of `7` was recorded as `7`, now
  `"7"`.
  ([#821](https://github.com/open-telemetry/opentelemetry-python-genai/pull/821))

### Fixed

- Record `gen_ai.response.finish_reasons` on `dspy.ReAct` and `dspy.ReActV2`
  agent spans regardless of content capture.
  ([#885](https://github.com/open-telemetry/opentelemetry-python-genai/pull/885))

## Version 1.2b0 (2026-09-24)

### Added

- Add initial DSPy instrumentation package setup.
  ([#439](https://github.com/open-telemetry/opentelemetry-python-genai/pull/439))
- Add instrumentation for DSPy Tool execution and ReAct agent invocations.
  ([#529](https://github.com/open-telemetry/opentelemetry-python-genai/pull/529))
- Support copy and deepcopy on wrapped DSPy methods to ensure compatibility
  with DSPy compilation and optimizers.
  ([#591](https://github.com/open-telemetry/opentelemetry-python-genai/pull/591))
- Instrument dspy.Retrieve to emit GenAI retrieval spans.
  ([#594](https://github.com/open-telemetry/opentelemetry-python-genai/pull/594))

### Changed

- Record metrics `gen_ai.invoke_agent.duration` and
  `gen_ai.execute_tool.duration` instead of `gen_ai.client.operation.duration`.
  ([#616](https://github.com/open-telemetry/opentelemetry-python-genai/pull/616))
- Use the shared RetrievalDocument model for retrieval results, with null IDs
  and scores for text-only passages, instead of capturing passage text.
  ([#775](https://github.com/open-telemetry/opentelemetry-python-genai/pull/775))

### Fixed

- Emit telemetry under the `opentelemetry.instrumentation.genai.dspy`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
