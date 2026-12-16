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

- Add instrumentation for background workflow executions.
  ([#737](https://github.com/open-telemetry/opentelemetry-python-genai/pull/737))
- Add instrumentation for standalone Agno Embedder operations.
  ([#738](https://github.com/open-telemetry/opentelemetry-python-genai/pull/738))
- Add instrumentation for Agno Model inference operations.
  ([#773](https://github.com/open-telemetry/opentelemetry-python-genai/pull/773))
- Add support for configuring content capture modes programmatically
  ([#840](https://github.com/open-telemetry/opentelemetry-python-genai/pull/840))
- Add support for Python 3.15.
  ([#992](https://github.com/open-telemetry/opentelemetry-python-genai/pull/992))
- Add provider mapping for the Agno 3.3 Sarvam model.
  ([#1194](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1194))

### Changed

- Raise the minimum supported `agno` version to `2.3.9`.
  ([#737](https://github.com/open-telemetry/opentelemetry-python-genai/pull/737))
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

- Record Moonshot AI models under the registered `gen_ai.provider.name` value
  `moonshot_ai` instead of `moonshot`.
  ([#1155](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1155))
- Preserve the full JSON payload when passing non-message dictionary inputs
  containing a `content` key to Agno runs.
  ([#1194](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1194))

## Version 1.3b0 (2026-10-23)

### Added

- Add instrumentation for Agent, Team, and Workflow continue_run and
  acontinue_run methods.
  ([#731](https://github.com/open-telemetry/opentelemetry-python-genai/pull/731))
- Capture conversation ID at span start
  ([#868](https://github.com/open-telemetry/opentelemetry-python-genai/pull/868))

### Changed

- Record tool call arguments and dict results as compact JSON. Previously they
  included spaces, e.g. `{"a": 3, "b": 4}`, now `{"a":3,"b":4}`.
  ([#821](https://github.com/open-telemetry/opentelemetry-python-genai/pull/821))

## Version 1.2b0 (2026-09-24)

### Added

- Add instrumentation for Agno Team and Workflow run methods.
  ([#350](https://github.com/open-telemetry/opentelemetry-python-genai/pull/350))
- Add streaming support for Agno Agent, Team, and Workflow executions.
  ([#590](https://github.com/open-telemetry/opentelemetry-python-genai/pull/590))
- Add retrieval instrumentation for Knowledge search and streaming support for
  tool executions.
  ([#673](https://github.com/open-telemetry/opentelemetry-python-genai/pull/673))

### Changed

- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#365](https://github.com/open-telemetry/opentelemetry-python-genai/pull/365))
- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))
- Record metrics `gen_ai.invoke_agent.duration` and
  `gen_ai.execute_tool.duration` instead of `gen_ai.client.operation.duration`.
  ([#616](https://github.com/open-telemetry/opentelemetry-python-genai/pull/616))

### Fixed

- Mark failed Agno tool executions as errors.
  ([#587](https://github.com/open-telemetry/opentelemetry-python-genai/pull/587))
- Emit telemetry under the `opentelemetry.instrumentation.genai.agno`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))

## Version 1.1b0 (2026-08-20)

### Added

- Add skeleton and boilerplate for Agno instrumentation package
  (``opentelemetry-instrumentation-genai-agno``).
  ([#301](https://github.com/open-telemetry/opentelemetry-python-genai/pull/301))
- Instrument agent.run as a client side invoke agent span. Instrument agno
  function calls an execute tool span.
  ([#328](https://github.com/open-telemetry/opentelemetry-python-genai/pull/328))
