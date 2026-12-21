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
- Set ``gen_ai.tool.type`` to ``function`` on ``execute_tool`` spans for
  automatic function calling.
  ([#1026](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1026))
- Add support for ``google-genai`` 3.x.
  ([#1068](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1068))
- Record `gen_ai.request.stream = true` on streaming `interactions.get`
  (`fetch_response`) and streaming `interactions.create(agent=...)`
  (`invoke_agent`) spans.
  ([#1198](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1198))

### Changed

- BREAKING: Emit `chat` instead of `interactions.create` as
  `gen_ai.operation.name` (and span name prefix) for model calls to
  `interactions.create`.
  ([#1128](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1128))
- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
- Require `opentelemetry-api ~= 1.46` and migrate to the stable
  `opentelemetry.logs` API.
  ([#1175](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1175))
- Emit `gen_ai.client.invoke_agent.duration` instead of
  `gen_ai.client.operation.duration` (and stop emitting
  `gen_ai.client.token.usage`) for remote managed-agent interactions.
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

- Stop mutating global state (``OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT``) during
  instrumentation.
  ([#836](https://github.com/open-telemetry/opentelemetry-python-genai/pull/836))
- Rebuild captured output messages for streamed `interactions.create` spans,
  and derive finish reasons from the interaction status for streamed and
  non-streamed creates.
  ([#951](https://github.com/open-telemetry/opentelemetry-python-genai/pull/951))
- Don't sum thinking tokens across streamed chunks in
  gen_ai.usage.output_tokens.
  ([#1017](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1017))
- Fix Interactions API input capture of user input steps and media content,
  output message parts, tool definitions, and nested SDK model serialization.
  ([#1074](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1074))
- `interactions.create` emits one span per automatically continued call, with
  usage and output from every continuation request, and no longer fails
  `with_raw_response` / `with_streaming_response` calls.
  ([#1084](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1084))
- Fix the span being left open when the ``generate_content_stream`` call
  raises, and no longer fail async calls when listing MCP session tools fails.
  ([#1096](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1096))
- Record `gen_ai.request.top_k` as an int, as the semantic conventions define,
  instead of the float the SDK config carries.
  ([#1154](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1154))
- Include thinking tokens in `gen_ai.usage.output_tokens` for
  `interactions.create`, as `generate_content` already does.
  ([#1243](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1243))
- Finalize Interactions stream telemetry when the caller closes
  `stream.response` directly.
  ([#1246](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1246))

## Version 1.3b0 (2026-10-23)

### Added

- Capture `previous_interaction_id` on `interactions.create` as
  `gen_ai.request.previous_response.id`
  ([#811](https://github.com/open-telemetry/opentelemetry-python-genai/pull/811))

### Changed

- Record tool-call arguments as bound parameter dictionaries serialized by the
  shared GenAI utility instead of custom code.function.parameters entries,
  preserving normalization of Pydantic models and other objects.
  ([#791](https://github.com/open-telemetry/opentelemetry-python-genai/pull/791))
- Record string tool call results as-is and drop only the arguments that cannot
  be converted. Previously string results were JSON-quoted, e.g. `done` was
  recorded as `"done"`, and one unconvertible argument dropped all arguments.
  ([#821](https://github.com/open-telemetry/opentelemetry-python-genai/pull/821))
- Drop unsupported interaction input items and non-text system instruction
  parts instead of recording them as type-only `GenericPart`.
  ([#936](https://github.com/open-telemetry/opentelemetry-python-genai/pull/936))

### Fixed

- Preserve tool parameter schemas supplied through ``parameters_json_schema``
  in Google GenAI function declarations.
  ([#834](https://github.com/open-telemetry/opentelemetry-python-genai/pull/834))
- Preserve method snapshots on GoogleGenAiSdkInstrumentor re-instantiation.
  ([#853](https://github.com/open-telemetry/opentelemetry-python-genai/pull/853))
- Normalize tuple contents to lists during telemetry capture to prevent
  instrumentation extraction errors before the SDK request.
  ([#861](https://github.com/open-telemetry/opentelemetry-python-genai/pull/861))
- Stop request extraction from raising on `generate_content` with missing or
  empty `contents`, or an `interactions.create` input item whose `type` is not
  a string.
  ([#866](https://github.com/open-telemetry/opentelemetry-python-genai/pull/866))
- Forward the caller's config unchanged when a ``GenerateContentConfig`` dict
  cannot be parsed, instead of replacing it with an empty config; the fallback
  is logged at debug level.
  ([#898](https://github.com/open-telemetry/opentelemetry-python-genai/pull/898))
- Restore caller context between Google GenAI stream reads while preserving
  invocation context during iteration and cleanup.
  ([#899](https://github.com/open-telemetry/opentelemetry-python-genai/pull/899))
- Log a debug record when the raw embedding response body cannot be parsed for
  ``usageMetadata``, instead of dropping input tokens silently.
  ([#903](https://github.com/open-telemetry/opentelemetry-python-genai/pull/903))
- Report a streamed `generate_content_stream` response as one output message
  per candidate instead of one per chunk.
  ([#908](https://github.com/open-telemetry/opentelemetry-python-genai/pull/908))
- Report text parts with `thought=True` as `ReasoningPart` instead of
  `TextPart` in `generate_content` and `generate_content_stream` messages.
  ([#930](https://github.com/open-telemetry/opentelemetry-python-genai/pull/930))
- Record the response id, model and token usage on streamed
  `interactions.create` spans by matching the SDK's `interaction.completed`
  event.
  ([#947](https://github.com/open-telemetry/opentelemetry-python-genai/pull/947))

## Version 1.2b0 (2026-09-24)

### Added

- Record modality token usage breakdown attributes (text, image, audio) for
  interactions.
  ([#613](https://github.com/open-telemetry/opentelemetry-python-genai/pull/613))
- Record modality token usage breakdown attributes (text, image, audio) for
  generate_content.
  ([#674](https://github.com/open-telemetry/opentelemetry-python-genai/pull/674))
- Record `gen_ai.client.operation.time_to_first_chunk` and
  `gen_ai.client.operation.time_per_output_chunk` metrics on streamed
  responses.
  ([#711](https://github.com/open-telemetry/opentelemetry-python-genai/pull/711))
- Capture generation configuration and output format attributes for
  synchronous, asynchronous, and streaming Interactions requests.
  ([#752](https://github.com/open-telemetry/opentelemetry-python-genai/pull/752))
- Add `fetch_response` spans for Google GenAI `interactions.get`, including
  streamed and resumed retrieval.
  ([#755](https://github.com/open-telemetry/opentelemetry-python-genai/pull/755))

### Changed

- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#365](https://github.com/open-telemetry/opentelemetry-python-genai/pull/365))
- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))

### Fixed

- Record failed Google Interactions streaming requests instead of leaving their
  spans open.
  ([#538](https://github.com/open-telemetry/opentelemetry-python-genai/pull/538))
- Emit telemetry under the `opentelemetry.instrumentation.google_genai`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Record failed Google GenAI interaction invocations when cancellation raises a
  `BaseException`.
  ([#656](https://github.com/open-telemetry/opentelemetry-python-genai/pull/656))
- Capture provider-executed tool calls and results as server tool message
  parts.
  ([#701](https://github.com/open-telemetry/opentelemetry-python-genai/pull/701))
- Do not record `gen_ai.embeddings.dimension.count` on metrics.
  ([#708](https://github.com/open-telemetry/opentelemetry-python-genai/pull/708))

## Version 1.1b1 (2026-08-21)

### Changed

- Raised `opentelemetry-util-genai` dependency floor to 1.1b0.
  ([#433](https://github.com/open-telemetry/opentelemetry-python-genai/pull/433))

## Version 1.1b0 (2026-08-20)

### Added

- Add response.id semantic convention attribute to interactions telemetry.
  ([#233](https://github.com/open-telemetry/opentelemetry-python-genai/pull/233))
- Add tool definitions attribute to interactions API spans/events. Use invoke
  remote agent span instead of inference span when an agent is specified.
  ([#271](https://github.com/open-telemetry/opentelemetry-python-genai/pull/271))
- Surface the HTTP status code (e.g. ``429``) as ``error.type`` on failed
  ``generate_content`` and ``interactions.create`` inference spans and metrics,
  instead of collapsing every ``google.genai`` error into ``ClientError`` /
  ``ServerError``.
  ([#304](https://github.com/open-telemetry/opentelemetry-python-genai/pull/304))

### Fixed

- Include reasoning/thinking tokens in `gen_ai.usage.output_tokens` on both the
  span and the token-usage metric (candidates_token_count excludes thoughts).
  ([#283](https://github.com/open-telemetry/opentelemetry-python-genai/pull/283))
- Finalize the span successfully when an async `generate_content_stream` is
  closed before being drained, instead of recording it as an error
  ([#390](https://github.com/open-telemetry/opentelemetry-python-genai/pull/390))

## Version 1.0b1 (2026-07-13)

### Added

- Add Weaver conformance test scenarios for ``generate_content``,
  ``interactions.create``, and ``embed_content``.
  ([#232](https://github.com/open-telemetry/opentelemetry-python-genai/pull/232))

### Changed

- Bump dependencies: opentelemetry-api from ~= 1.40 to ~= 1.43,
  opentelemetry-instrumentation and opentelemetry-semantic-conventions from >=
  0.61b0 to >= 0.64b0, and opentelemetry-util-genai from >= 0.4b0 to >= 1.0b0.
  ([#244](https://github.com/open-telemetry/opentelemetry-python-genai/pull/244))
- Bump minimum required version of ``opentelemetry-api`` to ``1.43.0``,
  ``opentelemetry-instrumentation``/``opentelemetry-semantic-conventions`` to
  ``0.64b0``, and ``wrapt`` to ``1.17.0``.
  ([#254](https://github.com/open-telemetry/opentelemetry-python-genai/pull/254))

### Fixed

- Fix minimum version of `opentelemetry-util-genai` dependency.
  ([#248](https://github.com/open-telemetry/opentelemetry-python-genai/pull/248))
- Ensure ``__code__.co_filename`` on wrapped functions matches the
  instrumentation file path.
  ([#260](https://github.com/open-telemetry/opentelemetry-python-genai/pull/260))

## Version 1.0b0 (2026-07-09)

### Added

- Added missing `gen_ai.response.id` attribute to span and event.
  ([#119](https://github.com/open-telemetry/opentelemetry-python-genai/pull/119))
- Add instrumentation for InteractionsResource.create and
  AsyncInteractionsResource.create.
  ([#165](https://github.com/open-telemetry/opentelemetry-python-genai/pull/165))
- Add telemetry support for the Google GenAI SDK embedding API (embed_content
  and embed_content_async).
  ([#176](https://github.com/open-telemetry/opentelemetry-python-genai/pull/176))
- Record response model (`gen_ai.response.model`) attribute on inference span.
  ([#205](https://github.com/open-telemetry/opentelemetry-python-genai/pull/205))
- Add `gen_ai.usage.cache_read.input_tokens` attribute to capture cached tokens
  on spans/events when the experimental sem conv flag is set.
  ([#4313](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4313))
- Add `gen_ai.usage.reasoning.output_tokens` attribute to capture thinking
  tokens on spans/events when the experimental sem conv flag is set. Add
  thinking tokens to output tokens.
  ([#4313](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4313))

### Changed

- Refactor code to make use of the shared GenAi Utils package
  `opentelemetry-util-genai`. This shared package is used by multiple GenAI
  instrumentations, and ensures sem convs are followed and up to date. This
  does result in some span attributes on the `execute_tool` span being removed
  (`code.function.parameters.someparam.type`,
  `code.function.parameters.someparam.value` etc.), and other sem conv
  compliant attributes being added to the span (specifically:
  `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`), it also correctly
  changes the `SpanKind` from `INTERNAL` to `CLIENT`. The `generate_content`
  span also is switched to `SpanKind` `CLIENT`, and the `gen_ai.provider.name`
  attribute which was missing has been added, its value is `vertex_ai`. The
  `InstrumentationScope` of the log and trace will also change, as the
  `TelemetryHandler` class in the utils package is now used to write the logs
  and traces.
  ([#10](https://github.com/open-telemetry/opentelemetry-python-genai/pull/10))
- Relax version constraint of `google-genai` to allow v2 of that library to be
  used with the instrumentation library.
  ([#21](https://github.com/open-telemetry/opentelemetry-python-genai/pull/21))
- Bumped the version to `1.0b0` to align with the OpenTelemetry GenAI packages.
  ([#60](https://github.com/open-telemetry/opentelemetry-python-genai/pull/60))
- Use `wrapt` instead of `functools.wraps` to monkey patch the SDK.
  ([#151](https://github.com/open-telemetry/opentelemetry-python-genai/pull/151))
- Update the `generate_content` streaming method variants to return streaming
  wrapper classes to enable users to iterate over the stream of responses from
  the model.
  ([#167](https://github.com/open-telemetry/opentelemetry-python-genai/pull/167))

### Removed

- Remove the code supporting the old semantic conventions, and the
  `OTEL_SEMCONV_STABILITY_OPT_IN` flag that was gating the new conventions. The
  newest conventions will be used by default.
  ([#110](https://github.com/open-telemetry/opentelemetry-python-genai/pull/110))

### Fixed

- Fix VCR cassette lookup for Google GenAI upload hook tests under newer pytest
  versions.
  ([#133](https://github.com/open-telemetry/opentelemetry-python-genai/pull/133))

## Version 0.7b0 (2026-02-20)
- Fix bug in how tokens are counted when using the streaming `generateContent` method.  ([#4152](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4152)).
- Add `gen_ai.tool.definitions` attribute to `gen_ai.client.inference.operation.details` log event ([#4142](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4142)).
- Add `gen_ai.tool_definitions` to completion hook ([#4181](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4181))


## Version 0.6b0 (2026-01-27)

- Enable the addition of custom attributes to the `generate_content {model.name}` span via the Context API. ([#3961](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3961)).
- Enable the addition of custom attributes to `gen_ai.client.inference.operation.details` log events ([#4103](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4103)).

## Version 0.5b0 (2025-12-11)

- Ensure log event is written and completion hook is called even when model call results in exception. Put new
log event (` gen_ai.client.inference.operation.details`) behind the flag `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental`.
Ensure same sem conv attributes are on the log and span. Fix an issue where the instrumentation would crash when a pydantic.BaseModel class was passed as the response schema ([#3905](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3905)).
- Add the `GEN_AI_OUTPUT_TYPE` sem conv request attributes to events/spans generated in the stable instrumentation. This was added pre sem conv 1.36 so it should be in the stable instrumentation. Fix a bug in how system instructions were recorded in the `gen_ai.system.message` log event. It will now always be recorded as `{"content" : "text of system instructions"}`. See ([#4011](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4011)).

## Version 0.4b0 (2025-10-16)

- Implement the new semantic convention changes made in https://github.com/open-telemetry/semantic-conventions/pull/2179.
A single event (`gen_ai.client.inference.operation.details`) is used to capture Chat History. This is opt-in,
an environment variable OTEL_SEMCONV_STABILITY_OPT_IN needs to be set to `gen_ai_latest_experimental` to see them ([#3386](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3386))
- Support CompletionHook for upload to cloud storage. 

## Version 0.3b0 (2025-07-08)

- Add automatic instrumentation to tool call functions ([#3446](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3446))

## Version 0.2b0 (2025-04-28)

- Add more request configuration options to the span attributes ([#3374](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3374))
- Restructure tests to keep in line with repository conventions ([#3344](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3344))

- Fix [bug](https://github.com/open-telemetry/opentelemetry-python-contrib/issues/3416) where
span attribute `gen_ai.response.finish_reasons` is empty ([#3417](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3417))

## Version 0.1b0 (2025-03-05)

- Add support for async and streaming.
  ([#3298](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3298))

Create an initial version of Open Telemetry instrumentation for github.com/googleapis/python-genai.
([#3256](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3256)) 
