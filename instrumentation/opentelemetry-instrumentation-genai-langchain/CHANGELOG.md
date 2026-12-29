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
- Capture number of inference and tool calls on agent invocations
  ([#1001](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1001))
- Record `gen_ai.conversation.id` on `execute_tool` spans from callback
  metadata or the enclosing agent or workflow context.
  ([#1197](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1197))
- Record `error.type = "_OTHER"` and error span status on `execute_tool` when a
  tool completes with an error `ToolMessage` without emitting a synthetic
  exception event.
  ([#1200](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1200))

### Changed

- Workflow spans for LangGraph graphs compiled without a `name` no longer
  record the default `"LangGraph"` as `gen_ai.agent.name`.
  ([#1103](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1103))
- Require `opentelemetry-util-genai` from the same minor release, e.g. `>=
  1.4b0, <1.5`.
  ([#1159](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1159))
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

- Record cache and reasoning token counts for langchain-openai flex and
  priority service tier requests.
  ([#1004](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1004))
- Capture token usage from llm_output and generation_info fallbacks on chat
  ([#1163](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1163))
- Instrument applications that install `langchain-core` without `langchain`,
  such as LangGraph apps.
  ([#1238](https://github.com/open-telemetry/opentelemetry-python-genai/pull/1238))

## Version 1.3b0 (2026-10-23)

### Added

- Capture prompt template name - `gen_ai.prompt.name` and variables -
  `gen_ai.prompt.variable.<key>` on chat
  ([#730](https://github.com/open-telemetry/opentelemetry-python-genai/pull/730))

### Changed

- Require `langchain >= 0.3.22`. Context propagation across LangGraph nodes
  requires LangGraph 0.3.18 or later.
  ([#818](https://github.com/open-telemetry/opentelemetry-python-genai/pull/818))
  ([#884](https://github.com/open-telemetry/opentelemetry-python-genai/pull/884))

### Fixed

- langchain: record `message.tool_calls` on the output message even when the
  provider spells the stop reason differently (e.g. ChatOllama `done_reason`)
  instead of dropping them
  ([#771](https://github.com/open-telemetry/opentelemetry-python-genai/pull/771))
- Set `gen_ai.conversation.id` on agents created without a name, and pass the
  conversation id to child spans through the OTel context.
  ([#798](https://github.com/open-telemetry/opentelemetry-python-genai/pull/798))
- Fix context propagation to nested calls across tasks and threads, and
  finalize chat spans when async calls are cancelled or interrupted.
  ([#818](https://github.com/open-telemetry/opentelemetry-python-genai/pull/818))
- Record the tool call result when a tool is invoked without a tool call id.
  Previously the result was dropped because LangChain passes the raw return
  value instead of a `ToolMessage`, e.g. `weather.invoke({"city": "Paris"})`
  returning `{"temp": 20}` recorded no result, now `{"temp":20}`.
  ([#821](https://github.com/open-telemetry/opentelemetry-python-genai/pull/821))
- Stop logging `AttributeError` warnings when LangGraph dispatches interrupt
  and resume callbacks.
  ([#835](https://github.com/open-telemetry/opentelemetry-python-genai/pull/835))
- Record assistant messages given as role/content dicts or `(role, content)`
  tuples in workflow and agent `gen_ai.output.messages` instead of dropping
  them, and keep convertible messages when another entry in the list cannot be
  converted.
  ([#881](https://github.com/open-telemetry/opentelemetry-python-genai/pull/881))
- Reduce message conversion when capturing workflow and agent
  `gen_ai.output.messages`.
  ([#909](https://github.com/open-telemetry/opentelemetry-python-genai/pull/909))
- Stop cached callback managers from recording new runs after uninstrumentation
  and refresh inactive handlers on reinstrumentation, including direct callback
  dispatch.
  ([#924](https://github.com/open-telemetry/opentelemetry-python-genai/pull/924))
- Record Anthropic cache-write input tokens reported by langchain-anthropic as
  per-TTL `ephemeral_*_input_tokens` breakdowns.
  ([#937](https://github.com/open-telemetry/opentelemetry-python-genai/pull/937))
- Read finish reasons from response metadata when generation info does not
  provide a finish reason
  ([#944](https://github.com/open-telemetry/opentelemetry-python-genai/pull/944))
- Skip input message processing for unnamed agents when content capture is
  disabled.
  ([#945](https://github.com/open-telemetry/opentelemetry-python-genai/pull/945))

## Version 1.2b0 (2026-09-24)

### Added

- (OpenInference Migration: LangChain) - Capture multimodal image content
  (OpenAI ``image_url`` and Responses API ``input_image``, Anthropic ``image``,
  and LangChain standard ``image`` blocks) as
  ``BlobPart``/``UriPart``/``FilePart`` message parts.
  ([#296](https://github.com/open-telemetry/opentelemetry-python-genai/pull/296))
- Capture document relevance score on retrieval spans per OpenTelemetry GenAI
  semantic conventions.
  ([#670](https://github.com/open-telemetry/opentelemetry-python-genai/pull/670))
- Record `cache_write_input_tokens` and modality token breakdown attributes
  (`text`, `image`, `audio`) from LangChain usage metadata on
  `InferenceInvocation`.
  ([#671](https://github.com/open-telemetry/opentelemetry-python-genai/pull/671))
- Capture request model from ls_model_name metadata on chat
  ([#682](https://github.com/open-telemetry/opentelemetry-python-genai/pull/682))
- Capture top_k - `gen_ai.request.top_k` and choice count -
  `gen_ai.request.choice.count` on chat
  ([#684](https://github.com/open-telemetry/opentelemetry-python-genai/pull/684))
- Record finish_reasons from chat generation metadata.
  ([#705](https://github.com/open-telemetry/opentelemetry-python-genai/pull/705))
- Classify agent chains by name on on_chain_start
  ([#766](https://github.com/open-telemetry/opentelemetry-python-genai/pull/766))

### Changed

- Bump the minimum `opentelemetry-util-genai` version to 1.2b0.
  ([#365](https://github.com/open-telemetry/opentelemetry-python-genai/pull/365))
- Tool definitions are not emitted when content capture is disabled
  ([#377](https://github.com/open-telemetry/opentelemetry-python-genai/pull/377))
- Raised the opentelemetry-util-genai dependency floor to 1.2b0 for
  ``GenAIInvocation.record_stream_chunk``
  ([#482](https://github.com/open-telemetry/opentelemetry-python-genai/pull/482))
- Populate name attribute on captured input and output messages when available.
  ([#611](https://github.com/open-telemetry/opentelemetry-python-genai/pull/611))
- Record metrics `gen_ai.invoke_agent.duration` and
  `gen_ai.execute_tool.duration` instead of `gen_ai.client.operation.duration`,
  and stop setting span attribute `gen_ai.agent.id` on internal agent spans.
  ([#616](https://github.com/open-telemetry/opentelemetry-python-genai/pull/616))
- Record modality token usage through the shared `InferenceInvocation` setters;
  `extract_token_details` no longer returns modality keys.
  ([#674](https://github.com/open-telemetry/opentelemetry-python-genai/pull/674))
- Use the shared RetrievalDocument model to capture only document IDs and
  scores, with null for unavailable fields, instead of document text.
  ([#775](https://github.com/open-telemetry/opentelemetry-python-genai/pull/775))

### Fixed

- Emit invoke_agent spans for LangChain create_agent graph roots, including
  nested agents, which get their own spans.
  ([#391](https://github.com/open-telemetry/opentelemetry-python-genai/pull/391))
- Populate ``gen_ai.conversation.id`` on model call and workflow spans,
  resolved from the ``thread_id``, ``session_id`` or ``conversation_id``
  metadata keys and inherited by nested runs.
  ([#474](https://github.com/open-telemetry/opentelemetry-python-genai/pull/474))
- Mark streamed calls with `gen_ai.request.stream` and record
  `gen_ai.response.time_to_first_chunk` plus the streaming timing metrics,
  which were never emitted for LangChain.
  ([#482](https://github.com/open-telemetry/opentelemetry-python-genai/pull/482))
- Record gen_ai.response.model on streamed spans
  ([#505](https://github.com/open-telemetry/opentelemetry-python-genai/pull/505))
- Resolve message roles by class so streaming chunk messages no longer report
  their class name (``AIMessageChunk``) as the role
  ([#506](https://github.com/open-telemetry/opentelemetry-python-genai/pull/506))
- Record `gen_ai.tool.call.id` on failed `execute_tool` spans
  ([#510](https://github.com/open-telemetry/opentelemetry-python-genai/pull/510))
- Set `gen_ai.agent.name` on child `execute_tool` spans when running under an
  enclosing `invoke_agent`
  ([#512](https://github.com/open-telemetry/opentelemetry-python-genai/pull/512))
- Emit telemetry under the `opentelemetry.instrumentation.genai.langchain`
  instrumentation scope instead of `opentelemetry.util.genai.handler`
  ([#632](https://github.com/open-telemetry/opentelemetry-python-genai/pull/632))
- Propagate parent context to nested agent, tool, retrieval, and workflow spans
  in async execution paths.
  ([#758](https://github.com/open-telemetry/opentelemetry-python-genai/pull/758))

## Version 1.1b1 (2026-08-21)

### Changed

- Raised `opentelemetry-util-genai` dependency floor to 1.1b0.
  ([#433](https://github.com/open-telemetry/opentelemetry-python-genai/pull/433))

## Version 1.1b0 (2026-08-20)

### Added

- Added retrieval span support.
  ([#124](https://github.com/open-telemetry/opentelemetry-python-genai/pull/124))
- Add ChatAnthropic tool-calling test coverage and fix finish_reason extraction
  for
  Anthropic responses in LangChain instrumentation.
  ([#188](https://github.com/open-telemetry/opentelemetry-python-genai/pull/188))
- (Openinference Migration: Langchain) - Add support for cache and reasoning
  token counts
  ([#272](https://github.com/open-telemetry/opentelemetry-python-genai/pull/272))
- Capture legacy OpenAI ``function_call`` responses
  (``additional_kwargs['function_call']``) as tool-call requests in input and
  output messages, matching the modern ``tool_calls`` path.
  ([#281](https://github.com/open-telemetry/opentelemetry-python-genai/pull/281))
- Forward the configured ``CompletionHook``
  (``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK`` or the
  ``instrument(completion_hook=...)`` argument) to the telemetry handler.
  ([#302](https://github.com/open-telemetry/opentelemetry-python-genai/pull/302))
- Populate gen_ai.response.model from responses API when the response body
  includes the served model header
  ([#305](https://github.com/open-telemetry/opentelemetry-python-genai/pull/305))
- Surface legacy OpenAI function calls in gen_ai.tool.definitions
  ([#334](https://github.com/open-telemetry/opentelemetry-python-genai/pull/334))

### Changed

- Support raw LangChain message inputs (`("role", content)` tuples, dicts, and
  strings) in input messages, so the prompt is recorded and duplicate
  `invoke_agent` spans are avoided.
  ([#261](https://github.com/open-telemetry/opentelemetry-python-genai/pull/261))

### Fixed

- Strip ``models/`` prefix from the request model attribute name when populated
  by certain providers.
  ([#254](https://github.com/open-telemetry/opentelemetry-python-genai/pull/254))
- Add guard for the response header value to avoid passing in empty model name
  ([#355](https://github.com/open-telemetry/opentelemetry-python-genai/pull/355))

## Version 1.0b0 (2026-07-09)

### Added

- Add LangChain workflow and agent span support
  ([#25](https://github.com/open-telemetry/opentelemetry-python-genai/pull/25))
- Added tool spans and captured tool definitions on inference spans.
  ([#37](https://github.com/open-telemetry/opentelemetry-python-genai/pull/37))
- Added log and metrics provider to langchain genai utils handler
  ([#4214](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4214))
- Added span support for GenAI LangChain LLM invocation.
  ([#3665](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3665))
- Added support to call genai utils handler for langchain LLM invocations.
  ([#3889](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/3889))

### Changed

- Renamed package to `opentelemetry-instrumentation-genai-langchain` (imports
  `opentelemetry.instrumentation.genai.langchain`).
  ([#60](https://github.com/open-telemetry/opentelemetry-python-genai/pull/60))
- Update langchain instrumentation to use latest semantic conventions
  ([#129](https://github.com/open-telemetry/opentelemetry-python-genai/pull/129))

### Removed

- Stopped setting `gen_ai.provider.name` on internal agent spans.
  ([#132](https://github.com/open-telemetry/opentelemetry-python-genai/pull/132))
- Removed the unused span_manager.py from the langchain instrumentation
  ([#190](https://github.com/open-telemetry/opentelemetry-python-genai/pull/190))

### Fixed

- Fix compatibility with wrapt 2.x by using positional arguments in
  `wrap_function_wrapper()` calls
  ([#4445](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/4445))
