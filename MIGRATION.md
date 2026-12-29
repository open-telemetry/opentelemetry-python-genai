# Migration guide

This guide covers Python-specific changes when you move from the older packages
to the current ones. Each library has its own section, so more can be added.

- [OpenAI](#openai): `opentelemetry-instrumentation-openai-v2` to
  `opentelemetry-instrumentation-genai-openai`
- [OpenAI Agents](#openai-agents): `opentelemetry-instrumentation-openai-agents-v2`
  to `opentelemetry-instrumentation-genai-openai-agents`

Renamed spans, attributes, metrics and events that come from the GenAI semantic
conventions, and example queries for them, are in the
[GenAI semantic conventions migration guide](https://github.com/open-telemetry/semantic-conventions-genai/pull/572).
This guide does not repeat them.

The changes below were observed by running the same program against the old and
new packages. See [How these changes were checked](#how-these-changes-were-checked).

> [!NOTE]
> The GenAI semantic conventions are in development, so names can change again
> between releases.

## OpenAI

### Packages and imports

| Before | After |
| --- | --- |
| `opentelemetry-instrumentation-openai-v2` | `opentelemetry-instrumentation-genai-openai` |
| `opentelemetry.instrumentation.openai_v2` | `opentelemetry.instrumentation.genai.openai` |

The class keeps its name, `OpenAIInstrumentor`. The instrumentation scope name
follows the import path, so queries that filter on the old scope name need the
new one.

### Behavior changes

| Area | Before | After |
| --- | --- | --- |
| Provider on spans | `gen_ai.system` | `gen_ai.provider.name`. The value for OpenAI is `openai` in both. |
| Server address | Not set on `chat` spans | `server.address` and `server.port` are set on `chat` spans. `server.port` is left out when the port is 443, so calls to the default OpenAI HTTPS endpoint have `server.address` only. |
| `error.type` value | `InternalServerError` | `openai.InternalServerError`. The value is prefixed with the module name. |
| Response format | `gen_ai.openai.request.response_format` | `gen_ai.output.type` |
| Streaming spans | No `gen_ai.response.finish_reasons` | `gen_ai.response.finish_reasons`, `gen_ai.request.stream` and `gen_ai.response.time_to_first_chunk` |
| Log events | `gen_ai.system.message`, `gen_ai.user.message`, `gen_ai.assistant.message`, `gen_ai.tool.message` and `gen_ai.choice` | `gen_ai.client.inference.operation.details`, one per model call. It is emitted even when content capture is off, and then holds metadata only. |

For OpenAI-compatible hosts such as Ollama, both versions set the provider to
`openai`. Only the new version sets `server.address` and `server.port`, so use
those to tell hosts apart.

### More operations are instrumented

`openai-v2` instrumented chat completions and embeddings. `genai-openai` also
instruments the following, which produced no spans before:

| Call | Span |
| --- | --- |
| `client.completions.create` | `text_completion <model>` |
| `client.responses.create` | `chat <model>` with `openai.api.type = responses` |
| `client.chat.completions.parse()` | `chat <model>` with `gen_ai.output.type = json` |
| `client.chat.completions.stream()` | `chat <model>` with `gen_ai.request.stream = true` |

With `openai-v2` active, `client.chat.completions.stream()` also raised
`AttributeError: 'StreamWrapper' object has no attribute 'response'`. It worked
with no instrumentation, and it works with `genai-openai`.

### Content capture

Content capture is off by default in `genai-openai`. `openai-v2` never put
content on spans. It emitted the message events above on every call, with empty
bodies unless `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` was exactly
`true`.

In `genai-openai`, the variable accepts `NO_CONTENT` (the default), `SPAN_ONLY`,
`EVENT_ONLY` and `SPAN_AND_EVENT`. Any other value, including `true` and
`false`, logs a warning and uses `NO_CONTENT`. To get content on spans, set
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`.

In the next release (`opentelemetry-util-genai` 1.5b0, not released at the time
of writing), the variable is renamed to `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`
and `OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK` becomes
`OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK`. The old names keep working as
fallbacks and log a deprecation warning.

With `SPAN_ONLY`, `genai-openai` records image URLs as `uri` parts. It records
image data URLs and audio input as `blob` parts that hold the decoded bytes, so
these spans can be large and can contain private data. Embeddings spans carry no
message content.

For chat completions, `gen_ai.system_instructions` is no longer set. System
prompts appear as messages with the role `system` inside `gen_ai.input.messages`.
For the Responses API, `genai-openai` still records `instructions=` in
`gen_ai.system_instructions`: on the span with `SPAN_ONLY` or `SPAN_AND_EVENT`,
and on the event with `EVENT_ONLY` or `SPAN_AND_EVENT`.

## OpenAI Agents

### Packages and imports

| Before | After |
| --- | --- |
| `opentelemetry-instrumentation-openai-agents-v2` | `opentelemetry-instrumentation-genai-openai-agents` |
| `opentelemetry.instrumentation.openai_agents` | `opentelemetry.instrumentation.genai.openai_agents` |

The class keeps its name, `OpenAIAgentsInstrumentor`. The instrumentation scope
name follows the import path.

### Install and instrument genai-openai too

`openai-agents-v2` emitted `chat` spans for model calls itself. `genai-openai-agents`
emits only `invoke_workflow`, `invoke_agent` and `execute_tool` spans. To keep
`chat` spans and the inference metrics, install and instrument
`opentelemetry-instrumentation-genai-openai` as well.

With the old packages, an agent that used the Chat Completions API produced a
`chat` span from each package for every model call, and was counted twice in the
duration and token metrics, once under each package's scope. With both new
packages, it is recorded once, by `genai-openai`.

An agent that used the Responses API, which is the default in the Agents SDK, was
not doubled. `openai-v2` did not instrument the Responses API, so only
`openai-agents-v2` emitted the `chat` span. `genai-openai` instruments the
Responses API, and its span has `openai.api.type = responses`.

### Spans and attributes

| Before | After |
| --- | --- |
| Span `Agent workflow`, or the `RunConfig.workflow_name` when you set one | Span `invoke_workflow`, or `invoke_workflow <workflow_name>` when you set one. Both have `gen_ai.agent.invocation.root = true`. |
| Spans named `unknown` | Not emitted |
| `gen_ai.system` and `gen_ai.provider.name` on every span | Neither on agents spans. `chat` spans from `genai-openai` set `gen_ai.provider.name`. |
| `server.address` and `server.port` on agents spans | Not set on agents spans. The old values were `api.openai.com` on spans other than `chat`, even when the request went to another host. |
| `gen_ai.agent.id`, `gen_ai.agent.description`, `gen_ai.output.type` and `gen_ai.request.model` on agents spans | Not set |
| `gen_ai.agent.name` on agent, tool and `chat` spans | On `invoke_agent`, and on `invoke_workflow` when you set `RunConfig.workflow_name` (the value is the workflow name). On `execute_tool` from 1.5b0. |
| No token usage on `invoke_agent` | `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` |

From 1.5b0, `execute_tool` spans also record `gen_ai.agent.name`, and
`gen_ai.tool.call.id` when you use `openai-agents` 0.28.0 or newer.

### Content capture

`openai-agents-v2` recorded messages, system instructions and tool arguments and
results by default (`SPAN_AND_EVENT`). `genai-openai-agents` defaults to
`NO_CONTENT`.

| | Before | After |
| --- | --- | --- |
| Environment variable | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` |
| Accepted values | `true` (same as `SPAN_AND_EVENT`), `false`, `SPAN_ONLY`, `SPAN_AND_EVENT`, `NO_CONTENT` | `NO_CONTENT`, `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT` |
| Default | `SPAN_AND_EVENT` | `NO_CONTENT` |

The rename in 1.5b0 is described in the OpenAI section above.

With `SPAN_ONLY`, values that used to be JSON strings are now structured values:

| Attribute | Before | After |
| --- | --- | --- |
| `gen_ai.input.messages` | string | list of objects |
| `gen_ai.output.messages` | string | list of objects |
| `gen_ai.tool.call.arguments` | string | object |
| `gen_ai.tool.call.result` | string | object (a string result stays a string) |

Input and output messages are set on the `chat` spans from `genai-openai`, not on
the `invoke_agent` span. Tool arguments and results stay on the `execute_tool`
span. `gen_ai.system_instructions` is no longer set when the agent uses chat
completions. Instructions appear as a `system` message in `gen_ai.input.messages`.

## How these changes were checked

The same program ran against each stack, against a local fake OpenAI server: a
direct chat completion, a chat completion with request options, streaming with and
without usage, an async call, embeddings, a legacy completion, a Responses API
call, a failing call, image and audio input, the `parse()` and `stream()` helpers,
and an agent run with one tool call. Chat calls also ran against a local Ollama
server (`llama3.1:8b`). Spans, metrics and log records were read from in-memory
exporters.

- Before: `openai-v2` 2.3b0 and `openai-agents-v2` 0.1.0.
- After: `genai-openai` 1.4b0 and `genai-openai-agents` 1.4b0.
- Both: `opentelemetry-util-genai` 1.4b0, `openai` 3.76.1, `openai-agents` 0.30.0,
  Python 3.14. The span and metric names also matched on Python 3.13.
- The old stack needed `wrapt` below 2.
- The renamed content variable and `gen_ai.tool.call.id` were checked against the
  `main` branch (1.5b0.dev).

These checks did not use the real OpenAI API or Azure OpenAI.
