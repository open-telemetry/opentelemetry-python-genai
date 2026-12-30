# Migration guide

This guide covers Python-specific changes when you move from the older packages
to the current ones. Each library has its own section, so more can be added.

Renamed spans, attributes, metrics and events that come from the GenAI semantic
conventions, and example queries for them, are in the
[GenAI semantic conventions migration guide](https://github.com/open-telemetry/semantic-conventions-genai/pull/572).
This guide does not repeat them.

> [!NOTE]
> The GenAI semantic conventions are in development, and these libraries are in
> beta, so names and APIs can change between releases.

## OpenAI

### Packages and imports

Replace `opentelemetry-instrumentation-openai-v2` with
`opentelemetry-instrumentation-genai-openai`, and change the import:

```python
# before
from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
# after
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
```

The class keeps its name, `OpenAIInstrumentor`. The instrumentation scope name
follows the import path, so queries that filter on the old scope name need the
new one.

The schema URL changes from `https://opentelemetry.io/schemas/1.30.0` (or
`https://opentelemetry.io/schemas/1.37.0` with
`OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental`) to
`https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev`.

### Behavior changes

| Area | Before | After |
| --- | --- | --- |
| Server address | Not set on `chat` spans | `server.address` and `server.port` are set on `chat` spans. `server.port` is left out when the port is 443, so calls to the default OpenAI HTTPS endpoint have `server.address` only. |
| `error.type` value | `InternalServerError` | `openai.InternalServerError`. The value is prefixed with the module name. |
| Streaming spans | No `gen_ai.response.finish_reasons` | `gen_ai.response.finish_reasons`, `gen_ai.request.stream` and `gen_ai.response.time_to_first_chunk` |

### More operations are instrumented

`openai-v2` instrumented chat completions and embeddings. `genai-openai` also
instruments the following, which produced no spans before:

| Call | Span |
| --- | --- |
| `client.completions.create` | `text_completion <model>` |
| `client.responses.create` | `chat <model>` with `openai.api.type = responses` |
| `client.chat.completions.parse()` | `chat <model>` with `gen_ai.output.type = json` |
| `client.chat.completions.stream()` | `chat <model>` with `gen_ai.request.stream = true` |

### Content capture

Content capture is off by default in both `openai-v2` and `genai-openai`.

By default, `openai-v2` put content in log events only, and only when
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` was `true`. With
`OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental`, `openai-v2` 2.4b0
instead read the same variable with the values `SPAN_ONLY`, `EVENT_ONLY` and
`SPAN_AND_EVENT`, and recorded `gen_ai.input.messages` and
`gen_ai.output.messages` as JSON strings.

`genai-openai` is configured with `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`.
It accepts `NO_CONTENT` (the default), `SPAN_ONLY`, `EVENT_ONLY` and
`SPAN_AND_EVENT`. Any other value, including `true` and `false`, logs a warning
and uses `NO_CONTENT`. To get content on spans, set
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY`.

If you used the experimental mode, remove `OTEL_SEMCONV_STABILITY_OPT_IN`. It has
no effect in `genai-openai`. The values are the same, and the messages on spans
are now lists of objects instead of JSON strings.

For chat completions, `gen_ai.system_instructions` is no longer set. System
prompts appear as messages with the role `system` inside `gen_ai.input.messages`.
For the Responses API, `genai-openai` still records `instructions=` in
`gen_ai.system_instructions`: on the span with `SPAN_ONLY` or `SPAN_AND_EVENT`,
and on the event with `EVENT_ONLY` or `SPAN_AND_EVENT`.

## OpenAI Agents

### Packages and imports

Replace `opentelemetry-instrumentation-openai-agents-v2` with
`opentelemetry-instrumentation-genai-openai-agents`, and change the import:

```python
# before
from opentelemetry.instrumentation.openai_agents import OpenAIAgentsInstrumentor
# after
from opentelemetry.instrumentation.genai.openai_agents import OpenAIAgentsInstrumentor
```

The class keeps its name, `OpenAIAgentsInstrumentor`. The instrumentation scope
name follows the import path.

The schema URL changes from `https://opentelemetry.io/schemas/1.28.0` to
`https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev`.

### Install and instrument genai-openai too

`openai-agents-v2` emitted `chat` spans for model calls itself. `genai-openai-agents`
emits only `invoke_workflow`, `invoke_agent` and `execute_tool` spans. To keep
`chat` spans and the inference metrics, install and instrument
`opentelemetry-instrumentation-genai-openai` as well.

With both new packages, each model call is recorded once, by `genai-openai`.

### Spans and attributes

| Before | After |
| --- | --- |
| Span `Agent workflow`, or the `RunConfig.workflow_name` when you set one | Span `invoke_workflow`, or `invoke_workflow <workflow_name>` when you set one. Both have `gen_ai.agent.invocation.root = true`. |
| `server.address` and `server.port` on agents spans | Not set on agents spans. |
| `gen_ai.agent.name` on agent, tool and `chat` spans | On `invoke_agent`, and on `invoke_workflow` when you set `RunConfig.workflow_name` (the value is the workflow name). On `execute_tool` from 1.5b0. |

From 1.5b0, `execute_tool` spans also record `gen_ai.agent.name`, and
`gen_ai.tool.call.id` when you use `openai-agents` 0.28.0 or newer.

### Content capture

`openai-agents-v2` recorded messages, system instructions and tool arguments and
results by default (`SPAN_AND_EVENT`). `genai-openai-agents` defaults to
`NO_CONTENT`.

| | Before | After |
| --- | --- | --- |
| Accepted values | `true` (same as `SPAN_AND_EVENT`), `false`, `SPAN_ONLY`, `SPAN_AND_EVENT`, `NO_CONTENT` | `NO_CONTENT`, `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT` |
| Default | `SPAN_AND_EVENT` | `NO_CONTENT` |

The variable is `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`, as in the OpenAI section above.

Input and output messages are set on the `chat` spans from `genai-openai`, not on
the `invoke_agent` span. Tool arguments and results stay on the `execute_tool`
span. `gen_ai.system_instructions` is no longer set when the agent uses chat
completions. Instructions appear as a `system` message in `gen_ai.input.messages`.
