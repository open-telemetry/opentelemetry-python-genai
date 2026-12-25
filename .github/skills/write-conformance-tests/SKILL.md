---
name: write-conformance-tests
description: Author GenAI conformance-test scenarios for an OpenTelemetry instrumentation package - standalone scenario programs under tests/conformance/, conformance.yaml expectations and declared gaps, and cassette replay through genai-cassette-server. Use when adding or updating conformance tests for any instrumentation, whether greenfield or ported, or when moving a package off the old test_conformance.py runner.
---

# Write GenAI conformance tests

Conformance tests check that an instrumentation package emits telemetry matching the
[GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai).
They run on the `genai-conformance` runner from
[semantic-conventions-conformance](https://github.com/open-telemetry/semantic-conventions-conformance):
each scenario runs as its own process under `opentelemetry-instrument`, its HTTP calls are
answered by a local server, and its telemetry is exported to Weaver live-check.

A package ships:

1. `tests/conformance/<scenario>.py` - standalone programs that call the library.
2. `tests/conformance/conformance.yaml` - the server, how each scenario runs, what it must emit,
   and its declared gaps.

There is no `test_conformance.py`. Lib-specific assertions the yaml can't express belong in unit
tests (see [What goes in unit tests](#what-goes-in-unit-tests)).

Packages that still have `tests/test_conformance.py` use the old in-process runner and are being
moved over. New packages use the yaml runner. To move a package, port each `Scenario` to a
program plus a yaml entry with the same requests, cassettes, span counts, and metrics, and move
`validate()` checks the yaml can't express into unit tests. The openai package is the reference.

The always-on rules are in the **Conformance tests** section of
[instrumentation/AGENTS.md](../../../instrumentation/AGENTS.md#conformance-tests). Runner
reference:
[tools/runner/README.md](https://github.com/open-telemetry/semantic-conventions-conformance/blob/main/tools/runner/README.md).

## One scenario per operation

Write a scenario for **every** semconv operation the library emits, even one currently blocked
by a util-genai or semconv gap. Skipping the scenario hides the gap; writing it records the gap
(see [Declared gaps](#declared-gaps)). **Never** drop a scenario because it fails today.

One scenario per operation or code path: ten small scenarios tell you which path broke, one big
one only tells you something did.

## Recommended scenarios

Cover the rows that apply. Skip a row only when the library can't perform that operation.

**LLM client instrumentations:**

| Scenario | File | Covers |
|---|---|---|
| Inference | `inference.py` | A `chat` operation. |
| Streaming | `inference_streaming.py` | A streamed `chat`, drained completely. |
| Tool calling | `tool_calling.py` | A `chat` turn returning tool calls, then a turn feeding tool results back. Don't expect `execute_tool` spans unless the library itself instruments tool execution. |
| Multimodal content | `multimodal.py` | A `chat` turn with the non-text parts the client accepts (inline bytes, media URLs, file refs). |
| Reasoning | `reasoning.py` | A `chat` turn whose response carries reasoning content. |
| Embeddings | `embedding.py` | An `embeddings` operation. |

**Agent / orchestration instrumentations:**

| Scenario | File | Covers |
|---|---|---|
| Agent invocation with tools | `invoke_agent.py` | `invoke_agent` plus the nested `execute_tool` / `chat` spans the framework emits. |
| Multi-agent orchestration | `multi_agent.py` | One agent handing off to or invoking another. |
| Workflows | `invoke_workflow.py` | An `invoke_workflow` run wrapping the agent/tool spans it drives. |

## Scenario programs

A scenario is a plain program: build the client, call the library, exit. No pytest, no
providers or exporters, no `instrument()` call, no VCR. The runner sets the OTLP endpoint, and
`conformance.yaml` sets the base URL and keys through the environment.

```python
# tests/conformance/inference.py
from openai import OpenAI

OpenAI().chat.completions.create(
    messages=[{"role": "user", "content": "Say this is a test"}],
    model="gpt-4o-mini",
    service_tier="auto",
    stream=False,
)
```

- Read endpoints and keys from env vars declared in `conformance.yaml`, not hardcoded.
- Send the same requests the cassette recorded, in the same order.
- Drain streams completely in streaming scenarios.
- Keep in-process fakes only for things with no HTTP layer (e.g. a vector DB).
- Offer only process-local, side-effect-free tools defined in the scenario, and disable framework
  built-ins such as shell, file system, code execution, or browser tools.

## Cassette replay

Scenarios replay the package's VCR cassettes through `genai-cassette-server` from
`opentelemetry-test-util-genai`, declared as the scenario server. The runner starts it on
`${PORT}` and passes its URL as `${MOCK_SERVER_URL}`. A scenario picks its cassettes through
its base URL: `${MOCK_SERVER_URL}/cassettes/<name>[,<name>...]/<api prefix>`.

- Requests match on method, path, and query, across the named cassettes in order.
- Every recorded interaction is replayed once. Name a cassette twice to replay it twice. Once
  all of them have been replayed, the next request starts over.
- An unmatched request gets a 404, so the scenario fails instead of reaching the network.
- Reuse the cassettes unit tests already record; add `<scenario>_conformance.yaml` cassettes only
  for requests no unit test records. Record and scrub them the same way as unit-test cassettes.

The upstream `genai-mock-server` works too, but it couples scenarios to its supported behaviors
and prompt markers. Prefer cassettes unless the mock already covers everything the package needs.

**AI-generated cassettes.** Lacking provider access, you may synthesize a cassette from the
provider's API reference. Start it with a `# TODO: this is generated by AI, re-record` comment,
mention it in the PR, and suggest a follow-up issue to re-record it against the real provider.

## conformance.yaml

```yaml
# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

runner: genai-conformance
instrumented_library: openai
instrumentation_library: opentelemetry-instrumentation-genai-openai

server:
  run: genai-cassette-server --port ${PORT} --cassettes instrumentation/opentelemetry-instrumentation-genai-openai/tests/cassettes

env:
  OPENAI_API_KEY: test_openai_api_key
  OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT: SPAN_ONLY

scenarios:
  inference:
    run: opentelemetry-instrument python inference.py
    env:
      OPENAI_BASE_URL: ${MOCK_SERVER_URL}/cassettes/inference_conformance/v1
    spans:
      - match:
          attributes:
            gen_ai.operation.name: chat
        expect:
          count: 1
          attributes:
            gen_ai.request.service_tier: auto
    metrics:
      - gen_ai.client.inference.duration
      - gen_ai.client.inference.usage.input_tokens
      - gen_ai.client.inference.usage.output_tokens
    events:
      - gen_ai.client.inference.operation.details
```

- `--cassettes` is relative to the repo root, because the runner starts the server from
  wherever pytest runs.
- Don't add a `weaver:` block: a package `weaver.config` replaces the runner's default filters
  instead of adding to them.
- A scenario-level `env` overrides the top-level one. Use it for the base URL and for a scenario
  that needs a different content-capture mode or other config.

## Expectations

Declare `spans`, `metrics`, and `events` upfront for **every** scenario. Each key is exact:
nothing missing, nothing extra; `events: []` means no events.

- `spans`: `match` selects by attribute value, span `kind`, or exact `name`; `expect.count` is
  exact, and a span no entry selects fails as undeclared.
- `expect.attributes`: an exact value, `present: true|false`, or `distinct: N` across the
  selected spans. Assert the value whenever the scenario determines it (request params, finish
  reason, tool names).
- `metrics` / `events`: exact lists of names.

To bring up a new scenario, run it, read
`tests/conformance/output/weaver-reports/<scenario>.json`, and write the expectations from what
it emitted. Check each emitted signal is correct before declaring it; don't copy a bug into the
expectations.

## What goes in unit tests

Weaver validates shape and requirement levels; the yaml adds counts and span attribute values.
Anything else lib-specific is tested in the package's unit tests:

- which message part types landed on input/output messages (tool calls, tool results,
  reasoning, blobs, URIs, files) and their contents;
- metric data-point attributes and event contents;
- attribute value types, absence checks, and span status;
- parent/child relations between spans;
- behavior that differs per library version.

Before adding a scenario for a new part type or attribute, check a unit test covers what the
yaml can't. The part types to cover:

| Part `type` | util-genai type | Emitted when the library accepts... |
|---|---|---|
| `text` | `TextPart` | plain text (always) |
| `tool_call` / `tool_call_response` | `ToolCallRequestPart` / `ToolCallResponsePart` | function/tool calling |
| `server_tool_call` / `server_tool_call_response` | `ServerToolCallPart` / `ServerToolCallResponsePart` | vendor server-side tools (web_search, code_interpreter, ...) |
| `reasoning` | `ReasoningPart` | reasoning / thinking items |
| `blob` | `BlobPart` | inline image/audio/video bytes (`modality` distinguishes them) |
| `uri` | `UriPart` | an external media URL (`modality`) |
| `file` | `FilePart` | a file reference / id (`modality`) |

Weaver still validates each part's schema in conformance runs.

## Declared gaps

Weaver violations fail the run unless declared under `expected_violations` with:

- `id`: the finding id from the runner output or weaver report (e.g.
  `genai_expected_attribute_missing`, `genai_content_schema`, `missing_attribute`).
- `context`: the finding's full context, matched exactly. Leave it out only when every finding
  with that id is the same gap.
- `reason`: why it happens, with a link to the tracking issue when there is one.

```yaml
  tool_calling:
    expected_violations:
      - id: genai_expected_attribute_missing
        context:
          operation: chat
          missing_attribute: openai.api.type
        reason: >-
          openai.api.type is only recorded on Responses API spans.
```

Declare at scenario level when that scenario must produce the finding; top-level entries are for
package-wide gaps. A declared violation weaver stops reporting fails the run, so suppressions
don't outlive their gap. The same violation `id` can't be declared at both levels; share repeated
entries between scenarios with YAML anchors.

Real semconv violations a new scenario surfaces are instrumentation bugs or registry gaps: declare
them and report them. Fix the instrumentation in a separate change.

When a scenario can't run in some env (e.g. an older library version lacks the API), exclude it
there with `-k "not <scenario>"` on that env's command in `tox.ini`. `-k` matches substrings, so
`not inference` also drops `inference_streaming`; make the expression specific. **Ask the user to
file a tracking issue** for a scenario that can't run anywhere yet and link it in a comment.
Never delete the scenario.

## Running

```sh
uv run tox -e py314-test-instrumentation-genai-<lib>-conformance
```

- The env runs `pytest <pkg>/tests/conformance/conformance.yaml`; the upstream pytest plugin
  collects one test per scenario. Run one with `-- -k <scenario>`.
- Weaver must be on `PATH`.
- The runner packages come from `dev-requirements-conformance-runner.txt`, which the package's
  `<lib>-conformance` deps in `tox.ini` include. They're pinned to the
  semantic-conventions-conformance commit in `SEMCONV_CONFORMANCE_REF` in `versions.env`, which
  tox loads into every env. Bump it by hand; the repo has no releases.
- Raw weaver reports go to `tests/conformance/output/` and `data.json` to `tests/conformance/`
  (both gitignored).
- Regular `*-{oldest,latest}` envs don't collect the yaml, so they don't need the runner or
  weaver.
