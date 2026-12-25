---
applyTo: "instrumentation/**"
---

Review rules for PRs touching `instrumentation/**`. Flag violations with a link to the rule.

## Top checks

Go through these on every PR before the detailed sections below.

**Tests.** For every new or changed instrumented method, list which of these are missing and flag
the PR. Only count variants the API actually has and paths that apply to it: sync | async |
streaming | provider error | stream closed early | content capture on | content capture off
(content absent).
- For a fix or behavior change, flag tests that would pass without it (no assertion on the
  changed value). Tests that only add coverage are fine. Require exact values when the value is
  the contract; presence, absence, length, or substring checks are appropriate when those are
  the behavior under test.
- Flag tests that call `_private` helpers or hand-built SDK mocks instead of the instrumented
  client public API.
- Flag changes that drop coverage of a previously tested code path (deleted cassettes, removed
  branches, fixtures forced onto a different API mode).
- Flag tests that use `with` / `async with` on a stream the SDK doesn't make a context manager
  (generators, botocore event streams), and stream fakes with protocols the real SDK stream lacks.

**Stream parity.** Flag stream wrappers whose behavior differs from the uninstrumented stream:
protocols or methods the SDK stream lacks (e.g. `__enter__` on a generator wrapper), closing the
stream on paths where the application didn't close it, or changed iteration, `close()`, or
exception behavior. See [streaming responses](../../instrumentation/AGENTS.md#streaming-responses).

**Types and speculative code.**
- Flag `Any`/`object` in signatures and `getattr`/`hasattr` on known SDK types. Flag reads of
  fields, params, or methods that don't exist in every supported library version, and guards for
  cases the library never produces.
  ```python
  # Flag
  def _set_response(inv, response: Any) -> None:
      inv.response_model_name = getattr(response, "model", None)


  # Prefer
  def _set_response(inv: InferenceInvocation, response: ChatCompletion) -> None:
      inv.response_model_name = response.model
  ```

**Semconv values.**
- Flag `gen_ai.provider.name` fallbacks other than `unknown` (e.g. the framework name),
  `gen_ai.agent.id` set from a local object id or name, finish reasons defaulted instead of
  mapped, and spans/metric points emitted per retry.
- Flag sampling-relevant values (agent name, conversation id) set after the `handler.*()` call.

**Values and finalization.**
- Flag `x or default` / `if x:` on numeric or boolean telemetry values, and placeholder `''`/`0`
  for missing values.
  ```python
  # Flag
  inv.temperature = kwargs.get("temperature") or None
  # Prefer
  if (temperature := kwargs.get("temperature")) is not None:
      inv.temperature = temperature
  ```
- Flag code paths that start an invocation without reaching `stop()`/`fail()`.

**Messages and content.**
- Flag `json.dumps`/`str()` results assigned to util message or tool fields,
  `TextPart(content=str(block))` or `GenericPart` for non-text blocks, and branches that
  silently drop block types the library documents.
- Flag message parts, tool definitions, or streamed text built when content capture is disabled.
- Flag any deprecated util API (e.g. `LLMInvocation`, deprecated part aliases or fields), such as `GenericPart` and `get_telemetry_handler()`.

**Versions.**
- Flag patches of optional or version-specific symbols that break `instrument()` or uninstrument
  when the symbol is missing, patches applied to re-exporting modules instead of the defining
  class, and version-specific branches no `oldest`/`latest` test reaches.

**Performance.** Flag per-call work that can run once at instrument time (imports, signature
inspection, feature checks - binding each call's arguments is per-call work), per-chunk stream
processing that re-joins or re-parses everything accumulated so far, and blocking work on async
code paths.

**Errors.** Flag telemetry code that can raise into the user's call or import (e.g. unguarded
base64/JSON parsing). Also flag broad `try`/`except` around whole wrappers or around util calls -
extraction should be typed so it can't raise, with narrow `try`/`except` only around parsing
untyped data.

**Spans.** Flag duplicate spans when one wrapped entry point calls another for the same logical
operation (distinct nested operations like agent tool calls or nested workflows keep their
spans), and code that disables or alters the library's own telemetry by default.

**Util helpers.** Flag package-local copies of provider-agnostic helpers (base64/data URLs,
provider-name maps) that exist in, or belong in, the util, and use or mimicry of private
(`_`-prefixed) util APIs.

**Conformance.** Every semconv operation the package emits needs a scenario. Flag new attributes,
modes, or streaming variants not exercised by a scenario, and `expected_metrics` not updated when
the util adds a signal.

**Return contract.** Flag wrappers that change the returned type or shape (`isinstance` breaks, a
coroutine becomes a value), trigger work early (`raw_response.parse()`, reading request bodies,
iterating inputs before the SDK), alter values the library receives (transparent pass-through
wrappers like `IteratorCapture` are fine), or replace functions without `@functools.wraps`.

**Context.** Flag paths where the invocation's span stays current in the caller's context after
the call returns (streams, tool streams, raw responses, early returns); async invocations started
when the coroutine is created instead of inside it; and suppressed context detach errors.

**Parity.** Check affected sync/async counterparts and callers of changed shared helpers for
the same bug or inconsistent behavior. Unrelated pre-existing bugs in sibling instrumentations
are nonblocking follow-ups, not reasons to expand the PR or require a tracking issue.

## 0. Reviewer mindset

Review as long-term maintainer.

For new instrumentations, consult upstream library docs and judge:

- Does the library already emit its own telemetry, making this instrumentation redundant?
- Is the library used widely enough to warrant a package in this repo?
- Does it avoid unbounded in-memory accumulation or other side-effects?

For a new instrumentation, check whether the instrumented library has a *runtime* dependency on
`opentelemetry-api` (or other `opentelemetry-*` packages) in its `pyproject.toml` / lockfile (a
dev/test-only dependency doesn't count), or documents a first-party OpenTelemetry plugin. If so,
flag the PR and link to the
[When to add an instrumentation here](../../CONTRIBUTING.md#when-to-add-an-instrumentation-here)
policy — the library may already be natively instrumented or ship a first-party plugin that we
should not duplicate here.

For changes to existing instrumentations: prefer back-compat. Break users only for a real reason;
prefer opt-in or additive. Breaking changes need explicit justification in the PR.

## 1. Maintenance commitment

- New instrumentations require contributor commitment to long-term maintenance. See
  [Expectations from contributors](../../CONTRIBUTING.md#expectations-from-contributors), the
  general [instrumentation checklist](../../CONTRIBUTING.md#guideline-for-instrumentations), and
  the GenAI-specific expectations in
  [`CONTRIBUTING.md#guideline-for-genai-instrumentations`](../../CONTRIBUTING.md#guideline-for-genai-instrumentations).

## 2. Telemetry and configuration via `opentelemetry-util-genai`

- Spans, logs, metrics, and events must go through `opentelemetry-util-genai`. Direct use of
  `Tracer`, `Meter`, `Logger`, or event APIs is not allowed.
- `TelemetryHandler` must use the dotted instrumentation package path as
  `instrumentation_scope_name` and its `__version__` as `instrumentation_scope_version` so spans,
  metrics, and logs carry the instrumentation's own scope. `__package__` may be used when it
  resolves to that exact path. The shared `TelemetryHandlerScopeTest` enforces both values. Flag
  handlers built without them. `get_telemetry_handler()` is deprecated; flag new uses.
- Content capture, hooks, and other cross-cutting configuration are owned by the util.
  Instrumentations must not introduce their own env vars, settings, or hook interfaces.
- Completion hook wiring must follow the util's contract (reference:
  [`OpenAIInstrumentor`](../../instrumentation/opentelemetry-instrumentation-genai-openai/src/opentelemetry/instrumentation/genai/openai/__init__.py)):
  `_instrument` resolves `kwargs.get("completion_hook") or load_completion_hook()` and passes it to
  the `TelemetryHandler` (an explicit `instrument(completion_hook=…)` takes precedence over the
  `OTEL_INSTRUMENTATION_GENAI_CONTENT_HOOK` env var). Flag instrumentations that define their own
  hook interface, call `on_completion` directly, wrap the hook in `try/except`, drop the
  `load_completion_hook()` fallback, or fail to thread `completion_hook` through `instrument()`.
- Message content, prompts, and tool call arguments must only be set through the util's content
  capture path — never as unconditional span/log attributes.
- Adding attributes to invocations produced by the util is fine.
- Flag captured request iterators that bypass `IteratorCapture`, eager consumption or replay,
  wrapping unrelated arguments, capture when disabled, snapshots taken before SDK consumption,
  or missing the `opentelemetry-util-genai[wrapt]` extra in `pyproject.toml`.
  See [request property capture](../../instrumentation/AGENTS.md#capturing-properties-that-may-contain-iterators).
- Streaming responses must be instrumented by subclassing the util's `SyncStreamWrapper` /
  `AsyncStreamWrapper` (`opentelemetry.util.genai.stream`, requiring `opentelemetry-util-genai[wrapt]`
  in `pyproject.toml`). Flag hand-rolled stream wrappers, and
  invocation-backed wrappers that do not pass the invocation to `super().__init__(stream, invocation)`
  or do not `invocation.suspend()` before the stream is returned. Flag an `_execution_context()`
  override that doesn't enter `super()._execution_context()` on a wrapper with an invocation:
  the base wrapper activates the invocation during reads, and skipping it bypasses that guard.
- Flag code that imports, calls, reads, sets, or mimics private (`_`-prefixed) util APIs, including
  stand-ins that fake util internals (e.g. a `_suspended` attribute) instead of a real invocation.
  Exceptions: `_process_chunk`, `_on_stream_end`, `_on_stream_error`, `_set_stream`,
  `_finalize_on_close`, `_finalize_on_aclose`, `_execution_context` (overrides that enter
  `super()`), `_self_*` attributes, `_attach_to_context`
  ([#1105](https://github.com/open-telemetry/opentelemetry-python-genai/issues/1105)). See
  [private APIs](../../instrumentation/AGENTS.md#private-apis).
- Instrumentation should not change what a call returns or when its work happens. Flag: work the SDK
  didn't do (materializing a result early to build telemetry — stay lazy); a changed return type
  (`isinstance`/`__class__` should still resolve to the original; `wrapt.ObjectProxy` is the usual
  way); replacement functions missing `@functools.wraps(original)`; and public (non-`_`) members
  added to a proxy returned to the user, which show up on the user's object and can shadow SDK
  attributes. Full transparency isn't always reachable — prefer the least intrusive option that
  works.
- Agent and workflow invocations start when the wrapped call starts, not later (e.g. on the first
  stream read or after the library normalizes its input). Starting the span at call time is not SDK
  work done early. Flag deferred starts.
- If a capability is missing in `opentelemetry-util-genai`, land it in the util first.

## 3. Operation scope

Investigate the library's real API and apply the litmus tests in
[`instrumentation/AGENTS.md`](../../instrumentation/AGENTS.md).
Flag, with a link to the rule:

- An operation the library has no concept of: inference/embeddings unless the library exposes a
  model-call API; `invoke_agent` unless it models agents; `invoke_workflow` unless it models
  workflows/graphs/complex agents.

## 4. Semantic conventions

- Attributes, spans, events, and metrics must match the
  [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/tree/main/docs/gen-ai).
- Attribute names must come from the semconv attribute modules, not hardcoded strings. Use the
  module matching the namespace under `opentelemetry.semconv` (e.g. `server_attributes`,
  `error_attributes`, `http_attributes`, `db_attributes`, …). `gen_ai.*` attribute names must
  come from `opentelemetry.semconv._incubating.attributes.gen_ai_attributes`.
- For attributes with a well-known value set in semconv, use the generated enum from the same
  module (e.g. `GenAiOutputTypeValues` for `gen_ai.output.type`) instead of string literals.
- Flag `Any`, a dict, `TypedDict`, or other ad-hoc value built for an attribute that semconv models in
  [`models.py`](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py)
  (messages, tool definitions, system instructions, retrieval documents, …). These must be built
  from the matching `opentelemetry.util.genai.types` dataclass.
- Flag `GenericPart` usage. It is deprecated; content must map to a specific part type or be
  dropped.
- Flag a local workaround for a util type that cannot represent what the provider returns —
  dropping the data, stuffing it into an unrelated field, or bypassing the type. The util type
  must be extended instead.
- If a signal is not in semconv, wait until semconv lands.

## 5. Exception handling

- When catching exceptions from the underlying library to record telemetry, always re-raise the
  original exception unmodified.
- Flag telemetry-finalizing handlers that catch `Exception` instead of `BaseException` to catch  `asyncio.CancelledError` and such.
- Do not raise **new** exceptions in instrumentation/telemetry code.

## 6. Tests

- For every public API instrumented, cover sync/async variants when both exist.
- Cover streaming and non-streaming variants when both exist.
- Flag missing iterator tests for nested values, partial reads, errors, or file-backed content.
- Cover happy path and error scenarios. For error scenarios, at minimum include: provider error /
  endpoint unavailable, stream interrupted by network, stream closed early by the caller, and a
  caller-side exception raised before the stream is drained - inside `with …stream(…) as stream:`
  when the SDK stream supports `with`, otherwise both with the caller closing the stream and
  dropping it.
- Use recorded VCR cassettes for provider calls. No live-key-only tests; skipping on missing key
  is not acceptable.
- Tests must verify exact attribute names **and value types**, checked against the semconv spec.
- Test against oldest and latest supported library versions via `tests/requirements.{oldest,latest}.txt`
  and `{oldest,latest}` `tox.ini` factors.
- `tests/conftest.py` must consume the shared fixtures from `opentelemetry.test_util_genai`
  by registering them as plugins. Always register the fixtures plugin; register the VCR plugin
  too when the package's tests use VCR cassettes —
  `pytest_plugins = ["opentelemetry.test_util_genai.fixtures", "opentelemetry.test_util_genai.vcr"]`
  (drop the `vcr` entry for packages with no cassette-backed tests), importing scrub helpers from
  `opentelemetry.test_util_genai.vcr` as needed. Do not re-implement in-memory provider/exporter
  setup or the VCR pretty-print serializer locally.
- When recording VCR cassettes, scrub account-identifying values in the conftest's
  `vcr_config` (`filter_headers` for requests, `scrub_response_headers_overwrite` for
  responses) before committing. Examples: `authorization`, `openai-organization`,
  `openai-project`, `Set-Cookie`, and any response-body field tied to a real
  account.
- Conformance: packages ship `tests/conformance/<scenario>.py` modules (each
  defining a subclass of
  `opentelemetry.test_util_genai.conformance.Scenario` that sets
  `expected_spans`, `expected_metrics`, and implements `run(...)`) and a
  `tests/test_conformance.py` that runs them via
  `opentelemetry.test_util_genai.conformance.run_conformance`. Flag
  `Scenario.validate()` overrides that duplicate unit tests: exact attribute
  values, message payloads, metric sums, attribute types, or span counts
  already in `expected_spans`. Keep `validate()` for checking that optional
  semconv attributes or message part types appeared so Weaver validates them.

## 7. Examples

New instrumentations must ship a minimal example under the package's `examples/`, with both a
`manual/` and a `zero-code/` (auto-instrumentation) variant.

## 8. README

- Each package's `README.rst` is published as its PyPI long description. Flag PRs that make
  user-visible changes to the public API, configuration (env vars, `instrument()` keyword
  arguments), supported operations/span types, or examples without updating the package
  `README.rst` to match.
- README claims must be accurate — reject documented options, span types, or metrics the code does not actually emit.

## 9. PR description

- Cover which part of the GenAI semconv the change implements or follows (when applicable) and
  how instrumentations should consume it.

## 10. Package naming and versioning

- Instrumentation packages must be named `opentelemetry-instrumentation-genai-{lib}` and import
  as `opentelemetry.instrumentation.genai.{lib}` (`opentelemetry-instrumentation-google-genai`
  is a pre-existing exception that keeps its historical name).
- Versions use the OpenTelemetry beta versioning format `MAJOR.MINORbN` (e.g. `1.0b0`);
  `version.py` carries a `.dev` suffix during development.

## 11. Dependency versioning and compatibility

- Reject dependency changes in `pyproject.toml` that unnecessarily pin versions to exact patch ranges (like `== x.y.z` or `~= x.y.z`).
- Prefer ranges that allow minor updates (e.g., `~= x.y` or `>= x.y.z, < (x+1)`).
- For OpenTelemetry-owned beta/pre-release packages (e.g., `opentelemetry-instrumentation`, `opentelemetry-semantic-conventions`), enforce the use of `>=` specifiers while pinning the upper boundary to the next major version (e.g., `>= 0.64b0, <1` for `0.x` packages, or `>= 1.0b0, <2` for `1.x` packages) instead of `~=`.
- `opentelemetry-util-genai` is the exception: instrumentations pin it to the current util minor (e.g., `>= 1.4b0.dev, <1.5`).


See also [AGENTS.md](../../AGENTS.md) for general repo rules.
