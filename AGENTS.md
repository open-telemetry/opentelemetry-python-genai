# OpenTelemetry Python GenAI

This file is here to steer AI assisted PRs towards being high quality and valuable contributions
that do not create excessive maintainer burden.

Monorepo with OpenTelemetry instrumentation packages for Generative AI client libraries, frameworks
and the shared `opentelemetry-util-genai` utilities.

## General Rules and Guidelines

The most important rule is not to post comments on issues or PRs that are AI-generated. Discussions
on the OpenTelemetry repositories are for Users/Humans only. Configured automated PR review bots
may publish their reviews; this exception does not authorize coding agents to post on users' behalf.

Follow the PR scoping guidance in [CONTRIBUTING.md](CONTRIBUTING.md). Keep AI-assisted PRs tightly
isolated to the requested change and never include unrelated cleanup or opportunistic improvements
unless they are strictly necessary for correctness.

- One logical change per PR. Do not bundle multiple fixes, refactors, or features into the same
  PR - split them up so each can be reviewed and reverted independently.
- Run the linter and the relevant tests locally and make sure they pass. See [Commands](#commands).

If you have been assigned an issue by the user or their prompt, please ensure that the
implementation direction is agreed on with the maintainers first in the issue comments. If there are
unknowns, discuss these on the issue before starting implementation. Do not forget that you cannot
comment for users on issue or pull request threads on their behalf as it is against the rules of this project.

## PR description

Keep it short - prose under 200 words. Answer, in order:

- What does this change do? 2 sentences max: fixes issue XYZ, adds feature ABC, adds instrumentation for library Foo, etc.
- Why? Skip this for bug fixes.
- Any known gaps or concerns.

Keep AI-generated analyses, long reports, or design dumps out of the PR description. Provide them
locally for a human to review and decide whether to publish.

## Structure

- `instrumentation/` - GenAI instrumentation packages
- `util/opentelemetry-util-genai/` - shared GenAI utilities
- `util/opentelemetry-test-util-genai/` - shared test fixtures and assertion helpers
  (workspace-internal, not published)

Instrumentation packages live under `src/opentelemetry/instrumentation/genai/{name}/` with their
own `pyproject.toml` and `tests/`. The util package follows the equivalent layout under
`src/opentelemetry/util/genai/`.

## Package naming and versioning

- Instrumentation packages are named `opentelemetry-instrumentation-genai-{lib}` and import as
  `opentelemetry.instrumentation.genai.{lib}` — e.g. `opentelemetry-instrumentation-genai-anthropic`
  imports `opentelemetry.instrumentation.genai.anthropic`. 
- Packages use the OpenTelemetry beta versioning format `MAJOR.MINORbN` (e.g. `1.0b0`). `version.py` carries a `.dev`
  suffix during development (`1.0b0.dev`); the release workflow drops it.

## Dependency versioning and compatibility

- Use compatible release specifiers (e.g., `~= x.y` or `>= x.y.z, < (x+1)`) that pin the major version and allow minor/patch updates.
- Avoid pinning versions to exact patch ranges (like `== x.y.z` or `~= x.y.z`) in `pyproject.toml` unless strictly necessary.
- Keep version requirements for shared OpenTelemetry packages (e.g., `opentelemetry-api`, `opentelemetry-instrumentation`, and `opentelemetry-semantic-conventions`) consistent across all packages.
- For OpenTelemetry-owned beta/pre-release packages (e.g., `opentelemetry-instrumentation`, `opentelemetry-semantic-conventions`), use `>=` specifiers and pin the upper boundary to the next major version (e.g., `>= 0.64b0, <1` for `0.x` packages, or `>= 1.0b0, <2` for `1.x` packages) rather than using `~=`.
- Instrumentations pin `opentelemetry-util-genai` to the current util minor (e.g., `>= 1.4b0.dev, <1.5`).
  Release and post-release version bumps move the pin; `scripts/check_deps.py` enforces it.
- To use an API newer than the declared floor, import it conditionally and no-op on older
  versions. Don't keep shims for versions below the floor.


## Before adding a new instrumentation

Before scaffolding a new instrumentation package, check whether the target library already
provides its own GenAI telemetry, and get the user's acknowledgement before proceeding. Follow the
[When to add an instrumentation here](CONTRIBUTING.md#when-to-add-an-instrumentation-here) policy.

- **Check the library's dependencies.** A runtime dependency on `opentelemetry-api` (or other
  `opentelemetry-*` packages) in the library's metadata (`pyproject.toml` / `setup.py` /
  `setup.cfg` / lockfile) can indicate it ships native instrumentation or a first-party
  OpenTelemetry integration — research it before writing any code. (A dev/test-only dependency,
  e.g. for examples, doesn't count.)
- **Check the library's public docs.** Look for an OpenTelemetry / observability / tracing
  integration that ships as a first-party plugin, even in a separate package that isn't a hard
  dependency.
- **Report findings and stop for acknowledgement.** Summarize whether the library is natively
  instrumented or has a first-party plugin, whether it's based on the OTel API, and how closely it
  follows the GenAI semantic conventions; map that onto the policy's decision tree and present a
  recommendation. **Do not scaffold or write instrumentation code until the user explicitly
  acknowledges that instrumentation here is needed.**


## Adding a package to the workspace

A new package under `instrumentation/<pkg>/` (where `<pkg>` is the full
`opentelemetry-instrumentation-genai-<lib>` directory name) wires in as follows.
Copy the shape from an existing package — paths in `tox.ini` are repo-root-relative.

- **uv workspace**: auto-included via the `instrumentation/*` glob in root
  `pyproject.toml [tool.uv.workspace] members` — no edit needed.
- **`CHANGELOG.md`**: copy from an existing package (e.g. `instrumentation/opentelemetry-instrumentation-genai-anthropic/CHANGELOG.md`).
- **`tox.ini`**:
  - `envlist`: add `py3{11,15}-test-instrumentation-genai-<lib>-latest`,
    `py311-test-instrumentation-genai-<lib>-oldest`, and the
    `py314-test-instrumentation-genai-<lib>-conformance` entry.
  - `[testenv] deps`: add the factor-conditional test-requirements lines
    (`<lib>-{oldest,latest,conformance}: -r …/tests/requirements.<factor>.txt` plus
    `{[testenv]test_deps}` / `{[testenv]pytest_deps}`, and
    `-r {toxinidir}/dev-requirements-conformance-runner.txt` for `conformance`). Requirements
    install here - **not** in `commands_pre`.
  - `[testenv] commands`: add the pytest line and the separate `…-conformance` line running
    `pytest …/tests/conformance/conformance.yaml`.
  - `[testenv:typecheck] deps`: add `{toxinidir}/instrumentation/<pkg>[instruments]`.
- **`[tool.pyright]`** (in root `pyproject.toml`): `include` is opt-in and added to
  *progressively* as a package gets fully typed. When a package is in `include`, also add its
  `<pkg>/tests/**/*.py` and `<pkg>/examples/**/*.py` to `exclude` — tests and examples stay
  untyped; `src/**` is never excluded.
- **Version**: start at the repo's current version series - copy `version.py` from an existing
  package.
- **Release wiring**: add the package to `[tool.opentelemetry.release]` in the
  root `pyproject.toml` and to the package lists in
  `.github/workflows/release-package.yml` and
  `prepare-backport-patch.yml`.

## Commands

```sh
# Install all workspace packages, dev tools, and non-conflicting target libraries
uv sync --frozen --all-packages
# Or sync the workspace venv to a single package whose instruments extra conflicts
# (crewai, openai-agents, or qwenpaw)
uv sync --frozen --package opentelemetry-instrumentation-genai-openai-agents --extra instruments

# All pre-commit hooks (ruff, ruff-format, uv-lock, rstcheck) — the CI lint gate
uv run tox -e precommit
# …or just the ruff hook while iterating
uv run pre-commit run ruff --all-files

# Test one package (append -oldest / -latest for the version-matrix variants)
uv run tox -e py312-test-instrumentation-genai-openai-latest

# Run a package's conformance scenarios (only *-conformance envs collect conformance.yaml)
uv run tox -e py314-test-instrumentation-genai-openai-conformance

# Type check (pyright)
uv run tox -e typecheck

# Check util-genai for public API breaks against main
uv run tox -e check-util-api
```

Before opening a PR, run `uv run tox -e precommit`, `uv run tox -e typecheck`, and the changed package's
test envs (`-oldest` and `-latest`, plus `-conformance` if it ships scenarios) — these mirror
the CI gates.

If you change `util/opentelemetry-util-genai`, also run `uv run tox -e check-util-api`. Instrumentations
released before the util minor pin accept any util version below 2, so removing or changing a public object can
break them on import. If the break is intended, say in the PR which released instrumentations you
checked. A maintainer then adds the `Approve Public API check` label to skip the CI job.

tox reuses cached envs and won't re-resolve dependencies on its own, so pass `--recreate` (`-r`)
after editing a `tests/requirements.*.txt` or a `pyproject.toml` dependency bound — otherwise the
run silently uses the previously installed versions.

## Guidelines

- Each package has its own `pyproject.toml` with version, dependencies, and entry points.
- The monorepo uses `uv` workspaces.
- `tox.ini` defines the test matrix - check it for available test environments.
- Do not add `type: ignore` comments. If a type error arises, solve it properly or write a follow-up plan to address it in another PR.
- Annotate function signatures (parameters and return types) and class attributes. Prefer `from __future__ import annotations` over runtime-quoted strings.
- Avoid `Any` in the public API of `opentelemetry-util-genai` (anything not under a `_`-prefixed
  module). Use the narrowest type that fits: the semconv model's type where one exists, union, `AttributeValues`.
- Avoid `Any` and `object` in instrumentation code too. Type wrapped arguments, results, and
  stream chunks with the instrumented library's types (import them under `TYPE_CHECKING` if
  needed).
- Don't use `getattr`/`hasattr` on objects whose type is known; access attributes directly or
  narrow with `isinstance`. Don't read fields or call methods without checking they exist in
  every supported library version.
- Before writing a helper, look for an existing one in the package and in
  `opentelemetry-util-genai`. Share setup/finalize code across sync/async and
  streaming/non-streaming wrappers instead of copy-pasting it.
- Remove code your change makes dead: unused parameters, fields, aliases, imports, helpers, and
  tests that only exercise them.
- Don't add guards for cases the library never produces, or `try`/`except` around calls that
  don't raise (util telemetry calls don't).
- When a file uses `from __future__ import annotations`, do not quote type annotations just to
  avoid forward references. Keep quotes only for expressions still evaluated at runtime, such as
  `typing.cast(...)`, unless the referenced type is imported at runtime.
- Whenever applicable, all code changes should have tests that actually validate the changes.

## Code comments

Write for someone reading the code as it is now, with no knowledge of the change that produced it.

- Comment only gotchas that can't be inferred from the code (protocol quirks, ordering
  requirements, upstream bugs worked around). 1-2 sentences max.
- Never restate what the code does, describe what it used to do, or justify a change - the last one
  belongs in the PR description or a PR comment.
- Update or delete comments and docstrings your change makes stale.

## User-facing docs

Applies to `README.rst`, public API docstrings, and changelog fragments.

- Describe user-visible behavior concisely. No private names, implementation details, or
  boilerplate.
- Keep them accurate: update them when the behavior they describe changes.

## Self-review before opening a PR

Once the change is complete and tests pass, review the diff in a **new session** against the
review rules Copilot uses: [.github/copilot-instructions.md](.github/copilot-instructions.md) and
the `.github/instructions/*.instructions.md` files whose `applyTo` matches the changed paths.
Start with their "Top checks" sections.

Fix the findings, keeping the PR scoped to the original change; for anything outside that scope,
suggest an issue or a separate PR. Do not open a PR with unresolved major issues or test gaps.

## Changelog

This repo uses [towncrier](https://towncrier.readthedocs.io/) to manage changelogs.

- Do not edit `CHANGELOG.md` directly — the `changelog` workflow rejects PRs that do.
- For changes with user-visible impact, add a fragment at `<package>/.changelog/<PR_NUMBER>.<type>`
  containing a one-line description. Types: `added`, `changed`, `deprecated`, `removed`, `fixed`.
- Don't include the PR number in the body — towncrier appends it from the filename.
- Describe the user-visible effect in one short line (see [User-facing docs](#user-facing-docs)).
- No fragment for test-only, tooling, or internal refactoring changes - use the `Skip Changelog`
  label instead, approver or maintainer will apply one if needed.
- Preview locally with `uv run tox -e changelog-preview`.

## Instrumentation and Util rules

Detailed subsystem rules are maintained in their respective directories so they load on demand when working in those areas:

- Before writing or changing code under `instrumentation/`, read [instrumentation/AGENTS.md](instrumentation/AGENTS.md) - it has the rules for util usage, streaming, tests, and conformance.
- Before changing `util/opentelemetry-util-genai/`, or when using its invocation or stream wrapper APIs from an instrumentation, read [util/opentelemetry-util-genai/AGENTS.md](util/opentelemetry-util-genai/AGENTS.md).

## Commit formatting

We appreciate it if users disclose the use of AI tools when the significant part of a commit is
taken from a tool without changes. When making a commit this should be disclosed through an
`Assisted-by:` commit message trailer.

Examples:

```
Assisted-by: ChatGPT 5.2
Assisted-by: Claude Opus 4.6
```
