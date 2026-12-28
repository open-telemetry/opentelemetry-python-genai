# Release process

All published packages release together at the same version, like
`opentelemetry-python-contrib`. Instrumentations pin `opentelemetry-util-genai`
to the current minor (e.g. `>= 1.4b0.dev, <1.5`), so every minor release ships
util and every instrumentation, with or without changes. Per-package workflows
are only for patch releases.

Normal releases are **tag-from-`main`**: each publish creates a tag
(`<pkg>==<version>`) pointing at the release commit on `main`. Patches are the
exception — they are cut from `package-release/<pkg>/v*` branches created lazily
from a release tag, and their tags point at the backport branch, not `main`.

Releases are driven by GitHub Actions workflows. They handle version bumps,
changelog generation (via [towncrier](https://towncrier.readthedocs.io/)),
tagging, PyPI publishing, GitHub releases, and changelog updates on `main`.

## Version model

Packages use the OpenTelemetry beta versioning format `MAJOR.MINORbN`
(e.g. `1.0b0`). `version.py` carries a `.dev` suffix during development
(e.g. `1.0b0.dev`); the prepare workflow drops it at release time.

Version cadence on `main`:

- **The post-release bump advances the minor automatically.** After each
  successful release of `X.YbN`, the release workflow opens a PR bumping `main`
  to the next unreleased minor `X.(Y+1)b0.dev`. `main` therefore always sits on
  an unreleased minor line, and the next release from `main` is that minor.
- **Patches come from release branch.** To patch an already-released version you
  cut a backport branch from its tag (see
  [Backport patch](#backport-patch-older-line)) — this is the same procedure
  whether the release is the latest or an older one.
- **Major bumps are maintainer-led.** See
  [Bumping to the next major](#bumping-to-the-next-major).

## Release model

Unlike `opentelemetry-python-contrib`, we do not maintain a long-lived release
branch for every minor. Normal releases tag `main` directly; patch branches
are created on demand from a release tag when patching an already-released
version.

| | opentelemetry-python-contrib | This repo |
|---|---|---|
| Normal release | Long-lived `package-release/<pkg>/v*` branch | Tag on `main` |
| Tag target | Commit on the release branch | Commit on `main` |
| Patch a released version | Commits + tags on the release branch | Branch from the tag (lazy) |
| Branch sprawl | One branch per package per minor | Branches only for patches |

## Release

1. Run the
   [`Prepare release`](./.github/workflows/prepare-release.yml)
   workflow against `main`.
   - Opens one combined PR on `main` that drops `.dev` suffixes (including the
     `opentelemetry-util-genai` pin) and runs `towncrier build` for every package
     in `[tool.opentelemetry.release]` in `pyproject.toml`. Packages
     without fragments get a "No significant changes" entry.
   - Labels the PR `release`.
2. Review and merge the prepare PR.
3. The
   [`Release all`](./.github/workflows/release-all.yml)
   workflow runs automatically when a labelled prepare PR merges (or trigger
   it manually against `main`).
   - Publishes each ready package to PyPI.
   - Creates a GitHub release tag (`<pkg>==<version>`) on `main` for each.
   - Opens a PR bumping all packages to the next minor `.dev` version and
     moving the instrumentations' `opentelemetry-util-genai` pin to that minor.
4. Review and merge the post-release version-bump PR.

## Bumping to the next major

The minor advances automatically as the last step of every release (see
[Version model](#version-model)). Moving to the next major line is a
maintainer decision and applies to all packages at once:

```sh
uv run --only-group packaging ./scripts/version_utils.py bump --major
```

It moves every `version.py` to `(X+1).0b0.dev` and the
instrumentations' `opentelemetry-util-genai` pin to `>= (X+1).0b0.dev, <(X+1).1`.
Open a PR with the result, merge it, then follow the normal [release](#release)
flow.

## Backport patch (older line)

Patching *any* already-released version — the latest or an older one —
comes from a branch cut from that version's tag.

1. Create `package-release/<pkg>/v<X>.<Y>bx` from the `<pkg>==<X>.<Y>b<N>`
   tag if it does not exist yet.
2. Open a pull request targeting `package-release/<pkg>/v<X>.<Y>bx` with the
   cherry-picked or developed fix, and merge it after review and CI pass.
3. Run
   [`Prepare backport patch`](./.github/workflows/prepare-backport-patch.yml)
   against the backport branch. Bumps the patch version and runs
   `towncrier build`.
4. Review and merge the prepare PR into the backport branch.
5. Run
   [`Release package`](./.github/workflows/release-package.yml)
   against the backport branch.
   - Tags the backport branch and opens a PR copying changelog updates to
     `main`.
6. Review and merge the post-release PR on `main`.

If an instrumentation patch depends on an `opentelemetry-util-genai` patch:

1. Release the util patch from its own backport branch.
2. In the instrumentation's backport PR:
   - cherry-pick the util fix,
   - set util's `version.py` to the released util patch version,
   - raise the instrumentation's `opentelemetry-util-genai` floor to that version.
3. Continue from step 3 above.

## Pre-existing static `## Unreleased` entries

Several packages carry CHANGELOG entries that pre-date towncrier (added
before the towncrier marker was inserted). `towncrier build` does **not**
fold them into the generated release section. Before the first towncrier
release of a given package, fold those entries by hand into the new
release section produced by `towncrier build` (or convert them into
fragments first). The do-not-edit comment in each `CHANGELOG.md` flags
this.

## Adding a new publishable package

When a new package is ready to ship:

1. Add its name to `packages` under `[tool.opentelemetry.release]` in the root
   `pyproject.toml`. Packages not listed here are skipped by the release
   workflows.
2. Add the package to the dropdown options in `release-package.yml` and
   `prepare-backport-patch.yml`.
3. Create the PyPI project and register **two** trusted publishers (*Manage*
   → *Publishing* → *Add a new pending publisher*), one for each workflow
   that publishes. For detailed instructions, refer to PyPI's documentation on
   [Creating a PyPI project with a Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   or [Adding a Trusted Publisher to an existing PyPI project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
   Note that
   [creating a pending publisher does not reserve the project name on PyPI](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/):

| Field             | Entry 1                         | Entry 2                      |
|-------------------|---------------------------------|------------------------------|
| PyPI project name | e.g. `opentelemetry-util-genai` | same                         |
| Owner             | `open-telemetry`                | `open-telemetry`             |
| Repository name   | `opentelemetry-python-genai`    | `opentelemetry-python-genai` |
| Workflow name     | `release-package.yml`           | `release-all.yml`            |
| Environment name  | `pypi`                          | `pypi`                       |

4. Optionally reserve the package name to prevent name-squatting shortly after
   the introductory PR lands on `main` by navigating to
   <https://pypi.org/manage/organization/opentelemetry/projects/>, scrolling to
   the bottom (**Add project to organization**), and using the form.

All packages share the same environment. The first upload from CI activates
each publisher.

## Verifying Release Provenance

Every release publishes **PEP 740 PyPI Digital Attestations** and a **GitHub
SLSA Build Provenance Attestation**, and attaches the exact `.whl` and
`.tar.gz` files to the GitHub Release tag (`<pkg>==<version>`).

Users can cryptographically verify that a downloaded wheel or sdist was built
by this repository's official workflow from the tagged commit SHA:

```bash
gh attestation verify <wheel-or-sdist-file> \
  --repo open-telemetry/opentelemetry-python-genai \
  --signer-workflow open-telemetry/opentelemetry-python-genai/.github/workflows/_release-build.yml
```

## Troubleshooting

### PyPI publish failed mid-workflow

Re-run the release workflow (`Release package` or `Release all`). Trusted
Publishing only works from GitHub Actions, there is no repo-stored PyPI token
for manual `twine upload`.

If the wheel was built but upload failed, fix the underlying issue (PyPI
project missing, trusted publisher misconfigured, environment approval pending)
and re-run. The workflow uses `skip-existing`, so a partial upload is safe to
retry.

After a successful PyPI upload, re-running picks up remaining steps (GitHub
release tag + follow-up PRs) if those failed.

### Version still has a `.dev` suffix at release time

Merge the prepare PR first. Release workflows require a non-`.dev` version in
`version.py`.

## Out of scope

- A `backport` workflow (create backport branches manually from release tags
  when needed).
