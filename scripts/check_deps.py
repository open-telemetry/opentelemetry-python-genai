#!/usr/bin/env python3
# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Guard dependency invariants across packages.

1. Package runtime dependency specifier invariant:
   Instrumentation packages declare their target library dependencies in [project.optional-dependencies]
   `instruments` in pyproject.toml, and expose them at runtime via `_instruments` in `package.py`.
   These two must match, and each dependency must declare both lower and upper bounds (e.g., `>= x.y.z, < (x+1)`)
   to ensure version compatibility and prevent unbounded dependencies.

2. Oldest dependency invariant:
   The oldest tox envs install the lowest versions of each package's *declared* deps straight from
   pyproject.toml via ``UV_RESOLUTION=lowest-direct`` (see AGENTS.md). pyproject.toml is therefore the
   single source of truth for those floors and running the env is what validates them. This script
   covers gaps a passing oldest env can't see:
   - Re-introduced drift: a pyproject-declared dep hand-pinned again in tests/requirements.oldest.txt.
     Such a pin silently overrides the derived floor and can drift from the declared bound; remove it.
   - Missing coverage: a package with an oldest tox factor (a tests/requirements.latest.txt) but no
     tests/requirements.oldest.txt at all, so its declared floors are never exercised.
   - Local installs: `opentelemetry-util-genai` is pinned to the current minor (see 4), so
     tests/requirements.oldest.txt must install it from the workspace. Local installs are only
     allowed for workspace packages; released versions of those pin an older util-genai minor.

3. Latest dependency pinning invariant:
   Target library dependencies in tests/requirements.latest.txt must have upper bounds or pins
   (e.g., `~= major.minor` or `== major.minor.patch`) to prevent newly released major versions from
   breaking test runs unexpectedly.

4. util-genai pin invariant:
   Instrumentation packages pin `opentelemetry-util-genai` to the current util minor
   (e.g. `>= 1.4b0.dev, <1.5`) so util can change its API between minors.
   `version_utils.py bump --release` / `--dev` / `--major` moves the pin.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

scripts_dir = Path(__file__).resolve().parent
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from version_utils import (
    UTIL_GENAI,
    get_version_file_path,
    get_version_from_file,
    parse_major_minor,
    util_genai_specifier,
)


def get_declared_requirements(pyproject: dict) -> list[Requirement]:
    """Return all Requirements declared in [project.dependencies] and optional-dependencies."""
    project = pyproject.get("project", {})
    reqs: list[Requirement] = []
    for dep in project.get("dependencies", []):
        reqs.append(Requirement(dep))
    for deps in project.get("optional-dependencies", {}).values():
        for dep in deps:
            reqs.append(Requirement(dep))
    return reqs


def get_workspace_packages(repo_root: Path) -> dict[str, tuple[Path, str]]:
    """Return map of canonical_name -> (package_dir, current_version_str)."""
    packages: dict[str, tuple[Path, str]] = {}
    pyprojects = sorted(
        repo_root.glob("instrumentation/*/pyproject.toml")
    ) + sorted(repo_root.glob("util/*/pyproject.toml"))
    for pyproject_path in pyprojects:
        pkg_dir = pyproject_path.parent
        try:
            pyproject = tomllib.loads(
                pyproject_path.read_text(encoding="utf-8")
            )
            name = pyproject.get("project", {}).get("name")
            if not name:
                continue
            v_path = get_version_file_path(pkg_dir)
            if v_path and v_path.exists():
                version_str = get_version_from_file(v_path)
                packages[canonicalize_name(name)] = (pkg_dir, version_str)
        except Exception:
            continue
    return packages


def _workspace_dirs(
    workspace_packages: dict[str, tuple[Path, str]],
) -> dict[Path, str]:
    return {
        pkg_dir.resolve(): name
        for name, (pkg_dir, _) in workspace_packages.items()
    }


def _match_local_package(
    line: str,
    oldest_path: Path,
    repo_root: Path,
    workspace_dirs: dict[Path, str],
) -> str | None:
    """Return the canonical name of the local package a requirement line installs, if any."""
    path_str = line
    if line.startswith(("-e", "--editable")):
        parts = line.split(maxsplit=1)
        path_str = parts[1].strip() if len(parts) > 1 else ""

    path_clean = (
        path_str.split("[", 1)[0]
        .strip()
        .replace("{toxinidir}", str(repo_root))
    )

    for base in (oldest_path.parent, oldest_path.parent.parent, repo_root):
        resolved = (base / path_clean).resolve()
        if resolved in workspace_dirs:
            return workspace_dirs[resolved]
        if (resolved / "pyproject.toml").is_file():
            try:
                data = tomllib.loads(
                    (resolved / "pyproject.toml").read_text(encoding="utf-8")
                )
                name = data.get("project", {}).get("name")
                if name:
                    return canonicalize_name(name)
            except Exception:
                pass
    return None


def parse_local_workspace_lines(
    oldest_path: Path,
    repo_root: Path,
    workspace_packages: dict[str, tuple[Path, str]],
) -> dict[str, str]:
    """Find lines in a requirements file that install local workspace packages."""
    workspace_dirs = _workspace_dirs(workspace_packages)
    local_pkgs: dict[str, str] = {}

    for raw in oldest_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        matched_pkg = _match_local_package(
            line, oldest_path, repo_root, workspace_dirs
        )
        if matched_pkg:
            local_pkgs[matched_pkg] = line
        elif line.startswith(("-e", "--editable")):
            local_pkgs[line] = line

    return local_pkgs


def check_oldest_local_installs(
    pkg_dir: Path,
    pyproject: dict,
    oldest_path: Path,
    repo_root: Path,
    workspace_packages: dict[str, tuple[Path, str]],
) -> list[str]:
    """Verify oldest requirements install util-genai locally and only install workspace packages locally."""
    if not oldest_path.exists():
        return []

    local_pkgs = parse_local_workspace_lines(
        oldest_path, repo_root, workspace_packages
    )
    errors: list[str] = []

    if UTIL_GENAI in declared_dep_names(pyproject) and (
        UTIL_GENAI not in local_pkgs
    ):
        errors.append(
            f"{pkg_dir.name}: tests/requirements.oldest.txt must install {UTIL_GENAI} "
            f"from the workspace (-e util/{UTIL_GENAI})."
        )

    for name, line in local_pkgs.items():
        if name not in workspace_packages:
            errors.append(
                f"{pkg_dir.name}: '{line}' in tests/requirements.oldest.txt is not permitted. "
                f"Local/editable installs in oldest requirements are only allowed for workspace packages."
            )

    return errors


def check_util_genai_pin(
    pkg_dir: Path,
    pyproject: dict,
    workspace_packages: dict[str, tuple[Path, str]],
) -> list[str]:
    """Verify an instrumentation pins util-genai to the current util minor."""
    if pkg_dir.parent.name != "instrumentation" or (
        UTIL_GENAI not in workspace_packages
    ):
        return []

    util_version = workspace_packages[UTIL_GENAI][1]
    major, minor = parse_major_minor(util_version)
    expected = util_genai_specifier(util_version)

    errors: list[str] = []
    for req in get_declared_requirements(pyproject):
        if canonicalize_name(req.name) != UTIL_GENAI:
            continue
        specs = {s.operator: s.version for s in req.specifier}
        floor = specs.get(">=")
        upper = specs.get("<")
        if (
            len(req.specifier) != 2
            or floor is None
            or upper is None
            or Version(floor).release[:2] != (major, minor)
            or Version(floor) > Version(util_version)
            or Version(upper) != Version(f"{major}.{minor + 1}")
        ):
            errors.append(
                f"{pkg_dir.name}: '{req}' must pin {UTIL_GENAI} to the current minor, "
                f"e.g. '{UTIL_GENAI} {expected}'."
            )
    return errors


def declared_dep_names(pyproject: dict) -> set[str]:
    """Canonical names of every dep declared in [project.dependencies] and optional-dependencies."""
    return {
        canonicalize_name(r.name) for r in get_declared_requirements(pyproject)
    }


def parse_requirements_file(path: Path) -> list[Requirement]:
    """Extract valid Requirements from a requirements file, skipping options and comments."""
    reqs: list[Requirement] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            reqs.append(Requirement(line))
        except Exception:
            continue
    return reqs


def has_lower_bound(req: Requirement) -> bool:
    """Check if requirement has a lower bound (>=, >, ~=, ==)."""
    return any(s.operator in (">=", ">", "~=", "==") for s in req.specifier)


def has_upper_bound(req: Requirement) -> bool:
    """Check if requirement has an upper bound (<, <=, ~=, ==)."""
    return any(s.operator in ("<", "<=", "~=", "==") for s in req.specifier)


def extract_instruments_from_package_py(
    package_py_path: Path,
) -> tuple[tuple[str, ...], str | None]:
    """Parse package.py with AST and extract _instruments value."""
    try:
        tree = ast.parse(
            package_py_path.read_text(encoding="utf-8"),
            filename=str(package_py_path),
        )
    except Exception as exc:
        return (), f"failed to parse {package_py_path}: {exc}"

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "_instruments"
                ):
                    try:
                        val = ast.literal_eval(stmt.value)
                    except Exception as exc:
                        return (
                            (),
                            f"failed to evaluate _instruments in {package_py_path}: {exc}",
                        )
                    if not isinstance(val, (list, tuple)):
                        return (
                            (),
                            f"_instruments in {package_py_path} must be a tuple or list",
                        )
                    return tuple(val), None
    return (), f"_instruments definition not found in {package_py_path}"


def _validate_extra_bounds(
    pkg_name: str, extra_name: str, raw_reqs: list[str]
) -> tuple[set[Requirement] | None, list[str]]:
    errors: list[str] = []
    try:
        reqs = {Requirement(r) for r in raw_reqs}
    except Exception as exc:
        return None, [
            f"{pkg_name}: invalid requirement in pyproject.toml {extra_name} extra: {exc}"
        ]

    for req in sorted(reqs, key=lambda r: str(r)):
        if not has_lower_bound(req):
            errors.append(
                f"{pkg_name}: requirement '{req}' in pyproject.toml {extra_name} extra is missing a lower bound (e.g. '>= x.y.z')."
            )
        if not has_upper_bound(req):
            errors.append(
                f"{pkg_name}: requirement '{req}' in pyproject.toml {extra_name} extra is missing an upper bound (e.g. '< 2')."
            )
    return reqs, errors


def check_instruments_match(pkg_dir: Path, pyproject: dict) -> list[str]:
    """Verify that package.py _instruments matches pyproject.toml [project.optional-dependencies] instruments."""
    errors: list[str] = []
    optional_deps = pyproject.get("project", {}).get(
        "optional-dependencies", {}
    )
    pyproject_instruments_raw = optional_deps.get("instruments", None)
    pyproject_instruments_any_raw = optional_deps.get("instruments-any", None)
    is_instrumentation = pkg_dir.parent.name == "instrumentation"

    if pyproject_instruments_any_raw:
        _, any_errors = _validate_extra_bounds(
            pkg_dir.name, "instruments-any", pyproject_instruments_any_raw
        )
        errors.extend(any_errors)

    package_py_files = sorted((pkg_dir / "src").glob("**/package.py"))

    if pyproject_instruments_raw is None and pyproject_instruments_any_raw:
        return errors

    if pyproject_instruments_raw is None and not package_py_files:
        if is_instrumentation:
            errors.append(
                f"{pkg_dir.name}: instrumentation package must declare a non-empty "
                "[project.optional-dependencies] instruments (or instruments-any) extra"
            )
        return errors

    if pyproject_instruments_raw is not None and not package_py_files:
        errors.append(
            f"{pkg_dir.name}: pyproject.toml declares instruments extra, but no package.py found under src/"
        )
        return errors

    if pyproject_instruments_raw is None and package_py_files:
        errors.append(
            f"{pkg_dir.name}: package.py found under src/, but pyproject.toml is missing [project.optional-dependencies] instruments"
        )
        return errors

    if (
        is_instrumentation
        and not pyproject_instruments_raw
        and not pyproject_instruments_any_raw
    ):
        errors.append(
            f"{pkg_dir.name}: instrumentation package must declare a non-empty "
            "[project.optional-dependencies] instruments (or instruments-any) extra"
        )
        return errors

    if len(package_py_files) > 1:
        errors.append(
            f"{pkg_dir.name}: found multiple package.py files under src/: "
            f"{[str(p.relative_to(pkg_dir)) for p in package_py_files]}"
        )
        return errors

    package_py_path = package_py_files[0]
    pkg_instruments_raw, parse_err = extract_instruments_from_package_py(
        package_py_path
    )
    if parse_err:
        errors.append(f"{pkg_dir.name}: {parse_err}")
        return errors

    pyproject_reqs, extra_errors = _validate_extra_bounds(
        pkg_dir.name, "instruments", pyproject_instruments_raw
    )
    if pyproject_reqs is None:
        errors.extend(extra_errors)
        return errors

    try:
        pkg_reqs = {Requirement(r) for r in pkg_instruments_raw}
    except Exception as exc:
        errors.append(
            f"{pkg_dir.name}: invalid requirement in package.py _instruments: {exc}"
        )
        return errors

    if pyproject_reqs != pkg_reqs:
        errors.append(
            f"{pkg_dir.name}: package.py _instruments ({list(pkg_instruments_raw)}) "
            f"does not match pyproject.toml instruments extra ({pyproject_instruments_raw})."
        )

    errors.extend(extra_errors)
    return errors


def check_oldest_requirements(pkg_dir: Path, pyproject: dict) -> list[str]:
    """Check oldest requirements coverage and redundancy."""
    errors: list[str] = []
    oldest = pkg_dir / "tests" / "requirements.oldest.txt"
    latest = pkg_dir / "tests" / "requirements.latest.txt"

    if not oldest.exists():
        if latest.exists():
            errors.append(
                f"{pkg_dir.name}: has tests/requirements.latest.txt but no "
                f"tests/requirements.oldest.txt - declared floors are never tested."
            )
        return errors

    pinned = {
        canonicalize_name(r.name) for r in parse_requirements_file(oldest)
    }
    redundant = declared_dep_names(pyproject) & pinned
    for name in sorted(redundant):
        errors.append(
            f"{pkg_dir.name}: '{name}' is declared in pyproject.toml and also pinned in "
            f"tests/requirements.oldest.txt. Remove the pin - the oldest env derives it from "
            f"the pyproject.toml floor via UV_RESOLUTION=lowest-direct."
        )

    return errors


def check_latest_requirements(pkg_dir: Path, pyproject: dict) -> list[str]:
    """Verify that target dependencies in tests/requirements.latest.txt have upper bounds / pins."""
    errors: list[str] = []
    latest_path = pkg_dir / "tests" / "requirements.latest.txt"
    if not latest_path.exists():
        return errors

    instruments_raw = (
        pyproject.get("project", {})
        .get("optional-dependencies", {})
        .get("instruments", [])
    )
    if not instruments_raw:
        return errors

    instrumented_names = {
        canonicalize_name(Requirement(r).name) for r in instruments_raw
    }

    for req in parse_requirements_file(latest_path):
        if canonicalize_name(
            req.name
        ) in instrumented_names and not has_upper_bound(req):
            errors.append(
                f"{pkg_dir.name}: target dependency '{req}' in tests/requirements.latest.txt "
                f"is missing an upper bound or pin (use '~= major.minor' or '== major.minor.patch')."
            )

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    errors: list[str] = []

    workspace_packages = get_workspace_packages(repo_root)

    pyprojects = sorted(
        repo_root.glob("instrumentation/*/pyproject.toml"),
    ) + sorted(repo_root.glob("util/*/pyproject.toml"))

    for pyproject_path in pyprojects:
        pkg_dir = pyproject_path.parent
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        # Check 1: instruments extra in pyproject.toml matches _instruments in package.py
        errors.extend(check_instruments_match(pkg_dir, pyproject))

        # Check 2: oldest dependency coverage and redundancy
        errors.extend(check_oldest_requirements(pkg_dir, pyproject))

        # Check 3: target dependencies in requirements.latest.txt are pinned / upper-bounded
        errors.extend(check_latest_requirements(pkg_dir, pyproject))

        # Check 4: oldest requirements install util-genai and other workspace packages locally
        errors.extend(
            check_oldest_local_installs(
                pkg_dir,
                pyproject,
                pkg_dir / "tests" / "requirements.oldest.txt",
                repo_root,
                workspace_packages,
            )
        )

        # Check 5: instrumentations pin util-genai to the current minor
        errors.extend(
            check_util_genai_pin(pkg_dir, pyproject, workspace_packages)
        )

    if errors:
        print("Dependency check failed:\n", file=sys.stderr)
        for err in errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1

    print("Dependency checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
