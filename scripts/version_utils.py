#!/usr/bin/env python3
# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Version and release utility for workspace packages."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

UTIL_GENAI = "opentelemetry-util-genai"
PRIVATE_CLASSIFIER = "Private :: Do Not Upload"


def workspace_package_dirs(repo_root: Path) -> list[Path]:
    root_pyproject = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    members = (
        root_pyproject.get("tool", {})
        .get("uv", {})
        .get("workspace", {})
        .get("members", [])
    )
    return sorted(
        {
            pyproject_path.parent
            for pattern in members
            for pyproject_path in repo_root.glob(f"{pattern}/pyproject.toml")
        }
    )


def list_release_packages(repo_root: Path) -> list[str]:
    root_pyproject = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    packages = (
        root_pyproject.get("tool", {})
        .get("opentelemetry", {})
        .get("release", {})
        .get("packages")
    )
    if not isinstance(packages, list) or not all(
        isinstance(name, str) and name for name in packages
    ):
        raise ValueError(
            "Missing or invalid [tool.opentelemetry.release].packages "
            f"in {repo_root / 'pyproject.toml'}"
        )
    return packages


def find_package_dir(repo_root: Path, package_name: str) -> Path | None:
    for pkg_dir in workspace_package_dirs(repo_root):
        pyproject = tomllib.loads(
            (pkg_dir / "pyproject.toml").read_text(encoding="utf-8")
        )
        if pyproject.get("project", {}).get("name") == package_name:
            return pkg_dir
    return None


def get_version_file_path(
    package_dir: Path, pyproject: dict | None = None
) -> Path | None:
    if pyproject is None:
        pyproject_path = package_dir / "pyproject.toml"
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version_rel_path = (
        pyproject.get("tool", {})
        .get("hatch", {})
        .get("version", {})
        .get("path")
    )
    if not version_rel_path:
        return None
    return package_dir / version_rel_path


def get_version_from_file(file_path: Path) -> str:
    content = file_path.read_text(encoding="utf-8")
    match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", content)
    if not match:
        raise ValueError(f"__version__ assignment not found in {file_path}")
    return match.group(1)


def set_version_in_file(file_path: Path, new_version: str) -> None:
    content = file_path.read_text(encoding="utf-8")
    new_content = re.sub(
        r"(__version__\s*=\s*[\"']).*?([\"'])",
        rf"\g<1>{new_version}\g<2>",
        content,
    )
    file_path.write_text(new_content, encoding="utf-8")


def _resolve_package_version_file(repo_root: Path, package_name: str) -> Path:
    pkg_dir = find_package_dir(repo_root, package_name)
    if pkg_dir is None:
        raise ValueError(f"package '{package_name}' not found.")
    version_file = get_version_file_path(pkg_dir)
    if version_file is None:
        raise ValueError(
            f"package '{package_name}' does not use dynamic versioning."
        )
    if not version_file.exists():
        raise ValueError(f"version file '{version_file}' does not exist.")
    return version_file


def get_package_version(repo_root: Path, package_name: str) -> str:
    return get_version_from_file(
        _resolve_package_version_file(repo_root, package_name)
    )


def get_repo_version(repo_root: Path) -> str:
    return get_package_version(repo_root, UTIL_GENAI)


def parse_major_minor(version: str) -> tuple[int, int]:
    match = re.match(r"^([0-9]+)\.([0-9]+)", version)
    if not match:
        raise ValueError(f"Invalid version format: {version}")
    return int(match.group(1)), int(match.group(2))


def util_genai_specifier(util_version: str) -> str:
    """Specifier that pins instrumentations to the util-genai minor they're developed against."""
    major, minor = parse_major_minor(util_version)
    return f">= {util_version}, <{major}.{minor + 1}"


def _util_genai_deps(pyproject: dict) -> list[str]:
    # Deferred so non-bump commands run on stdlib Python without uv.
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = pyproject.get("project", {})
    deps = list(project.get("dependencies", []))
    for extra_deps in project.get("optional-dependencies", {}).values():
        deps.extend(extra_deps)
    return [
        dep
        for dep in deps
        if canonicalize_name(Requirement(dep).name) == UTIL_GENAI
    ]


def _pin_requirement(dep: str, spec: str) -> str:
    from packaging.requirements import Requirement

    extras = sorted(Requirement(dep).extras)
    extras_str = f"[{','.join(extras)}]" if extras else ""
    # Keep the marker text as written: packaging re-renders it with double quotes.
    marker = dep.partition(";")[2]
    marker_str = f";{marker}" if marker else ""
    return f"{UTIL_GENAI}{extras_str} {spec}{marker_str}"


def pin_util_genai(repo_root: Path, util_version: str) -> list[Path]:
    """Rewrite the util-genai requirement in every instrumentation pyproject.toml.

    Returns the modified files.
    """
    spec = util_genai_specifier(util_version)
    modified: list[Path] = []
    for pkg_dir in workspace_package_dirs(repo_root):
        if pkg_dir.parent.name != "instrumentation":
            continue
        pyproject_path = pkg_dir / "pyproject.toml"
        content = pyproject_path.read_text(encoding="utf-8")
        new_content = content
        for dep in dict.fromkeys(_util_genai_deps(tomllib.loads(content))):
            pinned = _pin_requirement(dep, spec)
            quoted = [
                (f"'{dep}'", f"'{pinned}'"),
                # Basic strings may escape quotes in markers; JSON escaping matches TOML here.
                (
                    json.dumps(dep, ensure_ascii=False),
                    json.dumps(pinned, ensure_ascii=False),
                ),
            ]
            if not any(old in new_content for old, _ in quoted):
                raise ValueError(
                    f"{pyproject_path}: can't locate '{dep}' to rewrite"
                )
            for old, new in quoted:
                new_content = new_content.replace(old, new)
        if new_content != content:
            pyproject_path.write_text(new_content, encoding="utf-8")
            modified.append(pyproject_path)
    return modified


def bump_minor(version: str) -> str:
    base = version.split(".dev")[0]
    match_semver = re.match(r"^([0-9]+)\.([0-9]+)\.[0-9]+$", base)
    if match_semver:
        major, minor = match_semver.groups()
        return f"{major}.{int(minor) + 1}.0.dev"
    match_beta = re.match(r"^([0-9]+)\.([0-9]+)b([0-9]+)$", base)
    if match_beta:
        major, minor, _ = match_beta.groups()
        return f"{major}.{int(minor) + 1}b0.dev"
    raise ValueError(f"Unexpected version format for minor bump: {version}")


def bump_major(version: str) -> str:
    base = version.split(".dev")[0]
    match_semver = re.match(r"^([0-9]+)\.[0-9]+\.[0-9]+$", base)
    if match_semver:
        major = match_semver.group(1)
        return f"{int(major) + 1}.0.0.dev"
    match_beta = re.match(r"^([0-9]+)\.[0-9]+b[0-9]+$", base)
    if match_beta:
        major = match_beta.group(1)
        return f"{int(major) + 1}.0b0.dev"
    raise ValueError(f"Unexpected version format for major bump: {version}")


def bump_patch(version: str) -> str:
    base = version.split(".dev")[0]
    match_semver = re.match(r"^([0-9]+)\.([0-9]+)\.([0-9]+)$", base)
    if match_semver:
        major, minor, patch = match_semver.groups()
        return f"{major}.{minor}.{int(patch) + 1}"
    match_beta = re.match(r"^([0-9]+)\.([0-9]+)b([0-9]+)$", base)
    if match_beta:
        major, minor, patch = match_beta.groups()
        return f"{major}.{minor}b{int(patch) + 1}"
    raise ValueError(f"Unexpected version format for patch bump: {version}")


def run_check(repo_root: Path) -> int:
    try:
        target_version = get_repo_version(repo_root)
        target_major, target_minor = parse_major_minor(target_version)
    except Exception as err:
        print(
            f"Error reading/parsing target version from {UTIL_GENAI}: {err}",
            file=sys.stderr,
        )
        return 1

    pkg_dirs = workspace_package_dirs(repo_root)
    if not pkg_dirs:
        print("No workspace packages found.", file=sys.stderr)
        return 1

    errors: list[str] = []
    workspace_by_name: dict[str, tuple[Path | None, dict]] = {}

    for pkg_dir in pkg_dirs:
        pyproject_path = pkg_dir / "pyproject.toml"
        try:
            pyproject = tomllib.loads(
                pyproject_path.read_text(encoding="utf-8")
            )
            version_file_path = get_version_file_path(pkg_dir, pyproject)
            name = pyproject.get("project", {}).get("name")
            if isinstance(name, str) and name:
                if name in workspace_by_name:
                    errors.append(f"Duplicate workspace package '{name}'.")
                else:
                    workspace_by_name[name] = (version_file_path, pyproject)
            if version_file_path is None:
                continue
        except Exception as err:
            errors.append(f"Failed to parse {pyproject_path}: {err}")
            continue

        if not version_file_path.exists():
            errors.append(
                f"{version_file_path.relative_to(repo_root)} does not exist."
            )
            continue

        try:
            version = get_version_from_file(version_file_path)
            major, minor = parse_major_minor(version)
            if (major, minor) != (target_major, target_minor):
                errors.append(
                    f"{version_file_path.relative_to(repo_root)} version is {version}. "
                    f"Expected major.minor to be {target_major}.{target_minor} "
                    f"(matching {UTIL_GENAI})."
                )
        except Exception as err:
            errors.append(
                f"Error checking {version_file_path.relative_to(repo_root)}: {err}"
            )

    try:
        release_packages = list_release_packages(repo_root)
    except Exception as err:
        errors.append(str(err))
        release_packages = []

    seen: set[str] = set()
    for pkg_name in release_packages:
        if pkg_name in seen:
            errors.append(
                f"Duplicate package '{pkg_name}' in "
                "[tool.opentelemetry.release].packages."
            )
            continue
        seen.add(pkg_name)

        entry = workspace_by_name.get(pkg_name)
        if entry is None:
            errors.append(
                f"Release package '{pkg_name}' in "
                "[tool.opentelemetry.release].packages not found in workspace."
            )
            continue

        version_file_path, pyproject = entry
        classifiers = pyproject.get("project", {}).get("classifiers", [])
        if PRIVATE_CLASSIFIER in classifiers:
            errors.append(
                f"Release package '{pkg_name}' is marked "
                f"'{PRIVATE_CLASSIFIER}'."
            )
        if version_file_path is None:
            errors.append(
                f"Release package '{pkg_name}' does not define "
                "[tool.hatch.version].path."
            )

    if errors:
        print("Version and release check failed:", file=sys.stderr)
        for err in errors:
            print(f"  [ERROR] {err}", file=sys.stderr)
        return 1

    print(
        f"All version.py files are aligned with {UTIL_GENAI} "
        f"({target_major}.{target_minor}) and release packages are valid."
    )
    return 0


def main(argv: list[str] | None = None, repo_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Version and release utility for workspace packages."
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, help="Command to run"
    )

    subparsers.add_parser(
        "check",
        help="Check major/minor version alignment and release configuration.",
    )

    version_parser = subparsers.add_parser(
        "version", help="Print the version of a package or the repository."
    )
    version_parser.add_argument(
        "--package",
        help="Package name. If omitted, prints the repository version.",
    )

    find_parser = subparsers.add_parser(
        "find-package",
        help="Print the repo-relative directory path for a package.",
    )
    find_parser.add_argument(
        "--package",
        required=True,
        help="Package name.",
    )

    subparsers.add_parser(
        "list-release-packages",
        help="List publishable package names from pyproject.toml.",
    )

    bump_parser = subparsers.add_parser(
        "bump", help="Bump package or repository versions."
    )
    bump_parser.add_argument(
        "--package",
        help="Package to bump. If omitted, bumps the entire repository.",
    )
    group = bump_parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--release",
        action="store_true",
        help="Prepare for release (drop .dev suffix).",
    )
    group.add_argument(
        "--dev",
        action="store_true",
        help="Bump to next dev version (minor).",
    )
    group.add_argument(
        "--patch",
        action="store_true",
        help="Bump patch component.",
    )
    group.add_argument(
        "--major",
        action="store_true",
        help="Bump major component.",
    )

    args = parser.parse_args(argv)

    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    if args.command == "check":
        return run_check(repo_root)

    if args.command == "version":
        try:
            version = (
                get_package_version(repo_root, args.package)
                if args.package
                else get_repo_version(repo_root)
            )
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        print(version)
        return 0

    if args.command == "find-package":
        pkg_dir = find_package_dir(repo_root, args.package)
        if pkg_dir is None:
            print(
                f"Error: package '{args.package}' not found.", file=sys.stderr
            )
            return 1
        print(pkg_dir.relative_to(repo_root).as_posix())
        return 0

    if args.command == "list-release-packages":
        try:
            packages = list_release_packages(repo_root)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        for package in packages:
            print(package)
        return 0

    # Bump logic
    version_file: Path | None = None
    try:
        if args.package:
            version_file = _resolve_package_version_file(
                repo_root, args.package
            )
            current_version = get_version_from_file(version_file)
        else:
            current_version = get_repo_version(repo_root)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    if args.release:
        if version_file is not None and not current_version.endswith(".dev"):
            print(
                f"Version {current_version} does not have .dev suffix. Nothing to do.",
                file=sys.stderr,
            )
            return 0
        next_version = current_version.removesuffix(".dev")
    elif args.dev:
        next_version = bump_minor(current_version)
    elif args.patch:
        next_version = bump_patch(current_version)
    else:  # --major
        next_version = bump_major(current_version)

    updated = False
    if version_file is not None:
        print(
            f"Updating package '{args.package}' version from {current_version} to {next_version}"
        )
        set_version_in_file(version_file, next_version)
        updated = True
    else:
        if not args.release:
            print(
                f"Updating repository-wide version from {current_version} to {next_version}"
            )
        for pkg_dir in workspace_package_dirs(repo_root):
            try:
                pkg_version_file = get_version_file_path(pkg_dir)
                if pkg_version_file is None:
                    continue
                if args.release:
                    pkg_version = get_version_from_file(pkg_version_file)
                    if not pkg_version.endswith(".dev"):
                        continue
                    target_version = pkg_version.removesuffix(".dev")
                else:
                    target_version = next_version
                print(
                    f"Updating {pkg_version_file.relative_to(repo_root)} to {target_version}"
                )
                set_version_in_file(pkg_version_file, target_version)
                updated = True
            except Exception as err:
                print(
                    f"Warning: failed to update {pkg_dir / 'pyproject.toml'}: {err}",
                    file=sys.stderr,
                )

    pinned: list[Path] = []
    if not args.patch and args.package in (None, UTIL_GENAI):
        pinned = pin_util_genai(repo_root, next_version)
        for path in pinned:
            print(
                f"Pinned {UTIL_GENAI} to {util_genai_specifier(next_version)} in {path.relative_to(repo_root)}"
            )

    if args.release and not updated and not pinned:
        print(
            "No packages have a .dev suffix. Nothing to do.",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
