#!/usr/bin/env python3
# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = ["ruff==0.16.10"]
# ///

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).with_name("templates")
OUTPUT = (
    ROOT
    / "util/opentelemetry-util-genai/src/opentelemetry/util/genai/_semconv"
)


def _versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for line in (
        (ROOT / "versions.env").read_text(encoding="utf-8").splitlines()
    ):
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            versions[name.strip()] = value.strip()
    return versions


def _default_registry(versions: dict[str, str]) -> str:
    ref = versions["SEMCONV_GENAI_REF"]
    return (
        "https://github.com/open-telemetry/semantic-conventions-genai.git@"
        f"{ref}[model]"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate private semconv constants for opentelemetry-util-genai."
    )
    parser.add_argument(
        "--registry",
        default=None,
        help="Override the semantic-conventions-genai registry path or URL.",
    )
    args = parser.parse_args(argv)

    versions = _versions()
    weaver = shutil.which("weaver")
    if weaver is None:
        raise RuntimeError(
            "weaver binary not found on PATH. Install it from "
            "https://github.com/open-telemetry/weaver/releases"
        )
    expected = versions["WEAVER_VERSION"].lstrip("v")
    actual = subprocess.run(
        [weaver, "--version"], capture_output=True, text=True, check=True
    ).stdout
    if expected not in actual:
        raise RuntimeError(
            f"weaver {expected} is required, found: {actual.strip()}"
        )

    registry = args.registry or _default_registry(versions)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            weaver,
            "registry",
            "generate",
            "--registry",
            registry,
            "--templates",
            str(TEMPLATES),
            "--v2",
            "python-genai",
            str(OUTPUT),
        ],
        cwd=ROOT,
        check=True,
    )

    ruff = shutil.which("ruff")
    if ruff is None:
        raise RuntimeError(
            "ruff is required; run via `tox -e generate` or `uv run`"
        )

    generated_files = sorted(
        path
        for path in OUTPUT.glob("**/*.py")
        if "Code generated" in path.read_text(encoding="utf-8")[:256]
    )
    subprocess.run(
        [ruff, "check", "--fix", *map(str, generated_files)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [ruff, "format", *map(str, generated_files)],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
