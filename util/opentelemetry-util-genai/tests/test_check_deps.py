# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile
import unittest
from pathlib import Path

# Add scripts directory to sys.path to import check_deps
repo_root = Path(__file__).resolve().parent.parent.parent.parent
scripts_dir = str(repo_root / "scripts")
sys.path.insert(0, scripts_dir)
try:
    from check_deps import (
        check_instruments_match,
        check_latest_requirements,
        check_oldest_local_installs,
        check_util_genai_pin,
    )
finally:
    if scripts_dir in sys.path:
        sys.path.remove(scripts_dir)


class TestCheckOldestLocalInstalls(unittest.TestCase):
    UTIL = "opentelemetry-util-genai"

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temp_dir.name)

        util_dir = self.repo_root / "util" / self.UTIL
        util_dir.mkdir(parents=True)
        (util_dir / "pyproject.toml").write_text(
            f'[project]\nname = "{self.UTIL}"\n', encoding="utf-8"
        )
        self.workspace_packages = {self.UTIL: (util_dir, "1.2b0.dev")}

        self.pkg_dir = (
            self.repo_root
            / "instrumentation"
            / "opentelemetry-instrumentation-test"
        )
        (self.pkg_dir / "tests").mkdir(parents=True)
        self.oldest_path = self.pkg_dir / "tests" / "requirements.oldest.txt"
        self.pyproject = {
            "project": {
                "name": "opentelemetry-instrumentation-test",
                "dependencies": [f"{self.UTIL} >= 1.2b0.dev, <1.3"],
            }
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def check(self, oldest: str) -> list[str]:
        self.oldest_path.write_text(oldest, encoding="utf-8")
        return check_oldest_local_installs(
            self.pkg_dir,
            self.pyproject,
            self.oldest_path,
            self.repo_root,
            self.workspace_packages,
        )

    def test_editable_util_passes(self):
        self.assertEqual(self.check(f"-e ../../util/{self.UTIL}[wrapt]\n"), [])

    def test_non_editable_local_util_passes(self):
        self.assertEqual(self.check(f"../../util/{self.UTIL}\n"), [])

    def test_missing_util_install_fails(self):
        errors = self.check("foo==1.0\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("must install", errors[0])

    def test_no_oldest_file_passes(self):
        self.assertEqual(
            check_oldest_local_installs(
                self.pkg_dir,
                self.pyproject,
                self.oldest_path,
                self.repo_root,
                self.workspace_packages,
            ),
            [],
        )

    def test_test_only_workspace_package_passes(self):
        other_dir = self.repo_root / "instrumentation" / "other-instr"
        other_dir.mkdir(parents=True)
        self.workspace_packages["other-instr"] = (other_dir, "1.2b0.dev")
        self.assertEqual(
            self.check(f"-e ../../util/{self.UTIL}\n-e ../other-instr\n"),
            [],
        )

    def test_non_workspace_local_install_fails(self):
        other_dir = self.repo_root / "util" / "other-pkg"
        other_dir.mkdir(parents=True)
        (other_dir / "pyproject.toml").write_text(
            '[project]\nname = "other-pkg"\n', encoding="utf-8"
        )
        errors = self.check(
            f"-e ../../util/{self.UTIL}\n-e ../../util/other-pkg\n"
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("is not permitted", errors[0])


class TestCheckInstrumentsMatch(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.pkg_dir = Path(self.temp_dir.name)
        self.src_dir = (
            self.pkg_dir
            / "src"
            / "opentelemetry"
            / "instrumentation"
            / "genai"
            / "test_pkg"
        )
        self.src_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_matching_with_bounds_passes(self):
        (self.src_dir / "package.py").write_text(
            '_instruments = ("some-pkg >= 1.0.0, < 2",)\n',
            encoding="utf-8",
        )
        pyproject = {
            "project": {
                "optional-dependencies": {
                    "instruments": ["some-pkg >= 1.0.0, < 2"]
                }
            }
        }
        errors = check_instruments_match(self.pkg_dir, pyproject)
        self.assertEqual(errors, [])

    def test_missing_upper_bound_fails(self):
        (self.src_dir / "package.py").write_text(
            '_instruments = ("some-pkg >= 1.0.0",)\n',
            encoding="utf-8",
        )
        pyproject = {
            "project": {
                "optional-dependencies": {"instruments": ["some-pkg >= 1.0.0"]}
            }
        }
        errors = check_instruments_match(self.pkg_dir, pyproject)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing an upper bound", errors[0])

    def test_missing_lower_bound_fails(self):
        (self.src_dir / "package.py").write_text(
            '_instruments = ("some-pkg < 2",)\n',
            encoding="utf-8",
        )
        pyproject = {
            "project": {
                "optional-dependencies": {"instruments": ["some-pkg < 2"]}
            }
        }
        errors = check_instruments_match(self.pkg_dir, pyproject)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing a lower bound", errors[0])

    def test_mismatch_fails(self):
        (self.src_dir / "package.py").write_text(
            '_instruments = ("some-pkg >= 1.0.0, < 2",)\n',
            encoding="utf-8",
        )
        pyproject = {
            "project": {
                "optional-dependencies": {
                    "instruments": ["other-pkg >= 1.0.0, < 2"]
                }
            }
        }
        errors = check_instruments_match(self.pkg_dir, pyproject)
        self.assertEqual(len(errors), 1)
        self.assertIn("does not match", errors[0])

    def test_instrumentation_without_instruments_extra_fails(self):
        instr_dir = (
            Path(self.temp_dir.name)
            / "instrumentation"
            / "opentelemetry-instrumentation-genai-empty"
        )
        (instr_dir / "src").mkdir(parents=True)
        errors = check_instruments_match(instr_dir, {"project": {}})
        self.assertEqual(len(errors), 1)
        self.assertIn("must declare a non-empty", errors[0])

    def test_instrumentation_with_empty_instruments_extra_fails(self):
        instr_dir = (
            Path(self.temp_dir.name)
            / "instrumentation"
            / "opentelemetry-instrumentation-genai-empty"
        )
        src_dir = instr_dir / "src" / "pkg"
        src_dir.mkdir(parents=True)
        (src_dir / "package.py").write_text(
            "_instruments = ()\n", encoding="utf-8"
        )
        pyproject = {"project": {"optional-dependencies": {"instruments": []}}}
        errors = check_instruments_match(instr_dir, pyproject)
        self.assertEqual(len(errors), 1)
        self.assertIn("must declare a non-empty", errors[0])

    def test_instrumentation_with_instruments_any_passes(self):
        instr_dir = (
            Path(self.temp_dir.name)
            / "instrumentation"
            / "opentelemetry-instrumentation-genai-any"
        )
        src_dir = instr_dir / "src" / "pkg"
        src_dir.mkdir(parents=True)
        (src_dir / "package.py").write_text(
            '_instruments = ("some-pkg >= 1.0.0, < 2",)\n',
            encoding="utf-8",
        )
        pyproject = {
            "project": {
                "optional-dependencies": {
                    "instruments-any": ["some-pkg >= 1.0.0, < 2"]
                }
            }
        }
        self.assertEqual(check_instruments_match(instr_dir, pyproject), [])

    def test_instrumentation_with_unbounded_instruments_any_fails(self):
        instr_dir = (
            Path(self.temp_dir.name)
            / "instrumentation"
            / "opentelemetry-instrumentation-genai-any"
        )
        (instr_dir / "src").mkdir(parents=True)
        pyproject = {
            "project": {
                "optional-dependencies": {"instruments-any": ["some-pkg"]}
            }
        }
        errors = check_instruments_match(instr_dir, pyproject)
        self.assertEqual(len(errors), 2)
        self.assertIn("missing a lower bound", errors[0])
        self.assertIn("missing an upper bound", errors[1])

    def test_util_without_instruments_extra_passes(self):
        util_dir = (
            Path(self.temp_dir.name) / "util" / "opentelemetry-util-genai"
        )
        (util_dir / "src").mkdir(parents=True)
        self.assertEqual(
            check_instruments_match(util_dir, {"project": {}}), []
        )


class TestCheckLatestRequirements(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.pkg_dir = Path(self.temp_dir.name)
        self.tests_dir = self.pkg_dir / "tests"
        self.tests_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.tests_dir / "requirements.latest.txt"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_latest_pinned_passes(self):
        self.latest_path.write_text("some-pkg ~= 1.0\n", encoding="utf-8")
        pyproject = {
            "project": {
                "optional-dependencies": {
                    "instruments": ["some-pkg >= 1.0.0, < 2"]
                }
            }
        }
        errors = check_latest_requirements(self.pkg_dir, pyproject)
        self.assertEqual(errors, [])

    def test_latest_unbounded_fails(self):
        self.latest_path.write_text("some-pkg >= 1.0\n", encoding="utf-8")
        pyproject = {
            "project": {
                "optional-dependencies": {
                    "instruments": ["some-pkg >= 1.0.0, < 2"]
                }
            }
        }
        errors = check_latest_requirements(self.pkg_dir, pyproject)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing an upper bound or pin", errors[0])


class TestCheckUtilGenaiPin(unittest.TestCase):
    UTIL = "opentelemetry-util-genai"

    def setUp(self):
        self.workspace_packages = {
            self.UTIL: (Path("util") / self.UTIL, "1.4b0.dev"),
        }
        self.pkg_dir = (
            Path("instrumentation") / "opentelemetry-instrumentation-test"
        )

    def check(self, dep: str, pkg_dir: Path | None = None) -> list[str]:
        pyproject = {
            "project": {
                "name": "opentelemetry-instrumentation-test",
                "dependencies": [dep],
            }
        }
        return check_util_genai_pin(
            pkg_dir or self.pkg_dir, pyproject, self.workspace_packages
        )

    def test_current_minor_pin_passes(self):
        self.assertEqual(
            self.check(f"{self.UTIL}[wrapt] >= 1.4b0.dev, <1.5"), []
        )

    def test_released_floor_passes_after_release_bump(self):
        self.workspace_packages[self.UTIL] = (
            Path("util") / self.UTIL,
            "1.4b0",
        )
        self.assertEqual(self.check(f"{self.UTIL} >= 1.4b0, <1.5"), [])

    def test_major_upper_bound_fails(self):
        self.assertEqual(len(self.check(f"{self.UTIL} >= 1.4b0.dev, <2")), 1)

    def test_previous_minor_floor_fails(self):
        self.assertEqual(len(self.check(f"{self.UTIL} >= 1.3b0, <1.5")), 1)

    def test_missing_upper_bound_fails(self):
        self.assertEqual(len(self.check(f"{self.UTIL} >= 1.4b0.dev")), 1)

    def test_floor_above_workspace_version_fails(self):
        self.assertEqual(len(self.check(f"{self.UTIL} >= 1.4b1, <1.5")), 1)

    def test_major_only_floor_fails(self):
        self.assertEqual(len(self.check(f"{self.UTIL} >= 1, <1.5")), 1)

    def test_non_instrumentation_package_skipped(self):
        self.assertEqual(
            self.check(
                f"{self.UTIL} >= 1.0b0, <2",
                Path("util") / "opentelemetry-test-util-genai",
            ),
            [],
        )
