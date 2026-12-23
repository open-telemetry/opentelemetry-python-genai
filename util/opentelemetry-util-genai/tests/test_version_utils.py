# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

# Add scripts directory to sys.path to import version_utils
repo_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(repo_root / "scripts"))

from version_utils import (
    UTIL_GENAI,
    bump_major,
    bump_minor,
    bump_patch,
    get_repo_version,
    parse_major_minor,
    run_check,
)
from version_utils import main as version_utils_main


class _WorkspaceTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_root_pyproject(
        self,
        release_packages: list[str] | None = None,
        members: list[str] | None = None,
    ) -> None:
        workspace_members = (
            members if members is not None else ["instrumentation/*", "util/*"]
        )
        members_toml = ", ".join(f'"{m}"' for m in workspace_members)
        content = f"[tool.uv.workspace]\nmembers = [{members_toml}]\n"
        if release_packages is not None:
            pkgs_toml = ", ".join(f'"{p}"' for p in release_packages)
            content += (
                f"\n[tool.opentelemetry.release]\npackages = [{pkgs_toml}]\n"
            )
        (self.repo_root / "pyproject.toml").write_text(
            content, encoding="utf-8"
        )

    def create_mock_package(
        self,
        name: str,
        relative_version_path: str | None,
        version_content: str | None = None,
        parent: str = "instrumentation",
        deps: list[str] | None = None,
        classifiers: list[str] | None = None,
    ) -> Path:
        pkg_dir = self.repo_root / parent / name
        pkg_dir.mkdir(parents=True, exist_ok=True)

        lines = ["[project]", f'name = "{name}"']
        if deps is not None:
            deps_toml = ", ".join(f'"{d}"' for d in deps)
            lines.append(f"dependencies = [{deps_toml}]")
        if classifiers is not None:
            cls_toml = ", ".join(f'"{c}"' for c in classifiers)
            lines.append(f"classifiers = [{cls_toml}]")
        if relative_version_path:
            lines.extend(
                [
                    "[tool.hatch.version]",
                    f'path = "{relative_version_path}"',
                ]
            )

        pyproject_path = pkg_dir / "pyproject.toml"
        pyproject_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if relative_version_path and version_content is not None:
            version_file = pkg_dir / relative_version_path
            version_file.parent.mkdir(parents=True, exist_ok=True)
            version_file.write_text(version_content, encoding="utf-8")

        return pyproject_path

    def create_util_package(self, version: str) -> Path:
        return self.create_mock_package(
            UTIL_GENAI,
            "src/opentelemetry/util/genai/version.py",
            f'__version__ = "{version}"\n',
            parent="util",
        )

    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            ret = version_utils_main(argv=argv, repo_root=self.repo_root)
        return ret, stdout.getvalue(), stderr.getvalue()


class TestVersionUtils(unittest.TestCase):
    def test_parse_major_minor(self):
        self.assertEqual(parse_major_minor("1.1b0.dev"), (1, 1))
        self.assertEqual(parse_major_minor("1.2.3.dev"), (1, 2))
        self.assertEqual(parse_major_minor("10.5"), (10, 5))
        self.assertEqual(parse_major_minor("2.0b0"), (2, 0))

        with self.assertRaises(ValueError):
            parse_major_minor("invalid")
        with self.assertRaises(ValueError):
            parse_major_minor("1")

    def test_bump_minor(self):
        self.assertEqual(bump_minor("1.0.5"), "1.1.0.dev")
        self.assertEqual(bump_minor("1.0.5.dev"), "1.1.0.dev")
        self.assertEqual(bump_minor("1.0b3.dev"), "1.1b0.dev")
        self.assertEqual(bump_minor("1.0b3"), "1.1b0.dev")

        with self.assertRaises(ValueError):
            bump_minor("invalid")

    def test_bump_major(self):
        self.assertEqual(bump_major("1.5b2.dev"), "2.0b0.dev")
        self.assertEqual(bump_major("1.5b2"), "2.0b0.dev")
        self.assertEqual(bump_major("1.5.3"), "2.0.0.dev")
        self.assertEqual(bump_major("1.5.3.dev"), "2.0.0.dev")

        with self.assertRaises(ValueError):
            bump_major("invalid")

    def test_bump_patch(self):
        self.assertEqual(bump_patch("1.2.3"), "1.2.4")
        self.assertEqual(bump_patch("1.2.3.dev"), "1.2.4")
        self.assertEqual(bump_patch("1.1b0"), "1.1b1")
        self.assertEqual(bump_patch("1.1b0.dev"), "1.1b1")
        self.assertEqual(bump_patch("1.1.0"), "1.1.1")

        with self.assertRaises(ValueError):
            bump_patch("invalid")


class TestVersionUtilsCheck(_WorkspaceTestCase):
    def test_run_check_happy_path(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-a"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        # Unreleased workspace package still checked for major.minor alignment.
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1.5b1"'
        )
        self.create_mock_package("pkg-c", None)

        self.assertEqual(run_check(self.repo_root), 0)

    def test_run_check_mismatched_minor(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-a"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.2.0"'
        )

        self.assertEqual(run_check(self.repo_root), 1)

    def test_run_check_missing_version_file(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-a"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package("pkg-a", "src/pkg_a/version.py", None)

        self.assertEqual(run_check(self.repo_root), 1)

    def test_run_check_rejects_unknown_release_package(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "missing-pkg"])
        self.create_util_package("1.1b0.dev")

        ret, _, stderr = self.run_cli(["check"])
        self.assertEqual(ret, 1)
        self.assertIn("missing-pkg", stderr)

    def test_run_check_rejects_duplicate_release_package(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, UTIL_GENAI])
        self.create_util_package("1.1b0.dev")

        ret, _, stderr = self.run_cli(["check"])
        self.assertEqual(ret, 1)
        self.assertIn("Duplicate", stderr)

    def test_run_check_rejects_private_release_package(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-priv"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package(
            "pkg-priv",
            "src/pkg_priv/version.py",
            '__version__ = "1.1b0.dev"',
            classifiers=["Private :: Do Not Upload"],
        )

        ret, _, stderr = self.run_cli(["check"])
        self.assertEqual(ret, 1)
        self.assertIn("Private :: Do Not Upload", stderr)

    def test_run_check_rejects_static_version_release_package(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-static"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package("pkg-static", None)

        ret, _, stderr = self.run_cli(["check"])
        self.assertEqual(ret, 1)
        self.assertIn("[tool.hatch.version].path", stderr)

    def test_run_check_rejects_missing_release_section(self):
        self.write_root_pyproject(release_packages=None)
        self.create_util_package("1.1b0.dev")

        ret, _, stderr = self.run_cli(["check"])
        self.assertEqual(ret, 1)
        self.assertIn("[tool.opentelemetry.release].packages", stderr)


class TestVersionUtilsQuery(_WorkspaceTestCase):
    def setUp(self):
        super().setUp()
        self.write_root_pyproject(release_packages=["pkg-a", UTIL_GENAI])
        self.create_util_package("1.5b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.5b2"'
        )
        self.create_mock_package("pkg-internal", None, parent="util")

    def test_version_subcommand(self):
        ret, stdout, _ = self.run_cli(["version", "--package", "pkg-a"])
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.strip(), "1.5b2")

        ret, stdout, _ = self.run_cli(["version"])
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.strip(), "1.5b0.dev")

        ret, _, stderr = self.run_cli(["version", "--package", "unknown"])
        self.assertEqual(ret, 1)
        self.assertIn("not found", stderr)

        ret, _, stderr = self.run_cli(["version", "--package", "pkg-internal"])
        self.assertEqual(ret, 1)
        self.assertIn("dynamic versioning", stderr)

    def test_find_package_subcommand(self):
        ret, stdout, _ = self.run_cli(["find-package", "--package", "pkg-a"])
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.strip(), "instrumentation/pkg-a")

        ret, stdout, _ = self.run_cli(
            ["find-package", "--package", UTIL_GENAI]
        )
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.strip(), f"util/{UTIL_GENAI}")

        ret, _, stderr = self.run_cli(["find-package", "--package", "unknown"])
        self.assertEqual(ret, 1)
        self.assertIn("not found", stderr)

    def test_list_release_packages_subcommand(self):
        ret, stdout, _ = self.run_cli(["list-release-packages"])
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.splitlines(), ["pkg-a", UTIL_GENAI])

        self.write_root_pyproject(release_packages=None)
        ret, _, stderr = self.run_cli(["list-release-packages"])
        self.assertEqual(ret, 1)
        self.assertIn("[tool.opentelemetry.release].packages", stderr)

    def test_real_repo_release_configuration(self):
        self.assertEqual(run_check(repo_root), 0)

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ret = version_utils_main(
                argv=["list-release-packages"], repo_root=repo_root
            )
        self.assertEqual(ret, 0)
        self.assertIn(UTIL_GENAI, stdout.getvalue().splitlines())

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            ret = version_utils_main(
                argv=["find-package", "--package", UTIL_GENAI],
                repo_root=repo_root,
            )
        self.assertEqual(ret, 0)
        self.assertEqual(stdout.getvalue().strip(), f"util/{UTIL_GENAI}")


class TestVersionUtilsBump(_WorkspaceTestCase):
    def get_version_file_content(
        self, name: str, relative_version_path: str
    ) -> str:
        version_file = (
            self.repo_root / "instrumentation" / name / relative_version_path
        )
        return version_file.read_text(encoding="utf-8")

    def test_bump_single_package(self):
        self.write_root_pyproject(
            release_packages=[UTIL_GENAI, "pkg-a", "pkg-b"]
        )
        self.create_util_package("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1b0.dev"'
        )

        # Bump only pkg-a
        ret = version_utils_main(
            argv=["bump", "--package", "pkg-a", "--patch"],
            repo_root=self.repo_root,
        )
        self.assertEqual(ret, 0)

        # pkg-a should be bumped to patch version 1.1b1
        pkg_a_content = self.get_version_file_content(
            "pkg-a", "src/pkg_a/version.py"
        )
        self.assertIn('__version__ = "1.1b1"', pkg_a_content)

        # pkg-b and util-genai should remain unchanged
        pkg_b_content = self.get_version_file_content(
            "pkg-b", "src/pkg_b/version.py"
        )
        self.assertIn('__version__ = "1.1b0.dev"', pkg_b_content)
        self.assertEqual(get_repo_version(self.repo_root), "1.1b0.dev")

    def test_bump_repo_wide(self):
        self.write_root_pyproject(
            release_packages=[UTIL_GENAI, "pkg-a", "pkg-b"]
        )
        self.create_util_package("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-c", None
        )  # Ignored non-dynamically versioned package

        # Bump repo-wide to next minor dev version
        ret = version_utils_main(
            argv=["bump", "--dev"], repo_root=self.repo_root
        )
        self.assertEqual(ret, 0)

        self.assertEqual(get_repo_version(self.repo_root), "1.2b0.dev")

        # pkg-a & pkg-b should be updated to 1.2b0.dev
        pkg_a_content = self.get_version_file_content(
            "pkg-a", "src/pkg_a/version.py"
        )
        self.assertIn('__version__ = "1.2b0.dev"', pkg_a_content)

        pkg_b_content = self.get_version_file_content(
            "pkg-b", "src/pkg_b/version.py"
        )
        self.assertIn('__version__ = "1.2b0.dev"', pkg_b_content)

    def test_bump_missing_version_file(self):
        self.write_root_pyproject(release_packages=[UTIL_GENAI, "pkg-a"])
        self.create_util_package("1.1b0.dev")
        self.create_mock_package("pkg-a", "src/pkg_a/version.py", None)

        ret = version_utils_main(
            argv=["bump", "--package", "pkg-a", "--patch"],
            repo_root=self.repo_root,
        )
        self.assertEqual(ret, 1)

    def test_bump_repo_wide_release_after_util_already_released(self):
        self.write_root_pyproject(
            release_packages=[UTIL_GENAI, "pkg-a", "pkg-b"]
        )
        self.create_util_package("1.5b0.dev")
        self.create_mock_package(
            "pkg-a",
            "src/pkg_a/version.py",
            '__version__ = "1.5b0.dev"\n',
            deps=[f"{UTIL_GENAI} >= 1.5b0.dev, <1.6"],
        )
        self.create_mock_package(
            "pkg-b",
            "src/pkg_b/version.py",
            '__version__ = "1.5b1"\n',
        )

        # Prepare util-genai first, then run repository-wide --release.
        ret, _, _ = self.run_cli(
            ["bump", "--package", UTIL_GENAI, "--release"]
        )
        self.assertEqual(ret, 0)
        self.assertEqual(get_repo_version(self.repo_root), "1.5b0")

        ret, _, _ = self.run_cli(["bump", "--release"])
        self.assertEqual(ret, 0)
        self.assertIn(
            '__version__ = "1.5b0"',
            self.get_version_file_content("pkg-a", "src/pkg_a/version.py"),
        )
        self.assertIn(
            '__version__ = "1.5b1"',
            self.get_version_file_content("pkg-b", "src/pkg_b/version.py"),
        )

        # Re-running when no package has .dev is a no-op.
        ret, _, stderr = self.run_cli(["bump", "--release"])
        self.assertEqual(ret, 0)
        self.assertIn("Nothing to do", stderr)


class TestBumpPinsUtilGenai(_WorkspaceTestCase):
    UTIL = UTIL_GENAI

    def setup_repo(self, version: str, deps: list[str]) -> Path:
        self.write_root_pyproject(
            release_packages=[self.UTIL, "opentelemetry-instrumentation-test"]
        )
        self.create_util_package(version)
        return self.create_mock_package(
            "opentelemetry-instrumentation-test",
            "src/version.py",
            f'__version__ = "{version}"\n',
            deps=deps,
        )

    def bump(self, flag: str) -> None:
        self.assertEqual(
            version_utils_main(argv=["bump", flag], repo_root=self.repo_root),
            0,
        )

    def bump_package(self, package: str, flag: str) -> None:
        self.assertEqual(
            version_utils_main(
                argv=["bump", "--package", package, flag],
                repo_root=self.repo_root,
            ),
            0,
        )

    def test_dev_bump_moves_pin_to_next_minor(self):
        pyproject = self.setup_repo(
            "1.4b0",
            [
                f"{self.UTIL}[wrapt] >= 1.4b0.dev, <1.5",
                "opentelemetry-util-genai-other >= 1.0, <2",
                f"{self.UTIL} >= 1.4b0.dev, <1.5; python_version >= '3.10'",
            ],
        )
        self.bump("--dev")
        content = pyproject.read_text(encoding="utf-8")
        self.assertIn(f'"{self.UTIL}[wrapt] >= 1.5b0.dev, <1.6"', content)
        self.assertIn('"opentelemetry-util-genai-other >= 1.0, <2"', content)
        self.assertIn(
            f"\"{self.UTIL} >= 1.5b0.dev, <1.6; python_version >= '3.10'\"",
            content,
        )

    def test_dev_bump_rewrites_only_declared_deps(self):
        pyproject = self.setup_repo("1.4b0", [])
        pyproject.write_text(
            "[project]\n"
            'name = "opentelemetry-instrumentation-test"\n'
            "dependencies = ['opentelemetry_util_genai >= 1.4b0.dev, <1.5']\n"
            "[project.optional-dependencies]\n"
            'extra = ["opentelemetry-util-genai[wrapt] >= 1.4b0.dev, <1.5"]\n'
            "[tool.other]\n"
            'names = ["opentelemetry-util-genai"]\n'
            "[tool.hatch.version]\n"
            'path = "src/version.py"\n',
            encoding="utf-8",
        )
        self.bump("--dev")
        content = pyproject.read_text(encoding="utf-8")
        self.assertIn(f"'{self.UTIL} >= 1.5b0.dev, <1.6'", content)
        self.assertIn(f'"{self.UTIL}[wrapt] >= 1.5b0.dev, <1.6"', content)
        self.assertIn(f'names = ["{self.UTIL}"]', content)

    def test_dev_bump_rewrites_duplicate_deps(self):
        dep = f"{self.UTIL} >= 1.4b0.dev, <1.5"
        pyproject = self.setup_repo("1.4b0", [dep])
        pyproject.write_text(
            pyproject.read_text(encoding="utf-8")
            + f'[project.optional-dependencies]\nextra = ["{dep}"]\n',
            encoding="utf-8",
        )
        self.bump("--dev")
        content = pyproject.read_text(encoding="utf-8")
        self.assertEqual(content.count(f'"{self.UTIL} >= 1.5b0.dev, <1.6"'), 2)

    def test_dev_bump_rewrites_escaped_marker(self):
        pyproject = self.setup_repo("1.4b0", [])
        pyproject.write_text(
            "[project]\n"
            'name = "opentelemetry-instrumentation-test"\n'
            'dependencies = ["opentelemetry-util-genai >= 1.4b0.dev, <1.5; '
            'python_version >= \\"3.10\\""]\n'
            "[tool.hatch.version]\n"
            'path = "src/version.py"\n',
            encoding="utf-8",
        )
        self.bump("--dev")
        self.assertIn(
            f'"{self.UTIL} >= 1.5b0.dev, <1.6; python_version >= \\"3.10\\""',
            pyproject.read_text(encoding="utf-8"),
        )

    def test_major_bump_moves_pin_to_next_major(self):
        pyproject = self.setup_repo(
            "1.4b0", [f"{self.UTIL} >= 1.4b0.dev, <1.5"]
        )
        self.bump("--major")
        self.assertIn(
            f'"{self.UTIL} >= 2.0b0.dev, <2.1"',
            pyproject.read_text(encoding="utf-8"),
        )

    def test_release_bump_drops_dev_from_pin(self):
        pyproject = self.setup_repo(
            "1.4b0.dev", [f"{self.UTIL} >= 1.4b0.dev, <1.5"]
        )
        self.bump("--release")
        self.assertIn(
            f'"{self.UTIL} >= 1.4b0, <1.5"',
            pyproject.read_text(encoding="utf-8"),
        )

    def test_util_package_release_drops_dev_from_pin(self):
        pyproject = self.setup_repo(
            "1.4b0.dev", [f"{self.UTIL} >= 1.4b0.dev, <1.5"]
        )
        self.bump_package(self.UTIL, "--release")
        self.assertIn(
            f'"{self.UTIL} >= 1.4b0, <1.5"',
            pyproject.read_text(encoding="utf-8"),
        )

    def test_util_patch_bump_keeps_pin(self):
        dep = f"{self.UTIL} >= 1.4b0, <1.5"
        pyproject = self.setup_repo("1.4b0", [dep])
        self.bump_package(self.UTIL, "--patch")
        self.assertIn(f'"{dep}"', pyproject.read_text(encoding="utf-8"))

    def test_instrumentation_release_keeps_pin(self):
        dep = f"{self.UTIL} >= 1.4b0.dev, <1.5"
        pyproject = self.setup_repo("1.4b0.dev", [dep])
        self.bump_package("opentelemetry-instrumentation-test", "--release")
        self.assertIn(f'"{dep}"', pyproject.read_text(encoding="utf-8"))
