# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile
import unittest
from pathlib import Path

# Add scripts directory to sys.path to import version_utils
repo_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(repo_root / "scripts"))

from version_utils import bump_major, bump_minor, bump_patch, parse_major_minor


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


class TestVersionUtilsCheck(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temp_dir.name)
        self.ini_path = self.repo_root / "eachdist.ini"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_eachdist_ini(self, version: str):
        content = f"""[prerelease]
version={version}
"""
        self.ini_path.write_text(content, encoding="utf-8")

    def create_mock_package(
        self,
        name: str,
        relative_version_path: str | None,
        version_content: str | None = None,
    ):
        pkg_dir = self.repo_root / "instrumentation" / name
        pkg_dir.mkdir(parents=True, exist_ok=True)

        pyproject_content = f'[project]\nname = "{name}"\n'
        if relative_version_path:
            pyproject_content += (
                f'[tool.hatch.version]\npath = "{relative_version_path}"\n'
            )

        (pkg_dir / "pyproject.toml").write_text(
            pyproject_content, encoding="utf-8"
        )

        if relative_version_path and version_content is not None:
            version_file = pkg_dir / relative_version_path
            version_file.parent.mkdir(parents=True, exist_ok=True)
            version_file.write_text(version_content, encoding="utf-8")

    def test_run_check_happy_path(self):
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1.5b1"'
        )
        self.create_mock_package("pkg-c", None)

        from version_utils import run_check

        self.assertEqual(run_check(self.repo_root, self.ini_path), 0)

    def test_run_check_mismatched_minor(self):
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.2.0"'
        )

        from version_utils import run_check

        self.assertEqual(run_check(self.repo_root, self.ini_path), 1)

    def test_run_check_missing_version_file(self):
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package("pkg-a", "src/pkg_a/version.py", None)

        from version_utils import run_check

        self.assertEqual(run_check(self.repo_root, self.ini_path), 1)


class TestVersionUtilsBump(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temp_dir.name)
        self.ini_path = self.repo_root / "eachdist.ini"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_eachdist_ini(self, version: str):
        content = f"""[prerelease]
version={version}
"""
        self.ini_path.write_text(content, encoding="utf-8")

    def create_mock_package(
        self,
        name: str,
        relative_version_path: str | None,
        version_content: str | None = None,
    ):
        pkg_dir = self.repo_root / "instrumentation" / name
        pkg_dir.mkdir(parents=True, exist_ok=True)

        pyproject_content = f'[project]\nname = "{name}"\n'
        if relative_version_path:
            pyproject_content += (
                f'[tool.hatch.version]\npath = "{relative_version_path}"\n'
            )

        (pkg_dir / "pyproject.toml").write_text(
            pyproject_content, encoding="utf-8"
        )

        if relative_version_path and version_content is not None:
            version_file = pkg_dir / relative_version_path
            version_file.parent.mkdir(parents=True, exist_ok=True)
            version_file.write_text(version_content, encoding="utf-8")

    def get_version_file_content(
        self, name: str, relative_version_path: str
    ) -> str:
        version_file = (
            self.repo_root / "instrumentation" / name / relative_version_path
        )
        return version_file.read_text(encoding="utf-8")

    def test_bump_single_package(self):
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1b0.dev"'
        )

        from version_utils import get_repo_version
        from version_utils import main as version_utils_main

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

        # pkg-b should remain unchanged
        pkg_b_content = self.get_version_file_content(
            "pkg-b", "src/pkg_b/version.py"
        )
        self.assertIn('__version__ = "1.1b0.dev"', pkg_b_content)

        # eachdist.ini version should NOT be updated
        self.assertEqual(get_repo_version(self.ini_path), "1.1b0.dev")

    def test_bump_repo_wide(self):
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package(
            "pkg-a", "src/pkg_a/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-b", "src/pkg_b/version.py", '__version__ = "1.1b0.dev"'
        )
        self.create_mock_package(
            "pkg-c", None
        )  # Ignored non-dynamically versioned package

        from version_utils import get_repo_version
        from version_utils import main as version_utils_main

        # Bump repo-wide to next minor dev version
        ret = version_utils_main(
            argv=["bump", "--dev"], repo_root=self.repo_root
        )
        self.assertEqual(ret, 0)

        # eachdist.ini should be updated to next dev version
        self.assertEqual(get_repo_version(self.ini_path), "1.2b0.dev")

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
        self.write_eachdist_ini("1.1b0.dev")
        self.create_mock_package("pkg-a", "src/pkg_a/version.py", None)

        from version_utils import main as version_utils_main

        ret = version_utils_main(
            argv=["bump", "--package", "pkg-a", "--patch"],
            repo_root=self.repo_root,
        )
        self.assertEqual(ret, 1)


class TestBumpPinsUtilGenai(unittest.TestCase):
    UTIL = "opentelemetry-util-genai"

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_package(
        self, parent: str, name: str, version: str, deps: list[str]
    ) -> Path:
        pkg_dir = self.repo_root / parent / name
        version_rel = "src/version.py"
        deps_toml = ", ".join(f'"{d}"' for d in deps)
        (pkg_dir / "src").mkdir(parents=True, exist_ok=True)
        (pkg_dir / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\ndependencies = [{deps_toml}]\n'
            f'[tool.hatch.version]\npath = "{version_rel}"\n',
            encoding="utf-8",
        )
        (pkg_dir / version_rel).write_text(
            f'__version__ = "{version}"\n', encoding="utf-8"
        )
        return pkg_dir / "pyproject.toml"

    def setup_repo(self, version: str, deps: list[str]) -> Path:
        (self.repo_root / "eachdist.ini").write_text(
            f"[prerelease]\nversion={version}\n", encoding="utf-8"
        )
        self.write_package("util", self.UTIL, version, [])
        return self.write_package(
            "instrumentation",
            "opentelemetry-instrumentation-test",
            version,
            deps,
        )

    def bump(self, flag: str) -> None:
        from version_utils import main as version_utils_main

        self.assertEqual(
            version_utils_main(argv=["bump", flag], repo_root=self.repo_root),
            0,
        )

    def bump_package(self, package: str, flag: str) -> None:
        from version_utils import main as version_utils_main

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
