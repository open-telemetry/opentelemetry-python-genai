# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile
import unittest
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(repo_root / "scripts"))

from generate_instrumentation_readme import get_pypi_badge, is_released


class TestGenerateInstrumentationReadme(unittest.TestCase):
    def test_is_released_missing_changelog(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertFalse(is_released(tmpdir, "1.4b0.dev"))

    def test_is_released_unreleased_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "CHANGELOG.md").write_text(
                "# Changelog\n\n## Unreleased\n\n- Initial skeleton\n",
                encoding="utf-8",
            )
            self.assertFalse(is_released(tmpdir, "1.4b0.dev"))

    def test_is_released_dev_with_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "CHANGELOG.md").write_text(
                "# Changelog\n\n## Version 1.4b0 (2026-12-16)\n",
                encoding="utf-8",
            )
            self.assertTrue(is_released(tmpdir, "1.5b0.dev"))

    def test_is_released_inflight_first_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "CHANGELOG.md").write_text(
                "# Changelog\n\n## Version 1.4b0 (2026-12-16)\n",
                encoding="utf-8",
            )
            self.assertFalse(is_released(tmpdir, "1.4b0"))

    def test_is_released_subsequent_or_patch_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "CHANGELOG.md").write_text(
                "# Changelog\n\n## Version 1.4b1 (2026-12-20)\n\n"
                "## Version 1.4b0 (2026-12-16)\n",
                encoding="utf-8",
            )
            self.assertTrue(is_released(tmpdir, "1.4b1"))

    def test_get_pypi_badge(self):
        self.assertEqual(
            get_pypi_badge("opentelemetry-instrumentation-genai-openai"),
            "[![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-openai"
            "?include_prereleases)]"
            "(https://pypi.org/project/opentelemetry-instrumentation-genai-openai/)",
        )
