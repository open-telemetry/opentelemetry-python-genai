# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
import vcr

from opentelemetry.test_util_genai import _setup_weaver


class _Connected(OSError):
    pass


def test_download_bypasses_active_cassette(tmp_path, monkeypatch):
    def connect(self):
        raise _Connected(self.host)

    # Reaching the real connect() proves the request bypassed the cassette
    # without hitting the network.
    monkeypatch.setattr(_setup_weaver._HTTPSConnection, "connect", connect)
    with (
        vcr.use_cassette(str(tmp_path / "cassette.yaml"), record_mode="none"),
        pytest.raises(RuntimeError) as exc_info,
    ):
        _setup_weaver._download_and_extract(
            "https://example.com/registry.tar.gz",
            tmp_path / "registry",
            label="registry",
        )
    assert isinstance(exc_info.value.__cause__.reason, _Connected)
