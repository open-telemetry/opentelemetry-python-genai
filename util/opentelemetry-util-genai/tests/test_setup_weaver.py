# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import http.client

import pytest
import vcr

from opentelemetry.test_util_genai import _setup_weaver
from opentelemetry.test_util_genai.fixtures import VCR_IGNORED_HOSTS


class _Connected(Exception):
    pass


def test_registry_download_bypasses_active_cassette(tmp_path, monkeypatch):
    def connect(self):
        raise _Connected(self.host)

    # Reaching the real connect() proves the request bypassed the cassette
    # without hitting the network.
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", connect)
    with (
        vcr.VCR(ignore_hosts=VCR_IGNORED_HOSTS).use_cassette(
            str(tmp_path / "cassette.yaml"), record_mode="none"
        ),
        pytest.raises(_Connected),
    ):
        _setup_weaver._download_and_extract(
            "https://github.com/open-telemetry/registry.tar.gz",
            tmp_path / "registry",
            label="registry",
        )
