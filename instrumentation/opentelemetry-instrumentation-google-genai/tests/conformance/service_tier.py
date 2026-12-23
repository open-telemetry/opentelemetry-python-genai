# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from opentelemetry.test.weaver_live_check import LiveCheckReport


def assert_service_tier_recorded(report: LiveCheckReport) -> None:
    names = {
        attr["name"]
        for entry in report["samples"]
        if "span" in entry
        for attr in entry["span"]["attributes"]
    }
    assert {
        "gen_ai.request.service_tier",
        "gen_ai.response.service_tier",
    } <= names
