# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance test scenarios for Portkey AI."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.test.weaver_live_check import LiveCheckReport


def assert_service_tier(
    report: LiveCheckReport, request_tier: str, response_tier: str
) -> None:
    span_attrs = {
        attr["name"]: attr["value"]
        for entry in report["samples"]
        if "span" in entry
        for attr in entry["span"]["attributes"]
    }
    assert span_attrs["gen_ai.request.service_tier"] == request_tier
    assert span_attrs["gen_ai.response.service_tier"] == response_tier
    points = [
        point
        for entry in report["samples"]
        if "metric" in entry
        for point in entry["metric"]["data_points"]
    ]
    assert points
    for point in points:
        attrs = {attr["name"]: attr["value"] for attr in point["attributes"]}
        assert attrs["gen_ai.response.service_tier"] == response_tier
