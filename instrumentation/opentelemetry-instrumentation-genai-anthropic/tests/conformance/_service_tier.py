# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from opentelemetry.test.weaver_live_check import LiveCheckReport

REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"
RESPONSE_SERVICE_TIER = "gen_ai.response.service_tier"


def assert_service_tier(
    report: LiveCheckReport, *, request: str, response: str
) -> None:
    """Assert the exact service tiers on the span and the response tier on
    every metric data point."""
    (span,) = [entry["span"] for entry in report["samples"] if "span" in entry]
    span_attrs = {attr["name"]: attr["value"] for attr in span["attributes"]}
    assert span_attrs.get(REQUEST_SERVICE_TIER) == request
    assert span_attrs.get(RESPONSE_SERVICE_TIER) == response

    metrics = [
        entry["metric"] for entry in report["samples"] if "metric" in entry
    ]
    assert metrics
    for metric in metrics:
        assert metric["data_points"]
        for point in metric["data_points"]:
            point_attrs = {
                attr["name"]: attr["value"] for attr in point["attributes"]
            }
            assert point_attrs.get(RESPONSE_SERVICE_TIER) == response, metric[
                "name"
            ]
            assert REQUEST_SERVICE_TIER not in point_attrs, metric["name"]
