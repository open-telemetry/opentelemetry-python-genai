# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from opentelemetry.test.weaver_live_check import LiveCheckReport

_TIMING_METRICS = (
    "gen_ai.client.inference.time_to_first_chunk",
    "gen_ai.client.inference.time_per_output_chunk",
)


def assert_service_tier(
    report: LiveCheckReport,
    *,
    request: str,
    response: str,
    timing_response: str | None = None,
) -> None:
    """Assert service tier attributes on the span and metric samples.

    Timing metrics carry the tier known when the first chunk arrived
    (``timing_response``); other metrics and the span carry ``response``.
    """
    span_tiers = {
        attr["name"]: (attr["value"], attr["type"])
        for entry in report["samples"]
        if "span" in entry
        for attr in entry["span"]["attributes"]
        if attr["name"].endswith(".service_tier")
    }
    assert span_tiers == {
        "gen_ai.request.service_tier": (request, "string"),
        "gen_ai.response.service_tier": (response, "string"),
    }, span_tiers
    for entry in report["samples"]:
        if "metric" not in entry:
            continue
        metric = entry["metric"]
        expected = (
            timing_response if metric["name"] in _TIMING_METRICS else response
        )
        for point in metric["data_points"]:
            tiers = [
                attr["value"]
                for attr in point["attributes"]
                if attr["name"] == "gen_ai.response.service_tier"
            ]
            assert tiers == ([] if expected is None else [expected]), (
                f"{metric['name']}: expected {expected!r}, saw {tiers!r}"
            )
