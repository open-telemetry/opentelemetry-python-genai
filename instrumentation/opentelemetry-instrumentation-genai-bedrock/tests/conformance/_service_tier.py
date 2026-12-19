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
    request: str | None,
    response: str,
    timing_response: str | None = None,
) -> None:
    """Assert service tiers on the chat span and inference metrics.

    ``timing_response`` is the tier expected on streaming timing metrics, or
    ``None`` when they must not carry one.
    """
    (span_attrs,) = [
        {attr["name"]: attr["value"] for attr in entry["span"]["attributes"]}
        for entry in report["samples"]
        if "span" in entry
    ]
    assert span_attrs.get("gen_ai.request.service_tier") == request
    assert span_attrs["gen_ai.response.service_tier"] == response

    for entry in report["samples"]:
        if "metric" not in entry:
            continue
        name = entry["metric"]["name"]
        expected = timing_response if name in _TIMING_METRICS else response
        assert entry["metric"]["data_points"], name
        for point in entry["metric"]["data_points"]:
            attrs = {
                attr["name"]: attr["value"] for attr in point["attributes"]
            }
            assert "gen_ai.request.service_tier" not in attrs, name
            assert attrs.get("gen_ai.response.service_tier") == expected, name
