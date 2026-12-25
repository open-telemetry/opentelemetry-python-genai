# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import (
    assert_span_only_streaming,
)


@pytest.mark.parametrize(
    "metric_name",
    [
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    ],
)
def test_span_only_streaming_rejects_inference_timing_metrics(
    metric_name: str,
) -> None:
    report = LiveCheckReport(
        {
            "samples": [
                {
                    "span": {
                        "attributes": [
                            {"name": "gen_ai.request.stream", "value": True}
                        ]
                    }
                },
                {
                    "metric": {
                        "name": "gen_ai.client.operation.duration",
                        "data_points": [{"attributes": []}],
                    }
                },
                {"metric": {"name": metric_name}},
            ]
        }
    )
    with pytest.raises(AssertionError, match="should not emit"):
        assert_span_only_streaming(report, "streaming fetch_response")
