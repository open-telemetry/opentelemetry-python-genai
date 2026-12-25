# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for google-genai.

Each scenario runs the instrumentation against a recorded API call and
validates the emitted telemetry against the GenAI semantic conventions via
Weaver live-check.
"""

from __future__ import annotations

from typing import Any

import pytest

# Skip collection when weaver_live_check isn't installed (non-conformance envs).
pytest.importorskip("opentelemetry.test.weaver_live_check")

from opentelemetry.test.weaver_live_check import (
    LiveCheckReport,
    WeaverLiveCheck,
)
from opentelemetry.test_util_genai.conformance import (
    Scenario,
    assert_span_only_streaming,
    run_conformance,
)

from .conformance.continuation import (
    ContinuationScenario,
    ContinuationStreamingScenario,
)
from .conformance.embedding import EmbeddingScenario
from .conformance.fetch_response import (
    FetchResponseScenario,
    FetchResponseStreamingScenario,
)
from .conformance.generate_content import GenerateContentScenario
from .conformance.inference import InferenceScenario
from .conformance.interactions_agent import InteractionsAgentStreamingScenario
from .conformance.interactions_media_input import (
    InteractionsMediaInputScenario,
)
from .conformance.interactions_tool_calling import (
    InteractionsToolCallingScenario,
)
from .conformance.server_tool_calling import (
    GenerateContentServerToolCallingScenario,
    InteractionsServerToolCallingScenario,
)
from .conformance.tool_calling import (
    ToolCallingScenario,
    ToolCallingStreamingScenario,
)


@pytest.mark.parametrize(
    "scenario",
    [
        InferenceScenario(),
        InteractionsAgentStreamingScenario(),
        InteractionsMediaInputScenario(),
        InteractionsToolCallingScenario(),
        EmbeddingScenario(),
        GenerateContentScenario(),
        ToolCallingScenario(),
        ToolCallingStreamingScenario(),
        FetchResponseScenario(),
        FetchResponseStreamingScenario(),
        GenerateContentServerToolCallingScenario(),
        InteractionsServerToolCallingScenario(),
        ContinuationScenario(),
        ContinuationStreamingScenario(),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, vcr: Any, weaver_live_check: WeaverLiveCheck
) -> None:
    run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)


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
