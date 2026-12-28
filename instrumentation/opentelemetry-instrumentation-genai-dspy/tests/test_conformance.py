# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for DSPy."""

from __future__ import annotations

from typing import Any

import pytest

# Skip collection when weaver_live_check or OTLP exporters aren't installed
# (non-conformance envs).
pytest.importorskip("opentelemetry.test.weaver_live_check")
pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc")

from opentelemetry.test.weaver_live_check import WeaverLiveCheck
from opentelemetry.test_util_genai.conformance import (
    Scenario,
    run_conformance,
)

from .conformance.embedder import EmbedderScenario, HostedEmbedderScenario
from .conformance.lm import (
    LMResponsesScenario,
    LMScenario,
    LMStreamingScenario,
)
from .conformance.react import ReActScenario
from .conformance.react_v2 import ReActV2Scenario
from .conformance.retrieve import (
    ColBERTv2Scenario,
    EmbeddingsRetrievalScenario,
    RetrieveScenario,
)
from .conformance.tool import ToolScenario


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(EmbedderScenario()),
        pytest.param(HostedEmbedderScenario()),
        pytest.param(LMScenario()),
        pytest.param(LMResponsesScenario()),
        pytest.param(LMStreamingScenario()),
        pytest.param(ReActScenario()),
        pytest.param(ReActV2Scenario()),
        pytest.param(RetrieveScenario()),
        pytest.param(ColBERTv2Scenario()),
        pytest.param(EmbeddingsRetrievalScenario()),
        pytest.param(ToolScenario()),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, vcr: Any, weaver_live_check: WeaverLiveCheck
) -> None:
    run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)
