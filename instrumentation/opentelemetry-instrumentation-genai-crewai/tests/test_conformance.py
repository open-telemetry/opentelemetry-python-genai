# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for CrewAI."""

from __future__ import annotations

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

from .conformance.agent import CrewAgentScenario, KickoffScenario
from .conformance.messages import KickoffMessagesScenario
from .conformance.tool import ToolScenario
from .conformance.workflow import FlowScenario


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(CrewAgentScenario()),
        pytest.param(KickoffScenario()),
        pytest.param(KickoffMessagesScenario()),
        pytest.param(ToolScenario()),
        pytest.param(FlowScenario()),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, weaver_live_check: WeaverLiveCheck
) -> None:
    # The scenarios use a scripted LLM, so no requests are recorded.
    run_conformance(scenario, vcr=None, weaver=weaver_live_check)
