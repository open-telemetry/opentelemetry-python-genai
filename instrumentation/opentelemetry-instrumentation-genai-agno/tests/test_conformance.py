# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for agno."""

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

from .conformance.agent import (
    AgentAsyncUsageScenario,
    AgentContinuationUsageScenario,
    AgentEventStreamScenario,
    AgentScenario,
    AgentStreamingToolScenario,
    AgentUsageScenario,
    TeamUsageScenario,
)
from .conformance.chat import (
    ChatAudioOutputScenario,
    ChatGeminiScenario,
    ChatGeminiStreamingScenario,
    ChatMultimodalScenario,
    ChatOpenAIResponsesScenario,
    ChatScenario,
    ChatStreamingScenario,
    ChatToolCallingScenario,
)
from .conformance.embedding import EmbeddingScenario
from .conformance.retrieval import RetrievalScenario
from .conformance.workflow import WorkflowScenario
from .conformance.workflow_background import WorkflowBackgroundScenario
from .conformance.workflow_streaming import WorkflowStreamingScenario


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(AgentScenario()),
        pytest.param(AgentUsageScenario()),
        pytest.param(AgentEventStreamScenario()),
        pytest.param(AgentAsyncUsageScenario()),
        pytest.param(AgentContinuationUsageScenario()),
        pytest.param(TeamUsageScenario()),
        pytest.param(AgentStreamingToolScenario()),
        pytest.param(ChatScenario()),
        pytest.param(ChatOpenAIResponsesScenario()),
        pytest.param(ChatGeminiScenario()),
        pytest.param(ChatGeminiStreamingScenario()),
        pytest.param(ChatStreamingScenario()),
        pytest.param(ChatToolCallingScenario()),
        pytest.param(ChatMultimodalScenario()),
        pytest.param(ChatAudioOutputScenario()),
        pytest.param(EmbeddingScenario()),
        pytest.param(RetrievalScenario()),
        pytest.param(WorkflowScenario()),
        pytest.param(WorkflowStreamingScenario()),
        pytest.param(WorkflowBackgroundScenario()),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, vcr: Any, weaver_live_check: WeaverLiveCheck
) -> None:
    run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)
