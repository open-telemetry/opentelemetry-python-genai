# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for langchain."""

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

from .conformance.agent import AgentScenario, NamedAgentScenario
from .conformance.inference import (
    InferenceCustomPortScenario,
    InferenceScenario,
)
from .conformance.inference_streaming import InferenceStreamingScenario
from .conformance.multimodal import (
    AnthropicFileRefMultimodalScenario,
    AnthropicMultimodalScenario,
    OpenAIMultimodalScenario,
    OpenAIResponsesInputImageScenario,
    OpenAIStandardBlockMultimodalScenario,
)
from .conformance.retrieval import RetrievalScenario
from .conformance.text_completion import TextCompletionScenario
from .conformance.text_completion_streaming import (
    TextCompletionStreamingScenario,
)
from .conformance.tool_calling import (
    ToolCallingScenario,
    ToolResultErrorScenario,
)
from .conformance.workflow import WorkflowScenario


@pytest.mark.parametrize(
    "scenario",
    [
        InferenceScenario(),
        InferenceCustomPortScenario(),
        InferenceStreamingScenario(),
        TextCompletionScenario(),
        TextCompletionStreamingScenario(),
        OpenAIMultimodalScenario(),
        OpenAIStandardBlockMultimodalScenario(),
        OpenAIResponsesInputImageScenario(),
        AnthropicMultimodalScenario(),
        AnthropicFileRefMultimodalScenario(),
        AgentScenario(),
        NamedAgentScenario(),
        ToolCallingScenario(),
        ToolResultErrorScenario(),
        WorkflowScenario(),
        RetrievalScenario(),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, vcr: Any, weaver_live_check: WeaverLiveCheck
) -> None:
    run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)
