# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance tests for bedrock."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("opentelemetry.test.weaver_live_check")
pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc")

from opentelemetry.test.weaver_live_check import WeaverLiveCheck
from opentelemetry.test_util_genai.conformance import (
    Scenario,
    run_conformance,
)

from .conformance.embedding import EmbeddingScenario
from .conformance.embedding_file_body import EmbeddingFileBodyScenario
from .conformance.inference import InferenceScenario
from .conformance.inference_streaming import InferenceStreamingScenario
from .conformance.invoke_agent import (
    InvokeAgentScenario,
    InvokeAgentTraceScenario,
)
from .conformance.invoke_inline_agent import InvokeInlineAgentScenario
from .conformance.invoke_model import InvokeModelScenario
from .conformance.invoke_model_file_body import InvokeModelFileBodyScenario
from .conformance.invoke_model_streaming import InvokeModelStreamingScenario
from .conformance.invoke_model_streaming_file_body import (
    InvokeModelStreamingFileBodyScenario,
)
from .conformance.retrieve import RetrieveScenario
from .conformance.retrieve_and_generate import RetrieveAndGenerateScenario
from .conformance.retrieve_and_generate_streaming import (
    RetrieveAndGenerateStreamingScenario,
)
from .conformance.tool_calling import ToolCallingScenario


@pytest.mark.parametrize(
    "scenario",
    [
        InferenceScenario(),
        InferenceStreamingScenario(),
        ToolCallingScenario(),
        InvokeModelScenario(),
        InvokeModelFileBodyScenario(),
        InvokeModelStreamingScenario(),
        InvokeModelStreamingFileBodyScenario(),
        EmbeddingScenario(),
        EmbeddingFileBodyScenario(),
        InvokeAgentScenario(),
        InvokeAgentTraceScenario(),
        InvokeInlineAgentScenario(),
        RetrieveScenario(),
        RetrieveAndGenerateScenario(),
        RetrieveAndGenerateStreamingScenario(),
    ],
    ids=lambda s: type(s).__name__,
)
def test_conformance(
    scenario: Scenario, vcr: Any, weaver_live_check: WeaverLiveCheck
) -> None:
    run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)
