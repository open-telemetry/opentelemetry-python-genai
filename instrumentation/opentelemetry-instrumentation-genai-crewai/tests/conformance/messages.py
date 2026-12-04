# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario for every ``kickoff`` message form CrewAI accepts."""

from __future__ import annotations

import base64
import json
from typing import Any, cast

from opentelemetry.instrumentation.genai.crewai import CrewAIInstrumentor
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.test.weaver_live_check import LiveCheckReport
from opentelemetry.test_util_genai.conformance import Scenario
from opentelemetry.test_util_genai.instrumentor import instrument

from crewai import Agent

from ..scripted import ScriptedLLM

_DATA = base64.b64encode(b"conformance").decode()

MESSAGES: list[dict[str, Any]] = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe these."},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/cat.png"},
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_DATA}"},
            },
            {
                "type": "input_audio",
                "input_audio": {"data": _DATA, "format": "wav"},
            },
            {"type": "file", "file": {"file_id": "file-123"}},
            {
                "type": "file",
                "file": {"file_data": f"data:application/pdf;base64,{_DATA}"},
            },
        ],
    },
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_add_1",
                "type": "function",
                "function": {
                    "name": "add",
                    "arguments": json.dumps({"left": 2, "right": 3}),
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_add_1", "content": "5"},
]

EXPECTED_PARTS = {
    ("text", None),
    ("uri", "image"),
    ("blob", "image"),
    ("blob", "audio"),
    ("file", "document"),
    ("blob", "document"),
    ("tool_call", None),
    ("tool_call_response", None),
}


def _attr(span: dict[str, Any], name: str) -> Any:
    for entry in span["attributes"]:
        if entry["name"] == name:
            return entry["value"]
    return None


class KickoffMessagesScenario(Scenario):
    """``Agent.kickoff`` with media, file, tool-call and tool-result messages."""

    expected_spans = {"invoke_agent": 1}
    expected_metrics = ("gen_ai.invoke_agent.duration",)

    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None:
        with instrument(
            CrewAIInstrumentor(),
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
            content_capture="SPAN_ONLY",
        ):
            Agent(
                role="Describer",
                goal="Describe attachments",
                backstory="You describe attachments.",
                llm=ScriptedLLM(responses=["Two images, audio and files."]),
            ).kickoff(MESSAGES)  # type: ignore[arg-type]

    def validate(self, report: LiveCheckReport) -> None:
        super().validate(report)
        samples = cast("list[dict[str, Any]]", report["samples"])
        messages = [
            message
            for entry in samples
            if "span" in entry
            for message in cast(
                "list[dict[str, Any]]",
                _attr(entry["span"], "gen_ai.input.messages") or [],
            )
        ]
        parts = {
            (str(part["type"]), part.get("modality"))
            for message in messages
            for part in cast("list[dict[str, Any]]", message["parts"])
        }
        missing = EXPECTED_PARTS - parts
        assert not missing, f"input parts {missing} were dropped; saw {parts}"
