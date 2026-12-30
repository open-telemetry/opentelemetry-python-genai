# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: a tool-calling qwen-agent Assistant run."""

from __future__ import annotations

import json
from typing import Any

from qwen_agent.agents import Assistant
from qwen_agent.tools.base import BaseTool, register_tool


@register_tool("get_current_weather_test", allow_overwrite=True)
class _GetCurrentWeatherTool(BaseTool):
    description = "Get the current weather for a given city."
    parameters = [
        {
            "name": "city",
            "type": "string",
            "description": "The city name to get weather for.",
            "required": True,
        }
    ]

    def call(self, params: Any, **kwargs: Any) -> str:
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except ValueError:
                params = {"city": params}
        city = (
            params.get("city", "unknown")
            if isinstance(params, dict)
            else "unknown"
        )
        return f"The weather in {city} is sunny and 22 degrees Celsius."


bot = Assistant(
    llm={"model": "qwen-max", "model_type": "qwen_dashscope"},
    name="WeatherAgent",
    function_list=["get_current_weather_test"],
)
list(
    bot.run(
        [
            {
                "role": "user",
                "content": "What is the weather in Beijing right now?",
            }
        ]
    )
)
