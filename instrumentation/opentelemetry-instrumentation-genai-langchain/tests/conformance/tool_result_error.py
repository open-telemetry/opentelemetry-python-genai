# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from langchain_core.tools import StructuredTool, ToolException


def get_forecast(location: str) -> str:
    """Get the weather forecast for a location."""
    raise ToolException(f"Forecast is not available for {location}")


forecast = StructuredTool.from_function(get_forecast, handle_tool_error=True)
forecast.invoke(
    {
        "type": "tool_call",
        "name": "get_forecast",
        "id": "call_forecast",
        "args": {"location": "Seattle"},
    }
)
