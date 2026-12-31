# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Triage agent hands off to a specialist that uses a tool."""

from agents import Agent, Runner, function_tool

MODEL = "gpt-4o-mini"


@function_tool
def get_weather(city: str) -> str:
    """Return a canned weather forecast for the requested city."""

    return f"The forecast for {city} is sunny with a high of 24C."


weather_specialist = Agent(
    name="weather_specialist",
    instructions=(
        "You answer weather questions. Always call the get_weather tool "
        "for the requested city, then summarize the result in one short "
        "sentence with a packing suggestion."
    ),
    tools=[get_weather],
    model=MODEL,
)
triage = Agent(
    name="triage",
    instructions=(
        "You are a triage agent. If the user asks about weather, "
        "hand off to weather_specialist. Otherwise answer briefly yourself."
    ),
    handoffs=[weather_specialist],
    model=MODEL,
)
Runner.run_sync(
    triage,
    "I'm visiting Barcelona this weekend. Should I pack a jacket?",
)
