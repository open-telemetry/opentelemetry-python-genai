# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os

from crewai import Agent, Crew, Task
from crewai.tools import tool


@tool("add")
def add(left: int, right: int) -> int:
    """Add two integers."""
    return left + right


def main():
    agent = Agent(
        role="Calculator",
        goal="Answer arithmetic questions",
        backstory="You answer arithmetic questions using your tools.",
        llm=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        tools=[add],
    )
    task = Task(
        description="What is 17 + 25?",
        expected_output="The sum as a number.",
        agent=agent,
    )
    print(Crew(agents=[agent], tasks=[task]).kickoff())
    print(agent.kickoff("What is 3 + 4?").raw)


if __name__ == "__main__":
    main()
