# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


model = ChatOpenAI(
    model="gpt-3.5-turbo", temperature=0.1, max_tokens=100, top_p=0.9, seed=100
)
metadata = {"session_id": "test-session-conformance"}
if len(sys.argv) > 1:
    metadata["agent_name"] = sys.argv[1]

agent = create_agent(model, tools=[multiply, add]).with_config(
    {"metadata": metadata}
)
agent.invoke({"messages": [HumanMessage(content="What is (3 * 4) + 7?")]})
