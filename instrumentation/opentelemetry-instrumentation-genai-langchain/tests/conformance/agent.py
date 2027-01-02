# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from argparse import ArgumentParser
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


def create_agent_with_filtered_tools(
    model: BaseChatModel, visible_tools: list[BaseTool]
) -> Runnable:
    """Keep a custom tool and a tool without a JSON schema local to the agent."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        ModelRequest,
        ModelResponse,
        wrap_model_call,
    )
    from langchain_openai import custom_tool

    @custom_tool
    def buy(item: str) -> str:
        """Buy an item."""
        return item

    @tool
    def run(callback: Callable[[], str]) -> str:
        """Run a callback."""
        return callback()

    @wrap_model_call
    def filter_tools(
        request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(request.override(tools=visible_tools))

    return create_agent(
        model, [*visible_tools, buy, run], middleware=[filter_tools]
    )


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name", nargs="?")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--react", action="store_true")
    args = parser.parse_args()

    model = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.1,
        max_tokens=100,
        top_p=0.9,
        seed=100,
    )
    metadata = {"session_id": "test-session-conformance"}
    if args.name:
        metadata["agent_name"] = args.name

    factory = (
        create_react_agent if args.react else create_agent_with_filtered_tools
    )
    agent = factory(model, [multiply, add]).with_config({"metadata": metadata})
    inputs = {"messages": [HumanMessage(content="What is (3 * 4) + 7?")]}
    if args.stream:
        list(agent.stream(inputs))
    else:
        agent.invoke(inputs)
