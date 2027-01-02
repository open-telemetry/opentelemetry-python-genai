# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    research: str


llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.1,
    max_tokens=200,
    seed=42,
)


def researcher(state: GraphState) -> dict:
    response = llm.invoke(
        [
            SystemMessage(
                content="You are a research assistant. Provide 2-3 factual sentences."
            ),
            HumanMessage(content=state["messages"][-1].content),
        ]
    )
    return {
        "research": response.content,
        "messages": [response],
    }


def summariser(state: GraphState) -> dict:
    prompt = ChatPromptTemplate(
        [
            SystemMessage(
                content="You are an expert summariser. Condense the text below into one clear sentence."
            ),
            ("human", "{research}"),
        ],
        name="summary",
        metadata={"prompt_version": "v1"},
    )
    response = (prompt | llm).invoke({"research": state["research"]})
    return {"messages": [response]}


builder = StateGraph(GraphState)
builder.add_node("researcher", researcher)
builder.add_node("summariser", summariser)
builder.add_edge(START, "researcher")
builder.add_edge("researcher", "summariser")
builder.add_edge("summariser", END)
graph = builder.compile()
graph.invoke(
    {
        "messages": [HumanMessage(content="What is the capital of France?")],
        "research": "",
    }
)
