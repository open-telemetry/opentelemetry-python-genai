# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from langchain_core.callbacks.manager import trace_as_chain_group
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

stream = "--stream" in sys.argv
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.1,
    max_tokens=100,
    top_p=0.9,
    frequency_penalty=0.5,
    presence_penalty=0.5,
    stop_sequences=["\n", "Human:", "AI:"],
    seed=100,
    service_tier="auto",
    stream_usage=stream,
)
messages = [
    SystemMessage(content="You are a helpful assistant!"),
    HumanMessage(content="What is the capital of France?"),
]
if stream:
    template = ChatPromptTemplate(
        messages, name="capital_chat", metadata={"prompt_version": "v1"}
    )
    with trace_as_chain_group("chat") as callbacks:
        config = {"callbacks": callbacks}
        value = template.invoke({}, config)
        list(llm.stream(value, config))
else:
    llm.invoke(messages)
