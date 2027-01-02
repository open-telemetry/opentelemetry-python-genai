# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class Capital(BaseModel):
    capital: str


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
if "--schema" in sys.argv:
    llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(
        Capital, method="json_schema"
    )
elif "--responses" in sys.argv:
    llm = ChatOpenAI(model="gpt-4o-mini", use_responses_api=True).bind(
        response_format={"type": "json_object"},
        extra_body={"text": {"format": {"type": "text"}}},
    )
elif "--json" in sys.argv:
    llm = llm.bind(response_format={"type": "json_object"})
    messages = [
        HumanMessage(content="Return the capital of France as a JSON object.")
    ]

if stream:
    list(llm.stream(messages))
else:
    llm.invoke(messages)
