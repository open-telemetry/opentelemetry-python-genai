# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from langchain_core.callbacks.manager import trace_as_chain_group
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAI


def completion_llm(*, max_retries: int = 2) -> OpenAI:
    """Build the OpenAI completion LLM whose requests the cassettes record."""
    return OpenAI(
        model="gpt-3.5-turbo-instruct",
        temperature=0.1,
        max_tokens=20,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.5,
        seed=100,
        # Older langchain-openai always sends logit_bias; setting it keeps the
        # request body the same across versions.
        logit_bias={},
        max_retries=max_retries,
    )


if __name__ == "__main__":
    llm = completion_llm()
    prompt = "What is the capital of France?"
    if "--stream" in sys.argv:
        template = PromptTemplate.from_template(
            prompt, name="capital_text", metadata={"prompt_version": "v2"}
        )
        with trace_as_chain_group("completion") as callbacks:
            config = {"callbacks": callbacks}
            value = template.invoke({}, config)
            list(llm.stream(value, config))
    else:
        llm.invoke(prompt)
