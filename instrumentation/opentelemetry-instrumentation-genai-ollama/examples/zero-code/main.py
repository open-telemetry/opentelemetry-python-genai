# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Protocol, cast

import ollama


class _ChatClient(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
    ) -> ollama.ChatResponse: ...


def main():
    response = cast(_ChatClient, ollama).chat(
        model=os.getenv("CHAT_MODEL", "qwen2.5:0.5b"),
        messages=[
            {
                "role": "user",
                "content": "Write a short poem on OpenTelemetry.",
            },
        ],
    )
    print(response.message.content)


if __name__ == "__main__":
    main()
