# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI
from pydantic import BaseModel


class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


OpenAI().chat.completions.parse(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": "Extract the event information from: Team Meeting on 2024-01-15 with Alice and Bob",
        }
    ],
    response_format=CalendarEvent,
)
