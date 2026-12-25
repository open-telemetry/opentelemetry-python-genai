# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI
from pydantic import BaseModel


class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


OpenAI().responses.parse(
    model="gpt-4o-mini",
    instructions="You are a helpful assistant.",
    input="Say this is a test",
    text_format=CalendarEvent,
    stream=False,
)
