# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

client = OpenAI()
prompt = {"role": "user", "content": "Use run_sql to select 42."}
first = client.chat.completions.create(
    model="gpt-5",
    messages=[prompt],
    tools=[{"type": "custom", "custom": {"name": "run_sql"}}],
)
assistant = first.choices[0].message
(call,) = assistant.tool_calls or []
client.chat.completions.create(
    model="gpt-5",
    messages=[
        prompt,
        assistant.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": "42"},
    ],
)
