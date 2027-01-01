# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

_REAL_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAARklEQVR42u3X"
    "QQ0AIAwAsSnZG4lInJxJwMRICGlyAvq9yF1PFUBAQEBAQBdAXWskICAgICAg"
    "ICAgICAgIOcKBAQEBPQd6ACUHHNEU5qggAAAAABJRU5ErkJggg=="
)

# An Anthropic Files API image reference. Pinned to the recorded cassette.
_ANTHROPIC_FILE_ID = "file_01Y2U724wHRo2D9zsfYpvQhK"

variant = sys.argv[1]
prompt = "What is in this image?"
data_url = f"data:image/png;base64,{_REAL_PNG_B64}"

if variant in ("anthropic", "anthropic_file"):
    anthropic = ChatAnthropic(
        model="claude-sonnet-5-5",
        max_tokens=1024,
        default_headers={"anthropic-beta": "files-api-2025-04-14"},
    )
    source = (
        {"type": "file", "file_id": _ANTHROPIC_FILE_ID}
        if variant == "anthropic_file"
        else {
            "type": "base64",
            "media_type": "image/png",
            "data": _REAL_PNG_B64,
        }
    )
    anthropic.invoke(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image", "source": source},
                ]
            )
        ]
    )
else:
    responses = variant == "openai_responses"
    openai = ChatOpenAI(
        model="gpt-4o",
        temperature=0.1,
        max_tokens=100,
        use_responses_api=responses,
        include_response_headers=responses,
    )
    image = {
        "openai": {"type": "image_url", "image_url": {"url": data_url}},
        "openai_standard": {
            "type": "image",
            "base64": _REAL_PNG_B64,
            "mime_type": "image/png",
        },
        "openai_responses": {"type": "input_image", "image_url": data_url},
    }[variant]
    openai.invoke(
        [
            HumanMessage(
                content=[
                    {
                        "type": "input_text" if responses else "text",
                        "text": prompt,
                    },
                    image,
                ]
            )
        ]
    )
