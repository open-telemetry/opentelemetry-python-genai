# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from openai import OpenAI

with OpenAI().responses.stream(
    response_id="resp_048385de343c399f006a2e1ac3c6e881a0b3e7d86be0a3aa51",
) as stream:
    stream.until_done()
