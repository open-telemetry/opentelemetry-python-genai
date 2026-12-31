# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: one QwenPaw turn traced as ``invoke_agent``.

This package emits exactly one semconv operation — ``invoke_agent`` for
each runner (1.x) or runtime (2.x) turn. QwenPaw delegates model (LLM) and
tool execution to AgentScope, so no ``chat`` or ``execute_tool`` spans are
produced by this package and no scenario covers them — those operations
belong to the AgentScope instrumentation. A registered slash command drives the
real 2.x runtime; the 1.x command path uses a canned reply. Neither requires
HTTP or a cassette.
"""

from __future__ import annotations

import asyncio
import importlib
import pathlib
import sys
from importlib.metadata import version
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tests.harness import (
    fake_run_command_path,
    make_request,
    make_runtime,
    patched_command_path,
    runtime_request,
    user_command_msgs,
)


async def _drive_one_turn(runner_module: Any) -> None:
    runner = runner_module.AgentRunner(agent_id="conformance-agent")
    async for _ in runner.query_handler(
        user_command_msgs(), make_request(session_id="sess-conformance")
    ):
        pass


async def _drive_runtime() -> None:
    runtime = make_runtime("Conformance reply.")
    async for _ in runtime.run(runtime_request(session_id="sess-conformance")):
        pass


if int(version("qwenpaw").split(".")[0]) >= 2:
    asyncio.run(_drive_runtime())
else:
    runner_module = importlib.import_module("qwenpaw.app.runner.runner")
    with patched_command_path(
        runner_module, fake_run_command_path("Conformance reply.")
    ):
        asyncio.run(_drive_one_turn(runner_module))
