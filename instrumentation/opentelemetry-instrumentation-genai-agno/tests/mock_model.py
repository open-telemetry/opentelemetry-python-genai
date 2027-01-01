# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared model doubles for Agno tests."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from agno.models.base import Model


class MockModel(Model):
    """Dummy model implementation for testing without provider dependencies."""

    def _parse_provider_response(self, *args: Any, **kwargs: Any) -> Any:
        pass

    def _parse_provider_response_delta(self, *args: Any, **kwargs: Any) -> Any:
        pass

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        pass

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        pass

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        pass

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        pass


def message_metrics_cls() -> Any:
    """The agno class that carries one model response's token counts."""
    try:
        from agno.metrics import MessageMetrics
    except ImportError:  # agno < 3.0
        from agno.models.metrics import Metrics as MessageMetrics

    return MessageMetrics


class ScriptedModel(Model):
    """A provider-shaped model that answers with responses the test wrote.

    Unlike patching ``Model.response``, this keeps agno's own machinery in the
    path: metrics accumulate into the run, tool calls are dispatched, and a run
    paused on an external tool really is resumed by ``continue_run``. A test
    built on it exercises the lifecycle instead of a hand-built result object.
    """

    def __init__(
        self,
        responses: Iterable[Any],
        *,
        provider: str = "Anthropic",
        model_id: str = "claude-sonnet",
        base_url: str | None = None,
    ) -> None:
        super().__init__(id=model_id, name=model_id, provider=provider)
        self.responses = list(responses)
        if base_url is not None:
            self.base_url = base_url

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self.responses.pop(0)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        return self.responses.pop(0)

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        yield self.responses.pop(0)

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        yield self.responses.pop(0)

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> Any:
        return response

    def _parse_provider_response_delta(self, response: Any) -> Any:
        return response
