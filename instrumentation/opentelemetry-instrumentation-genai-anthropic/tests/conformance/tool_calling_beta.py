# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Conformance scenario: Anthropic beta chat with a tool call and its result."""

from .tool_calling import ToolCallingScenario


class ToolCallingBetaScenario(ToolCallingScenario):
    cassette = "tool_calling_beta_conformance.yaml"
    beta = True
