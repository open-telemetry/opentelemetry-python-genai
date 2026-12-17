# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``gen_ai.agent.invocation.root`` and its shared Context API."""

from __future__ import annotations

import unittest

from opentelemetry.context import (
    Context,
    attach,
    create_key,
    detach,
    get_value,
    set_value,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_OFF,
    Decision,
    SamplingResult,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.test.test_base import TestBase
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.invocation import (
    has_active_agent_invocation,
    with_active_agent_invocation,
)

_ROOT_ATTR = "gen_ai.agent.invocation.root"


class TestAgentInvocationContextAPI(unittest.TestCase):
    def test_has_active_returns_false_by_default(self) -> None:
        self.assertIs(has_active_agent_invocation(), False)
        self.assertIs(has_active_agent_invocation(Context()), False)

    def test_with_active_preserves_values_without_mutating_input(self) -> None:
        other_key = create_key("test.other")
        base = set_value(other_key, "preserved", context=Context())

        marked = with_active_agent_invocation(base)

        self.assertIs(has_active_agent_invocation(base), False)
        self.assertIs(has_active_agent_invocation(marked), True)
        self.assertEqual(get_value(other_key, context=marked), "preserved")
        self.assertIs(has_active_agent_invocation(), False)

    def test_with_active_defaults_to_current_context_and_detach_restores(
        self,
    ) -> None:
        other_key = create_key("test.ambient")
        base_token = attach(set_value(other_key, "value"))
        try:
            active_token = attach(with_active_agent_invocation())
            try:
                self.assertIs(has_active_agent_invocation(), True)
                self.assertEqual(get_value(other_key), "value")
            finally:
                detach(active_token)
            self.assertIs(has_active_agent_invocation(), False)
            self.assertEqual(get_value(other_key), "value")
        finally:
            detach(base_token)

    def test_has_active_with_explicit_context_ignores_current(self) -> None:
        token = attach(with_active_agent_invocation())
        try:
            self.assertIs(has_active_agent_invocation(), True)
            self.assertIs(has_active_agent_invocation(Context()), False)
        finally:
            detach(token)


class TestAgentInvocationRoot(TestBase):
    def _make_handler(
        self, tracer_provider: TracerProvider | None = None
    ) -> TelemetryHandler:
        return TelemetryHandler(
            tracer_provider=tracer_provider or self.tracer_provider,
            meter_provider=self.meter_provider,
        )

    def _spans_by_name(self):
        return {span.name: span for span in self.get_finished_spans()}

    def _metrics_by_name(self):
        metrics_by_name = {}
        for metric in self.get_sorted_metrics() or []:
            points = metric.data.data_points or []
            metrics_by_name.setdefault(metric.name, []).extend(points)
        return metrics_by_name

    def test_top_level_local_agent_sets_root_on_span_and_duration_only(
        self,
    ) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(
            agent_name="triage", request_model="gpt-4o"
        ) as inv:
            inv.inference_calls = 2
            inv.tool_calls = 1

        span = self._spans_by_name()["invoke_agent triage"]
        self.assertIs(span.attributes[_ROOT_ATTR], True)

        metrics = self._metrics_by_name()
        duration_point = metrics["gen_ai.invoke_agent.duration"][0]
        self.assertIs(duration_point.attributes[_ROOT_ATTR], True)
        self.assertNotIn(
            _ROOT_ATTR,
            metrics["gen_ai.invoke_agent.inference_calls"][0].attributes,
        )
        self.assertNotIn(
            _ROOT_ATTR, metrics["gen_ai.invoke_agent.tool_calls"][0].attributes
        )

    def test_root_available_to_sampler_with_unmodified_parent_context(
        self,
    ) -> None:
        observed: list[tuple[str, dict[str, object], bool]] = []

        class RecordingSampler:  # pylint: disable=no-self-use
            def should_sample(
                self,
                parent_context,
                trace_id,
                name,
                kind=None,
                attributes=None,
                links=None,
            ):
                observed.append(
                    (
                        name,
                        dict(attributes or {}),
                        has_active_agent_invocation(parent_context),
                    )
                )
                return SamplingResult(Decision.RECORD_AND_SAMPLE, attributes)

            def get_description(self) -> str:
                return "RecordingSampler"

        exporter = InMemorySpanExporter()
        provider = TracerProvider(sampler=RecordingSampler())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        handler = TelemetryHandler(tracer_provider=provider)

        with handler.invoke_local_agent(agent_name="outer"):
            with handler.invoke_local_agent(agent_name="inner"):
                pass

        with handler.workflow(name="wf"):
            with handler.invoke_local_agent(agent_name="wf_child"):
                pass

        by_name = {
            name: (attrs, parent_active)
            for name, attrs, parent_active in observed
        }

        outer_attrs, outer_parent_active = by_name["invoke_agent outer"]
        self.assertIs(outer_parent_active, False)
        self.assertIs(outer_attrs[_ROOT_ATTR], True)

        inner_attrs, inner_parent_active = by_name["invoke_agent inner"]
        self.assertIs(inner_parent_active, True)
        self.assertNotIn(_ROOT_ATTR, inner_attrs)

        wf_attrs, wf_parent_active = by_name["invoke_workflow wf"]
        self.assertIs(wf_parent_active, False)
        self.assertIs(wf_attrs[_ROOT_ATTR], True)

        wf_child_attrs, wf_child_parent_active = by_name[
            "invoke_agent wf_child"
        ]
        self.assertIs(wf_child_parent_active, True)
        self.assertNotIn(_ROOT_ATTR, wf_child_attrs)

    def test_nested_local_agents_omit_root_across_multiple_levels(
        self,
    ) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(agent_name="outer"):
            with handler.invoke_local_agent(agent_name="middle"):
                with handler.invoke_local_agent(agent_name="inner"):
                    pass

        spans = self._spans_by_name()
        self.assertIs(spans["invoke_agent outer"].attributes[_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent middle"].attributes)
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent inner"].attributes)

        points = {
            p.attributes[GenAI.GEN_AI_AGENT_NAME]: p.attributes
            for p in self._metrics_by_name()["gen_ai.invoke_agent.duration"]
        }
        self.assertIs(points["outer"][_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, points["middle"])
        self.assertNotIn(_ROOT_ATTR, points["inner"])

    def test_nested_through_intermediate_tool_span_omits_root(self) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(agent_name="outer"):
            with handler.tool("delegate"):
                with handler.invoke_local_agent(agent_name="sub_agent"):
                    pass

        spans = self._spans_by_name()
        self.assertIs(spans["invoke_agent outer"].attributes[_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, spans["execute_tool delegate"].attributes)
        self.assertNotIn(
            _ROOT_ATTR, spans["invoke_agent sub_agent"].attributes
        )

    def test_explicit_context_with_attach_to_context_false(self) -> None:
        handler = self._make_handler()
        outer = handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        )
        self.assertIs(has_active_agent_invocation(), False)
        self.assertIs(has_active_agent_invocation(outer.context), True)

        tool = handler.tool(
            "delegate", context=outer.context, _attach_to_context=False
        )
        inner = handler.invoke_local_agent(
            agent_name="inner", context=tool.context, _attach_to_context=False
        )
        sibling = handler.invoke_local_agent(
            agent_name="sibling", _attach_to_context=False
        )
        inner.stop()
        tool.stop()
        outer.stop()
        sibling.stop()

        spans = self._spans_by_name()
        self.assertIs(spans["invoke_agent outer"].attributes[_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent inner"].attributes)
        self.assertIs(
            spans["invoke_agent sibling"].attributes[_ROOT_ATTR], True
        )

    def test_activate_propagates_active_marker_and_restores(self) -> None:
        handler = self._make_handler()
        outer = handler.invoke_local_agent(
            agent_name="outer", _attach_to_context=False
        )
        with outer.activate():
            with handler.invoke_local_agent(agent_name="inner"):
                pass
        with handler.invoke_local_agent(agent_name="after_activate"):
            pass
        outer.stop()

        spans = self._spans_by_name()
        self.assertIs(spans["invoke_agent outer"].attributes[_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent inner"].attributes)
        self.assertIs(
            spans["invoke_agent after_activate"].attributes[_ROOT_ATTR], True
        )

    def test_workflow_wrapping_local_agent_and_nested_workflow(self) -> None:
        handler = self._make_handler()
        with handler.workflow(name="outer_wf"):
            with handler.invoke_local_agent(agent_name="worker"):
                with handler.workflow(name="inner_wf"):
                    pass

        spans = self._spans_by_name()
        self.assertIs(
            spans["invoke_workflow outer_wf"].attributes[_ROOT_ATTR], True
        )
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent worker"].attributes)
        self.assertNotIn(
            _ROOT_ATTR, spans["invoke_workflow inner_wf"].attributes
        )

        metrics = self._metrics_by_name()
        points = {
            (
                p.attributes[GenAI.GEN_AI_OPERATION_NAME],
                p.attributes[GenAI.GEN_AI_AGENT_NAME],
            ): p.attributes
            for p in metrics["gen_ai.invoke_agent.duration"]
        }
        self.assertIs(
            points[("invoke_workflow", "outer_wf")][_ROOT_ATTR], True
        )
        self.assertNotIn(_ROOT_ATTR, points[("invoke_agent", "worker")])
        self.assertNotIn(_ROOT_ATTR, points[("invoke_workflow", "inner_wf")])

    def test_workflow_nested_in_local_agent_omits_root(self) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(agent_name="orchestrator"):
            with handler.workflow(name="sub_wf"):
                pass

        spans = self._spans_by_name()
        self.assertIs(
            spans["invoke_agent orchestrator"].attributes[_ROOT_ATTR], True
        )
        self.assertNotIn(
            _ROOT_ATTR, spans["invoke_workflow sub_wf"].attributes
        )

        metrics = self._metrics_by_name()
        points = {
            (
                p.attributes[GenAI.GEN_AI_OPERATION_NAME],
                p.attributes[GenAI.GEN_AI_AGENT_NAME],
            ): p.attributes
            for p in metrics["gen_ai.invoke_agent.duration"]
        }
        self.assertIs(
            points[("invoke_agent", "orchestrator")][_ROOT_ATTR],
            True,
        )
        self.assertNotIn(_ROOT_ATTR, points[("invoke_workflow", "sub_wf")])

    def test_sequential_top_level_invocations_each_set_root_true(self) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(agent_name="first"):
            pass
        second = handler.invoke_local_agent(agent_name="second")
        second.fail(RuntimeError("boom"))
        with handler.invoke_local_agent(agent_name="third"):
            pass

        spans = self._spans_by_name()
        for name in ("first", "second", "third"):
            self.assertIs(
                spans[f"invoke_agent {name}"].attributes[_ROOT_ATTR],
                True,
                name,
            )

        points = {
            p.attributes[GenAI.GEN_AI_AGENT_NAME]: p.attributes
            for p in self._metrics_by_name()["gen_ai.invoke_agent.duration"]
        }
        for name in ("first", "second", "third"):
            self.assertIs(points[name][_ROOT_ATTR], True, name)

    def test_fail_path_preserves_root_and_nested_semantics(self) -> None:
        handler = self._make_handler()
        outer = handler.invoke_local_agent(agent_name="outer")
        inner = handler.invoke_local_agent(agent_name="inner")
        inner.fail(ValueError("inner fail"))
        outer.fail(RuntimeError("outer fail"))

        wf = handler.workflow(name="failing_wf")
        wf.fail(RuntimeError("wf fail"))

        spans = self._spans_by_name()
        self.assertIs(spans["invoke_agent outer"].attributes[_ROOT_ATTR], True)
        self.assertEqual(
            spans["invoke_agent outer"].attributes["error.type"],
            "RuntimeError",
        )
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent inner"].attributes)
        self.assertEqual(
            spans["invoke_agent inner"].attributes["error.type"], "ValueError"
        )
        self.assertIs(
            spans["invoke_workflow failing_wf"].attributes[_ROOT_ATTR], True
        )

        metrics = self._metrics_by_name()
        points = {
            (
                p.attributes[GenAI.GEN_AI_OPERATION_NAME],
                p.attributes[GenAI.GEN_AI_AGENT_NAME],
            ): p.attributes
            for p in metrics["gen_ai.invoke_agent.duration"]
        }
        self.assertIs(points[("invoke_agent", "outer")][_ROOT_ATTR], True)
        self.assertEqual(
            points[("invoke_agent", "outer")]["error.type"], "RuntimeError"
        )
        self.assertNotIn(_ROOT_ATTR, points[("invoke_agent", "inner")])
        self.assertEqual(
            points[("invoke_agent", "inner")]["error.type"], "ValueError"
        )
        self.assertIs(
            points[("invoke_workflow", "failing_wf")][_ROOT_ATTR], True
        )
        self.assertEqual(
            points[("invoke_workflow", "failing_wf")]["error.type"],
            "RuntimeError",
        )

    def test_unsampled_outer_span_still_tracks_nesting_for_metrics(
        self,
    ) -> None:
        exporter = InMemorySpanExporter()
        unsampled_provider = TracerProvider(sampler=ALWAYS_OFF)
        unsampled_provider.add_span_processor(SimpleSpanProcessor(exporter))
        handler = self._make_handler(tracer_provider=unsampled_provider)

        with handler.invoke_local_agent(agent_name="outer"):
            with handler.invoke_local_agent(agent_name="inner"):
                pass

        with handler.workflow(name="wf"):
            with handler.invoke_local_agent(agent_name="wf_inner"):
                pass

        self.assertEqual(exporter.get_finished_spans(), ())

        metrics = self._metrics_by_name()
        points = {
            (
                p.attributes[GenAI.GEN_AI_OPERATION_NAME],
                p.attributes[GenAI.GEN_AI_AGENT_NAME],
            ): p.attributes
            for p in metrics["gen_ai.invoke_agent.duration"]
        }
        self.assertIs(points[("invoke_agent", "outer")][_ROOT_ATTR], True)
        self.assertNotIn(_ROOT_ATTR, points[("invoke_agent", "inner")])
        self.assertNotIn(_ROOT_ATTR, points[("invoke_agent", "wf_inner")])
        self.assertIs(points[("invoke_workflow", "wf")][_ROOT_ATTR], True)

    def test_remote_agent_omits_root_and_does_not_mark_active(self) -> None:
        handler = self._make_handler()
        with handler.invoke_remote_agent("openai", agent_name="remote"):
            self.assertIs(has_active_agent_invocation(), False)
            with handler.invoke_local_agent(agent_name="local_inside_remote"):
                pass

        spans = self._spans_by_name()
        self.assertNotIn(_ROOT_ATTR, spans["invoke_agent remote"].attributes)
        self.assertIs(
            spans["invoke_agent local_inside_remote"].attributes[_ROOT_ATTR],
            True,
        )

        metrics = self._metrics_by_name()
        self.assertNotIn(
            _ROOT_ATTR,
            metrics["gen_ai.client.invoke_agent.duration"][0].attributes,
        )
        self.assertIs(
            metrics["gen_ai.invoke_agent.duration"][0].attributes[_ROOT_ATTR],
            True,
        )

    def test_external_active_context_suppresses_root(self) -> None:
        handler = self._make_handler()
        token = attach(with_active_agent_invocation())
        try:
            with handler.invoke_local_agent(agent_name="nested_agent"):
                pass
            with handler.workflow(name="nested_wf"):
                pass
        finally:
            detach(token)

        spans = self._spans_by_name()
        self.assertNotIn(
            _ROOT_ATTR, spans["invoke_agent nested_agent"].attributes
        )
        self.assertNotIn(
            _ROOT_ATTR, spans["invoke_workflow nested_wf"].attributes
        )

        metrics = self._metrics_by_name()
        points = {
            (
                p.attributes[GenAI.GEN_AI_OPERATION_NAME],
                p.attributes[GenAI.GEN_AI_AGENT_NAME],
            ): p.attributes
            for p in metrics["gen_ai.invoke_agent.duration"]
        }
        self.assertNotIn(_ROOT_ATTR, points[("invoke_agent", "nested_agent")])
        self.assertNotIn(_ROOT_ATTR, points[("invoke_workflow", "nested_wf")])

    def test_explicit_clean_context_overrides_ambient_active_invocation(
        self,
    ) -> None:
        handler = self._make_handler()
        with handler.invoke_local_agent(agent_name="ambient"):
            with handler.invoke_local_agent(
                agent_name="detached_root", context=Context()
            ):
                pass

        spans = self._spans_by_name()
        self.assertIs(
            spans["invoke_agent ambient"].attributes[_ROOT_ATTR], True
        )
        self.assertIs(
            spans["invoke_agent detached_root"].attributes[_ROOT_ATTR], True
        )
