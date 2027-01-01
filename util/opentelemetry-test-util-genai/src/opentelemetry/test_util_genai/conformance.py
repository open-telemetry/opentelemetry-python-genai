# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-scenario conformance runner for GenAI instrumentations.

Intended call shape from a per-package ``tests/test_conformance.py``::

    @pytest.mark.parametrize(
        "scenario", [InferenceScenario(), ToolCallingScenario()]
    )
    def test_conformance(scenario, vcr, weaver_live_check):
        report = run_conformance(scenario, vcr=vcr, weaver=weaver_live_check)
        # Optionally layer lib-specific assertions on `report` here.

The ``*-conformance`` tox envs point pytest directly at
``tests/test_conformance.py``; the regular ``*-{oldest,latest}`` envs
``--ignore`` it. The OTLP/gRPC exporter and ``weaver_live_check`` only need
to be installed in the conformance envs.

Each ``tests/conformance/<op>.py`` defines a :class:`Scenario` subclass with:

- ``expected_spans`` — maps each ``gen_ai.operation.name`` to the exact number
  of spans the report must carry it on, with no undeclared operations present.
- ``expected_metrics`` — metric names that must appear in
  ``statistics.seen_registry_metrics`` or
  ``statistics.seen_non_registry_metrics``.
- ``expected_violations`` — :class:`ExpectedViolation` entries for known
  gaps. ``run_conformance`` fails on undeclared violations and on declared
  entries weaver no longer reports.
- ``run(*, tracer_provider, meter_provider, logger_provider, vcr)`` — wires
  the instrumentor against the providers and exercises one semconv operation
  type's happy path inside ``vcr.use_cassette(...)``.
- ``validate(report)`` — asserts the emitted telemetry matches the scenario.
  The base implementation enforces the exact ``expected_spans`` operation
  counts and ``expected_metrics`` presence; per-scenario overrides call
  ``super().validate(report)`` and layer on additional checks against the
  weaver report.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.test.weaver_live_check import (
    LiveCheckError,
    LiveCheckReport,
    WeaverLiveCheck,
)


@dataclass(frozen=True)
class ExpectedViolation:
    """One known-and-accepted semconv violation.

    Matched by weaver advice ``id`` plus a substring of its ``message``.
    Declared entries the report no longer contains are flagged so
    suppressions don't rot.
    """

    advice_id: str
    message_substring: str

    def matches(self, violation: dict[str, Any]) -> bool:
        return violation.get(
            "id"
        ) == self.advice_id and self.message_substring in str(
            violation.get("message", "")
        )


class Scenario(ABC):
    """Base class every ``tests/conformance/<op>.py`` scenario must subclass."""

    expected_spans: ClassVar[dict[str, int]] = {}
    expected_metrics: ClassVar[tuple[str, ...]] = ()
    expected_violations: ClassVar[tuple[ExpectedViolation, ...]] = ()

    @abstractmethod
    def run(
        self,
        *,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        vcr: Any,
    ) -> None: ...

    def validate(self, report: LiveCheckReport) -> None:
        """Assert the weaver live-check report matches the scenario.

        ``expected_spans`` maps each ``gen_ai.operation.name`` to the exact
        number of spans that must carry it: the report's spans must match these
        operation counts exactly — no missing, no extra. ``expected_metrics``
        entries must each appear at least once. Subclasses should override and
        call ``super().validate(report)`` to layer on extra scenario-specific
        checks against the report.
        """
        expected_spans = dict(self.expected_spans)
        seen_spans = _seen_span_operations(report)
        assert seen_spans == expected_spans, (
            f"Expected span operation counts {dict(sorted(expected_spans.items()))} "
            f"but weaver saw {dict(sorted(seen_spans.items()))}"
        )

        expected_metrics = set(self.expected_metrics)
        seen_metrics = _seen_metric_names(report)
        missing_metrics = expected_metrics - seen_metrics
        assert not missing_metrics, (
            f"Expected metrics {sorted(expected_metrics)} but weaver only "
            f"saw {sorted(seen_metrics)} — missing {sorted(missing_metrics)}"
        )


def assert_span_only_streaming(
    report: LiveCheckReport,
    operation: str,
    *,
    expected_metrics: Sequence[str] = ("gen_ai.client.operation.duration",),
) -> None:
    """Assert ``gen_ai.request.stream=true`` is recorded on the span only.

    Checks that a single ``gen_ai.request.stream`` span attribute is present
    with boolean ``True``, that each metric in ``expected_metrics`` has data
    points without ``gen_ai.request.stream``, and that inference-only
    chunk-timing metrics are not emitted.
    """
    stream_values = [
        attr["value"]
        for entry in report["samples"]
        if "span" in entry
        for attr in entry["span"]["attributes"]
        if attr["name"] == "gen_ai.request.stream"
    ]
    assert stream_values == [True] and type(stream_values[0]) is bool, (
        f"{operation} should set gen_ai.request.stream=true on the span; "
        f"saw {stream_values!r}"
    )
    metric_entries = [
        entry["metric"] for entry in report["samples"] if "metric" in entry
    ]
    metric_names = {metric["name"] for metric in metric_entries}
    for metric_name in expected_metrics:
        matching_metrics = [
            metric
            for metric in metric_entries
            if metric["name"] == metric_name
        ]
        assert matching_metrics, f"expected {metric_name}"
        for metric in matching_metrics:
            assert metric["data_points"]
            for point in metric["data_points"]:
                attr_names = {attr["name"] for attr in point["attributes"]}
                assert "gen_ai.request.stream" not in attr_names
    for metric_name in (
        "gen_ai.client.inference.time_to_first_chunk",
        "gen_ai.client.inference.time_per_output_chunk",
    ):
        assert metric_name not in metric_names, (
            f"{operation} should not emit {metric_name}"
        )


def _build_providers(
    endpoint: str,
) -> tuple[
    TracerProvider,
    MeterProvider,
    LoggerProvider,
    InMemorySpanExporter,
    InMemoryLogRecordExporter,
]:
    # OTLP/gRPC exporters are only installed in the *-conformance tox envs
    # (see dev-requirements-conformance.txt). Import lazily so this module
    # stays importable in regular test envs that exclude conformance tests.
    from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
        OTLPLogExporter,
    )
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter,
    )
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter,
    )

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True))
    )
    span_exporter = InMemorySpanExporter()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    # Disable periodic export — metrics flush via the explicit force_flush()
    # at the end of the scenario, so the report is deterministic.
    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=endpoint, insecure=True),
        export_interval_millis=2**31 - 1,
    )
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(
        SimpleLogRecordProcessor(
            OTLPLogExporter(endpoint=endpoint, insecure=True)
        )
    )
    log_exporter = InMemoryLogRecordExporter()
    logger_provider.add_log_record_processor(
        SimpleLogRecordProcessor(log_exporter)
    )

    return (
        tracer_provider,
        meter_provider,
        logger_provider,
        span_exporter,
        log_exporter,
    )


def _seen_metric_names(report: LiveCheckReport) -> set[str]:
    """Names of metrics weaver observed at least one data point for."""
    stats = report["statistics"]
    seen = {
        name
        for name, count in stats.get("seen_registry_metrics", {}).items()
        if count
    }
    seen.update(
        name
        for name, count in stats.get("seen_non_registry_metrics", {}).items()
        if count
    )
    return seen


def _seen_span_operations(report: LiveCheckReport) -> dict[str, int]:
    """`gen_ai.operation.name` counts across the report's span samples."""
    counts: dict[str, int] = {}
    for entry in report["samples"]:
        if "span" not in entry:
            continue
        for attr in entry["span"]["attributes"]:
            if attr["name"] == "gen_ai.operation.name":
                counts[attr["value"]] = counts.get(attr["value"], 0) + 1
                break
    return counts


def _normalize_sample_value(val: Any) -> Any:
    if isinstance(val, (tuple, list)):
        return [_normalize_sample_value(x) for x in cast(Sequence[Any], val)]
    if isinstance(val, dict):
        return {
            k: _normalize_sample_value(v)
            for k, v in cast(dict[str, Any], val).items()
        }
    return val


def _enrich_attributes(
    sample_attrs: list[dict[str, Any]], attrs: Mapping[str, Any]
) -> None:
    for attr_entry in sample_attrs:
        name = attr_entry.get("name")
        if name is None or name not in attrs:
            continue
        attr_entry["value"] = _normalize_sample_value(attrs[name])


def _sample_scalar_attrs(
    sample_attrs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        a["name"]: a.get("value")
        for a in sample_attrs
        if "name" in a and isinstance(a.get("value"), (str, int, float, bool))
    }


def _span_matches_sample(
    span: ReadableSpan,
    sample_span: dict[str, Any],
    sample_scalars: dict[str, Any],
) -> bool:
    if span.name != sample_span.get("name"):
        return False
    sample_kind = sample_span.get("kind")
    if sample_kind and span.kind.name.lower() != str(sample_kind).lower():
        return False
    status: dict[str, Any] = sample_span.get("status") or {}
    sample_status = status.get("code")
    if (
        sample_status
        and span.status.status_code.name.lower() != str(sample_status).lower()
    ):
        return False
    span_attrs = span.attributes or {}
    return all(
        k in span_attrs and span_attrs[k] == v
        for k, v in sample_scalars.items()
    )


def _match_span(
    sample_span: dict[str, Any],
    remaining_spans: list[ReadableSpan],
) -> ReadableSpan:
    sample_scalars = _sample_scalar_attrs(sample_span.get("attributes", []))
    matches = [
        idx
        for idx, span in enumerate(remaining_spans)
        if _span_matches_sample(span, sample_span, sample_scalars)
    ]
    assert matches, (
        f"Could not correlate report span {sample_span.get('name')!r} "
        f"(scalars={sample_scalars}) with any finished span"
    )
    if len(matches) > 1:
        matched_attrs = [
            dict(remaining_spans[i].attributes or {}) for i in matches
        ]
        assert all(a == matched_attrs[0] for a in matched_attrs[1:]), (
            f"Ambiguous report span {sample_span.get('name')!r} "
            f"(scalars={sample_scalars}) matched {len(matches)} distinct spans"
        )
    return remaining_spans.pop(matches[0])


def _log_matches_sample(
    log: Any,
    sample_log: dict[str, Any],
    sample_scalars: dict[str, Any],
) -> bool:
    log_record = getattr(log, "log_record", log)
    sample_span_id = sample_log.get("span_id")
    sample_trace_id = sample_log.get("trace_id")
    sample_event_name = sample_log.get("event_name")
    span_id = getattr(log_record, "span_id", None)
    trace_id = getattr(log_record, "trace_id", None)
    event_name = getattr(log_record, "event_name", None)
    if sample_span_id and (
        not isinstance(span_id, int) or f"{span_id:016x}" != sample_span_id
    ):
        return False
    if sample_trace_id and (
        not isinstance(trace_id, int) or f"{trace_id:032x}" != sample_trace_id
    ):
        return False
    if sample_event_name and event_name != sample_event_name:
        return False
    log_attrs: Mapping[str, Any] = (
        getattr(log_record, "attributes", None) or {}
    )
    return all(
        k in log_attrs and log_attrs[k] == v for k, v in sample_scalars.items()
    )


def _match_log(
    sample_log: dict[str, Any],
    remaining_logs: list[Any],
) -> Any:
    sample_scalars = _sample_scalar_attrs(sample_log.get("attributes", []))
    matches = [
        idx
        for idx, log in enumerate(remaining_logs)
        if _log_matches_sample(log, sample_log, sample_scalars)
    ]
    assert matches, (
        f"Could not correlate report log {sample_log.get('event_name')!r} "
        f"(span_id={sample_log.get('span_id')}, scalars={sample_scalars}) "
        "with any finished log record"
    )
    if len(matches) > 1:
        matched_attrs = [
            dict(
                getattr(
                    getattr(
                        remaining_logs[i], "log_record", remaining_logs[i]
                    ),
                    "attributes",
                    None,
                )
                or {}
            )
            for i in matches
        ]
        assert all(a == matched_attrs[0] for a in matched_attrs[1:]), (
            f"Ambiguous report log {sample_log.get('event_name')!r} "
            f"(span_id={sample_log.get('span_id')}, scalars={sample_scalars}) "
            f"matched {len(matches)} distinct log records"
        )
    return remaining_logs.pop(matches[0])


def _enrich_report_samples(
    report: LiveCheckReport,
    finished_spans: Sequence[ReadableSpan],
    finished_logs: Sequence[Any],
) -> None:
    # Weaver drops KvlistValue (maps) during OTLP-to-JSON conversion, resulting in
    # empty lists [] or None for structured content attributes (messages, tool definitions).
    # Re-hydrate them from the emitted spans/logs so scenario validate() checks succeed.
    remaining_spans = list(finished_spans)
    remaining_logs = list(finished_logs)
    for entry in report.get("samples", []):
        if "span" in entry:
            span = _match_span(entry["span"], remaining_spans)
            if span.attributes:
                _enrich_attributes(
                    entry["span"].get("attributes", []), span.attributes
                )
        elif "log" in entry:
            log = _match_log(entry["log"], remaining_logs)
            if log is not None:
                log_record = getattr(log, "log_record", log)
                attrs = getattr(log_record, "attributes", None)
                if attrs:
                    _enrich_attributes(
                        entry["log"].get("attributes", []), attrs
                    )


def _dump_report(scenario: Scenario, report: LiveCheckReport) -> None:
    out = Path("weaver_reports") / f"{type(scenario).__name__}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            report.to_dict(),
            indent=2,
            sort_keys=True,
            default=lambda o: repr(o) if isinstance(o, bytes) else str(o),
        )
    )


def run_conformance(
    scenario: Scenario,
    *,
    vcr: Any,
    weaver: WeaverLiveCheck,
) -> LiveCheckReport:
    """Run one conformance scenario and return the weaver report.

    Raises :class:`LiveCheckError` on undeclared violations and
    :class:`AssertionError` on declared violations weaver no longer
    reports.
    """
    (
        tracer_provider,
        meter_provider,
        logger_provider,
        span_exporter,
        log_exporter,
    ) = _build_providers(weaver.otlp_endpoint)

    try:
        scenario.run(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            vcr=vcr,
        )
        tracer_provider.force_flush()
        meter_provider.force_flush()
        logger_provider.force_flush()

        report = weaver.end(timeout=120)
        _enrich_report_samples(
            report,
            span_exporter.get_finished_spans(),
            log_exporter.get_finished_logs(),
        )
        _dump_report(scenario, report)

        _check_violations(
            scenario, report, stdout=weaver.stdout, stderr=weaver.stderr
        )
        scenario.validate(report)
        return report
    finally:
        tracer_provider.shutdown()
        meter_provider.shutdown()
        logger_provider.shutdown()


def _check_violations(
    scenario: Scenario,
    report: LiveCheckReport,
    *,
    stdout: str = "",
    stderr: str = "",
) -> None:
    """Reconcile weaver violations against ``scenario.expected_violations``."""
    violations = report.violations
    expected = scenario.expected_violations

    unexpected = [
        v for v in violations if not any(ev.matches(v) for ev in expected)
    ]
    if unexpected:
        raise LiveCheckError(
            "Unexpected semconv violations (not declared in "
            "scenario.expected_violations):\n"
            + "\n".join(f"- {v}" for v in unexpected),
            report,
            stdout=stdout,
            stderr=stderr,
        )

    unmet = [
        ev for ev in expected if not any(ev.matches(v) for v in violations)
    ]
    if unmet:
        raise AssertionError(
            "Scenario declares expected_violations that weaver did not "
            "report — likely fixed upstream. Remove these entries:\n"
            + "\n".join(f"- {ev}" for ev in unmet)
        )


def assert_tool_result_error(
    report: LiveCheckReport, *, expected_result: str
) -> None:
    """Assert that a tool-result error emitted ``error.type="_OTHER"`` with no exception event."""
    tool_spans = [
        entry["span"]
        for entry in report["samples"]
        if "span" in entry
        and any(
            attr["name"] == "gen_ai.operation.name"
            and attr["value"] == "execute_tool"
            for attr in entry["span"]["attributes"]
        )
    ]
    assert len(tool_spans) == 1
    tool_attrs = {
        attr["name"]: attr["value"] for attr in tool_spans[0]["attributes"]
    }
    assert tool_attrs["error.type"] == "_OTHER"
    assert tool_attrs["gen_ai.tool.call.result"] == expected_result

    metrics = {
        entry["metric"]["name"]: entry["metric"]
        for entry in report["samples"]
        if "metric" in entry
    }
    (point,) = metrics["gen_ai.execute_tool.duration"]["data_points"]
    metric_attrs = {
        attr["name"]: attr["value"] for attr in point["attributes"]
    }
    assert metric_attrs["error.type"] == "_OTHER"

    exception_logs = [
        entry["log"]
        for entry in report["samples"]
        if "log" in entry
        and entry["log"].get("event_name") == "gen_ai.execute_tool.exception"
    ]
    assert exception_logs == []
