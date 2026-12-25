# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest.mock import patch

from opentelemetry.context import Context, get_current
from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import INVALID_SPAN_ID, INVALID_TRACE_ID
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import Error


def _make_handler():
    tracer_provider = TracerProvider()
    log_exporter = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(
        SimpleLogRecordProcessor(log_exporter)
    )
    handler = TelemetryHandler(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
    )
    return handler, tracer_provider, log_exporter


def test_evaluation_result_sets_all_attributes():
    handler, _, log_exporter = _make_handler()

    handler.emit_evaluation_result(
        "Relevance",
        score_value=4.0,
        score_label="relevant",
        explanation="The response answers the question.",
        response_id="chatcmpl-123",
    )

    (log,) = log_exporter.get_finished_logs()
    record = log.log_record
    assert record.event_name == "gen_ai.evaluation.result"
    assert record.severity_number == SeverityNumber.INFO
    assert dict(record.attributes) == {
        GenAI.GEN_AI_EVALUATION_NAME: "Relevance",
        GenAI.GEN_AI_EVALUATION_SCORE_VALUE: 4.0,
        GenAI.GEN_AI_EVALUATION_SCORE_LABEL: "relevant",
        GenAI.GEN_AI_EVALUATION_EXPLANATION: "The response answers the question.",
        GenAI.GEN_AI_RESPONSE_ID: "chatcmpl-123",
    }


def test_evaluation_result_omits_unset_attributes():
    handler, _, log_exporter = _make_handler()

    handler.emit_evaluation_result("Relevance")

    (log,) = log_exporter.get_finished_logs()
    assert dict(log.log_record.attributes) == {
        GenAI.GEN_AI_EVALUATION_NAME: "Relevance",
    }


def test_evaluation_result_records_integer_score_as_double():
    handler, _, log_exporter = _make_handler()

    handler.emit_evaluation_result("Correctness", score_value=1)

    (log,) = log_exporter.get_finished_logs()
    score = log.log_record.attributes[GenAI.GEN_AI_EVALUATION_SCORE_VALUE]
    assert score == 1.0
    assert isinstance(score, float)


def test_evaluation_result_failure_default_and_custom_resolver():
    handler, _, log_exporter = _make_handler()

    handler.emit_evaluation_result(
        "Relevance", error=TimeoutError("judge timed out")
    )
    handler.emit_evaluation_result(
        "Relevance",
        error=TimeoutError("judge timed out"),
        error_type_resolver=lambda exc: f"custom.{type(exc).__name__}",
    )
    handler.emit_evaluation_result(
        "Relevance", error=Error(message="rate limited", type="429")
    )

    logs = log_exporter.get_finished_logs()
    assert [log.log_record.severity_number for log in logs] == [
        SeverityNumber.WARN
    ] * 3
    assert [
        log.log_record.attributes[error_attributes.ERROR_TYPE] for log in logs
    ] == ["TimeoutError", "custom.TimeoutError", "429"]


def test_evaluation_result_is_parented_to_the_evaluated_operation():
    handler, tracer_provider, log_exporter = _make_handler()
    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("chat gpt-4o") as evaluated:
        evaluated_context = get_current()
    handler.emit_evaluation_result("Relevance", context=evaluated_context)
    with tracer.start_as_current_span("evaluate") as current:
        handler.emit_evaluation_result("Relevance")

    explicit, implicit = (
        log.log_record for log in log_exporter.get_finished_logs()
    )
    assert explicit.span_id == evaluated.get_span_context().span_id
    assert explicit.trace_id == evaluated.get_span_context().trace_id
    assert implicit.span_id == current.get_span_context().span_id


def test_evaluation_result_with_empty_context_ignores_current_span():
    handler, tracer_provider, log_exporter = _make_handler()
    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("unrelated"):
        handler.emit_evaluation_result(
            "Relevance", response_id="chatcmpl-123", context=Context()
        )

    (log,) = log_exporter.get_finished_logs()
    record = log.log_record
    assert record.attributes[GenAI.GEN_AI_RESPONSE_ID] == "chatcmpl-123"
    assert record.span_id == INVALID_SPAN_ID
    assert record.trace_id == INVALID_TRACE_ID


def test_evaluation_result_respects_logger_enabled():
    handler, _, log_exporter = _make_handler()

    with patch.object(handler._logger, "enabled", return_value=False):
        handler.emit_evaluation_result("Relevance", score_value=4.0)

    assert log_exporter.get_finished_logs() == ()
