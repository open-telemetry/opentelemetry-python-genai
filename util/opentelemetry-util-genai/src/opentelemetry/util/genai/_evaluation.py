# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Final

from opentelemetry.context import Context, get_current
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.util.genai.types import Error, ErrorTypeResolver
from opentelemetry.util.types import AttributeValue

_EVALUATION_RESULT_EVENT_NAME: Final = "gen_ai.evaluation.result"


def emit_evaluation_result_event(
    logger: Logger,
    name: str,
    *,
    score_value: float | None = None,
    score_label: str | None = None,
    explanation: str | None = None,
    response_id: str | None = None,
    error: Error | BaseException | None = None,
    error_type_resolver: ErrorTypeResolver | None = None,
    context: Context | None = None,
) -> None:
    """Emit a ``gen_ai.evaluation.result`` event.

    Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-events.md#event-gen_aievaluationresult

    Sets severity to ``INFO``, or ``WARN`` when ``error`` is provided. Sets
    ``gen_ai.evaluation.name`` (Required) and, when provided,
    ``gen_ai.evaluation.score.value``, ``gen_ai.evaluation.score.label``,
    ``gen_ai.evaluation.explanation``, ``gen_ai.response.id``, and
    ``error.type`` (resolved from ``error``). The event is parented to
    ``context``, or to the current context when ``context`` is not provided.
    """
    severity_number = (
        SeverityNumber.WARN if error is not None else SeverityNumber.INFO
    )
    ctx = context if context is not None else get_current()
    if not logger.enabled(
        context=ctx,
        severity_number=severity_number,
        event_name=_EVALUATION_RESULT_EVENT_NAME,
    ):
        return
    if isinstance(error, BaseException):
        error = Error.from_exception(error, error_type_resolver)
    optional_attrs: tuple[tuple[str, AttributeValue | None], ...] = (
        (
            GenAI.GEN_AI_EVALUATION_SCORE_VALUE,
            float(score_value) if score_value is not None else None,
        ),
        (GenAI.GEN_AI_EVALUATION_SCORE_LABEL, score_label),
        (GenAI.GEN_AI_EVALUATION_EXPLANATION, explanation),
        (GenAI.GEN_AI_RESPONSE_ID, response_id),
        (
            error_attributes.ERROR_TYPE,
            error.type if error is not None else None,
        ),
    )
    attributes: dict[str, AttributeValue] = {
        GenAI.GEN_AI_EVALUATION_NAME: name
    }
    attributes.update((k, v) for k, v in optional_attrs if v is not None)
    logger.emit(
        LogRecord(
            event_name=_EVALUATION_RESULT_EVENT_NAME,
            severity_number=severity_number,
            attributes=attributes,
            context=ctx,
        )
    )
