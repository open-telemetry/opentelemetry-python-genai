# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable

from opentelemetry.context import Context, get_current
from opentelemetry.logs import Logger, LogRecord, SeverityNumber
from opentelemetry.semconv.attributes import error_attributes
from opentelemetry.trace import INVALID_SPAN, set_span_in_context
from opentelemetry.util.genai.types import Error, ErrorTypeResolver
from opentelemetry.util.types import AttributeValue


def emit_event(
    logger: Logger,
    event_name: str,
    attributes: Iterable[tuple[str, AttributeValue | None]],
    *,
    error: Error | BaseException | None = None,
    error_type_resolver: ErrorTypeResolver | None = None,
    context: Context | None = None,
) -> None:
    """Emit an event when the logger is enabled for it.

    Severity is ``INFO``, or ``WARN`` with ``error.type`` when ``error`` is
    provided. Attributes set to ``None`` are skipped. The event is parented
    to ``context``, or to the current context when ``context`` is not
    provided. An empty ``context`` leaves the event without a parent span.
    """
    severity_number = (
        SeverityNumber.WARN if error is not None else SeverityNumber.INFO
    )
    if context is None:
        ctx = get_current()
    elif not context:
        # LogRecord replaces an empty Context with the current one.
        ctx = set_span_in_context(INVALID_SPAN, context)
    else:
        ctx = context
    if not logger.enabled(
        context=ctx,
        severity_number=severity_number,
        event_name=event_name,
    ):
        return
    event_attributes: dict[str, AttributeValue] = {
        key: value for key, value in attributes if value is not None
    }
    if error is not None:
        if isinstance(error, BaseException):
            error = Error.from_exception(error, error_type_resolver)
        event_attributes[error_attributes.ERROR_TYPE] = error.type
    logger.emit(
        LogRecord(
            event_name=event_name,
            severity_number=severity_number,
            attributes=event_attributes,
            context=ctx,
        )
    )
