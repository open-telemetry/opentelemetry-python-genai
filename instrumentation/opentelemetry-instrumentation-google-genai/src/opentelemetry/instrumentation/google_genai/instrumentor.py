# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Collection
from os import environ
from typing import Any

from opentelemetry._logs import get_logger_provider
from opentelemetry.instrumentation.google_genai.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.metrics import get_meter_provider
from opentelemetry.trace import get_tracer_provider
from opentelemetry.util.genai.completion_hook import load_completion_hook
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.genai.utils import get_content_capturing_mode

from .allowlist_util import AllowList
from .embeddings import (
    instrument_embeddings,
    uninstrument_embeddings,
)
from .generate_content import (
    instrument_generate_content,
    uninstrument_generate_content,
)
from .interactions import (
    instrument_interactions,
    uninstrument_interactions,
)
from .live import (
    _LiveMethodsSnapshot,
    instrument_live,
    uninstrument_live,
)
from .package import _instruments


class GoogleGenAiSdkInstrumentor(BaseInstrumentor):
    # BaseInstrumentor is a singleton: __init__ re-runs on the existing
    # instance, so snapshots live on the class and are never reset here.
    _generate_content_snapshot: object | None = None
    _interactions_snapshot: object | None = None
    _embedding_snapshot: object | None = None
    _live_snapshot: _LiveMethodsSnapshot | None = None

    def __init__(
        self, generate_content_config_key_allowlist: AllowList | None = None
    ):
        super().__init__()
        self._generate_content_config_key_allowlist = (
            generate_content_config_key_allowlist
            or AllowList.from_env(
                "OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_INCLUDES",
                excludes_env_var="OTEL_GOOGLE_GENAI_GENERATE_CONTENT_CONFIG_EXCLUDES",
            )
        )

    # Inherited, abstract function from 'BaseInstrumentor'. Even though 'self' is
    # not used in the definition, a method is required per the API contract.
    def instrumentation_dependencies(self) -> Collection[str]:  # pylint: disable=no-self-use
        return _instruments

    def _instrument(self, **kwargs: Any):
        tracer_provider = (
            kwargs.get("tracer_provider") or get_tracer_provider()
        )
        logger_provider = (
            kwargs.get("logger_provider") or get_logger_provider()
        )
        meter_provider = kwargs.get("meter_provider") or get_meter_provider()
        explicit_hook = kwargs.get("completion_hook")
        completion_hook = explicit_hook or load_completion_hook()
        content_capturing_mode = kwargs.get("content_capturing_mode")
        telemetry_handler = TelemetryHandler(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,
            completion_hook=completion_hook,
            instrumentation_scope_name=__package__,
            instrumentation_scope_version=__version__,
            content_capturing_mode=content_capturing_mode,
        )
        resolved_mode = (
            content_capturing_mode
            if content_capturing_mode is not None
            else get_content_capturing_mode()
        )
        has_completion_hook = explicit_hook is not None or bool(
            environ.get(OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK)
        )
        capture_realtime_content = (
            telemetry_handler.should_capture_content()
            and (
                resolved_mode != ContentCapturingMode.EVENT_ONLY
                or has_completion_hook
            )
        )
        self._generate_content_snapshot = instrument_generate_content(
            telemetry_handler,
            generate_content_config_key_allowlist=self._generate_content_config_key_allowlist,
        )
        self._interactions_snapshot = instrument_interactions(
            telemetry_handler,
        )
        self._embedding_snapshot = instrument_embeddings(telemetry_handler)
        self._live_snapshot = instrument_live(
            telemetry_handler,
            capture_realtime_content=capture_realtime_content,
        )

    def _uninstrument(self, **kwargs: Any):
        if self._generate_content_snapshot is not None:
            uninstrument_generate_content(self._generate_content_snapshot)
            self._generate_content_snapshot = None
        if self._interactions_snapshot is not None:
            uninstrument_interactions(self._interactions_snapshot)
            self._interactions_snapshot = None
        if self._embedding_snapshot is not None:
            uninstrument_embeddings(self._embedding_snapshot)
            self._embedding_snapshot = None
        if self._live_snapshot is not None:
            uninstrument_live(self._live_snapshot)
            self._live_snapshot = None
