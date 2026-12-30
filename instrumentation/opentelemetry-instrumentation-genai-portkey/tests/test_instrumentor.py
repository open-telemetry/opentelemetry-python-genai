# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the PortkeyInstrumentor class."""

from __future__ import annotations

import sys

import pytest
from wrapt import wrap_function_wrapper

from opentelemetry.instrumentation.genai.portkey import (
    PortkeyInstrumentor,
)
from opentelemetry.instrumentation.utils import unwrap


def test_instrumentor_instantiation() -> None:
    """Test that the instrumentor can be instantiated."""
    instrumentor = PortkeyInstrumentor()
    assert instrumentor is not None
    assert isinstance(instrumentor, PortkeyInstrumentor)


def test_instrumentation_dependencies() -> None:
    """Test that instrumentation dependencies are correctly reported."""
    instrumentor = PortkeyInstrumentor()
    dependencies = instrumentor.instrumentation_dependencies()

    assert dependencies is not None
    assert len(dependencies) > 0
    assert "portkey-ai >= 1.0.0, < 3" in dependencies


def test_instrument_uninstrument_cycle(
    tracer_provider, logger_provider, meter_provider
) -> None:
    """Test that instrument() and uninstrument() can be called multiple times."""
    instrumentor = PortkeyInstrumentor()

    # First instrumentation
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    # First uninstrumentation
    instrumentor.uninstrument()

    # Second instrumentation (should work)
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    # Second uninstrumentation
    instrumentor.uninstrument()


def test_instrument_wraps_and_unwraps_methods(
    tracer_provider, logger_provider, meter_provider
) -> None:
    """Test that instrument() installs wrappers on Portkey methods and uninstrument() restores them."""
    from portkey_ai.api_resources.apis import (
        chat_complete,
        generation,
    )

    targets = []
    for mod, cls_name in [
        (chat_complete, "Completions"),
        (chat_complete, "AsyncCompletions"),
        (generation, "Completions"),
        (generation, "AsyncCompletions"),
    ]:
        cls = getattr(mod, cls_name, None)
        if cls is not None and hasattr(cls, "create"):
            targets.append((cls, cls.create))

    assert len(targets) >= 2

    instrumentor = PortkeyInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    for cls, original_create in targets:
        assert cls.create is not original_create
        assert getattr(cls.create, "__wrapped__", None) == original_create

    instrumentor.uninstrument()

    for cls, original_create in targets:
        assert cls.create is original_create


def test_multiple_instrumentation_calls(
    tracer_provider, logger_provider, meter_provider
) -> None:
    """Test that multiple instrument() calls don't cause issues."""
    instrumentor = PortkeyInstrumentor()

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    instrumentor.uninstrument()


@pytest.mark.parametrize(
    "submodule",
    [None, "chat_complete", "generation"],
)
def test_instrument_raises_when_target_module_missing(
    monkeypatch,
    tracer_provider,
    logger_provider,
    meter_provider,
    uninstrument_portkey,
    submodule,
) -> None:
    """Missing Portkey modules must raise instead of silently marking instrumented."""
    from portkey_ai.api_resources import apis
    from portkey_ai.api_resources.apis import chat_complete

    original_chat_create = chat_complete.Completions.__dict__["create"]
    original_chat_async_create = (
        chat_complete.AsyncCompletions.__dict__["create"]
        if hasattr(chat_complete, "AsyncCompletions")
        else None
    )

    instrumentor = PortkeyInstrumentor()

    with monkeypatch.context() as mp:
        if submodule is None:
            mp.setitem(sys.modules, "portkey_ai.api_resources.apis", None)
        else:
            mp.setitem(
                sys.modules,
                f"portkey_ai.api_resources.apis.{submodule}",
                None,
            )
            mp.delattr(apis, submodule, raising=False)
        with pytest.raises(ModuleNotFoundError):
            instrumentor.instrument(
                skip_dep_check=True,
                tracer_provider=tracer_provider,
                logger_provider=logger_provider,
                meter_provider=meter_provider,
            )

    assert not instrumentor.is_instrumented_by_opentelemetry
    assert chat_complete.Completions.__dict__["create"] is original_chat_create
    if original_chat_async_create is not None:
        assert (
            chat_complete.AsyncCompletions.__dict__["create"]
            is original_chat_async_create
        )

    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    assert instrumentor.is_instrumented_by_opentelemetry


def test_instrument_raises_and_rolls_back_when_required_method_missing(
    monkeypatch,
    tracer_provider,
    logger_provider,
    meter_provider,
    uninstrument_portkey,
) -> None:
    """Missing required methods must raise and undo earlier patches."""
    from portkey_ai.api_resources.apis import chat_complete, generation

    original_chat_create = chat_complete.Completions.__dict__["create"]
    original_chat_async_create = (
        chat_complete.AsyncCompletions.__dict__["create"]
        if hasattr(chat_complete, "AsyncCompletions")
        else None
    )

    monkeypatch.delattr(generation.Completions, "create")

    instrumentor = PortkeyInstrumentor()
    with pytest.raises(AttributeError):
        instrumentor.instrument(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            meter_provider=meter_provider,
        )

    assert not instrumentor.is_instrumented_by_opentelemetry
    assert chat_complete.Completions.__dict__["create"] is original_chat_create
    if original_chat_async_create is not None:
        assert (
            chat_complete.AsyncCompletions.__dict__["create"]
            is original_chat_async_create
        )


def test_failed_instrument_rolls_back_and_preserves_third_party_wrapper(
    monkeypatch,
    tracer_provider,
    logger_provider,
    meter_provider,
    uninstrument_portkey,
) -> None:
    """Partial patch failure must restore only OTel patches and preserve others."""
    from portkey_ai.api_resources.apis import chat_complete, generation

    import opentelemetry.instrumentation.genai.portkey.patch as patch_mod

    original_chat_create = chat_complete.Completions.__dict__["create"]
    original_chat_async_create = (
        chat_complete.AsyncCompletions.__dict__["create"]
        if hasattr(chat_complete, "AsyncCompletions")
        else None
    )
    original_gen_create = generation.Completions.__dict__["create"]
    original_gen_async_create = (
        generation.AsyncCompletions.__dict__["create"]
        if hasattr(generation, "AsyncCompletions")
        else None
    )

    def passthrough(wrapped, instance, args, kwargs):
        return wrapped(*args, **kwargs)

    wrap_function_wrapper(chat_complete.Completions, "create", passthrough)
    wrap_function_wrapper(generation.Completions, "create", passthrough)
    third_party_gen_create = generation.Completions.__dict__["create"]

    real_wrap = patch_mod.wrap_function_wrapper
    calls = 0

    def failing_wrap(target, name, wrapper):
        nonlocal calls
        calls += 1
        if target is generation.Completions:
            raise RuntimeError("boom")
        return real_wrap(target, name, wrapper)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(patch_mod, "wrap_function_wrapper", failing_wrap)
            with pytest.raises(RuntimeError, match="boom"):
                PortkeyInstrumentor().instrument(
                    tracer_provider=tracer_provider,
                    logger_provider=logger_provider,
                    meter_provider=meter_provider,
                )

        assert calls > 1
        assert not PortkeyInstrumentor().is_instrumented_by_opentelemetry
        rolled_back_chat_create = chat_complete.Completions.__dict__["create"]
        assert rolled_back_chat_create._self_wrapper is passthrough
        assert rolled_back_chat_create.__wrapped__ is original_chat_create
        if original_chat_async_create is not None:
            assert (
                chat_complete.AsyncCompletions.__dict__["create"]
                is original_chat_async_create
            )
        assert (
            generation.Completions.__dict__["create"] is third_party_gen_create
        )
    finally:
        unwrap(generation.Completions, "create")
        unwrap(chat_complete.Completions, "create")

    assert chat_complete.Completions.__dict__["create"] is original_chat_create
    assert generation.Completions.__dict__["create"] is original_gen_create

    PortkeyInstrumentor().instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )
    PortkeyInstrumentor().uninstrument()

    assert chat_complete.Completions.__dict__["create"] is original_chat_create
    assert generation.Completions.__dict__["create"] is original_gen_create
    if original_chat_async_create is not None:
        assert (
            chat_complete.AsyncCompletions.__dict__["create"]
            is original_chat_async_create
        )
    if original_gen_async_create is not None:
        assert (
            generation.AsyncCompletions.__dict__["create"]
            is original_gen_async_create
        )
