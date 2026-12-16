# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for opentelemetry-genai-context."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncGenerator, AsyncIterator

from opentelemetry import context as otel_context
from opentelemetry.context import Context
from opentelemetry.genai.context import (
    CLIENT_EMBEDDING_CONTEXT_KEY,
    CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
    CLIENT_INFERENCE_CONTEXT_KEY,
    CLIENT_RETRIEVAL_CONTEXT_KEY,
    GenAIContext,
    agent_invocation,
    clear_client_operations,
    get_agent_metric_attributes,
    get_agent_name,
    get_conversation_id,
    get_genai_context,
    get_main_agent_name,
    is_operation_suppressed,
    is_root_invocation,
    runner_invocation,
    suppress_operation,
    tool_invocation,
    with_agent_invocation,
    with_conversation_id,
    with_main_agent,
    with_runner_invocation,
    with_suppressed_operation,
    with_tool_invocation,
    wrap_agent_async_generator,
    wrap_runner_async_generator,
)


class _DummyContextData:
    def merge(self, other: object) -> None:
        del other


class _PlainAsyncIter:
    def __init__(self, count: int = 2) -> None:
        self._count = count
        self._i = 0
        self.closed = False

    def __aiter__(self) -> AsyncIterator[tuple[int, str | None]]:
        return self

    async def __anext__(self) -> tuple[int, str | None]:
        if self._i >= self._count:
            raise StopAsyncIteration
        self._i += 1
        return (self._i, get_agent_name())


class _ClosablePlainAsyncIter(_PlainAsyncIter):
    def __init__(self, count: int = 2) -> None:
        super().__init__(count)
        self.close_agent_name: str | None = None

    async def aclose(self) -> None:
        self.closed = True
        self.close_agent_name = get_agent_name()


class TestGenAIContext(unittest.TestCase):
    def setUp(self) -> None:
        self._base_token = otel_context.attach(Context())

    def tearDown(self) -> None:
        self.assertTrue(is_root_invocation())
        self.assertIsNone(get_agent_name())
        self.assertIsNone(get_main_agent_name())
        self.assertIsNone(get_conversation_id())
        self.assertIsNone(get_genai_context())
        otel_context.detach(self._base_token)

    def test_single_and_nested_named_agents(self) -> None:
        self.assertTrue(is_root_invocation())
        with agent_invocation("root_agent", conversation_id="conv-1"):
            self.assertFalse(is_root_invocation())
            self.assertEqual(get_agent_name(), "root_agent")
            self.assertEqual(get_main_agent_name(), "root_agent")
            self.assertEqual(get_conversation_id(), "conv-1")
            self.assertEqual(
                get_genai_context(),
                GenAIContext(
                    agent_name="root_agent",
                    main_agent_name="root_agent",
                    main_agent_locked=True,
                    in_invocation=True,
                    conversation_id="conv-1",
                ),
            )
            self.assertEqual(
                get_agent_metric_attributes(),
                {
                    "gen_ai.agent.name": "root_agent",
                    "gen_ai.main_agent.name": "root_agent",
                },
            )
            with agent_invocation("specialist"):
                self.assertFalse(is_root_invocation())
                self.assertEqual(get_agent_name(), "specialist")
                self.assertEqual(get_main_agent_name(), "root_agent")
                self.assertEqual(get_conversation_id(), "conv-1")
            self.assertEqual(get_agent_name(), "root_agent")
            self.assertEqual(get_main_agent_name(), "root_agent")

    def test_unnamed_root_agent_not_hijacked_by_named_child(self) -> None:
        with agent_invocation(None):
            self.assertIsNone(get_agent_name())
            self.assertIsNone(get_main_agent_name())
            with agent_invocation("weather"):
                self.assertEqual(get_agent_name(), "weather")
                self.assertIsNone(get_main_agent_name())
                self.assertEqual(
                    get_agent_metric_attributes(),
                    {"gen_ai.agent.name": "weather"},
                )

    def test_named_root_clears_agent_name_for_unnamed_child(self) -> None:
        with agent_invocation("root_agent"):
            with agent_invocation(None):
                self.assertIsNone(get_agent_name())
                self.assertEqual(get_main_agent_name(), "root_agent")
                self.assertEqual(
                    get_agent_metric_attributes(),
                    {"gen_ai.main_agent.name": "root_agent"},
                )

    def test_empty_string_agent_name_normalized_to_none(self) -> None:
        with agent_invocation(""):
            self.assertIsNone(get_agent_name())
            self.assertIsNone(get_main_agent_name())
            self.assertEqual(get_agent_metric_attributes(), {})

    def test_pass_control_handoff_under_runner(self) -> None:
        recorded: list[dict[str, str]] = []

        with runner_invocation(main_agent_name="agent-a"):
            self.assertIsNone(get_agent_name())
            self.assertEqual(get_main_agent_name(), "agent-a")
            self.assertFalse(is_root_invocation())

            with agent_invocation("agent-a"):
                recorded.append(get_agent_metric_attributes())
            self.assertIsNone(get_agent_name())
            self.assertEqual(get_main_agent_name(), "agent-a")

            with agent_invocation("agent-b"):
                recorded.append(get_agent_metric_attributes())

        self.assertEqual(
            recorded,
            [
                {
                    "gen_ai.agent.name": "agent-a",
                    "gen_ai.main_agent.name": "agent-a",
                },
                {
                    "gen_ai.agent.name": "agent-b",
                    "gen_ai.main_agent.name": "agent-a",
                },
            ],
        )

    def test_nested_runner_preserves_outer_main_agent(self) -> None:
        with runner_invocation(main_agent_name="root_agent"):
            with agent_invocation("root_agent"):
                with runner_invocation(main_agent_name="specialist"):
                    self.assertIsNone(get_agent_name())
                    self.assertEqual(get_main_agent_name(), "root_agent")
                    with agent_invocation("specialist"):
                        self.assertEqual(get_agent_name(), "specialist")
                        self.assertEqual(get_main_agent_name(), "root_agent")

    def test_runner_without_known_starting_agent(self) -> None:
        with runner_invocation():
            self.assertIsNone(get_agent_name())
            self.assertIsNone(get_main_agent_name())
            self.assertFalse(is_root_invocation())
            with agent_invocation("first_agent"):
                self.assertEqual(get_agent_name(), "first_agent")
                self.assertEqual(get_main_agent_name(), "first_agent")
                with agent_invocation("sub_agent"):
                    self.assertEqual(get_agent_name(), "sub_agent")
                    self.assertEqual(get_main_agent_name(), "first_agent")

    def test_runner_explicit_none_locks_unnamed_main_agent(self) -> None:
        with runner_invocation(main_agent_name=None):
            with agent_invocation("child"):
                self.assertEqual(get_agent_name(), "child")
                self.assertIsNone(get_main_agent_name())

    def test_explicit_with_main_agent_and_override(self) -> None:
        server_ctx = with_main_agent("a2a_card_agent")
        token = otel_context.attach(server_ctx)
        try:
            self.assertTrue(is_root_invocation())
            self.assertIsNone(get_agent_name())
            self.assertEqual(get_main_agent_name(), "a2a_card_agent")
            # Without override, locked main_agent_name is preserved.
            unchanged = with_main_agent("ignored")
            self.assertEqual(get_main_agent_name(unchanged), "a2a_card_agent")
            overridden = with_main_agent("new_main", override=True)
            self.assertEqual(get_main_agent_name(overridden), "new_main")
            with agent_invocation("internal_root"):
                self.assertEqual(get_agent_name(), "internal_root")
                self.assertEqual(get_main_agent_name(), "a2a_card_agent")
        finally:
            otel_context.detach(token)

    def test_with_conversation_id_preserves_enclosing_on_empty(self) -> None:
        ctx = with_conversation_id("conv-1")
        self.assertEqual(get_conversation_id(ctx), "conv-1")
        self.assertTrue(is_root_invocation(ctx))

        self.assertEqual(
            get_conversation_id(with_conversation_id(None, context=ctx)),
            "conv-1",
        )
        self.assertEqual(
            get_conversation_id(with_conversation_id("", context=ctx)),
            "conv-1",
        )
        updated = with_conversation_id("conv-2", context=ctx)
        self.assertEqual(get_conversation_id(updated), "conv-2")

    def test_pure_context_builders_do_not_mutate_ambient(self) -> None:
        ctx = with_agent_invocation("pure_agent", conversation_id="conv-9")
        self.assertIsNone(get_agent_name())
        self.assertEqual(get_agent_name(ctx), "pure_agent")
        self.assertEqual(get_main_agent_name(ctx), "pure_agent")
        self.assertEqual(get_conversation_id(ctx), "conv-9")

        runner_ctx = with_runner_invocation(
            main_agent_name="runner_main", context=Context()
        )
        self.assertIsNone(get_agent_name(runner_ctx))
        self.assertEqual(get_main_agent_name(runner_ctx), "runner_main")

        suppressed = with_suppressed_operation("inference", context=ctx)
        self.assertTrue(is_operation_suppressed("inference", suppressed))
        tool_ctx = with_tool_invocation(context=suppressed)
        self.assertFalse(is_operation_suppressed("inference", tool_ctx))
        self.assertEqual(get_agent_name(tool_ctx), "pure_agent")

    def test_async_generator_handoff_no_caller_leak(self) -> None:
        llm_calls: list[dict[str, str]] = []
        caller_seen: list[tuple[str | None, str | None]] = []

        async def specialist_run() -> AsyncGenerator[str, None]:
            llm_calls.append(get_agent_metric_attributes())
            yield "specialist-answer"

        async def root_agent_run() -> AsyncGenerator[str, None]:
            llm_calls.append(get_agent_metric_attributes())
            yield "transfer-to-specialist"

        async def runner_run() -> AsyncGenerator[str, None]:
            async for ev in wrap_agent_async_generator(
                root_agent_run(), "root_agent"
            ):
                self.assertIsNone(get_agent_name())
                self.assertEqual(get_main_agent_name(), "root_agent")
                yield ev
            async for ev in wrap_agent_async_generator(
                specialist_run(), "weather_specialist"
            ):
                self.assertIsNone(get_agent_name())
                self.assertEqual(get_main_agent_name(), "root_agent")
                yield ev

        async def run() -> list[str]:
            stream = wrap_runner_async_generator(
                runner_run(), main_agent_name="root_agent"
            )
            events: list[str] = []
            async for ev in stream:
                caller_seen.append((get_agent_name(), get_main_agent_name()))
                events.append(ev)
            return events

        events = asyncio.run(run())
        self.assertEqual(
            events, ["transfer-to-specialist", "specialist-answer"]
        )
        self.assertEqual(caller_seen, [(None, None), (None, None)])
        self.assertEqual(
            llm_calls,
            [
                {
                    "gen_ai.agent.name": "root_agent",
                    "gen_ai.main_agent.name": "root_agent",
                },
                {
                    "gen_ai.agent.name": "weather_specialist",
                    "gen_ai.main_agent.name": "root_agent",
                },
            ],
        )

    def test_interleaved_async_generators_and_early_close(self) -> None:
        cleanup_seen: list[tuple[str | None, str | None]] = []

        async def make_agent(
            label: str,
        ) -> AsyncGenerator[tuple[str, str | None, str | None], None]:
            try:
                yield (label, get_agent_name(), get_main_agent_name())
                yield (label, get_agent_name(), get_main_agent_name())
            finally:
                cleanup_seen.append((get_agent_name(), get_main_agent_name()))

        async def run() -> tuple[
            tuple[str, str | None, str | None],
            tuple[str, str | None, str | None],
        ]:
            g1 = wrap_agent_async_generator(make_agent("1"), "agent_1")
            g2 = wrap_agent_async_generator(make_agent("2"), "agent_2")

            r1 = await g1.__anext__()
            self.assertIsNone(get_agent_name())
            r2 = await g2.__anext__()
            self.assertIsNone(get_agent_name())

            await g1.aclose()
            await g2.aclose()
            # Closing a second time is idempotent.
            await g1.aclose()
            return r1, r2

        r1, r2 = asyncio.run(run())
        self.assertEqual(r1, ("1", "agent_1", "agent_1"))
        self.assertEqual(r2, ("2", "agent_2", "agent_2"))
        self.assertEqual(
            cleanup_seen,
            [("agent_1", "agent_1"), ("agent_2", "agent_2")],
        )

    def test_async_generator_asend_and_athrow(self) -> None:
        handled: list[tuple[str, str | None]] = []

        async def echo_gen() -> AsyncGenerator[tuple[str, str | None], str]:
            try:
                val = yield ("ready", get_agent_name())
                yield (f"got:{val}", get_agent_name())
            except ValueError as err:
                handled.append((str(err), get_agent_name()))
                yield ("recovered", get_agent_name())

        async def run() -> tuple[
            tuple[str, str | None],
            tuple[str, str | None],
            tuple[str, str | None],
        ]:
            g = wrap_agent_async_generator(echo_gen(), "echo_agent")
            first = await g.__anext__()
            second = await g.asend("ping")
            third = await g.athrow(ValueError("oops"))
            await g.aclose()
            return first, second, third

        first, second, third = asyncio.run(run())
        self.assertEqual(first, ("ready", "echo_agent"))
        self.assertEqual(second, ("got:ping", "echo_agent"))
        self.assertEqual(third, ("recovered", "echo_agent"))
        self.assertEqual(handled, [("oops", "echo_agent")])

    def test_async_generator_preserves_inner_context_mutations(self) -> None:
        key = "test.rolling.key"

        async def mutating_gen() -> AsyncGenerator[object, None]:
            token = otel_context.attach(otel_context.set_value(key, "step-1"))
            try:
                yield otel_context.get_value(key)
                yield otel_context.get_value(key)
            finally:
                otel_context.detach(token)

        async def run() -> list[object]:
            g = wrap_agent_async_generator(mutating_gen(), "mutator")
            results: list[object] = []
            async for item in g:
                # Caller must not see inner context mutations between yields.
                self.assertIsNone(otel_context.get_value(key))
                self.assertIsNone(get_agent_name())
                results.append(item)
            return results

        self.assertEqual(asyncio.run(run()), ["step-1", "step-1"])

    def test_eager_capture_for_returned_async_generator(self) -> None:
        async def child_stream() -> AsyncGenerator[dict[str, str], None]:
            yield get_agent_metric_attributes()

        async def run() -> list[dict[str, str]]:
            with agent_invocation("parent_agent"):
                stream = wrap_agent_async_generator(
                    child_stream(), "child_agent"
                )
            self.assertIsNone(get_agent_name())
            return [item async for item in stream]

        items = asyncio.run(run())
        self.assertEqual(
            items,
            [
                {
                    "gen_ai.agent.name": "child_agent",
                    "gen_ai.main_agent.name": "parent_agent",
                }
            ],
        )

    def test_parallel_sub_agents_with_asyncio_gather(self) -> None:
        async def sub_agent(name: str) -> dict[str, str]:
            with agent_invocation(name):
                await asyncio.sleep(0.01)
                return get_agent_metric_attributes()

        async def run() -> list[dict[str, str]]:
            with agent_invocation("orchestrator"):
                return list(
                    await asyncio.gather(
                        sub_agent("flights"),
                        sub_agent("hotels"),
                    )
                )

        res = asyncio.run(run())
        self.assertEqual(
            res,
            [
                {
                    "gen_ai.agent.name": "flights",
                    "gen_ai.main_agent.name": "orchestrator",
                },
                {
                    "gen_ai.agent.name": "hotels",
                    "gen_ai.main_agent.name": "orchestrator",
                },
            ],
        )

    def test_streaming_llm_snapshot_outlives_agent_scope(self) -> None:
        recorded_metrics: list[dict[str, str]] = []

        def fake_llm_stream() -> list[str]:
            attrs = get_agent_metric_attributes()
            recorded_metrics.append(attrs)
            return ["hello", " world"]

        with agent_invocation("streamer"):
            chunks = fake_llm_stream()
        self.assertIsNone(get_agent_name())
        self.assertEqual(chunks, ["hello", " world"])
        self.assertEqual(
            recorded_metrics,
            [
                {
                    "gen_ai.agent.name": "streamer",
                    "gen_ai.main_agent.name": "streamer",
                }
            ],
        )

    def test_cross_task_async_generator_consumption_and_cancellation(
        self,
    ) -> None:
        seen_on_cancel: list[tuple[str | None, str | None]] = []

        async def slow_agent() -> AsyncGenerator[str | None, None]:
            try:
                yield get_agent_name()
                await asyncio.sleep(10)
                yield get_agent_name()
            except asyncio.CancelledError:
                seen_on_cancel.append(
                    (get_agent_name(), get_main_agent_name())
                )
                raise

        async def run() -> str | None:
            g = wrap_agent_async_generator(slow_agent(), "cross_task_agent")
            first = await asyncio.create_task(g.__anext__())
            task_b = asyncio.create_task(g.__anext__())
            await asyncio.sleep(0.01)
            task_b.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task_b
            await asyncio.create_task(g.aclose())
            return first

        first = asyncio.run(run())
        self.assertEqual(first, "cross_task_agent")
        self.assertEqual(
            seen_on_cancel,
            [("cross_task_agent", "cross_task_agent")],
        )

    def test_wrap_plain_async_iterator_and_aclose(self) -> None:
        async def run() -> tuple[
            list[tuple[int, str | None]],
            _ClosablePlainAsyncIter,
        ]:
            plain = _PlainAsyncIter()
            items = [
                x
                async for x in wrap_agent_async_generator(plain, "plain_agent")
            ]

            closable = _ClosablePlainAsyncIter()
            wrapped = wrap_agent_async_generator(closable, "closable_agent")
            first = await wrapped.__anext__()
            self.assertEqual(first, (1, "closable_agent"))
            await wrapped.aclose()
            return items, closable

        items, closable = asyncio.run(run())
        self.assertEqual(items, [(1, "plain_agent"), (2, "plain_agent")])
        self.assertTrue(closable.closed)
        self.assertEqual(closable.close_agent_name, "closable_agent")

    def test_wrap_plain_async_iterator_athrow_closes_and_raises(self) -> None:
        async def run() -> _ClosablePlainAsyncIter:
            closable = _ClosablePlainAsyncIter()
            wrapped = wrap_agent_async_generator(closable, "closable_agent")
            await wrapped.__anext__()
            with self.assertRaises(RuntimeError):
                await wrapped.athrow(RuntimeError("boom"))
            return closable

        closable = asyncio.run(run())
        self.assertTrue(closable.closed)
        self.assertEqual(closable.close_agent_name, "closable_agent")

    def test_layered_inference_suppression(self) -> None:
        self.assertFalse(is_operation_suppressed("inference"))
        with suppress_operation("inference"):
            self.assertTrue(is_operation_suppressed("inference"))
            with suppress_operation("inference"):
                self.assertTrue(is_operation_suppressed("inference"))
            self.assertTrue(is_operation_suppressed("inference"))
        self.assertFalse(is_operation_suppressed("inference"))

    def test_zero_dep_sdk_interop_both_directions(self) -> None:
        empty_mapping: dict[str, object] = {}
        markers: tuple[object, ...] = (
            True,
            empty_mapping,
            _DummyContextData(),
        )
        for marker in markers:
            token = otel_context.attach(
                otel_context.set_value(CLIENT_INFERENCE_CONTEXT_KEY, marker)
            )
            try:
                self.assertTrue(is_operation_suppressed("inference"))
                # Existing marker is preserved instead of overwritten with True.
                ctx = with_suppressed_operation("inference")
                self.assertIs(
                    otel_context.get_value(
                        CLIENT_INFERENCE_CONTEXT_KEY, context=ctx
                    ),
                    marker,
                )
            finally:
                otel_context.detach(token)

        with suppress_operation("inference"):
            self.assertIs(
                otel_context.get_value(CLIENT_INFERENCE_CONTEXT_KEY), True
            )

    def test_tool_boundary_clears_suppression_preserves_agent(self) -> None:
        with agent_invocation("research_agent"):
            with suppress_operation("inference"):
                self.assertTrue(is_operation_suppressed("inference"))

                with tool_invocation():
                    self.assertFalse(is_operation_suppressed("inference"))
                    self.assertEqual(
                        get_agent_metric_attributes(),
                        {
                            "gen_ai.agent.name": "research_agent",
                            "gen_ai.main_agent.name": "research_agent",
                        },
                    )
                    with suppress_operation("inference"):
                        self.assertTrue(is_operation_suppressed("inference"))

                self.assertTrue(is_operation_suppressed("inference"))

    def test_cross_operation_independence_and_clear_all(self) -> None:
        with suppress_operation("retrieval"):
            self.assertTrue(is_operation_suppressed("retrieval"))
            self.assertFalse(is_operation_suppressed("embedding"))
            self.assertFalse(is_operation_suppressed("embeddings"))
            self.assertFalse(is_operation_suppressed("inference"))
            self.assertFalse(is_operation_suppressed("fetch_response"))

        ctx = Context()
        for key in (
            CLIENT_INFERENCE_CONTEXT_KEY,
            CLIENT_EMBEDDING_CONTEXT_KEY,
            CLIENT_RETRIEVAL_CONTEXT_KEY,
            CLIENT_FETCH_RESPONSE_CONTEXT_KEY,
        ):
            ctx = otel_context.set_value(key, True, context=ctx)
        cleared = clear_client_operations(ctx)
        for op in ("inference", "embedding", "retrieval", "fetch_response"):
            self.assertFalse(is_operation_suppressed(op, context=cleared))

    def test_unknown_operation_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            is_operation_suppressed("unknown_op")
        with self.assertRaises(ValueError):
            with_suppressed_operation("unknown_op")

    def test_invalid_or_false_suppression_marker_ignored(self) -> None:
        for bad_val in ("invalid-data", False, 123):
            token = otel_context.attach(
                otel_context.set_value(CLIENT_INFERENCE_CONTEXT_KEY, bad_val)
            )
            try:
                self.assertFalse(is_operation_suppressed("inference"))
            finally:
                otel_context.detach(token)


if __name__ == "__main__":
    unittest.main()
