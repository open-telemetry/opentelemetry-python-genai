# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that an instrumented stream behaves like the stream it wraps.

A stream wrapper sits between the application and an SDK stream, a generator
or an async generator. Whatever it records, the application must see the same
stream: the same items, the same exceptions with the same chaining, the same
close methods, and the same state after ``close()`` or after leaving a
``with`` block. Inside a ``with`` block the scenarios iterate what
``__enter__`` returned, as the application does.

Each scenario opens a fresh stream from a factory, drives it the way an
application would, and records what the application observes. Run the
scenarios on the uninstrumented and the instrumented stream and compare::

    assert_stream_parity(
        raw=lambda: make_stream(),
        instrumented=lambda: MyStreamWrapper(make_stream(), invocation),
    )

When the instrumented stream comes from a patched SDK call, record the
uninstrumented side before instrumenting::

    raw = record_stream_behavior(lambda: client.chat.completions.create(**kw))
    with instrument(OpenAIInstrumentor(), ...):
        instrumented = record_stream_behavior(
            lambda: client.chat.completions.create(**kw)
        )
    assert_same_stream_behavior(raw, instrumented)

Pass ``closed`` to also compare whether the resource behind the stream, such
as the HTTP response, is closed at the end of each scenario. A resource that
keeps serving buffered data after it is closed hides a wrapper that never
closes it.

Exceptions are compared by type and by how each links to the next along
their ``__cause__`` / ``__context__`` chain, not by message: messages of
protocol errors name the object's class, which differs between a stream and
its proxy.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "StreamBehavior",
    "assert_async_stream_parity",
    "assert_same_stream_behavior",
    "assert_stream_parity",
    "record_async_stream_behavior",
    "record_stream_behavior",
]

# A stream that yields more items fails the check, so a stream that never ends
# can't hang the test.
_MAX_ITEMS = 10_000

_Outcome = tuple[Any, ...]
_Normalize = Callable[[Any], Any]
_Closed = Callable[[], bool]


class _CallerError(Exception):
    """Raised by the application inside ``with`` blocks and thrown into streams."""


@dataclass
class StreamBehavior:
    """What the application observed, per scenario."""

    scenarios: dict[str, list[_Outcome]] = field(default_factory=dict)


def _same(item: Any) -> Any:
    return item


def _error(
    error: BaseException, raised: BaseException | None = None
) -> _Outcome:
    chain: list[tuple[type[BaseException], str | None, bool]] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        following: BaseException | None = None
        link: str | None = None
        if current.__cause__ is not None:
            following, link = current.__cause__, "cause"
        elif (
            current.__context__ is not None
            and not current.__suppress_context__
        ):
            following, link = current.__context__, "context"
        chain.append((type(current), link, current.__suppress_context__))
        current = following
    if raised is None:
        return ("raise", tuple(chain))
    return ("raise", tuple(chain), error is raised)


def _returned(result: Any, stream: Any) -> _Outcome:
    if result is None:
        return ("return", None)
    return ("return", "stream" if result is stream else "other")


def _methods(stream: Any, names: tuple[str, ...]) -> _Outcome:
    return ("methods", tuple(name for name in names if hasattr(stream, name)))


class _TooLong(AssertionError):
    pass


def _too_long() -> _TooLong:
    return _TooLong(f"stream did not end within {_MAX_ITEMS} items")


class _Scenarios:
    def __init__(
        self,
        open_stream: Callable[[], Any],
        normalize: _Normalize,
        closed: _Closed | None,
    ):
        self._open_stream = open_stream
        self._normalize = normalize
        self._closed = closed
        # Held until the scenario is recorded, so ``closed`` sees what the
        # stream did and not what garbage collection did.
        self._stream: Any = None

    def recorded(self, outcomes: list[_Outcome]) -> list[_Outcome]:
        if self._closed is not None:
            outcomes.append(("closed", self._closed()))
        self._stream = None
        return outcomes


def _format(behavior: list[_Outcome]) -> str:
    return "\n      ".join(repr(outcome) for outcome in behavior)


def assert_same_stream_behavior(
    raw: StreamBehavior, instrumented: StreamBehavior
) -> None:
    """Fail with every scenario where the two streams behaved differently."""
    differences: list[str] = []
    for name in sorted(raw.scenarios.keys() | instrumented.scenarios.keys()):
        expected = raw.scenarios.get(name, [])
        actual = instrumented.scenarios.get(name, [])
        if expected != actual:
            differences.append(
                f"  {name}:\n"
                f"    uninstrumented:\n      {_format(expected)}\n"
                f"    instrumented:\n      {_format(actual)}"
            )
    if differences:
        raise AssertionError(
            "instrumented stream behaves differently from the uninstrumented one\n"
            + "\n".join(differences)
        )


# ---------------------------------------------------------------- sync streams


class _SyncScenarios(_Scenarios):
    def _open(self) -> Any:
        self._stream = self._open_stream()
        return self._stream

    def _read(self, read: Callable[[], Any]) -> _Outcome:
        try:
            item = read()
        except StopIteration:
            return ("stop",)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return _error(error)
        return ("item", self._normalize(item))

    def drain(self) -> list[_Outcome]:
        stream = self._open()
        outcomes = [_methods(stream, ("close", "send", "throw"))]
        try:
            iterator = iter(stream)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return [*outcomes, _error(error)]
        for _ in range(_MAX_ITEMS + 1):
            outcomes.append(self._read(lambda: next(iterator)))
            if outcomes[-1][0] != "item":
                break
        else:
            raise _too_long()
        # Reading past the end must end (or fail) the same way again.
        outcomes.append(self._read(lambda: next(iterator)))
        return outcomes

    def close(self) -> list[_Outcome]:
        stream = self._open()
        if not hasattr(stream, "close"):
            return [("missing", "close")]
        try:
            iterator = iter(stream)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return [_error(error)]
        outcomes = [self._read(lambda: next(iterator))]
        try:
            outcomes.append(_returned(stream.close(), stream))
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error))
        outcomes.append(self._read(lambda: next(iterator)))
        return outcomes

    def with_exit(self, fail: bool) -> list[_Outcome]:
        stream = self._open()
        raised = _CallerError()
        outcomes: list[_Outcome] = []
        iterator: Any = None
        try:
            with stream as entered:
                outcomes.append(_returned(entered, stream))
                # Iterate what ``__enter__`` returned, as the application does.
                iterator = iter(entered)
                outcomes.append(self._read(lambda: next(iterator)))
                if fail:
                    raise raised
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error, raised))
        if iterator is None:
            return outcomes
        # Leaving the block closes the stream only if the stream itself does.
        outcomes.append(self._read(lambda: next(iterator)))
        return outcomes

    def with_drained(self) -> list[_Outcome]:
        stream = self._open()
        outcomes: list[_Outcome] = []
        try:
            # Stream errors reach ``__exit__``, which must not swallow them.
            with stream as entered:
                iterator = iter(entered)
                for _ in range(_MAX_ITEMS + 1):
                    try:
                        item = next(iterator)
                    except StopIteration:
                        break
                    outcomes.append(("item", self._normalize(item)))
                else:
                    raise _too_long()
            outcomes.append(("exit",))
        except _TooLong:
            raise
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error))
        return outcomes

    def send(self) -> list[_Outcome]:
        stream = self._open()
        if not hasattr(stream, "send"):
            return [("missing", "send")]
        outcomes = [self._read(lambda: next(stream))]
        outcomes.append(self._read(lambda: stream.send(None)))
        return outcomes

    def throw(self) -> list[_Outcome]:
        stream = self._open()
        if not hasattr(stream, "throw"):
            return [("missing", "throw")]
        raised = _CallerError()
        outcomes = [self._read(lambda: next(stream))]
        try:
            outcomes.append(("item", self._normalize(stream.throw(raised))))
        except StopIteration:
            outcomes.append(("stop",))
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error, raised))
        outcomes.append(self._read(lambda: next(stream)))
        return outcomes


def record_stream_behavior(
    open_stream: Callable[[], Any],
    *,
    normalize: _Normalize = _same,
    closed: _Closed | None = None,
) -> StreamBehavior:
    """Drive fresh synchronous streams from ``open_stream`` through each scenario.

    ``normalize`` maps each item to a comparable value; items are compared
    with ``==`` by default. ``closed``, if given, reports whether the resource
    behind the last opened stream is closed; it is recorded at the end of each
    scenario. Raises ``AssertionError`` if a stream does not end within
    10,000 items.
    """
    scenarios = _SyncScenarios(open_stream, normalize, closed)
    return StreamBehavior(
        {
            "drain": scenarios.recorded(scenarios.drain()),
            "close": scenarios.recorded(scenarios.close()),
            "with": scenarios.recorded(scenarios.with_exit(fail=False)),
            "with, caller raises": scenarios.recorded(
                scenarios.with_exit(fail=True)
            ),
            "with, drained": scenarios.recorded(scenarios.with_drained()),
            "send": scenarios.recorded(scenarios.send()),
            "throw": scenarios.recorded(scenarios.throw()),
        }
    )


def assert_stream_parity(
    raw: Callable[[], Any],
    instrumented: Callable[[], Any],
    *,
    normalize: _Normalize = _same,
    closed: _Closed | None = None,
) -> None:
    """Assert that streams from both factories behave the same for the application."""
    assert_same_stream_behavior(
        record_stream_behavior(raw, normalize=normalize, closed=closed),
        record_stream_behavior(
            instrumented, normalize=normalize, closed=closed
        ),
    )


# --------------------------------------------------------------- async streams


class _AsyncScenarios(_Scenarios):
    async def _open(self) -> Any:
        stream = self._open_stream()
        if inspect.isawaitable(stream):
            stream = await stream
        self._stream = stream
        return stream

    async def _read(self, read: Callable[[], Any]) -> _Outcome:
        try:
            item = await read()
        except StopAsyncIteration:
            return ("stop",)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return _error(error)
        return ("item", self._normalize(item))

    async def drain(self) -> list[_Outcome]:
        stream = await self._open()
        outcomes = [
            _methods(stream, ("aclose", "close", "asend", "athrow")),
        ]
        try:
            iterator = aiter(stream)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return [*outcomes, _error(error)]
        for _ in range(_MAX_ITEMS + 1):
            outcomes.append(await self._read(lambda: anext(iterator)))
            if outcomes[-1][0] != "item":
                break
        else:
            raise _too_long()
        outcomes.append(await self._read(lambda: anext(iterator)))
        return outcomes

    async def close(self, name: str) -> list[_Outcome]:
        stream = await self._open()
        if not hasattr(stream, name):
            return [("missing", name)]
        try:
            iterator = aiter(stream)
        except Exception as error:  # pylint: disable=broad-exception-caught
            return [_error(error)]
        outcomes = [await self._read(lambda: anext(iterator))]
        try:
            result = getattr(stream, name)()
            # Async streams disagree on whether ``close`` is a coroutine;
            # the application sees which one it got.
            awaitable = inspect.isawaitable(result)
            if awaitable:
                result = await result
            outcomes.append(("awaitable", awaitable))
            outcomes.append(_returned(result, stream))
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error))
        outcomes.append(await self._read(lambda: anext(iterator)))
        return outcomes

    async def with_exit(self, fail: bool) -> list[_Outcome]:
        stream = await self._open()
        raised = _CallerError()
        outcomes: list[_Outcome] = []
        iterator: Any = None
        try:
            async with stream as entered:
                outcomes.append(_returned(entered, stream))
                iterator = aiter(entered)
                outcomes.append(await self._read(lambda: anext(iterator)))
                if fail:
                    raise raised
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error, raised))
        if iterator is None:
            return outcomes
        outcomes.append(await self._read(lambda: anext(iterator)))
        return outcomes

    async def with_drained(self) -> list[_Outcome]:
        stream = await self._open()
        outcomes: list[_Outcome] = []
        try:
            async with stream as entered:
                iterator = aiter(entered)
                for _ in range(_MAX_ITEMS + 1):
                    try:
                        item = await anext(iterator)
                    except StopAsyncIteration:
                        break
                    outcomes.append(("item", self._normalize(item)))
                else:
                    raise _too_long()
            outcomes.append(("exit",))
        except _TooLong:
            raise
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error))
        return outcomes

    async def asend(self) -> list[_Outcome]:
        stream = await self._open()
        if not hasattr(stream, "asend"):
            return [("missing", "asend")]
        outcomes = [await self._read(lambda: anext(stream))]
        outcomes.append(await self._read(lambda: stream.asend(None)))
        return outcomes

    async def athrow(self) -> list[_Outcome]:
        stream = await self._open()
        if not hasattr(stream, "athrow"):
            return [("missing", "athrow")]
        raised = _CallerError()
        outcomes = [await self._read(lambda: anext(stream))]
        try:
            outcomes.append(
                ("item", self._normalize(await stream.athrow(raised)))
            )
        except StopAsyncIteration:
            outcomes.append(("stop",))
        except Exception as error:  # pylint: disable=broad-exception-caught
            outcomes.append(_error(error, raised))
        outcomes.append(await self._read(lambda: anext(stream)))
        return outcomes


async def record_async_stream_behavior(
    open_stream: Callable[[], Any],
    *,
    normalize: _Normalize = _same,
    closed: _Closed | None = None,
) -> StreamBehavior:
    """Async counterpart of :func:`record_stream_behavior`.

    ``open_stream`` may return the stream or an awaitable resolving to it,
    such as the coroutine of an async SDK call.
    """
    scenarios = _AsyncScenarios(open_stream, normalize, closed)
    return StreamBehavior(
        {
            "drain": scenarios.recorded(await scenarios.drain()),
            "aclose": scenarios.recorded(await scenarios.close("aclose")),
            "close": scenarios.recorded(await scenarios.close("close")),
            "async with": scenarios.recorded(
                await scenarios.with_exit(fail=False)
            ),
            "async with, caller raises": scenarios.recorded(
                await scenarios.with_exit(fail=True)
            ),
            "async with, drained": scenarios.recorded(
                await scenarios.with_drained()
            ),
            "asend": scenarios.recorded(await scenarios.asend()),
            "athrow": scenarios.recorded(await scenarios.athrow()),
        }
    )


async def assert_async_stream_parity(
    raw: Callable[[], Any],
    instrumented: Callable[[], Any],
    *,
    normalize: _Normalize = _same,
    closed: _Closed | None = None,
) -> None:
    """Async counterpart of :func:`assert_stream_parity`."""
    assert_same_stream_behavior(
        await record_async_stream_behavior(
            raw, normalize=normalize, closed=closed
        ),
        await record_async_stream_behavior(
            instrumented, normalize=normalize, closed=closed
        ),
    )
