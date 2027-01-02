# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Record request iterator values as the SDK consumes them."""

from __future__ import annotations

import logging
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    MutableMapping,
    Sequence,
)
from functools import wraps
from io import IOBase
from typing import TYPE_CHECKING, TypeVar, cast

if TYPE_CHECKING:

    class _ObjectProxy:
        __wrapped__: object

        def __init__(self, wrapped: object) -> None: ...

else:
    try:
        from wrapt import ObjectProxy as _ObjectProxy
    except ModuleNotFoundError as exc:
        raise ImportError(
            "opentelemetry.util.genai.iterator_capture requires the 'wrapt' extra. "
            "Install it with: pip install 'opentelemetry-util-genai[wrapt]'"
        ) from exc

_logger = logging.getLogger(__name__)
_InputT = TypeVar("_InputT")
_ResultT = TypeVar("_ResultT")
UNCONSUMED: object = object()
"""Snapshot placeholder for an iterator the SDK has not read."""


class _Node:
    """A captured request value, with depth capped to avoid recursion errors."""

    _MAX_DEPTH = 64

    @staticmethod
    def capture(value: object, ancestors: set[int], depth: int = 0) -> _Node:
        if depth >= _Node._MAX_DEPTH:
            return _Node(value, unavailable=True)
        if isinstance(value, IOBase):
            return _Node(value)
        if isinstance(value, Iterator):
            return _IteratorNode(cast("Iterator[object]", value), depth)
        if isinstance(value, AsyncIterator):
            return _AsyncIteratorNode(
                cast("AsyncIterator[object]", value), depth
            )
        if isinstance(value, AsyncIterable):
            return _AsyncIterableNode(
                cast("AsyncIterable[object]", value), depth
            )
        if type(value) not in (dict, list, tuple):
            return _Node(value)
        value_id = id(value)
        if value_id in ancestors:
            return _Node(value, unavailable=True)
        ancestors.add(value_id)
        try:
            if type(value) is dict:
                mapping = cast("dict[object, object]", value)
                children = {
                    key: _Node.capture(item, ancestors, depth + 1)
                    for key, item in mapping.items()
                }
                wrapped = {
                    key: child.wrapped for key, child in children.items()
                }
                return _Node(
                    mapping
                    if all(
                        wrapped[key] is item for key, item in mapping.items()
                    )
                    else wrapped,
                    children,
                )
            sequence = cast("Sequence[object]", value)
            items = [
                _Node.capture(item, ancestors, depth + 1) for item in sequence
            ]
            wrapped_items = [item.wrapped for item in items]
            wrapped_sequence: object = value
            if any(
                new is not old for new, old in zip(wrapped_items, sequence)
            ):
                wrapped_sequence = (
                    tuple(wrapped_items)
                    if type(value) is tuple
                    else wrapped_items
                )
            return _Node(wrapped_sequence, items)
        finally:
            ancestors.remove(value_id)

    def __init__(
        self,
        wrapped: object,
        children: dict[object, _Node] | list[_Node] | None = None,
        *,
        unavailable: bool = False,
    ) -> None:
        self.wrapped: object = wrapped
        self.children: dict[object, _Node] | list[_Node] | None = children
        self.unavailable: bool = unavailable

    @property
    def complete(self) -> bool:
        if self.unavailable:
            return False
        children = self.children
        if isinstance(children, dict):
            return all(child.complete for child in children.values())
        if isinstance(children, list):
            return all(child.complete for child in children)
        return True

    def snapshot(self, unconsumed: object) -> object:
        if self.unavailable:
            return unconsumed
        children = self.children
        if isinstance(children, dict):
            return {
                key: child.snapshot(unconsumed)
                for key, child in children.items()
            }
        if isinstance(children, list):
            items = [child.snapshot(unconsumed) for child in children]
            return tuple(items) if isinstance(self.wrapped, tuple) else items
        return self.wrapped


class _ConsumedNode(_Node):
    """Base for nodes that record the values an iterator yields."""

    def __init__(self, iterator: object, depth: int) -> None:
        super().__init__(iterator)
        self.depth: int = depth
        self.items: list[_Node] = []
        self.started: bool = False
        self.exhausted: bool = False

    @property
    def complete(self) -> bool:
        return self.exhausted and all(item.complete for item in self.items)

    def snapshot(self, unconsumed: object) -> object:
        if not self.started:
            return unconsumed
        return [item.snapshot(unconsumed) for item in self.items]


class _IteratorNode(_ConsumedNode):
    def __init__(self, iterator: Iterator[object], depth: int) -> None:
        super().__init__(iterator, depth)
        self.wrapped = _RecordingIterator(iterator, self)


class _RecordingIterator(_ObjectProxy):
    _self_node: _IteratorNode

    def __init__(
        self, iterator: Iterator[object], node: _IteratorNode
    ) -> None:
        super().__init__(iterator)
        self._self_node = node

    def __iter__(self) -> _RecordingIterator:
        return self

    def __next__(self) -> object:
        iterator = cast("Iterator[object]", self.__wrapped__)
        return self._self_advance(lambda: next(iterator))

    def send(self, value: object) -> object:
        send = cast(
            "Callable[[object], object]", getattr(self.__wrapped__, "send")
        )
        return self._self_advance(lambda: send(value))

    def throw(self, *args: object) -> object:
        throw = cast(
            "Callable[..., object]", getattr(self.__wrapped__, "throw")
        )
        return self._self_advance(lambda: throw(*args))

    def _self_advance(self, advance: Callable[[], object]) -> object:
        node = self._self_node
        node.started = True
        try:
            item = advance()
        except StopIteration:
            node.exhausted = True
            raise
        # Snapshot before the next advance: generators can mutate and yield
        # the same dictionary repeatedly.
        captured = _Node.capture(item, set(), node.depth + 1)
        node.items.append(captured)
        return captured.wrapped


class _AsyncIteratorNode(_ConsumedNode):
    def __init__(self, iterator: AsyncIterator[object], depth: int) -> None:
        super().__init__(iterator, depth)
        self.source: AsyncIterator[object] = iterator
        self.wrapped = _RecordingAsyncIterator(iterator, self)


class _RecordingAsyncIterator(_ObjectProxy):
    _self_node: _AsyncIteratorNode

    def __init__(
        self, iterator: AsyncIterator[object], node: _AsyncIteratorNode
    ) -> None:
        super().__init__(iterator)
        self._self_node = node

    def __aiter__(self) -> _RecordingAsyncIterator:
        # The source may set itself up here, or hand out another iterator.
        source = cast("AsyncIterator[object]", self.__wrapped__)
        iterator = aiter(source)
        if iterator is source:
            return self
        return _RecordingAsyncIterator(iterator, self._self_node)

    async def __anext__(self) -> object:
        iterator = cast("AsyncIterator[object]", self.__wrapped__)
        return await self._self_advance(lambda: anext(iterator))

    if TYPE_CHECKING:
        # Declared for type checkers only. Defining them for real would make
        # every wrapped iterator advertise names that plain ones lack, and
        # callers that pick a generator path from ``hasattr`` would then fail.
        async def asend(self, value: object) -> object: ...

        async def athrow(self, *args: object) -> object: ...

    else:

        def __getattr__(self, name: str) -> object:
            # Forwards like ``wrapt.ObjectProxy.__getattr__``, except for the
            # generator methods: those are served here, and only when the
            # wrapped iterator has them, so a send or a throw is recorded too.
            method = getattr(
                object.__getattribute__(self, "__wrapped__"), name
            )
            if name not in ("asend", "athrow"):
                return method

            @wraps(method)
            async def advance(*args: object, **kwargs: object) -> object:
                return await self._self_advance(
                    lambda: method(*args, **kwargs)
                )

            return advance

    async def _self_advance(
        self, advance: Callable[[], Awaitable[object]]
    ) -> object:
        node = self._self_node
        node.started = True
        try:
            item = await advance()
        except StopAsyncIteration:
            node.exhausted = True
            raise
        # Snapshot before the next advance, for the same reason as the
        # synchronous wrapper: a generator can yield the same dict twice.
        captured = _Node.capture(item, set(), node.depth + 1)
        node.items.append(captured)
        return captured.wrapped


class _AsyncIterableNode(_Node):
    def __init__(self, iterable: AsyncIterable[object], depth: int) -> None:
        super().__init__(iterable)
        self.depth: int = depth
        self.source: AsyncIterable[object] = iterable
        self.iterator: _AsyncIteratorNode | None = None
        self.wrapped = _RecordingAsyncIterable(iterable, self)

    @property
    def complete(self) -> bool:
        return self.iterator is not None and self.iterator.complete

    def snapshot(self, unconsumed: object) -> object:
        if self.iterator is None:
            return unconsumed
        return self.iterator.snapshot(unconsumed)

    def iterate(self) -> _RecordingAsyncIterator:
        """Wrap the iterator the iterable hands out, once per iteration."""
        # A fresh node per iterator: re-iterables keep yielding after one pass,
        # and the last pass is the one the snapshot reports. A source that
        # returns the same iterator again resumes it, so its node is kept.
        iterator = aiter(self.source)
        if self.iterator is None or self.iterator.source is not iterator:
            self.iterator = _AsyncIteratorNode(iterator, self.depth)
        return cast("_RecordingAsyncIterator", self.iterator.wrapped)


class _RecordingAsyncIterable(_ObjectProxy):
    _self_node: _AsyncIterableNode

    def __init__(
        self, iterable: AsyncIterable[object], node: _AsyncIterableNode
    ) -> None:
        super().__init__(iterable)
        self._self_node = node

    def __aiter__(self) -> _RecordingAsyncIterator:
        # ``__aiter__`` is only called when the SDK starts reading, so nothing
        # is pulled before that. No ``__anext__`` here: adding one would make
        # the proxy look like an iterator its wrapped object is not.
        return self._self_node.iterate()


class IteratorCapture:
    """Capture input iterators as the SDK consumes them.

    Wrap iterators and async iterables in the input, synchronous or not,
    including those nested in built-in dicts, lists, and tuples. Copy
    containers that need wrappers; leave the originals, files, and other
    objects untouched. Store consumed values in memory, copying each yielded
    container.

    Read ``snapshot()`` or ``extract()`` after the SDK call, including on
    failure. Iterator exceptions propagate unchanged. Disabled captures pass
    the input through unchanged and return ``None`` snapshots.
    """

    def __init__(
        self,
        value: object,
        enabled: bool = True,
    ) -> None:
        self.property_name: str | None = None
        self._node: _Node | None = (
            _Node.capture(value, set()) if enabled else None
        )
        self.wrapped: object = self._node.wrapped if self._node else value

    @classmethod
    def from_property(
        cls,
        properties: MutableMapping[str, object],
        property_name: str,
        enabled: bool = True,
    ) -> IteratorCapture:
        """Replace one property's value; leave missing properties absent."""
        present = property_name in properties
        capture = cls(properties.get(property_name), enabled and present)
        capture.property_name = property_name
        if enabled and present:
            properties[property_name] = capture.wrapped
        return capture

    @property
    def complete(self) -> bool:
        """True if capture succeeded and all captured iterators are exhausted."""
        return self._node is not None and self._node.complete

    def snapshot(self, *, unconsumed: object = UNCONSUMED) -> object:
        """Return a snapshot without advancing iterators.

        Each iterator becomes a list of items consumed so far. Unread
        iterators, cycles, and values beyond the depth limit become
        ``unconsumed``.
        Empty iterators become ``[]`` after the SDK reads them.
        Disabled or missing properties return ``None``.
        """
        return self._node.snapshot(unconsumed) if self._node else None

    def extract(
        self, extractor: Callable[[_InputT | None], _ResultT]
    ) -> _ResultT | None:
        """Pass a snapshot to ``extractor`` and return its result.

        The extractor must accept lists for consumed iterators, ``()`` for
        unread or unavailable values, and ``None`` for disabled or missing
        properties. Log snapshot or conversion errors and return ``None``.
        """
        try:
            snapshot = cast("_InputT | None", self.snapshot(unconsumed=()))
            return extractor(snapshot)
        except Exception:
            # Extractors should handle user input defensively, but cannot guard
            # against every unexpected value or custom object. Extraction often
            # runs in finally blocks and its errors must not hide SDK failures.
            _logger.debug(
                "Failed to extract %s",
                self.property_name or "captured input",
                exc_info=True,
            )
            return None
