# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the reads the SDK makes of a file-like request body."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Protocol, TypeGuard

if TYPE_CHECKING:
    # ``wrapt.ObjectProxy`` is not subscriptable at runtime on the oldest
    # supported wrapt, so the generic form is only used for typing.
    class _ObjectProxy:
        __wrapped__: SeekableBody

        def __init__(self, wrapped: SeekableBody) -> None: ...

else:
    from wrapt import ObjectProxy as _ObjectProxy

#: Bytes kept at most; a larger body yields no snapshot.
_MAX_BYTES = 1024 * 1024

#: Methods the proxy shadows, and therefore the ones a body must already
#: expose to be wrapped.
_STREAM_METHODS = ("read", "seek")


#: What a read may return at runtime; a text or non-blocking body is rejected
#: from the capture but still forwarded untouched.
_ReadData = bytes | bytearray | str | None


class SeekableBody(Protocol):
    """A request body the SDK can read and reposition."""

    def read(self, size: int | None = -1) -> bytes: ...

    def seek(self, offset: int, whence: int = 0) -> int | None: ...


def _is_seekable_body(body: object) -> TypeGuard[SeekableBody]:
    """Whether *body* exposes the stream methods the proxy shadows."""
    return all(callable(getattr(body, name, None)) for name in _STREAM_METHODS)


def capture_body(
    body: object, *, max_bytes: int = _MAX_BYTES
) -> BodyCapture | None:
    """Wrap *body* in a capture if it is a seekable file-like object.

    A body without ``read`` and ``seek`` is passed to the SDK as it is:
    wrapping it would give botocore methods the caller's object never had.
    """
    if not _is_seekable_body(body):
        return None
    return BodyCapture(body, max_bytes=max_bytes)


class BodyCapture(_ObjectProxy):
    """A proxy that records the first complete pass over a file-like body.

    Only ``read`` is recorded: ``readinto`` and the other read methods bypass
    the capture. A pass that does not run from its first position through end
    of stream, or one larger than ``max_bytes``, yields no snapshot rather
    than a partial one.
    """

    def __init__(
        self, wrapped: SeekableBody, *, max_bytes: int = _MAX_BYTES
    ) -> None:
        super().__init__(wrapped)
        # ``_self_`` attributes stay on the proxy, never on the wrapped object.
        self._self_max_bytes = max_bytes
        self._self_buffer = bytearray()
        self._self_start: int | None = None
        self._self_end: int | None = None
        self._self_complete = False
        self._self_usable = True

    def read(self, size: int | None = -1) -> bytes:
        data = self.__wrapped__.read(size)
        self._self_record_safely(data, size)
        return data

    def seek(self, offset: int, whence: int = 0) -> int | None:
        position = self.__wrapped__.seek(offset, whence)
        self._self_track_seek_safely(position, whence)
        return position

    def _self_snapshot(self) -> bytes | None:
        """The recorded bytes, or ``None`` if the pass was not usable."""
        if self._self_complete and self._self_usable:
            return bytes(self._self_buffer)
        return None

    def _self_record_safely(self, data: _ReadData, size: int | None) -> None:
        try:
            self._self_record(data, size)
        except Exception:
            # Recording is telemetry; it must never break the SDK call.
            self._self_usable = False

    def _self_record(self, data: _ReadData, size: int | None) -> None:
        if self._self_complete or not self._self_usable:
            return

        if not isinstance(data, (bytes, bytearray)):
            # A text body, or a non-blocking stream that returned nothing.
            self._self_usable = False
            return

        if not data:
            # An empty read ends the pass, unless it asked for nothing:
            # read(0) returns nothing without reaching the end.
            if size != 0:
                self._self_complete = True
            return

        if len(self._self_buffer) + len(data) > self._self_max_bytes:
            self._self_usable = False
            self._self_buffer.clear()
            return

        self._self_buffer += data
        if size is None or size < 0:
            # read() and read(-1) read through end of stream in one call.
            self._self_complete = True
        elif (
            self._self_end is not None
            and self._self_start is not None
            and self._self_start + len(self._self_buffer) >= self._self_end
        ):
            # The read reached the length the SDK measured for itself, so the
            # stream is fully read even without a read that returns nothing.
            self._self_complete = True

    def _self_track_seek_safely(
        self, position: int | None, whence: int
    ) -> None:
        try:
            self._self_track_seek(position, whence)
        except Exception:
            self._self_usable = False

    def _self_track_seek(self, position: int | None, whence: int) -> None:
        if self._self_complete or not self._self_usable:
            return

        if not isinstance(position, int):
            # botocore gets positions through ``tell()`` and does not require
            # ``seek()`` to return one. The capture cannot infer a contiguous
            # pass across this seek, but a later full read can still complete.
            self._self_buffer.clear()
            self._self_start = None
            self._self_end = None
            return

        if whence == io.SEEK_END and position >= 0:
            # A seek to the end reports the stream's length, which tells the
            # capture where a complete pass finishes.
            self._self_end = position

        if self._self_start is None or (
            position != self._self_start + len(self._self_buffer)
        ):
            # The stream moved away from the end of what was recorded, so what
            # the capture holds is not one contiguous pass over the body. Start
            # again from here.
            self._self_buffer.clear()
            self._self_start = position
