# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the capture that records the reads made on a request body."""

from __future__ import annotations

import io

import pytest
from botocore.utils import determine_content_length

from opentelemetry.instrumentation.genai.bedrock._body_capture import (
    BodyCapture,
    capture_body,
)


class RecordingBody(io.BytesIO):
    """A seekable file-like request body that records the calls made on it.

    It is a real ``io.IOBase``, as a body the SDKs accept has to be, and as the
    bodies callers pass in usually are (``io.BytesIO``, an open file).
    ``chunk_size`` limits how much a single read returns, which is how a body
    that is only read in parts is reproduced.
    """

    def __init__(
        self,
        data: bytes,
        *,
        position: int = 0,
        chunk_size: int | None = None,
    ) -> None:
        super().__init__(data)
        self._chunk_size = chunk_size
        self._calls: list[str] = []
        self.seek(position)

    @property
    def calls(self) -> tuple[str, ...]:
        """Every call made on the body, in order."""
        return tuple(self._calls)

    def read(self, size: int | None = -1) -> bytes:
        if self._chunk_size is not None and (
            size is None or size < 0 or size > self._chunk_size
        ):
            size = self._chunk_size
        data = super().read(size)
        self._calls.append(f"read({size})")
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        position = super().seek(offset, whence)
        self._calls.append(f"seek({offset}, {whence})")
        return position

    def tell(self) -> int:
        position = super().tell()
        self._calls.append("tell")
        return position


DATA = b'{"max_tokens": 50, "temperature": 0.3}'


def read_pass(body: BodyCapture, start: int = 0) -> bytes:
    """Read a body the way botocore reads one: measure it, then read it out."""
    body.seek(0, 2)
    body.tell()
    body.seek(start)
    chunks: list[bytes] = []
    while chunk := body.read(1024 * 1024):
        chunks.append(chunk)
    body.seek(start)
    return b"".join(chunks)


def test_records_the_pass_the_sdk_makes() -> None:
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None

    assert read_pass(capture) == DATA
    assert capture._self_snapshot() == DATA


def test_records_a_seekable_body_when_seek_returns_none() -> None:
    """botocore measures these streams via ``tell()``, not ``seek()``'s return."""

    class NoneReturningSeekBody(RecordingBody):
        def seek(self, offset: int, whence: int = 0) -> None:
            super().seek(offset, whence)

    capture = capture_body(NoneReturningSeekBody(DATA))
    assert capture is not None

    assert determine_content_length(capture) == len(DATA)
    assert capture.tell() == 0
    assert capture.read() == DATA
    assert capture._self_snapshot() == DATA


def test_snapshot_reads_nothing() -> None:
    """The snapshot comes from what was recorded, never from the body."""
    body = RecordingBody(DATA)
    capture = capture_body(body)
    assert capture is not None
    read_pass(capture)
    calls_before = body.calls

    assert capture._self_snapshot() == DATA
    assert capture._self_snapshot() == DATA
    assert body.calls == calls_before


def test_capture_adds_no_calls_of_its_own() -> None:
    """Every call on the proxy is a call the test made, in the same order."""
    body = RecordingBody(DATA, chunk_size=8)
    capture = capture_body(body)
    assert capture is not None
    body.seek(0, 2)
    body.seek(0)
    while capture.read(8):
        pass
    capture.seek(0)

    # The constructor positions the body, which is the first call recorded.
    calls = body.calls[1:]
    assert calls[:2] == ("seek(0, 2)", "seek(0, 0)")
    assert set(calls[2:-1]) == {"read(8)"}
    assert calls[-1] == "seek(0, 0)"
    # The capture calls tell() only when the test does, here never.
    assert "tell" not in calls
    assert capture._self_snapshot() == DATA


def test_stops_after_the_first_complete_pass() -> None:
    """A retry rereads the body, and cannot duplicate what was recorded."""
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None
    read_pass(capture)

    for _ in range(3):
        capture.seek(0)
        while capture.read(8):
            pass

    assert capture._self_snapshot() == DATA


def test_records_a_pass_that_ends_at_the_measured_length() -> None:
    """A sender that stops at Content-Length needs no end-of-stream read.

    aiohttp measures a file it can ``fstat``, sends exactly that many bytes and
    returns, so the last read is a full one and no read returns nothing.
    """
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None

    capture.seek(0, 2)
    capture.seek(0)
    assert capture.read(len(DATA)) == DATA

    assert capture._self_snapshot() == DATA


def test_records_a_pass_read_in_parts() -> None:
    capture = capture_body(RecordingBody(DATA, chunk_size=7))
    assert capture is not None
    capture.seek(0, 2)
    capture.seek(0)
    chunks: list[bytes] = []
    while chunk := capture.read(7):
        chunks.append(chunk)

    assert b"".join(chunks) == DATA
    assert capture._self_snapshot() == DATA


def test_records_from_the_position_the_body_starts_at() -> None:
    """A body positioned part way in sends the rest, which is the payload."""
    capture = capture_body(RecordingBody(b"PAD!" + DATA, position=4))
    assert capture is not None

    assert read_pass(capture, start=4) == DATA
    assert capture._self_snapshot() == DATA


def test_a_body_larger_than_the_limit_is_left_uncaptured() -> None:
    capture = capture_body(RecordingBody(DATA), max_bytes=len(DATA) - 1)
    assert capture is not None
    read_pass(capture)

    assert capture._self_snapshot() is None


def test_a_body_of_exactly_the_limit_is_kept() -> None:
    capture = capture_body(RecordingBody(DATA), max_bytes=len(DATA))
    assert capture is not None
    read_pass(capture)

    assert capture._self_snapshot() == DATA


def test_a_text_body_is_not_captured() -> None:
    capture = capture_body(io.StringIO(DATA.decode()))
    assert capture is not None
    capture.seek(0)
    while capture.read(1024):
        pass

    assert capture._self_snapshot() is None


def test_a_partial_pass_yields_nothing() -> None:
    """Reading to the middle of the body is not a pass over it."""
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None
    capture.seek(0)
    capture.read(8)

    assert capture._self_snapshot() is None


def test_a_body_read_without_a_seek_is_recorded() -> None:
    """Reads start where the body was positioned, so the pass is the payload."""
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None
    while capture.read(1024):
        pass

    assert capture._self_snapshot() == DATA


def test_a_body_without_read_and_seek_is_not_wrapped() -> None:
    """Wrapping would give botocore methods the caller's object never had."""

    class OneShot:
        def read(self) -> bytes:
            return DATA

    assert capture_body(OneShot()) is None
    assert capture_body(None) is None
    assert capture_body(DATA) is None


def test_the_proxy_is_transparent() -> None:
    capture = capture_body(RecordingBody(DATA))
    assert capture is not None

    assert isinstance(capture, io.BytesIO)
    assert capture.read(4) == DATA[:4]
    assert capture.tell() == 4
    assert capture.seek(0) == 0
    assert hasattr(capture, "getvalue")


def test_a_failing_read_is_raised_unchanged() -> None:
    """A body that stops reading raises its own error through the proxy."""

    class BreakingBody(RecordingBody):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.reads = 0

        def read(self, size: int | None = -1) -> bytes:
            if self.reads:
                raise OSError("body is not readable")
            self.reads = 1
            return super().read(size)

    body = BreakingBody(DATA)
    capture = capture_body(body)
    assert capture is not None
    capture.seek(0)
    assert capture.read(4) == DATA[:4]

    with pytest.raises(OSError, match="body is not readable"):
        capture.read(len(DATA))
    assert capture._self_snapshot() is None
