# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import http.client
import http.server
import io
import tarfile
import threading
import types
import urllib.request
from pathlib import Path

from opentelemetry.test_util_genai._setup_weaver import (
    _download_and_extract,
    _HTTPSConnection,
    _UnpatchedHTTPSHandler,
)


def _build_tar_gz_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        payload = b"hello"
        info = tarfile.TarInfo(name="root-dir/file.txt")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_download_and_extract_bypasses_http_client_descriptor_patch(
    tmp_path: Path,
) -> None:
    """_download_and_extract must bypass descriptor-based http.client patches (e.g. vcrpy)."""
    archive_bytes = _build_tar_gz_bytes()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(archive_bytes)))
            self.end_headers()
            self.wfile.write(archive_bytes)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    original_module_class = http.client.__class__

    class _BlockedHTTPConnection:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("patched http.client.HTTPConnection was used")

    class _DescriptorPatchedModule(types.ModuleType):
        # Mimics vcrpy._patch_connection_module: a class-level data descriptor
        # shadows unittest.mock.patch.object writes into http.client.__dict__.
        @property
        def HTTPConnection(self) -> type:
            return _BlockedHTTPConnection

        @HTTPConnection.setter
        def HTTPConnection(self, _value: object) -> None:
            pass

    target = tmp_path / "extracted"
    try:
        http.client.__class__ = _DescriptorPatchedModule
        _download_and_extract(
            f"http://127.0.0.1:{port}/archive.tar.gz",
            target,
            label="test-archive",
        )
    finally:
        http.client.__class__ = original_module_class
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert (target / "file.txt").read_text(encoding="utf-8") == "hello"


def test_unpatched_https_handler_bypasses_descriptor_patch() -> None:
    original_module_class = http.client.__class__
    seen_classes: list[object] = []

    class _BlockedHTTPSConnection:
        pass

    class _DescriptorPatchedModule(types.ModuleType):
        @property
        def HTTPSConnection(self) -> type:
            return _BlockedHTTPSConnection

        @HTTPSConnection.setter
        def HTTPSConnection(self, _value: object) -> None:
            pass

    class _RecordingHTTPSHandler(_UnpatchedHTTPSHandler):
        def do_open(self, http_class, req, **http_conn_args):  # type: ignore[override]
            seen_classes.append(http_class)
            return http_class  # type: ignore[return-value]

    try:
        http.client.__class__ = _DescriptorPatchedModule
        _RecordingHTTPSHandler().https_open(
            urllib.request.Request("https://example.invalid/archive.tar.gz")
        )
    finally:
        http.client.__class__ = original_module_class

    assert seen_classes == [_HTTPSConnection]
