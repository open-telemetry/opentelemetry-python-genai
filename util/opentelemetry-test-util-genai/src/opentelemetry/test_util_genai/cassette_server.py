# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

"""HTTP server that replays VCR cassettes for conformance scenarios.

A scenario selects cassettes through its base URL:
``${MOCK_SERVER_URL}/cassettes/<name>[,<name>...]/<api path>``. Requests are
replayed with vcrpy, matched on method, path and query against the named
cassettes in order. Every interaction is replayed once; name a cassette twice
to replay it twice. Once all of them have been replayed, the next request
starts over, so several scenarios can share a cassette list.

Run as ``genai-cassette-server --port <port> --cassettes <dir>``. A relative
``--cassettes`` directory is resolved against the workspace root, since the
conformance runner starts the server from wherever pytest was invoked.
"""

from __future__ import annotations

import argparse
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from vcr import matchers
from vcr.cassette import Cassette
from vcr.errors import UnhandledHTTPRequestError
from vcr.request import Request
from vcr.serialize import deserialize
from vcr.serializers import yamlserializer

_logger = logging.getLogger(__name__)

_PREFIX = "/cassettes/"
# Recorded bodies are stored decoded, so framing headers no longer apply.
_DROPPED_RESPONSE_HEADERS = frozenset(
    {"content-encoding", "content-length", "transfer-encoding", "connection"}
)


class _ConcatenatingPersister:
    """Loads ``<dir>/a,b`` as the interactions of ``a.yaml`` then ``b.yaml``."""

    @staticmethod
    def load_cassette(
        cassette_path: str, serializer: Any
    ) -> tuple[list[Any], list[Any]]:
        path = Path(cassette_path)
        requests: list[Any] = []
        responses: list[Any] = []
        for name in path.name.split(","):
            text = (path.parent / f"{name}.yaml").read_text(encoding="utf-8")
            loaded_requests, loaded_responses = deserialize(text, serializer)
            requests.extend(loaded_requests)
            responses.extend(loaded_responses)
        return requests, responses

    @staticmethod
    def save_cassette(
        cassette_path: str, cassette_dict: Any, serializer: Any
    ) -> None:
        raise RuntimeError(
            f"replay never records, but {cassette_path} was saved"
        )


class _Replayer:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        self._cassettes: dict[str, Cassette] = {}

    def _cassette(self, names: str) -> Cassette:
        with self._lock:
            cassette = self._cassettes.get(names)
            if cassette is None or cassette.all_played:
                self._cassettes[names] = Cassette.load(
                    path=str(self._directory / names),
                    serializer=yamlserializer,
                    persister=_ConcatenatingPersister,
                    record_mode="none",
                    match_on=(matchers.method, matchers.path, matchers.query),
                )
            return self._cassettes[names]

    def replay(
        self, names: str, method: str, target: str, body: bytes
    ) -> dict[str, Any]:
        request = Request(method, f"http://replay{target}", body or None, {})
        return self._cassette(names).play_response(request)


def _handler(replayer: _Replayer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _handle(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b""
            if self.path == "/health":
                self._send(200, {}, b"ok")
                return
            if not self.path.startswith(_PREFIX):
                self._send_error(
                    f"expected {_PREFIX}<name>/..., got {self.path}"
                )
                return
            names, _, rest = self.path[len(_PREFIX) :].partition("/")
            try:
                response = replayer.replay(
                    unquote(names), self.command, f"/{rest}", body
                )
            except (UnhandledHTTPRequestError, OSError) as error:
                self._send_error(str(error))
                return
            recorded = response["body"]["string"]
            self._send(
                response["status"]["code"],
                response["headers"],
                recorded if isinstance(recorded, bytes) else recorded.encode(),
            )

        def _send(
            self,
            status: int,
            headers: dict[str, str | list[str]],
            body: bytes,
        ) -> None:
            self.send_response(status)
            for name, values in headers.items():
                if name.lower() in _DROPPED_RESPONSE_HEADERS:
                    continue
                # Headers rewritten by a cassette scrubber are plain strings.
                for value in [values] if isinstance(values, str) else values:
                    self.send_header(name, value)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, message: str) -> None:
            _logger.warning(message)
            self._send(
                404,
                {"content-type": ["text/plain; charset=utf-8"]},
                message.encode("utf-8"),
            )

        def log_message(self, format: str, *args: Any) -> None:
            _logger.info(format, *args)

        do_GET = _handle
        do_POST = _handle
        do_DELETE = _handle

    return Handler


def _workspace_root() -> Path:
    for ancestor in Path(__file__).resolve().parents:
        if (ancestor / "versions.env").is_file():
            return ancestor
    raise RuntimeError(f"versions.env not found above {__file__}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--cassettes", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    directory: Path = args.cassettes
    if not directory.is_absolute():
        directory = _workspace_root() / directory
    if not directory.is_dir():
        parser.error(f"cassette directory {directory} does not exist")
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), _handler(_Replayer(directory))
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
