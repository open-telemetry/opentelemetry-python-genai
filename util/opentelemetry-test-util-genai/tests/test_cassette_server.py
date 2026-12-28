# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import http.client
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from opentelemetry.test_util_genai.cassette_server import _handler, _Replayer


def _cassette(uri: str, body: str) -> str:
    return f"""interactions:
- request:
    body: null
    headers: {{}}
    method: POST
    uri: {uri}
  response:
    body:
      string: '{body}'
    headers:
      Content-Type:
      - application/json
      Content-Length:
      - '999'
      openai-organization: test_openai_org_id
    status:
      code: 200
      message: OK
version: 1
"""


@pytest.fixture(name="server")
def fixture_server(tmp_path: Path) -> Iterator[ThreadingHTTPServer]:
    (tmp_path / "first.yaml").write_text(
        _cassette("https://api.example.com/v1/chat", '{"n": 1}')
    )
    (tmp_path / "second.yaml").write_text(
        _cassette("https://api.example.com/v1/chat", '{"n": 2}')
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _handler(_Replayer(tmp_path))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _post(
    server: ThreadingHTTPServer, path: str
) -> tuple[int, bytes, http.client.HTTPMessage]:
    connection = http.client.HTTPConnection(*server.server_address[:2])
    try:
        connection.request("POST", path, body=b"{}")
        response = connection.getresponse()
        return response.status, response.read(), response.headers
    finally:
        connection.close()


def test_replays_named_cassettes_in_order(server: ThreadingHTTPServer) -> None:
    path = "/cassettes/first,second/v1/chat"
    assert _post(server, path)[1] == b'{"n": 1}'
    assert _post(server, path)[1] == b'{"n": 2}'


def test_starts_over_once_every_interaction_was_replayed(
    server: ThreadingHTTPServer,
) -> None:
    assert _post(server, "/cassettes/first/v1/chat")[1] == b'{"n": 1}'
    assert _post(server, "/cassettes/first/v1/chat")[1] == b'{"n": 1}'


def test_unmatched_request_is_not_found(server: ThreadingHTTPServer) -> None:
    assert _post(server, "/cassettes/first/v1/other")[0] == 404
    assert _post(server, "/cassettes/missing/v1/chat")[0] == 404
    assert _post(server, "/v1/chat")[0] == 404


def test_sends_recorded_headers(server: ThreadingHTTPServer) -> None:
    status, body, headers = _post(server, "/cassettes/first/v1/chat")

    assert status == 200
    assert headers.get_all("openai-organization") == ["test_openai_org_id"]
    assert headers.get_all("content-length") == [str(len(body))]
    assert headers["content-type"] == "application/json"
