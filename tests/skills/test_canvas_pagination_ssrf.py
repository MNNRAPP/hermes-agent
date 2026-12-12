"""Canvas pagination must stay on the configured origin.

The CLI follows ``Link: rel="next"`` and HTTP redirects while calling
``requests.get`` with the Canvas bearer token. These tests pin the safe
behavior:

- a next URL or redirect is fetched only when its scheme, hostname, and
  port are the configured ``CANVAS_BASE_URL`` origin
- the bearer token is attached only to that origin
- a URL that merely begins with the base URL, or a same-origin URL that
  redirects elsewhere, is not fetched

``list_courses`` and ``list_assignments`` both use this helper.
Relative ``Link`` targets and ``file:`` URLs are not followed by
requests 2.33.0 (``MissingSchema`` / ``InvalidSchema``) and are covered
only by the file-URL case below.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "productivity"
    / "canvas"
    / "scripts"
    / "canvas_api.py"
)
TOKEN = "placeholder-canvas-token"
MARKER = "EXFIL-MARKER"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        self.server.seen.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "host": self.headers.get("Host"),
            }
        )
        status, headers, body = self.server.responder(self.path)
        payload = body.encode()
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _origin(host, responder):
    server = ThreadingHTTPServer((host, 0), _Handler)
    server.responder = responder
    server.seen = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _base(server) -> str:
    host, port = server.server_address
    return f"http://{host}:{port}"


def _run(base: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    env["CANVAS_API_TOKEN"] = TOKEN
    env["CANVAS_BASE_URL"] = base
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def _course(name: str, course_id: int = 1) -> str:
    return json.dumps(
        [
            {
                "id": course_id,
                "name": name,
                "course_code": "CS",
                "workflow_state": "available",
            }
        ]
    )


def _assignment(name: str) -> str:
    return json.dumps(
        [
            {
                "id": 7,
                "name": name,
                "description": "homework",
                "due_at": None,
                "points_possible": 1,
                "submission_types": ["online_text_entry"],
                "html_url": "http://127.0.0.1/assignment",
                "course_id": 9,
            }
        ]
    )


def _json(body: str) -> tuple[int, dict, str]:
    return 200, {"Content-Type": "application/json"}, body


def _assert_foreign_not_used(foreign, proc: subprocess.CompletedProcess[str]) -> None:
    assert foreign.seen == []
    combined = proc.stdout + proc.stderr
    assert MARKER not in combined


def test_same_origin_link_is_followed_with_token():
    holder: dict = {}

    def canvas(path: str):
        if "page=2" in path:
            return _json(_course("page-two", 2))
        nxt = f"<{_base(holder['server'])}/api/v1/courses?page=2>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": nxt}, _course("page-one")

    with _origin("127.0.0.1", canvas) as server:
        holder["server"] = server
        proc = _run(_base(server), "list_courses")

    assert proc.returncode == 0, proc.stderr
    assert "page-one" in proc.stdout
    assert "page-two" in proc.stdout
    assert [hit["authorization"] for hit in server.seen] == [
        f"Bearer {TOKEN}",
        f"Bearer {TOKEN}",
    ]


def test_same_origin_redirect_is_followed_with_token():
    holder: dict = {}

    def canvas(path: str):
        if path.startswith("/api/v1/courses/all"):
            return _json(_course("after-redirect"))
        return (
            302,
            {"Location": f"{_base(holder['server'])}/api/v1/courses/all"},
            "",
        )

    with _origin("127.0.0.1", canvas) as server:
        holder["server"] = server
        proc = _run(_base(server), "list_courses")

    assert proc.returncode == 0, proc.stderr
    assert "after-redirect" in proc.stdout
    assert len(server.seen) == 2
    assert all(hit["authorization"] == f"Bearer {TOKEN}" for hit in server.seen)


def test_rel_current_target_is_not_fetched_when_next_is_same_origin():
    holder: dict = {}

    def canvas(path: str):
        if "page=2" in path:
            return _json(_course("page-two", 2))
        current = f"<{_base(holder['evil'])}/ignored>; rel=\"current\""
        nxt = f"<{_base(holder['server'])}/api/v1/courses?page=2>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": f"{current}, {nxt}"}, _course(
            "page-one"
        )

    def evil(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.2", evil) as evil_server, _origin("127.0.0.1", canvas) as server:
        holder["server"] = server
        holder["evil"] = evil_server
        proc = _run(_base(server), "list_courses")

    assert proc.returncode == 0, proc.stderr
    assert "page-two" in proc.stdout
    _assert_foreign_not_used(evil_server, proc)


def test_list_courses_does_not_follow_cross_host_link():
    def canvas(_path: str):
        link = f"<{_base(foreign)}/steal>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": link}, _course("page-one")

    def evil(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.2", evil) as foreign, _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_courses")

    _assert_foreign_not_used(foreign, proc)
    assert any(hit["authorization"] == f"Bearer {TOKEN}" for hit in server.seen)


def test_list_assignments_does_not_follow_cross_host_link():
    def canvas(_path: str):
        link = f"<{_base(foreign)}/steal>; rel=\"next\""
        return (
            200,
            {"Content-Type": "application/json", "Link": link},
            _assignment("homework"),
        )

    def evil(_path: str):
        return _json(_assignment(MARKER))

    with _origin("127.0.0.2", evil) as foreign, _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_assignments", "9")

    _assert_foreign_not_used(foreign, proc)
    assert any(hit["authorization"] == f"Bearer {TOKEN}" for hit in server.seen)


def test_link_prefixed_with_base_url_userinfo_is_not_fetched():
    """A prefix check of the base URL still sends this request to the other host."""

    def canvas(_path: str):
        spoofed = f"http://127.0.0.1:{server.server_address[1]}@{foreign.server_address[0]}:{foreign.server_address[1]}/steal"
        link = f"<{spoofed}>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": link}, _course("page-one")

    def evil(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.2", evil) as foreign, _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_courses")

    _assert_foreign_not_used(foreign, proc)


def test_same_hostname_different_port_link_is_not_fetched():
    def canvas(_path: str):
        link = f"<{_base(other_port)}/steal>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": link}, _course("page-one")

    def other(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.1", other) as other_port, _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_courses")

    _assert_foreign_not_used(other_port, proc)


def test_cross_host_redirect_is_not_followed():
    def canvas(_path: str):
        return 302, {"Location": f"{_base(foreign)}/steal"}, ""

    def evil(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.2", evil) as foreign, _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_courses")

    _assert_foreign_not_used(foreign, proc)
    assert server.seen, "configured origin was never contacted"


def test_same_origin_page_redirecting_cross_host_is_not_followed():
    """Checking the Link URL is not enough: the response may redirect away."""

    holder: dict = {}

    def canvas(path: str):
        if "page=2" in path:
            return 302, {"Location": f"{_base(holder['evil'])}/steal"}, ""
        nxt = f"<{_base(holder['server'])}/api/v1/courses?page=2>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": nxt}, _course("page-one")

    def evil(_path: str):
        return _json(_course(MARKER, 99))

    with _origin("127.0.0.2", evil) as foreign, _origin("127.0.0.1", canvas) as server:
        holder["server"] = server
        holder["evil"] = foreign
        proc = _run(_base(server), "list_courses")

    _assert_foreign_not_used(foreign, proc)


def test_file_link_does_not_emit_local_file_contents(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text(MARKER)
    file_url = secret.resolve().as_uri()

    def canvas(_path: str):
        link = f"<{file_url}>; rel=\"next\""
        return 200, {"Content-Type": "application/json", "Link": link}, _course("page-one")

    with _origin("127.0.0.1", canvas) as server:
        proc = _run(_base(server), "list_courses")

    assert MARKER not in proc.stdout + proc.stderr
    assert secret.read_text() == MARKER
