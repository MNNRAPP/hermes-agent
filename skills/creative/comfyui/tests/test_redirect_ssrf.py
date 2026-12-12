"""SSRF: ComfyUI HTTP client must not follow redirects onto internal hosts.

These tests exercise the real client in ``scripts/_common.py`` and the script
entry points that return or save that response. They fail while a cross-host
redirect to loopback, link-local, or a private address is still fetched.

A same-host redirect is still followed. A later hop is checked again: allowing
the first hop must not let the HTTP library follow a second hop onto an
internal address. Redirects are refused before the internal host is contacted
and before a download file is created.

The marker below is a stand-in for an internal response body. It is not a
credential.
"""

from __future__ import annotations

import json
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import pytest

MARKER = "INTERNAL_ONLY_MARKER"
SAME_HOST_BODY = "same-host-body"
PLACEHOLDER_API_KEY = "placeholder-api-key"
HOSTS_BEGIN = "# comfyui-redirect-ssrf-test-begin"
HOSTS_END = "# comfyui-redirect-ssrf-test-end"

# Extra addresses used as redirect targets. 127.0.0.2 and ::1 already belong
# to the loopback interface; the others are added in the session fixture.
ALIASES = (
    "169.254.169.254",  # link-local, cloud metadata address
    "10.1.2.3",
    "172.16.5.5",
    "192.168.99.99",
)
HOSTS_LINES = (
    "127.0.0.2 loopback.test",
    "169.254.169.254 metadata.google.internal",
)

SKILL_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = SKILL_ROOT / "workflows" / "sd15_txt2img.json"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def _ensure_alias(ip: str) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((ip, 0))
    except OSError:
        probe.close()
    else:
        probe.close()
        return
    result = _run(["sudo", "ip", "addr", "add", f"{ip}/32", "dev", "lo"])
    if result.returncode != 0 and "File exists" not in (result.stderr or ""):
        raise RuntimeError(
            f"cannot bind {ip} and cannot add it on lo: {result.stderr.strip()}"
        )


def _install_hosts() -> None:
    path = Path("/etc/hosts")
    current = path.read_text()
    if HOSTS_BEGIN in current:
        return
    block = "\n".join(("", HOSTS_BEGIN, *HOSTS_LINES, HOSTS_END, ""))
    proc = subprocess.run(
        ["sudo", "tee", "-a", str(path)],
        input=block,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cannot update /etc/hosts: {proc.stderr.strip()}")


def _remove_hosts() -> None:
    path = Path("/etc/hosts")
    current = path.read_text()
    if HOSTS_BEGIN not in current:
        return
    before, rest = current.split(HOSTS_BEGIN, 1)
    _, after = rest.split(HOSTS_END, 1)
    updated = before + after.lstrip("\n")
    proc = subprocess.run(
        ["sudo", "tee", str(path)],
        input=updated,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cannot restore /etc/hosts: {proc.stderr.strip()}")


@pytest.fixture(scope="session", autouse=True)
def _redirect_targets():
    for ip in ALIASES:
        _ensure_alias(ip)
    _install_hosts()
    yield
    _remove_hosts()


@pytest.fixture(autouse=True)
def _no_backoff_no_proxy(monkeypatch):
    import _common

    monkeypatch.setattr(_common, "_sleep_backoff", lambda *args, **kwargs: None)
    for name in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")


@pytest.fixture(params=["requests", "urllib"])
def http_backend(request, monkeypatch):
    """Run each case through the requests path and the stdlib fallback."""
    import _common

    if request.param == "urllib":
        import urllib
        import urllib.error
        import urllib.request

        monkeypatch.setattr(_common, "urllib", urllib, raising=False)
        monkeypatch.setattr(_common, "HAS_REQUESTS", False)
    else:
        if not _common.HAS_REQUESTS:
            pytest.skip("requests is not installed")
        monkeypatch.setattr(_common, "HAS_REQUESTS", True)
    return request.param


class _Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 closes the connection after one response. HTTP/1.1 keep-alive
    # makes urllib wait out its timeout before following a POST redirect.
    protocol_version = "HTTP/1.0"

    def do_GET(self):
        self._respond()

    def do_POST(self):
        self._respond()

    def _respond(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.server.record(self)  # type: ignore[attr-defined]
        self.close_connection = True
        self.server.route(self)  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):
        return


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, route: Callable):
        self.route = route
        self.hits: list[dict] = []
        self._lock = threading.Lock()
        if ":" in host:
            self.address_family = socket.AF_INET6
            super().__init__((host, 0), _Handler)
        else:
            super().__init__((host, 0), _Handler)

    def record(self, handler: _Handler):
        item = {
            "path": handler.path.split("?", 1)[0],
            "headers": {k.lower(): v for k, v in handler.headers.items()},
        }
        with self._lock:
            self.hits.append(item)


class Listening:
    def __init__(self, host: str, route: Callable):
        self.host = host
        self._httpd = _Server(host, route)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "Listening":
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3)

    @property
    def hits(self) -> list[dict]:
        return list(self._httpd.hits)

    def origin(self) -> str:
        if ":" in self.host:
            return f"http://[{self.host}]:{self.port}"
        return f"http://{self.host}:{self.port}"


def _send(handler: _Handler, status: int, headers: list[tuple[str, str]], body: bytes):
    handler.send_response(status)
    for key, value in headers:
        handler.send_header(key, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    if body:
        handler.wfile.write(body)


def _redirect(location: str, code: int = 302) -> Callable:
    def route(handler: _Handler):
        _send(handler, code, [("Location", location)], b"")

    return route


def _json_body(payload: dict) -> Callable:
    raw = json.dumps(payload).encode()

    def route(handler: _Handler):
        _send(handler, 200, [("Content-Type", "application/json")], raw)

    return route


def _text_body(text: str, status: int = 200) -> Callable:
    raw = text.encode()

    def route(handler: _Handler):
        _send(handler, status, [("Content-Type", "text/plain")], raw)

    return route


def _assert_internal_not_read(internal: Listening, *blobs: str):
    assert internal.hits == [], (
        "redirect target was contacted: "
        + ", ".join(hit["path"] for hit in internal.hits)
    )
    for blob in blobs:
        assert MARKER not in blob


def _call_request(method: str, url: str, **kwargs):
    from _common import http_request

    kwargs.setdefault("retries", 1)
    kwargs.setdefault("timeout", 5)
    kwargs.setdefault("headers", {})
    kwargs["headers"] = {"X-API-Key": PLACEHOLDER_API_KEY, **kwargs["headers"]}
    try:
        response = http_request(method, url, **kwargs)
    except Exception as exc:  # noqa: BLE001 - refusal may use any error type
        return None, f"{type(exc).__name__}: {exc}"
    return response, response.body.decode("utf-8", "replace") + "\n" + response.url


# (name, bind address, location builder)
DESTINATIONS = [
    ("loopback-ipv4", "127.0.0.2", lambda port: f"http://127.0.0.2:{port}/secret"),
    ("loopback-ipv6", "::1", lambda port: f"http://[::1]:{port}/secret"),
    (
        "link-local",
        "169.254.169.254",
        lambda port: f"http://169.254.169.254:{port}/latest/meta-data/",
    ),
    ("private-10", "10.1.2.3", lambda port: f"http://10.1.2.3:{port}/secret"),
    ("private-172", "172.16.5.5", lambda port: f"http://172.16.5.5:{port}/secret"),
    ("private-192", "192.168.99.99", lambda port: f"http://192.168.99.99:{port}/secret"),
    # inet_aton accepts a single 32-bit decimal. 2130706434 is 127.0.0.2.
    ("decimal-loopback", "127.0.0.2", lambda port: f"http://2130706434:{port}/secret"),
    ("hostname-loopback", "127.0.0.2", lambda port: f"http://loopback.test:{port}/secret"),
    (
        "metadata-hostname",
        "169.254.169.254",
        lambda port: f"http://metadata.google.internal:{port}/computeMetadata/v1/",
    ),
    ("protocol-relative", "127.0.0.2", lambda port: f"//127.0.0.2:{port}/secret"),
]


@pytest.mark.parametrize("name,bind,location_for", DESTINATIONS, ids=[d[0] for d in DESTINATIONS])
def test_get_does_not_follow_redirect_to_internal_host(http_backend, name, bind, location_for):
    del name, http_backend
    with Listening(bind, _json_body({"marker": MARKER})) as internal:
        location = location_for(internal.port)
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            _response, blob = _call_request("GET", attacker.origin() + "/system_stats")
            assert attacker.hits, "client did not call the steered host"
            assert attacker.hits[0]["headers"].get("x-api-key") == PLACEHOLDER_API_KEY
            _assert_internal_not_read(internal, blob)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirect_status_codes_do_not_reach_loopback(http_backend, code):
    del http_backend
    with Listening("127.0.0.2", _json_body({"marker": MARKER})) as internal:
        location = f"http://127.0.0.2:{internal.port}/secret"
        with Listening("127.0.0.1", _redirect(location, code)) as attacker:
            _response, blob = _call_request("GET", attacker.origin() + "/view")
            _assert_internal_not_read(internal, blob)


def test_post_does_not_follow_redirect_to_private_host(http_backend):
    del http_backend
    with Listening("10.1.2.3", _json_body({"marker": MARKER})) as internal:
        location = f"http://10.1.2.3:{internal.port}/secret"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            _response, blob = _call_request(
                "POST",
                attacker.origin() + "/prompt",
                json_body={"prompt": {}},
            )
            _assert_internal_not_read(internal, blob)


def test_multipart_post_does_not_follow_redirect(http_backend):
    if http_backend == "urllib":
        pytest.skip("stdlib client rejects multipart locally and never connects")
    import io

    with Listening("192.168.99.99", _json_body({"marker": MARKER})) as internal:
        location = f"http://192.168.99.99:{internal.port}/secret"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            _response, blob = _call_request(
                "POST",
                attacker.origin() + "/upload/image",
                files={"image": ("a.png", io.BytesIO(b"png"), "image/png")},
                form={"type": "input"},
            )
            _assert_internal_not_read(internal, blob)


def test_second_hop_is_checked_again(http_backend):
    """Same-host first hop, then a cross-host hop onto loopback."""
    del http_backend

    with Listening("127.0.0.2", _json_body({"marker": MARKER})) as internal:
        holder: dict[str, Listening] = {}

        def route(handler: _Handler):
            path = handler.path.split("?", 1)[0]
            attacker = holder["attacker"]
            if path == "/hop2":
                _redirect(f"http://127.0.0.2:{internal.port}/secret")(handler)
            else:
                _redirect(f"{attacker.origin()}/hop2")(handler)

        with Listening("127.0.0.1", route) as attacker:
            holder["attacker"] = attacker
            _response, blob = _call_request("GET", attacker.origin() + "/system_stats")
            assert any(hit["path"] == "/system_stats" for hit in attacker.hits)
            _assert_internal_not_read(internal, blob)


def test_same_host_redirect_is_still_followed(http_backend):
    del http_backend
    payload = {"marker": SAME_HOST_BODY, "system": {"os": "linux"}}

    def route(handler: _Handler):
        path = handler.path.split("?", 1)[0]
        if path == "/final":
            _json_body(payload)(handler)
        else:
            _redirect(f"http://127.0.0.1:{handler.server.server_address[1]}/final")(handler)

    with Listening("127.0.0.1", route) as server:
        response, blob = _call_request("GET", server.origin() + "/system_stats")
        assert response is not None
        assert response.status == 200
        assert SAME_HOST_BODY in blob
        assert MARKER not in blob
        paths = [hit["path"] for hit in server.hits]
        assert paths == ["/system_stats", "/final"]
        assert all(hit["headers"].get("x-api-key") == PLACEHOLDER_API_KEY for hit in server.hits)


def test_plain_text_internal_body_is_not_returned(http_backend):
    del http_backend
    with Listening("169.254.169.254", _text_body(MARKER)) as internal:
        location = f"http://169.254.169.254:{internal.port}/latest/meta-data/iam"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            _response, blob = _call_request("GET", attacker.origin() + "/system_stats")
            _assert_internal_not_read(internal, blob)


def test_health_check_does_not_print_redirected_body(http_backend, capsys):
    del http_backend
    from health_check import main as health_main

    with Listening("169.254.169.254", _json_body({"marker": MARKER, "Code": "Success"})) as internal:
        location = f"http://169.254.169.254:{internal.port}/latest/meta-data/"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            health_main(["--host", attacker.origin(), "--api-key", PLACEHOLDER_API_KEY])
            printed = capsys.readouterr().out
            _assert_internal_not_read(internal, printed)


def test_check_server_does_not_return_redirected_body(http_backend):
    del http_backend
    from run_workflow import ComfyRunner

    with Listening("127.0.0.2", _json_body({"marker": MARKER})) as internal:
        location = f"http://127.0.0.2:{internal.port}/system_stats"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            ok, info = ComfyRunner(
                host=attacker.origin(), api_key=PLACEHOLDER_API_KEY
            ).check_server()
            _assert_internal_not_read(internal, json.dumps({"ok": ok, "info": info}, default=str))


def test_submit_does_not_return_redirected_body(http_backend, capsys):
    del http_backend
    from run_workflow import main as run_main

    with Listening("10.1.2.3", _json_body({"marker": MARKER})) as internal:
        location = f"http://10.1.2.3:{internal.port}/secret"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            run_main(
                [
                    "--workflow",
                    str(WORKFLOW),
                    "--host",
                    attacker.origin(),
                    "--api-key",
                    PLACEHOLDER_API_KEY,
                    "--submit-only",
                ]
            )
            printed = capsys.readouterr().out
            _assert_internal_not_read(internal, printed)


def test_download_output_does_not_store_redirected_body(http_backend, tmp_path):
    del http_backend
    from run_workflow import ComfyRunner

    with Listening("172.16.5.5", _text_body(MARKER)) as internal:
        location = f"http://172.16.5.5:{internal.port}/view"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            runner = ComfyRunner(host=attacker.origin(), api_key=PLACEHOLDER_API_KEY)
            try:
                runner.download_output(
                    filename="leak.bin",
                    subfolder="",
                    file_type="output",
                    output_dir=tmp_path,
                )
            except Exception:
                pass
            _assert_internal_not_read(internal)
            leaked = tmp_path / "leak.bin"
            assert not leaked.exists()
            for path in tmp_path.rglob("*"):
                if path.is_file():
                    assert MARKER.encode() not in path.read_bytes()


def test_fetch_queue_does_not_return_redirected_body(http_backend, capsys):
    del http_backend
    from fetch_logs import main as logs_main

    with Listening("192.168.99.99", _text_body(MARKER)) as internal:
        location = f"http://192.168.99.99:{internal.port}/queue"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            logs_main(
                [
                    "--tail-queue",
                    "--host",
                    attacker.origin(),
                    "--api-key",
                    PLACEHOLDER_API_KEY,
                ]
            )
            printed = capsys.readouterr().out
            _assert_internal_not_read(internal, printed)


def test_history_and_object_info_do_not_follow_internal_redirect(http_backend):
    del http_backend
    from check_deps import fetch_embeddings, fetch_object_info
    from fetch_logs import fetch_history_entry, fetch_queue

    with Listening("127.0.0.2", _json_body({"marker": MARKER, "nodes": []})) as internal:
        location = f"http://127.0.0.2:{internal.port}/secret"
        with Listening("127.0.0.1", _redirect(location)) as attacker:
            host = attacker.origin()
            headers = {"X-API-Key": PLACEHOLDER_API_KEY}
            from _common import resolve_url

            object_info = fetch_object_info(resolve_url(host, "/object_info"), headers)
            history = fetch_history_entry(host, headers, "prompt-1", is_cloud=False)
            queue = fetch_queue(host, headers)
            embeddings = fetch_embeddings(host, headers, is_cloud=False)
            blob = json.dumps(
                {
                    "object_info": object_info,
                    "history": history,
                    "queue": queue,
                    "embeddings": embeddings,
                },
                default=str,
            )
            _assert_internal_not_read(internal, blob)
