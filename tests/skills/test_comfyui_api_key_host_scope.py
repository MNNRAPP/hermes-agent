"""Credential scope for the ComfyUI skill client.

The cloud credential is loaded from the environment and must be sent only to
an allowlisted Comfy host. These tests open a local HTTP server and drive the
real script entry points, then read the headers that arrived on the socket.

They fail while every caller-chosen host receives the credential. They pass
once the header is attached only for an allowlisted hostname, and only on the
request that is actually sent to that hostname.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

SCRIPTS = (
    Path(__file__).resolve().parents[2] / "skills" / "creative" / "comfyui" / "scripts"
)
WORKFLOW = (
    Path(__file__).resolve().parents[2]
    / "skills"
    / "creative"
    / "comfyui"
    / "workflows"
    / "sd15_txt2img.json"
)
sys.path.insert(0, str(SCRIPTS))

import auto_fix_deps  # noqa: E402
import check_deps  # noqa: E402
import fetch_logs  # noqa: E402
import health_check  # noqa: E402
import run_batch  # noqa: E402
import run_workflow  # noqa: E402
import ws_monitor  # noqa: E402
from _common import ENV_API_KEY  # noqa: E402

# Obvious placeholder. Not a credential.
PLACEHOLDER = "placeholder-comfy-credential"

# Hosts the product already treats as Comfy Cloud. The credential may be sent
# to these names. Subdomains use a leading-dot suffix so a lookalike that
# merely contains the name does not qualify.
ALLOWLISTED_HOSTS = (
    "cloud.comfy.org",
    "staging.cloud.comfy.org",
    "api.cloud.comfy.org",
)


class _Recorder(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _record(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        entry = {
            "method": self.command,
            "target": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
        }
        with self.server.lock:
            self.server.seen.append(entry)
        body = _response_body(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._record()

    def do_POST(self) -> None:  # noqa: N802
        self._record()

    def log_message(self, fmt: str, *args) -> None:
        return


def _response_body(target: str) -> bytes:
    path = urlsplit(target).path
    if path.endswith("/status") and "/job/" in path:
        return b'{"status":"completed"}'
    if "/history/" in path:
        prompt_id = path.rstrip("/").split("/")[-1]
        payload = {
            prompt_id: {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {},
            }
        }
        return json.dumps(payload).encode()
    if path.endswith("/prompt"):
        return b'{"prompt_id":"pid-fixed"}'
    if "/models" in path or path.endswith("/embeddings"):
        return b"[]"
    if path.endswith("/object_info"):
        return b'{"CheckpointLoaderSimple":{},"SaveImage":{},"KSampler":{}}'
    return b"{}"


@pytest.fixture
def capture_server():
    """Local server plus a DNS stand-in that never leaves the machine.

    Every hostname resolves to the loopback listener. A request whose URL
    names some other host still arrives here, on the port in that URL, which
    is how a lookalike or userinfo URL is shown to disclose the credential.
    """
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    httpd.seen = []
    httpd.lock = threading.Lock()
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    real_getaddrinfo = socket.getaddrinfo

    def _loopback_getaddrinfo(host, port, *args, **kwargs):
        name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
        if name not in ("127.0.0.1", "::1", None, ""):
            host = b"127.0.0.1" if isinstance(host, bytes) else "127.0.0.1"
        return real_getaddrinfo(host, port, *args, **kwargs)

    socket.getaddrinfo = _loopback_getaddrinfo
    try:
        yield httpd, port
    finally:
        socket.getaddrinfo = real_getaddrinfo
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def credential_env(monkeypatch):
    monkeypatch.setenv(ENV_API_KEY, PLACEHOLDER)


def _seen(httpd) -> list[dict]:
    with httpd.lock:
        return list(httpd.seen)


def _credential_on_request(entry: dict) -> bool:
    headers = entry["headers"]
    if headers.get("x-api-key"):
        return True
    blob = entry["target"] + "\n" + "\n".join(headers.values())
    return PLACEHOLDER in blob


def _assert_withheld(httpd) -> None:
    seen = _seen(httpd)
    assert seen, "the client never reached the server, so the header was not observed"
    leaked = [entry["target"] for entry in seen if _credential_on_request(entry)]
    assert not leaked, f"credential was sent to a non-allowlisted host on {leaked}"


def _assert_sent(httpd) -> None:
    seen = _seen(httpd)
    assert seen, "the client never reached the allowlisted host"
    missing = [entry["target"] for entry in seen if not _credential_on_request(entry)]
    assert not missing, f"allowlisted host did not receive the credential on {missing}"
    for entry in seen:
        assert entry["headers"].get("x-api-key") == PLACEHOLDER


def _url_for(case: str, port: int) -> str:
    if case == "attacker-host":
        return f"http://127.0.0.1:{port}"
    if case == "userinfo-lookalike":
        # Parsed hostname is the attacker. The allowlisted name is only userinfo.
        return f"http://cloud.comfy.org@127.0.0.1:{port}"
    if case == "path-lookalike":
        return f"http://127.0.0.1:{port}/cloud.comfy.org"
    if case == "suffix-lookalike":
        return f"http://cloud.comfy.org.evil.example:{port}"
    if case == "embedded-suffix":
        # Ends with the letters comfy.org, but not the leading-dot suffix.
        return f"http://notcomfy.org:{port}"
    if case == "localhost":
        return f"http://localhost:{port}"
    raise AssertionError(case)


UNSCOPED_CASES = (
    "attacker-host",
    "userinfo-lookalike",
    "path-lookalike",
    "suffix-lookalike",
    "embedded-suffix",
    "localhost",
)


def _workflow_path() -> str:
    assert WORKFLOW.is_file()
    return str(WORKFLOW)


def _exercise(operation: str, base_url: str, tmp_path: Path) -> None:
    """Run one real entry point. Each builds its own request headers."""
    workflow = _workflow_path()
    if operation == "run_workflow":
        run_workflow.main([
            "--workflow", workflow,
            "--host", base_url,
            "--submit-only",
            "--output-dir", str(tmp_path / "out"),
        ])
    elif operation == "check_deps":
        check_deps.main([workflow, "--host", base_url])
    elif operation == "fetch_logs_queue":
        fetch_logs.main(["--tail-queue", "--host", base_url])
    elif operation == "fetch_logs_history":
        fetch_logs.main(["pid-fixed", "--host", base_url])
    elif operation == "health_check":
        health_check.main(["--host", base_url, "--workflow", workflow])
    elif operation == "run_batch":
        run_batch.main([
            "--workflow", workflow,
            "--host", base_url,
            "--count", "1",
            "--timeout", "3",
            "--output-dir", str(tmp_path / "batch"),
        ])
    elif operation == "auto_fix_deps":
        auto_fix_deps.main([workflow, "--host", base_url, "--dry-run"])
    elif operation == "runner_methods":
        _exercise_runner(base_url, tmp_path)
    else:
        raise AssertionError(operation)


def _exercise_runner(base_url: str, tmp_path: Path) -> None:
    from _common import resolve_api_key

    runner = run_workflow.ComfyRunner(
        host=base_url, api_key=resolve_api_key(None),
    )
    runner.check_server()
    submitted = runner.submit({"1": {"class_type": "SaveImage", "inputs": {}}})
    prompt_id = submitted.get("prompt_id") or "pid-fixed"
    runner.poll_status(prompt_id, timeout=3)
    runner.get_outputs(prompt_id)
    runner.cancel(prompt_id)
    image = tmp_path / "pixel.png"
    image.write_bytes(b"png")
    try:
        runner.upload_image(image)
    except RuntimeError as exc:
        # Multipart needs the optional requests package. Other methods above
        # already exercised the header on the stdlib transport.
        if "requests" not in str(exc):
            raise
    runner.download_output(
        filename="pixel.png",
        subfolder="",
        file_type="output",
        output_dir=tmp_path / "downloads",
    )


OPERATIONS = (
    "run_workflow",
    "check_deps",
    "fetch_logs_queue",
    "fetch_logs_history",
    "health_check",
    "run_batch",
    "auto_fix_deps",
    "runner_methods",
)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("case", UNSCOPED_CASES)
def test_credential_not_sent_to_caller_chosen_host(
    operation, case, capture_server, credential_env, tmp_path,
):
    httpd, port = capture_server
    _exercise(operation, _url_for(case, port), tmp_path)
    _assert_withheld(httpd)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("host", ALLOWLISTED_HOSTS)
def test_credential_sent_to_allowlisted_host(
    operation, host, capture_server, credential_env, tmp_path,
):
    httpd, port = capture_server
    _exercise(operation, f"http://{host}:{port}", tmp_path)
    _assert_sent(httpd)


def test_allowlisted_check_uses_connected_hostname(
    capture_server, credential_env, tmp_path,
):
    """A second parse of the same URL must not attach the credential.

    The allowlisted name appears in the userinfo, and again in a path the
    server receives only after the client has already connected to the
    attacker host. The first request on the wire is the one that counts.
    """
    httpd, port = capture_server
    base_url = f"http://cloud.comfy.org@127.0.0.1:{port}/cloud.comfy.org"
    _exercise("run_workflow", base_url, tmp_path)
    seen = _seen(httpd)
    assert seen, "the client never reached the server"
    assert not _credential_on_request(seen[0])


def _install_fake_websocket(monkeypatch, captured: list) -> None:
    """Stand in for websocket-client after the URL, including the token, is built.

    The first frame ends a runner that is waiting for execution_success. The
    next read raises the timeout the monitor script already handles. The
    token is appended before create_connection, so the captured URL is the
    value the script was about to send.
    """
    import types

    module = types.ModuleType("websocket")

    class WebSocketTimeoutException(Exception):
        pass

    class _Socket:
        def __init__(self) -> None:
            self._frames = 0

        def settimeout(self, _timeout) -> None:
            return None

        def recv(self):
            self._frames += 1
            if self._frames == 1:
                return json.dumps({"type": "execution_success", "data": {}})
            raise WebSocketTimeoutException("stopped")

        def close(self) -> None:
            return None

    def create_connection(url, timeout=None):
        captured.append(url)
        return _Socket()

    module.WebSocketTimeoutException = WebSocketTimeoutException
    module.create_connection = create_connection
    monkeypatch.setitem(sys.modules, "websocket", module)


@pytest.mark.parametrize("case", UNSCOPED_CASES)
def test_websocket_url_omits_credential_for_unscoped_host(
    case, capture_server, credential_env, monkeypatch,
):
    _httpd, port = capture_server
    captured: list[str] = []
    _install_fake_websocket(monkeypatch, captured)
    ws_monitor.main(["--host", _url_for(case, port), "--timeout", "1"])
    assert captured, "websocket client was not invoked"
    assert PLACEHOLDER not in captured[0]


@pytest.mark.parametrize("host", ALLOWLISTED_HOSTS)
def test_websocket_url_includes_credential_for_allowlisted_host(
    host, capture_server, credential_env, monkeypatch,
):
    _httpd, port = capture_server
    captured: list[str] = []
    _install_fake_websocket(monkeypatch, captured)
    ws_monitor.main(["--host", f"http://{host}:{port}", "--timeout", "1"])
    assert captured, "websocket client was not invoked"
    assert f"token={PLACEHOLDER}" in captured[0]


def test_runner_websocket_omits_credential_for_attacker_host(
    capture_server, credential_env, monkeypatch,
):
    _httpd, port = capture_server
    captured: list[str] = []
    _install_fake_websocket(monkeypatch, captured)
    from _common import resolve_api_key

    runner = run_workflow.ComfyRunner(
        host=f"http://127.0.0.1:{port}", api_key=resolve_api_key(None),
    )
    result = runner.monitor_ws("pid-fixed", timeout=1)
    assert captured, "websocket client was not invoked"
    assert PLACEHOLDER not in captured[0]
    assert result.get("status") in {"timeout", "success", "error"}
