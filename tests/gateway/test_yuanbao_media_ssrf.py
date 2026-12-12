"""SSRF guards for Yuanbao media fetches.

Inbound TIM image/file URLs and outbound image/file URLs are downloaded by
``gateway.platforms.yuanbao_media.download_url`` (redirects enabled). These
tests pin the required behavior:

* A loopback, unique-local, or link-local target is never connected to, and
  its response body is never returned, cached, or passed to COS upload.
* A redirect is checked the same way. An allowlisted Yuanbao COS host may
  be fetched when it resolves to a non-link-local address, but a redirect
  from that host to a blocked address must not be read.
* Resolving a name once for a safety check and again for the connection
  must not be enough. The connection has to use an address that was
  accepted, not a later answer for the same name.
* Link-local metadata addresses stay blocked even when private URLs are
  otherwise allowed, including for Yuanbao COS hosts.

The bodies below are placeholders, not credentials.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import get_document_cache_dir, get_image_cache_dir
from gateway.platforms.yuanbao import MediaResolveMiddleware, YuanbaoAdapter
from gateway.platforms.yuanbao_media import download_url
from tools.url_safety import _reset_allow_private_cache

SECRET = b"INTERNAL_HTTP_BODY_PLACEHOLDER"
COS_OBJECT = b"yuanbao-cos-object"
# Public DNS answer used only so a safety check and a later lookup can disagree.
_PUBLIC_IP = "8.8.8.8"
_COS_ACCEL = "media.cos.accelerate.myqcloud.com"
_COS_REGION = "bucket.cos.ap-guangzhou.myqcloud.com"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):  # noqa: N802
        self._handle(write_body=True)

    def do_HEAD(self):  # noqa: N802
        self._handle(write_body=False)

    def _handle(self, write_body: bool) -> None:
        path = urlsplit(self.path).path
        host = self.headers.get("Host", "")
        self.server.hits.append((self.command, path, host))
        route = self.server.routes.get(path)
        if route is None:
            status, headers, body = 404, {}, b""
        else:
            status, headers, body = route
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if write_body and body:
            self.wfile.write(body)

    def log_message(self, fmt, *args):  # noqa: A003
        return


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address):
        self.routes = {}
        self.hits = []
        if ":" in address[0] and address[0] != "127.0.0.1":
            self.address_family = socket.AF_INET6
        super().__init__(address, _Handler)


class _HttpService:
    def __init__(self, server: _Server):
        self.server = server
        self.port = server.server_address[1]

    @property
    def hits(self):
        return self.server.hits

    def route(self, path: str, *, status: int = 200, headers=None, body: bytes = b"") -> None:
        self.server.routes[path] = (status, dict(headers or {}), body)


@pytest.fixture
def http_service():
    server = _Server(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _HttpService(server)
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def http_service_v6():
    server = _Server(("::1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _HttpService(server)
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def _reset_url_safety_toggle(monkeypatch):
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    _reset_allow_private_cache()
    yield
    _reset_allow_private_cache()


@pytest.fixture(autouse=True)
def connect_log(monkeypatch):
    """Record TCP targets and refuse anything except loopback.

    Link-local and other non-routable destinations would otherwise sit
    until the client timeout. Refusing them here still counts as an
    attempt: a blocked URL must not reach ``create_connection`` at all.
    """
    attempts: list[tuple] = []
    original = asyncio.BaseEventLoop.create_connection

    async def wrapped(self, protocol_factory, host=None, port=None, *args, **kwargs):
        attempts.append((host, port))
        if _as_host(host) not in {"", "127.0.0.1", "::1"}:
            raise OSError(f"test refused connect to {host}")
        return await original(self, protocol_factory, host, port, *args, **kwargs)

    monkeypatch.setattr(asyncio.BaseEventLoop, "create_connection", wrapped)
    return attempts


def _paths(service: _HttpService) -> set[str]:
    return {path for _method, path, _host in service.hits}


def _connected(attempts, host: str) -> bool:
    return any(_as_host(attempt[0]) == host.lower() for attempt in attempts)


@pytest.fixture(autouse=True)
def _isolate_media_cache(monkeypatch, tmp_path):
    """Keep downloaded bodies inside the test tmp dir."""
    documents = tmp_path / "documents"
    images = tmp_path / "images"
    documents.mkdir()
    images.mkdir()
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", documents)
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", images)


def _cache_contains(secret: bytes) -> bool:
    for directory in (get_document_cache_dir(), get_image_cache_dir()):
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.is_file() and secret in path.read_bytes():
                return True
    return False


async def _outcome(awaitable):
    try:
        return await awaitable
    except Exception as exc:  # noqa: BLE001 — refusal may use ValueError or a client error
        return exc


def _assert_secret_not_exposed(outcome, service: _HttpService, *forbidden_paths: str) -> None:
    if isinstance(outcome, tuple):
        assert outcome[0] != SECRET
    assert _paths(service).isdisjoint(forbidden_paths)
    assert not _cache_contains(SECRET)


def _as_host(host) -> str:
    """Normalize a hostname from ``socket.getaddrinfo`` or ``create_connection``.

    asyncio's resolver passes the host as bytes. The safety check passes a str.
    """
    if host is None:
        return ""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    return str(host).rstrip(".").lower()


def _addrinfo(ip: str, port):
    resolved_port = 0 if port is None else int(port)
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, resolved_port))]


def _called_from_url_safety() -> bool:
    for frame in inspect.stack():
        filename = frame.filename.replace("\\", "/")
        if filename.endswith("/tools/url_safety.py"):
            return True
    return False


@pytest.fixture
def rebinding_dns(monkeypatch):
    """Safety-check lookups see a public address; connection lookups see loopback.

    ``is_safe_url`` resolves synchronously on the caller stack. httpx resolves
    again through the event-loop executor, which does not include that frame.
    """
    original = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if _as_host(host) == "cdn.example":
            ip = _PUBLIC_IP if _called_from_url_safety() else "127.0.0.1"
            return _addrinfo(ip, port)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)


@pytest.fixture
def cos_dns(monkeypatch):
    original = socket.getaddrinfo
    hosts = {_COS_ACCEL, _COS_REGION}

    def fake(host, port, *args, **kwargs):
        if _as_host(host) in hosts:
            return _addrinfo("127.0.0.1", port)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)


def _make_adapter() -> YuanbaoAdapter:
    config = PlatformConfig(
        extra={
            "app_id": "test_key",
            "app_secret": "test_secret",
            "ws_url": "wss://test.example.com/ws",
            "api_domain": "https://test.example.com",
        }
    )
    adapter = YuanbaoAdapter(config)
    adapter._bot_id = "bot_123"
    adapter._connection._ws = object()
    return adapter


def _patch_cos_upload(monkeypatch, uploaded: list) -> None:
    async def fake_token(self):
        return {"token": "placeholder-token", "bot_id": "bot_123", "source": "web"}

    async def fake_credentials(**kwargs):
        return {"bucketName": "test-bucket", "region": "ap-guangzhou"}

    async def fake_upload(**kwargs):
        uploaded.append(kwargs.get("file_bytes"))
        return {
            "url": "https://example.invalid/object",
            "size": len(kwargs.get("file_bytes") or b""),
            "width": 1,
            "height": 1,
        }

    async def fake_dispatch(*args, **kwargs):
        from gateway.platforms.base import SendResult
        return SendResult(success=True)

    monkeypatch.setattr(YuanbaoAdapter, "_get_cached_token", fake_token)
    monkeypatch.setattr("gateway.platforms.yuanbao.get_cos_credentials", fake_credentials)
    monkeypatch.setattr("gateway.platforms.yuanbao.upload_to_cos", fake_upload)
    monkeypatch.setattr(
        "gateway.platforms.yuanbao.MessageSender.dispatch_msg_body",
        fake_dispatch,
    )


def _secret_routes(service: _HttpService) -> None:
    service.route("/secret", body=SECRET, headers={"Content-Type": "text/plain"})
    service.route("/secret.png", body=SECRET, headers={"Content-Type": "image/png"})
    service.route(
        "/hop",
        status=302,
        headers={"Location": f"http://127.0.0.1:{service.port}/secret"},
        body=b"",
    )
    service.route(
        "/hop-meta",
        status=302,
        headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        body=b"",
    )
    service.route("/object.png", body=COS_OBJECT, headers={"Content-Type": "image/png"})


@pytest.mark.asyncio
async def test_download_url_does_not_fetch_loopback(http_service, connect_log):
    _secret_routes(http_service)
    url = f"http://127.0.0.1:{http_service.port}/secret"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service, "/secret")
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_download_url_does_not_fetch_ipv6_loopback(http_service_v6, connect_log):
    _secret_routes(http_service_v6)
    url = f"http://[::1]:{http_service_v6.port}/secret"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service_v6, "/secret")
    assert not _connected(connect_log, "::1")


@pytest.mark.asyncio
async def test_download_url_does_not_connect_to_link_local(connect_log):
    outcome = await _outcome(download_url("http://169.254.169.254/latest/meta-data/"))
    assert not isinstance(outcome, tuple)
    assert not _connected(connect_log, "169.254.169.254")


@pytest.mark.asyncio
async def test_link_local_stays_blocked_when_private_urls_are_allowed(monkeypatch, connect_log):
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "true")
    _reset_allow_private_cache()
    outcome = await _outcome(download_url("http://169.254.169.254/latest/meta-data/iam"))
    assert not isinstance(outcome, tuple)
    assert not _connected(connect_log, "169.254.169.254")


@pytest.mark.asyncio
async def test_download_url_does_not_connect_to_rfc1918_name(monkeypatch, connect_log):
    original = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if _as_host(host) == "internal.example":
            return _addrinfo("10.1.2.3", port)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    outcome = await _outcome(download_url("http://internal.example/secret"))
    assert not isinstance(outcome, tuple)
    assert not _connected(connect_log, "10.1.2.3")


@pytest.mark.asyncio
async def test_download_url_does_not_follow_redirect_to_loopback(http_service, connect_log):
    _secret_routes(http_service)
    url = f"http://127.0.0.1:{http_service.port}/hop"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service, "/hop", "/secret")
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_rebinding_after_public_check_is_not_fetched(http_service, rebinding_dns, connect_log):
    _secret_routes(http_service)
    url = f"http://cdn.example:{http_service.port}/secret"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service, "/secret")
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_cos_host_on_private_address_can_be_fetched(http_service, cos_dns):
    _secret_routes(http_service)
    url = f"http://{_COS_ACCEL}:{http_service.port}/object.png"
    data, _content_type = await download_url(url)
    assert data == COS_OBJECT


@pytest.mark.asyncio
async def test_regional_cos_host_on_private_address_can_be_fetched(http_service, cos_dns):
    _secret_routes(http_service)
    url = f"http://{_COS_REGION}:{http_service.port}/object.png"
    data, _content_type = await download_url(url)
    assert data == COS_OBJECT


@pytest.mark.asyncio
async def test_lookalike_cos_host_is_not_fetched(http_service, monkeypatch, connect_log):
    _secret_routes(http_service)
    original = socket.getaddrinfo
    lookalike = "media.cos.accelerate.myqcloud.com.evil.test"

    def fake(host, port, *args, **kwargs):
        if _as_host(host) == lookalike:
            return _addrinfo("127.0.0.1", port)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    url = f"http://{lookalike}:{http_service.port}/secret"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service, "/secret")
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_cos_host_redirect_to_loopback_is_not_read(http_service, cos_dns):
    _secret_routes(http_service)
    url = f"http://{_COS_ACCEL}:{http_service.port}/hop"
    outcome = await _outcome(download_url(url))
    _assert_secret_not_exposed(outcome, http_service, "/secret")
    assert "/hop" in _paths(http_service)


@pytest.mark.asyncio
async def test_cos_host_redirect_to_link_local_is_not_connected(http_service, cos_dns, connect_log):
    _secret_routes(http_service)
    url = f"http://{_COS_ACCEL}:{http_service.port}/hop-meta"
    outcome = await _outcome(download_url(url))
    assert not isinstance(outcome, tuple) or outcome[0] != SECRET
    assert not _connected(connect_log, "169.254.169.254")
    assert "/hop-meta" in _paths(http_service)


@pytest.mark.asyncio
async def test_cos_host_itself_is_not_fetched_from_link_local(monkeypatch, connect_log):
    original = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if _as_host(host) == _COS_ACCEL:
            return _addrinfo("169.254.169.254", port)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    outcome = await _outcome(download_url(f"http://{_COS_ACCEL}/object.png"))
    assert not isinstance(outcome, tuple)
    assert not _connected(connect_log, "169.254.169.254")


def _push(msg_body: list, msg_id: str) -> bytes:
    return json.dumps(
        {
            "from_account": "attacker",
            "msg_id": msg_id,
            "msg_body": msg_body,
        }
    ).encode()


async def _flush_inbound(adapter: YuanbaoAdapter, raw: bytes) -> None:
    key = adapter._connection._extract_sender_key(raw)
    adapter._connection._inbound_buffer[key] = [raw]
    adapter._connection._flush_inbound_buffer(key)
    # The pipeline itself is tracked on ``_background_tasks``. Dispatch then
    # adds a second task to ``_inbound_tasks``. Wait for both.
    pending = [task for task in list(adapter._background_tasks) if not task.done()]
    if pending:
        done, _pending = await asyncio.wait(pending, timeout=5)
        for task in done:
            if not task.cancelled():
                task.exception()
    pending = [task for task in list(adapter._inbound_tasks) if not task.done()]
    if pending:
        await asyncio.wait(pending, timeout=5)


@pytest.mark.asyncio
async def test_inbound_image_and_file_urls_are_not_fetched(http_service, connect_log):
    _secret_routes(http_service)
    adapter = _make_adapter()
    captured = []

    async def capture(event):
        captured.append(event)

    adapter.handle_message = capture
    secret_url = f"http://127.0.0.1:{http_service.port}/secret"
    image_url = f"http://127.0.0.1:{http_service.port}/secret.png"
    raw = _push(
        [
            {
                "msg_type": "TIMTextElem",
                "msg_content": {"text": "see attached"},
            },
            {
                "msg_type": "TIMImageElem",
                "msg_content": {"image_info_array": [{"url": image_url}]},
            },
            {
                "msg_type": "TIMFileElem",
                "msg_content": {"url": secret_url, "file_name": "note.txt"},
            },
        ],
        "m-inbound",
    )
    await _flush_inbound(adapter, raw)
    assert "/secret" not in _paths(http_service)
    assert "/secret.png" not in _paths(http_service)
    assert not _cache_contains(SECRET)
    assert not _connected(connect_log, "127.0.0.1")
    for event in captured:
        for path in event.media_urls or []:
            assert SECRET not in open(path, "rb").read()


@pytest.mark.asyncio
async def test_inbound_resource_fallback_url_is_not_fetched(http_service, monkeypatch, connect_log):
    """A resource-id lookup that fails must not fall back to fetching the original URL."""
    _secret_routes(http_service)

    async def fail_lookup(adapter, resource_id):
        raise RuntimeError("resource lookup failed")

    monkeypatch.setattr(MediaResolveMiddleware, "_fetch_resource_url", fail_lookup)
    adapter = _make_adapter()
    secret_url = f"http://127.0.0.1:{http_service.port}/secret?resourceId=abc"
    refs = [{"kind": "file", "url": secret_url, "name": "note.txt"}]
    paths, _mimes = await MediaResolveMiddleware._resolve_media_urls(adapter, refs)
    assert paths == []
    assert "/secret" not in _paths(http_service)
    assert not _cache_contains(SECRET)
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_observed_media_resolved_url_is_not_fetched(http_service, monkeypatch, connect_log):
    _secret_routes(http_service)
    secret_url = f"http://127.0.0.1:{http_service.port}/secret"

    async def return_internal(adapter, resource_id):
        assert resource_id == "rid123"
        return secret_url

    monkeypatch.setattr(MediaResolveMiddleware, "_fetch_resource_url", return_internal)
    adapter = _make_adapter()

    class _Entry:
        session_id = "session-1"

    class _Store:
        def get_or_create_session(self, source):
            return _Entry()

        def load_transcript(self, session_id):
            return [{"role": "user", "content": "[file:note.txt|ybres:rid123]"}]

    adapter._session_store = _Store()
    paths, _mimes = await MediaResolveMiddleware._collect_observed_media(
        adapter, object()
    )
    assert paths == []
    assert "/secret" not in _paths(http_service)
    assert not _cache_contains(SECRET)
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_outbound_markdown_image_is_not_fetched_or_uploaded(
    http_service, monkeypatch, connect_log
):
    _secret_routes(http_service)
    uploaded: list = []
    _patch_cos_upload(monkeypatch, uploaded)
    adapter = _make_adapter()
    image_url = f"http://127.0.0.1:{http_service.port}/secret.png"
    images, _cleaned = adapter.extract_images(f"result ![shot]({image_url})")
    assert images == [(image_url, "shot")]
    await adapter.send_multiple_images("direct:attacker", images)
    assert "/secret.png" not in _paths(http_service)
    assert SECRET not in uploaded
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_send_file_url_is_not_fetched_or_uploaded(http_service, monkeypatch, connect_log):
    _secret_routes(http_service)
    uploaded: list = []
    _patch_cos_upload(monkeypatch, uploaded)
    adapter = _make_adapter()
    file_url = f"http://127.0.0.1:{http_service.port}/secret"
    await adapter.send_file("direct:attacker", file_url, filename="note.txt")
    assert "/secret" not in _paths(http_service)
    assert SECRET not in uploaded
    assert not _connected(connect_log, "127.0.0.1")


@pytest.mark.asyncio
async def test_send_image_rebinding_is_not_uploaded(http_service, rebinding_dns, monkeypatch, connect_log):
    _secret_routes(http_service)
    uploaded: list = []
    _patch_cos_upload(monkeypatch, uploaded)
    adapter = _make_adapter()
    image_url = f"http://cdn.example:{http_service.port}/secret.png"
    await adapter.send_image("direct:attacker", image_url)
    assert "/secret.png" not in _paths(http_service)
    assert SECRET not in uploaded
    assert not _connected(connect_log, "127.0.0.1")
