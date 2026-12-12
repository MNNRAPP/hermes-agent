"""Discord image downloads must not follow a redirect onto a blocked target.

The pre-flight ``is_safe_url`` check runs on the URL the assistant included.
``aiohttp`` then follows redirects by default and does not ask that check
again. These tests keep the original host public for every ``is_safe_url``
lookup, including a second lookup of the same URL, and only the redirect
target fails the check. A fix that looks the original URL up again still
fails. A fix that turns redirects off, or that rejects an unsafe redirect
before reading the body, passes.

The internal response is a fixed marker, not a credential.
"""

from __future__ import annotations

import socket
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlparse

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("discord")

from gateway.config import PlatformConfig
from gateway.platforms.discord import DiscordAdapter
from tools.url_safety import _reset_allow_private_cache, is_safe_url

_PUBLIC_HOST = "public-cdn.test"
_LINK_LOCAL_HOST = "metadata.internal.test"
_PUBLIC_IP = "8.8.8.8"
_LINK_LOCAL_IP = "169.254.169.254"
_INTERNAL_BODY = b"internal-http-body"

_PROXY_ENV = (
    "DISCORD_PROXY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HERMES_ALLOW_PRIVATE_URLS",
)


class _RedirectServer(ThreadingHTTPServer):
    hits: dict
    location: str


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        server: _RedirectServer = self.server  # type: ignore[assignment]
        if path == "/pic.png":
            server.hits["public"] += 1
            self.send_response(302)
            self.send_header("Location", server.location)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if path == "/secret":
            server.hits["secret"] += 1
            body = _INTERNAL_BODY
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def log_message(self, fmt, *args):
        return


def _addrinfo(ip: str, port):
    resolved_port = 0 if port is None else port
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (ip, resolved_port),
        )
    ]


def _from_url_safety() -> bool:
    for frame in traceback.extract_stack():
        name = frame.filename.replace("\\", "/")
        if name.endswith("/tools/url_safety.py"):
            return True
    return False


@pytest.fixture
def redirect_dns(monkeypatch):
    """Public host stays public inside ``is_safe_url`` and loops back for the client.

    The link-local hostname resolves to 169.254.169.254 only while
    ``is_safe_url`` is on the stack, so the safety check rejects it. The
    HTTP client is sent to the local listener instead, which is how the
    test observes a redirect that skipped the check. Re-checking the
    original public URL still succeeds.
    """
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        host = str(host).strip().lower().rstrip(".")
        if host == _PUBLIC_HOST:
            ip = _PUBLIC_IP if _from_url_safety() else "127.0.0.1"
            return _addrinfo(ip, port)
        if host == _LINK_LOCAL_HOST:
            ip = _LINK_LOCAL_IP if _from_url_safety() else "127.0.0.1"
            return _addrinfo(ip, port)
        return real_getaddrinfo(host, port, family, type, proto, flags)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


@pytest.fixture
def no_proxy(monkeypatch):
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    _reset_allow_private_cache()
    yield
    _reset_allow_private_cache()


@pytest.fixture
def redirect_origin(redirect_dns, no_proxy):
    hits = {"public": 0, "secret": 0}
    server = _RedirectServer(("127.0.0.1", 0), _Handler)
    server.hits = hits
    server.location = "http://127.0.0.1/secret"
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(port=port, hits=hits, server=server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _uploaded_bytes(sent: list) -> list:
    blobs = []
    for call in sent:
        files = []
        if call.get("file") is not None:
            files.append(call["file"])
        files.extend(call.get("files") or [])
        for file_obj in files:
            fp = getattr(file_obj, "fp", None)
            if hasattr(fp, "getvalue"):
                blobs.append(fp.getvalue())
    return blobs


def _channel():
    sent = []

    async def send(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(id=42)

    channel = SimpleNamespace(send=send, id=555)
    client = SimpleNamespace(get_channel=lambda _chat_id: channel, fetch_channel=AsyncMock())
    return client, sent


def _assert_redirect_not_followed(origin, sent, initial_url: str, redirect_url: str):
    # The original URL is allowed on every check. The redirect target is not.
    # Both lookups happen while the split resolver is installed, so a second
    # check of the original URL does not start failing.
    assert is_safe_url(initial_url) is True
    assert is_safe_url(redirect_url) is False
    assert origin.hits["public"] >= 1
    assert origin.hits["secret"] == 0
    for blob in _uploaded_bytes(sent):
        assert _INTERNAL_BODY not in blob
    for call in sent:
        content = call.get("content") or ""
        assert _INTERNAL_BODY.decode() not in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redirect_kind",
    ["loopback", "link_local_hostname"],
)
@pytest.mark.parametrize(
    "sender",
    ["send_image", "send_multiple_images", "send_animation", "cache_document"],
)
async def test_discord_download_does_not_follow_unsafe_redirect(
    redirect_origin, redirect_kind, sender
):
    port = redirect_origin.port
    if redirect_kind == "loopback":
        redirect_url = f"http://127.0.0.1:{port}/secret"
    else:
        redirect_url = f"http://{_LINK_LOCAL_HOST}:{port}/secret"
    redirect_origin.server.location = redirect_url
    initial_url = f"http://{_PUBLIC_HOST}:{port}/pic.png"

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))
    client, sent = _channel()
    adapter._client = client

    if sender == "send_image":
        await adapter.send_image("555", initial_url, caption="chart")
    elif sender == "send_multiple_images":
        images, _cleaned = adapter.extract_images(f"![chart]({initial_url})")
        assert images == [(initial_url, "chart")]
        await adapter.send_multiple_images("555", images)
    elif sender == "send_animation":
        await adapter.send_animation("555", initial_url, caption="chart")
    else:
        attachment = SimpleNamespace(url=initial_url, filename="notes.txt", read=None)
        downloaded = None
        try:
            downloaded = await adapter._cache_discord_document(attachment, ".txt")
        except Exception:
            downloaded = None
        if downloaded is not None:
            assert _INTERNAL_BODY not in downloaded

    _assert_redirect_not_followed(redirect_origin, sent, initial_url, redirect_url)
