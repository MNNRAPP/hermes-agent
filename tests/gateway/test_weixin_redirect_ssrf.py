"""Outbound Weixin image fetches must not follow redirects onto private hosts.

The gateway turns an assistant image URL into a Weixin attachment. The URL
safety check has to hold for every address the client actually reads. A
public URL that redirects to a loopback, link-local hostname, or later hop
must not be downloaded or uploaded to the chat.
"""

from __future__ import annotations

import asyncio
import socket
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest

from gateway.config import PlatformConfig
from gateway.platforms.weixin import (
    WeixinAdapter,
    _aes128_ecb_encrypt,
    _make_ssl_connector,
)
from tools.url_safety import _reset_allow_private_cache, is_safe_url

# Reserved example address. ipaddress treats it as global, so the safety
# check allows it. Nothing in these tests connects to that address.
_PUBLIC_HOST = "public.ssrf.test"
_PUBLIC_IP = "1.2.3.4"
_MARKER = b"weixin-redirect-internal-body"
_PROXY_ENV = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


class _SilentHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        self.server.paths.append(path)
        route = self.server.routes.get(path)
        if route is None:
            body = self.server.fallback_body
            status = 200
            location = None
        else:
            status, location = route
            body = b""
        self.send_response(status)
        if location is not None:
            self.send_header("Location", location)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if body:
            self.wfile.write(body)
        self.close_connection = True

    def log_message(self, fmt, *args):
        return


class _V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _serve(routes, fallback):
    """Listen on IPv4 loopback and, when it works, IPv6 loopback."""
    paths = []
    v4 = ThreadingHTTPServer(("127.0.0.1", 0), _SilentHandler)
    v4.daemon_threads = True
    port = v4.server_address[1]
    servers = [v4]
    try:
        v6 = _V6Server(("::1", port), _SilentHandler)
        v6.daemon_threads = True
        servers.append(v6)
    except OSError:
        v6 = None
    for server in servers:
        server.routes = routes
        server.fallback_body = fallback
        server.paths = paths
    threads = []
    for server in servers:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        threads.append(thread)
    return servers, threads, paths, port


def _stop(servers, threads):
    for server in servers:
        server.shutdown()
        server.server_close()
    for thread in threads:
        thread.join(timeout=5)


def _public_getaddrinfo(real):
    """Show the safety check a public address for the fixture hostname.

    ``is_safe_url`` resolves with ``port is None``. The Weixin client resolves
    the same name with the URL port, and that answer points at the local
    redirect listener so the test never dials a public address. Redirect
    targets are not rewritten here except ``metadata.google.internal``, which
    the safety check rejects by hostname before any DNS lookup.
    """

    def getaddrinfo(host, port, *args, **kwargs):
        name = host.decode("ascii", "ignore") if isinstance(host, bytes) else str(host)
        name = name.rstrip(".").lower()
        out_port = 0 if port is None else int(port)
        if name == _PUBLIC_HOST:
            ip = _PUBLIC_IP if port is None else "127.0.0.1"
            return [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, out_port))
            ]
        if name == "metadata.google.internal":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("127.0.0.1", out_port),
                )
            ]
        return real(host, port, *args, **kwargs)

    return getaddrinfo


def _adapter():
    adapter = WeixinAdapter(
        PlatformConfig(
            enabled=True,
            token="test-token",
            extra={"account_id": "test-account"},
        )
    )
    return adapter


def _response_for(url, source):
    if source == "markdown":
        return f"![chart]({url})"
    if source == "html":
        return f'<img src="{url}">'
    raise AssertionError(source)


@pytest.fixture
def _no_proxy(monkeypatch):
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    _reset_allow_private_cache()
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", _public_getaddrinfo(real))
    yield
    _reset_allow_private_cache()


def _install_upload_capture():
    uploaded = []

    def _capture(plaintext, aes_key):
        uploaded.append(bytes(plaintext))
        return _aes128_ecb_encrypt(plaintext, aes_key)

    patches = [
        patch("gateway.platforms.weixin._aes128_ecb_encrypt", side_effect=_capture),
        patch(
            "gateway.platforms.weixin._get_upload_url",
            new=AsyncMock(return_value={"upload_full_url": "https://upload.example/media"}),
        ),
        patch(
            "gateway.platforms.weixin._upload_ciphertext",
            new=AsyncMock(return_value="enc-param"),
        ),
        patch("gateway.platforms.weixin._api_post", new=AsyncMock(return_value={})),
        patch("gateway.platforms.weixin._send_message", new=AsyncMock()),
    ]
    return uploaded, patches


def _leftover_marker_files():
    found = []
    root = Path(tempfile.gettempdir())
    for path in root.iterdir():
        if not path.is_file():
            continue
        try:
            if _MARKER in path.read_bytes():
                found.append(path)
        except OSError:
            continue
    return found


async def _send_session():
    # Same construction as WeixinAdapter.connect().
    timeout = aiohttp.ClientTimeout(total=None, connect=None, sock_connect=None, sock_read=None)
    session = aiohttp.ClientSession(
        trust_env=True,
        connector=_make_ssl_connector(),
        timeout=timeout,
    )
    resolver = session.connector._resolver
    assert type(resolver).__name__ == "ThreadedResolver"
    return session


async def _deliver(adapter, response):
    images, _text = adapter.extract_images(response)
    assert len(images) == 1
    await adapter.send_multiple_images(chat_id="wxid_peer", images=images)


class TestWeixinImageRedirectSsrf:
    def test_direct_loopback_image_url_is_not_fetched(self, _no_proxy):
        servers, threads, paths, port = _serve({}, _MARKER)
        url = f"http://127.0.0.1:{port}/secret.png"
        adapter = _adapter()
        try:
            assert is_safe_url(url) is False

            async def _run():
                session = await _send_session()
                adapter._send_session = session
                adapter._token = "test-token"
                try:
                    await adapter.send_image(
                        chat_id="wxid_peer",
                        image_url=url,
                        caption="chart",
                    )
                finally:
                    await session.close()

            with pytest.raises(ValueError, match="Blocked unsafe URL"):
                asyncio.run(_run())
        finally:
            _stop(servers, threads)

        assert paths == []
        assert _leftover_marker_files() == []

    @pytest.mark.parametrize(
        ("source", "suffix", "status", "target"),
        [
            ("markdown", ".png", 301, "loopback"),
            ("markdown", ".png", 302, "loopback"),
            ("markdown", ".png", 303, "loopback"),
            ("markdown", ".png", 307, "loopback"),
            ("markdown", ".png", 308, "loopback"),
            ("markdown", ".gif", 302, "loopback"),
            ("html", ".png", 302, "loopback"),
            ("markdown", ".png", 302, "localhost"),
            ("markdown", ".png", 302, "metadata-host"),
            ("markdown", ".png", 302, "chain"),
        ],
    )
    def test_redirect_target_is_not_read_or_uploaded(
        self, _no_proxy, source, suffix, status, target
    ):
        internal_routes = {}
        internal_servers, internal_threads, internal_paths, internal_port = _serve(
            internal_routes, _MARKER
        )
        if target == "loopback":
            location = f"http://127.0.0.1:{internal_port}/secret"
        elif target == "localhost":
            location = f"http://localhost:{internal_port}/secret"
        elif target == "metadata-host":
            location = f"http://metadata.google.internal:{internal_port}/secret"
        elif target == "chain":
            location = None
        else:
            raise AssertionError(target)

        redirect_routes = {}
        redirect_servers, redirect_threads, redirect_paths, redirect_port = _serve(
            redirect_routes, b"public-origin-body"
        )
        public_url = f"http://{_PUBLIC_HOST}:{redirect_port}/cat{suffix}"
        if target == "chain":
            middle = f"http://{_PUBLIC_HOST}:{redirect_port}/next{suffix}"
            final = f"http://127.0.0.1:{internal_port}/secret"
            redirect_routes[f"/cat{suffix}"] = (status, middle)
            redirect_routes[f"/next{suffix}"] = (status, final)
            blocked_url = final
        else:
            redirect_routes[f"/cat{suffix}"] = (status, location)
            blocked_url = location

        adapter = _adapter()
        uploaded, patches = _install_upload_capture()
        try:
            assert is_safe_url(public_url) is True
            assert is_safe_url(blocked_url) is False

            async def _run():
                session = await _send_session()
                adapter._send_session = session
                adapter._token = "test-token"
                adapter._base_url = "https://weixin.example"
                try:
                    await _deliver(adapter, _response_for(public_url, source))
                finally:
                    await session.close()

            started = []
            for item in patches:
                item.start()
                started.append(item)
            try:
                asyncio.run(_run())
            finally:
                for item in reversed(started):
                    item.stop()
        finally:
            _stop(redirect_servers, redirect_threads)
            _stop(internal_servers, internal_threads)

        assert redirect_paths, "public image URL was not fetched"
        assert internal_paths == []
        assert not any(_MARKER in blob for blob in uploaded)
        assert _leftover_marker_files() == []
