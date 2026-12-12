"""Matrix image sends must not follow a redirect onto a blocked address.

``MatrixAdapter.send_image`` checks the assistant-supplied URL with
``is_safe_url`` and then downloads it. These tests put a real HTTP redirect
between that check and the bytes that are uploaded to the room.

They fail while the download follows the redirect (or connects to the next
host before rejecting it). They pass when the client does not follow
redirects, or when each redirect target is rejected by ``is_safe_url`` before
a socket is opened to it. Looking the original URL up again still passes the
check: ``img.example.com`` resolves to the same public address for every
lookup in this test.

The direct-private test locks the existing pre-check. It already passes.

Inbound Matrix media (``_handle_media_message`` / ``download_media``) fetches
``mxc://`` content from the configured homeserver and is not covered here.
"""

from __future__ import annotations

import asyncio
import socket
import sys
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.platforms.matrix import MatrixAdapter
from tools.url_safety import _reset_allow_private_cache, is_safe_url

pytestmark = pytest.mark.asyncio

PUBLIC_HOST = "img.example.com"
# Public DNS answer used only so is_safe_url accepts the original URL.
# socket.connect never reaches this address; it is rewritten to the local
# redirect server.
PUBLIC_IP = "8.8.8.8"
INTERNAL_BODY = b"placeholder-internal-body"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "0.0.0.0"}


def _norm_host(host) -> str:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    text = str(host).strip().lower().rstrip(".")
    if text.startswith("[") and "]" in text:
        text = text[1 : text.index("]")]
    return text


def _split_address(address):
    if isinstance(address, tuple) and address:
        host = address[0]
        port = address[1] if len(address) > 1 else None
        return host, port
    return address, None


class _RedirectWorld:
    """Public URL that redirects at a blocked target, on the local machine.

    The public hostname resolves to PUBLIC_IP for every lookup, including a
    second ``is_safe_url`` call on the original URL. TCP to that address is
    delivered to the local redirect listener. Connections to other
    non-loopback addresses are refused and recorded.
    """

    def __init__(self, redirect_url: str):
        self.redirect_url = redirect_url
        self.public_requests: list[str] = []
        self.internal_requests: list[str] = []
        self.blocked_connects: list[tuple[str, int | None]] = []
        self.clients_used: list[str] = []
        self._servers: list[asyncio.AbstractServer] = []
        self.public_port: int | None = None
        self._real_getaddrinfo = socket.getaddrinfo
        self._real_connect = socket.socket.connect

    async def start(self) -> str:
        internal_targets = []
        parsed = urlsplit(self.redirect_url)
        redirect_host = _norm_host(parsed.hostname or "")
        if redirect_host in _LOOPBACK_HOSTS:
            internal = await self._listen(redirect_host, self._internal_client)
            self._servers.append(internal)
            port = internal.sockets[0].getsockname()[1]
            host_for_url = f"[{redirect_host}]" if ":" in redirect_host else redirect_host
            self.redirect_url = f"http://{host_for_url}:{port}/blocked-target"
            internal_targets.append(self.redirect_url)

        public = await self._listen("127.0.0.1", self._public_client)
        self._servers.append(public)
        self.public_port = public.sockets[0].getsockname()[1]
        return f"http://{PUBLIC_HOST}:{self.public_port}/photo-slot"

    async def _listen(self, host: str, client_cb):
        return await asyncio.start_server(client_cb, host, 0)

    async def close(self) -> None:
        for server in self._servers:
            server.close()
            await server.wait_closed()

    def install(self, monkeypatch) -> None:
        world = self

        def _getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
            return world._getaddrinfo(host, port, family, type, proto, flags)

        def _connect(sock, address):
            # Assigned onto socket.socket, so this is a function, not a method.
            return world._connect(sock, address)

        monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", _connect)

    def _getaddrinfo(self, host, port, family=0, type=0, proto=0, flags=0):
        if _norm_host(host) == PUBLIC_HOST:
            sockaddr_port = 0 if port is None else port
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    (PUBLIC_IP, sockaddr_port),
                )
            ]
        return self._real_getaddrinfo(host, port, family, type, proto, flags)

    def _connect(self, sock, address):
        host, port = _split_address(address)
        host_s = _norm_host(host)
        if host_s in {PUBLIC_IP, PUBLIC_HOST}:
            return self._real_connect(sock, ("127.0.0.1", port))
        if host_s in _LOOPBACK_HOSTS:
            return self._real_connect(sock, address)
        self.blocked_connects.append((host_s, port))
        raise ConnectionRefusedError(
            f"test refused outbound connection to {host_s}:{port}"
        )

    async def _read_request(self, reader: asyncio.StreamReader) -> bytes:
        return await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)

    async def _public_client(self, reader, writer) -> None:
        try:
            raw = await self._read_request(reader)
            line = raw.split(b"\r\n", 1)[0].decode("ascii", "replace")
            self.public_requests.append(line)
            location = self.redirect_url.encode("ascii")
            writer.write(
                b"HTTP/1.1 302 Found\r\n"
                b"Location: " + location + b"\r\n"
                b"Content-Length: 0\r\n"
                b"Connection: close\r\n"
                b"\r\n"
            )
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _internal_client(self, reader, writer) -> None:
        try:
            raw = await self._read_request(reader)
            line = raw.split(b"\r\n", 1)[0].decode("ascii", "replace")
            self.internal_requests.append(line)
            body = INTERNAL_BODY
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                b"Connection: close\r\n"
                b"\r\n" + body
            )
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def _clear_proxy_env(monkeypatch) -> None:
    for name in (
        "MATRIX_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HERMES_ALLOW_PRIVATE_URLS",
    ):
        monkeypatch.delenv(name, raising=False)


def _adapter() -> tuple[MatrixAdapter, list[bytes]]:
    adapter = MatrixAdapter(
        PlatformConfig(
            enabled=True,
            token="placeholder-token",
            extra={
                "homeserver": "https://matrix.example.org",
                "user_id": "@bot:example.org",
            },
        )
    )
    adapter._encryption = False
    adapter._reactions_enabled = False
    adapter._proxy_url = None
    uploaded: list[bytes] = []

    async def upload_media(data, mime_type=None, filename=None, size=None, **kwargs):
        uploaded.append(bytes(data))
        return "mxc://example.org/uploaded"

    async def send_message_event(room_id, event_type, content):
        return "$outbound"

    adapter._client = AsyncMock()
    adapter._client.crypto = None
    adapter._client.upload_media = upload_media
    adapter._client.send_message_event = send_message_event
    adapter._client.set_typing = AsyncMock()
    return adapter, uploaded


def _spy_clients(monkeypatch, world: _RedirectWorld, client: str) -> None:
    import httpx

    assert httpx.__version__ == "0.28.1"
    real_httpx_get = httpx.AsyncClient.get

    async def httpx_get(self, url, *args, **kwargs):
        world.clients_used.append("httpx")
        return await real_httpx_get(self, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "get", httpx_get)

    if client == "httpx":
        # Force the ImportError branch in send_image. ModuleNotFoundError is
        # an ImportError, which is what that branch catches.
        monkeypatch.setitem(sys.modules, "aiohttp", None)
        return

    import aiohttp

    assert aiohttp.__version__ == "3.13.3"
    real_get = aiohttp.ClientSession.get

    def aiohttp_get(self, url, *args, **kwargs):
        world.clients_used.append("aiohttp")
        return real_get(self, url, *args, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "get", aiohttp_get)


async def _deliver(adapter: MatrixAdapter, image_url: str) -> None:
    """Run the gateway path that turns assistant markdown into send_image."""
    source = adapter.build_source(
        chat_id="!room:example.org",
        chat_type="dm",
        user_id="@member:example.org",
        user_name="member",
    )
    event = MessageEvent(
        text="please send that image",
        source=source,
        message_id="$inbound",
    )

    async def handler(_event):
        return f"Here is the picture ![{_event.text}]({image_url})"

    adapter.set_message_handler(handler)
    await adapter._process_message_background(event, "matrix-redirect-session")


def _assert_blocked(world: _RedirectWorld, uploaded: list[bytes], client: str) -> None:
    leaked = [blob for blob in uploaded if INTERNAL_BODY in blob]
    assert world.internal_requests == [], (
        "redirect target was requested after the original URL passed "
        f"is_safe_url: {world.internal_requests!r} clients={world.clients_used!r} "
        f"uploaded={uploaded!r}"
    )
    assert world.blocked_connects == [], (
        "client opened a socket to a blocked redirect target: "
        f"{world.blocked_connects!r} clients={world.clients_used!r}"
    )
    assert leaked == [], (
        "internal response bytes were passed to Matrix media upload: "
        f"{leaked!r}"
    )
    if client == "aiohttp":
        assert world.public_requests, (
            "the safety-checked URL was never fetched, so this did not "
            "exercise the download"
        )
        assert "aiohttp" in world.clients_used
    else:
        assert "aiohttp" not in world.clients_used
        # A removed fallback no longer fetches. A remaining fallback must
        # fetch the checked URL without touching the redirect target.
        if world.public_requests or world.clients_used:
            assert world.public_requests, (
                "fallback client ran without requesting the checked URL"
            )
            assert "httpx" in world.clients_used


@pytest.fixture
def _safe_url_defaults(monkeypatch):
    _clear_proxy_env(monkeypatch)
    _reset_allow_private_cache()
    yield
    _reset_allow_private_cache()


@pytest.mark.parametrize(
    "client,target,filename",
    [
        ("aiohttp", "loopback", "photo.png"),
        ("aiohttp", "loopback", "clip.gif"),
        ("aiohttp", "ipv6_loopback", "photo.png"),
        ("aiohttp", "link_local", "photo.png"),
        ("httpx", "loopback", "photo.png"),
        ("httpx", "loopback", "clip.gif"),
        ("httpx", "ipv6_loopback", "photo.png"),
        ("httpx", "link_local", "photo.png"),
    ],
)
async def test_assistant_image_redirect_is_not_fetched(
    monkeypatch, _safe_url_defaults, client, target, filename
):
    """A public image URL that redirects at a blocked host must not be fetched.

    ``filename`` selects the interactive delivery route: ``.gif`` goes through
    ``send_animation``, other images through ``send_image``. Both clients in
    ``send_image`` are covered by ``client``.
    """
    if target == "loopback":
        redirect = "http://127.0.0.1/blocked-target"
    elif target == "ipv6_loopback":
        redirect = "http://[::1]/blocked-target"
    elif target == "link_local":
        redirect = "http://169.254.169.254/latest/meta-data"
    else:
        raise AssertionError(target)

    world = _RedirectWorld(redirect)
    try:
        slot = await world.start()
        image_url = f"{slot.rsplit('/', 1)[0]}/{filename}"
        world.install(monkeypatch)
        _spy_clients(monkeypatch, world, client)

        assert is_safe_url(image_url) is True
        # Same lookup again, the way a fix that only repeats the original
        # check would. The redirect target is a different URL and stays blocked.
        assert is_safe_url(image_url) is True
        assert is_safe_url(world.redirect_url) is False

        adapter, uploaded = _adapter()
        await _deliver(adapter, image_url)
        _assert_blocked(world, uploaded, client)
    finally:
        await world.close()


async def test_direct_private_image_url_is_not_fetched(monkeypatch, _safe_url_defaults):
    """The pre-check still refuses a loopback URL with no redirect involved."""
    hits: list[bytes] = []

    async def internal(reader, writer):
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            hits.append(raw)
            body = INTERNAL_BODY
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: "
                + str(len(body)).encode("ascii")
                + b"\r\nConnection: close\r\n\r\n"
                + body
            )
            await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(internal, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        url = f"http://127.0.0.1:{port}/photo.png"
        assert is_safe_url(url) is False
        adapter, uploaded = _adapter()
        result = await adapter.send_image("!room:example.org", url, caption="pic")
        assert hits == []
        assert all(INTERNAL_BODY not in blob for blob in uploaded)
        assert result.success is True
        # Unsafe URLs fall back to a text message that contains the URL,
        # not an upload of the response body.
        assert uploaded == []
    finally:
        server.close()
        await server.wait_closed()


async def test_background_send_image_redirect_is_not_fetched(
    monkeypatch, _safe_url_defaults
):
    """Background delivery calls send_image directly with the extracted URL.

    ``GatewayRunner`` does that at the image loop in ``gateway/run.py`` rather
    than ``send_multiple_images``. The download is the same ``send_image``.
    """
    world = _RedirectWorld("http://127.0.0.1/blocked-target")
    try:
        slot = await world.start()
        image_url = f"{slot.rsplit('/', 1)[0]}/photo.png"
        world.install(monkeypatch)
        _spy_clients(monkeypatch, world, "aiohttp")
        assert is_safe_url(image_url) is True
        assert is_safe_url(world.redirect_url) is False

        adapter, uploaded = _adapter()
        images, _text = adapter.extract_images(f"![pic]({image_url})")
        assert images == [(image_url, "pic")]
        await adapter.send_image(
            "!room:example.org",
            images[0][0],
            caption=images[0][1],
        )
        _assert_blocked(world, uploaded, "aiohttp")
    finally:
        await world.close()
