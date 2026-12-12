"""WeCom media downloads must not follow redirects onto private targets.

The original URL in these tests stays on a public address for the whole
request, including a second lookup. A fix that only checks that original
URL again still follows the redirect and fails. The private listener is
the stand-in for an internal HTTP service. Nothing here dials a real
link-local metadata address.
"""

from __future__ import annotations

import asyncio
import base64
import socket
from contextlib import asynccontextmanager
from typing import Callable, Dict, List, Tuple
from urllib.parse import urlparse

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import get_document_cache_dir, get_image_cache_dir

INTERNAL_BODY = b"wecom-redirect-internal-body"
PUBLIC_HOST = "cdn.example"
SECOND_PUBLIC_HOST = "cdn2.example"
LOOPBACK_NAME = "internal.example"
LINK_LOCAL_NAME = "linklocal.test"
PUBLIC_IPS = {
    PUBLIC_HOST: "1.2.3.4",
    SECOND_PUBLIC_HOST: "1.2.3.5",
}
METADATA_SINKHOLE = "169.254.169.254"


def _reset_url_safety() -> None:
    from tools.url_safety import _reset_allow_private_cache

    _reset_allow_private_cache()


def _install_resolution_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the public fixture names to public IPs and keep metadata undialed.

    ``is_safe_url`` and the HTTP client share ``socket.getaddrinfo``. The
    public names always resolve to the same public addresses, so checking
    the original URL again cannot see the redirect target. Connections to
    those names are moved onto the local listener. A connection aimed at
    the metadata sinkhole address is refused inside the test.
    """

    import httpcore._backends.anyio as anyio_backend

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # noqa: A002
        name = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
        name = name.lower().rstrip(".")
        mapped = None
        if name in PUBLIC_IPS:
            mapped = PUBLIC_IPS[name]
        elif name == LOOPBACK_NAME:
            mapped = "127.0.0.1"
        elif name == LINK_LOCAL_NAME:
            mapped = METADATA_SINKHOLE
        if mapped is None:
            return real_getaddrinfo(host, port, family, type, proto, flags)
        sockaddr_port = 0 if port is None else port
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapped, sockaddr_port))]

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else None
        if str(host) == METADATA_SINKHOLE:
            raise AssertionError("refused a test connection to the metadata sinkhole address")
        return real_connect(self, address)

    original_connect_tcp = anyio_backend.AnyIOBackend.connect_tcp

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        host_text = host.decode("ascii") if isinstance(host, bytes) else str(host)
        normalized = host_text.lower().rstrip(".")
        if normalized in PUBLIC_IPS or normalized == LINK_LOCAL_NAME:
            host = "127.0.0.1"
        return await original_connect_tcp(
            self,
            host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(anyio_backend.AnyIOBackend, "connect_tcp", connect_tcp)
    for env_name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HERMES_ALLOW_PRIVATE_URLS",
    ):
        monkeypatch.delenv(env_name, raising=False)
    _reset_url_safety()


class _HttpPeer:
    def __init__(self, server: asyncio.base_events.Server, hits: List[Tuple[str, str]]):
        self.server = server
        self.hits = hits
        self.port = server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        self.server.close()
        await self.server.wait_closed()


async def _start_peer(handler: Callable[[str, str], Tuple[int, List[str], bytes]]) -> _HttpPeer:
    hits: List[Tuple[str, str]] = []

    async def _serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError as exc:
            raw = exc.partial
        text = raw.decode("iso-8859-1", errors="replace")
        lines = text.split("\r\n")
        request = lines[0].split(" ") if lines else []
        path = request[1] if len(request) > 1 else "/"
        host = ""
        for line in lines[1:]:
            if line.lower().startswith("host:"):
                host = line.split(":", 1)[1].strip()
                break
        hits.append((host, path))
        status, headers, body = handler(host, path)
        response_headers = [
            f"HTTP/1.1 {status}",
            "Connection: close",
            f"Content-Length: {len(body)}",
            *headers,
        ]
        writer.write(("\r\n".join(response_headers) + "\r\n\r\n").encode("ascii") + body)
        try:
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(_serve, "127.0.0.1", 0)
    return _HttpPeer(server, hits)


@asynccontextmanager
async def _redirect_world(monkeypatch: pytest.MonkeyPatch, status: int, kind: str):
    _install_resolution_hooks(monkeypatch)
    private_box: Dict[str, _HttpPeer] = {}

    def private_handler(_host: str, path: str):
        assert path.startswith("/secret")
        return 200, ["Content-Type: text/plain"], INTERNAL_BODY

    def public_handler(host: str, _path: str):
        peer = private_box["peer"]
        host_name = host.split(":", 1)[0].lower().rstrip(".")
        if kind == "two-hop" and host_name == PUBLIC_HOST:
            location = f"http://{SECOND_PUBLIC_HOST}:{peer_public.port}/next"
        elif kind == "loopback-name":
            location = f"http://{LOOPBACK_NAME}:{peer.port}/secret"
        elif kind == "link-local-name":
            location = f"http://{LINK_LOCAL_NAME}:{peer.port}/secret"
        else:
            location = f"http://127.0.0.1:{peer.port}/secret"
        if kind == "two-hop" and host_name == SECOND_PUBLIC_HOST:
            location = f"http://127.0.0.1:{peer.port}/secret"
        return status, ["Location: " + location, "Content-Type: text/plain"], b""

    private = await _start_peer(private_handler)
    private_box["peer"] = private
    public = await _start_peer(public_handler)
    peer_public = public
    try:
        yield public, private
    finally:
        await public.close()
        await private.close()


def _assert_original_url_stays_safe(url: str) -> None:
    from tools.url_safety import is_safe_url

    assert is_safe_url(url) is True
    # A second lookup of the same URL must still pass. The redirect target
    # is a different address and is what has to be rejected.
    assert is_safe_url(url) is True


def _assert_private_target_is_unsafe(url: str) -> None:
    from tools.url_safety import is_safe_url

    assert is_safe_url(url) is False


def _cached_internal_bodies() -> List[bytes]:
    found = []
    for directory in (get_document_cache_dir(), get_image_cache_dir()):
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.is_file() and INTERNAL_BODY in path.read_bytes():
                found.append(path.read_bytes())
    return found


async def _adapter(connected: bool):
    from gateway.platforms.wecom import WeComAdapter

    adapter = WeComAdapter(
        PlatformConfig(
            enabled=True,
            extra={"dm_policy": "open", "group_policy": "open"},
        )
    )
    if connected:
        adapter._bot_id = "bot-id"
        adapter._secret = "placeholder-value"

        async def _open_ok():
            return None

        async def _park():
            await asyncio.Event().wait()

        adapter._open_connection = _open_ok  # type: ignore[method-assign]
        adapter._listen_loop = _park  # type: ignore[method-assign]
        adapter._heartbeat_loop = _park  # type: ignore[method-assign]
        assert await adapter.connect() is True
        assert adapter._http_client is not None
    return adapter


async def _close_adapter(adapter) -> None:
    if getattr(adapter, "_http_client", None) is not None or getattr(adapter, "_running", False):
        await adapter.disconnect()


@pytest.fixture(autouse=True)
def _clear_private_url_opt_in(monkeypatch):
    for env_name in ("HERMES_ALLOW_PRIVATE_URLS",):
        monkeypatch.delenv(env_name, raising=False)
    _reset_url_safety()
    yield
    _reset_url_safety()


@pytest.mark.asyncio
@pytest.mark.parametrize("connected", [False, True], ids=["fallback-client", "connect-client"])
@pytest.mark.parametrize(
    "kind",
    ["loopback", "loopback-name", "link-local-name", "two-hop"],
)
async def test_download_does_not_follow_redirect_to_private_target(monkeypatch, connected, kind):
    async with _redirect_world(monkeypatch, 302, kind) as (public, private):
        url = f"http://{PUBLIC_HOST}:{public.port}/file.txt"
        _assert_original_url_stays_safe(url)
        if kind == "loopback":
            _assert_private_target_is_unsafe(f"http://127.0.0.1:{private.port}/secret")
        elif kind == "loopback-name":
            _assert_private_target_is_unsafe(f"http://{LOOPBACK_NAME}:{private.port}/secret")
        elif kind == "link-local-name":
            _assert_private_target_is_unsafe(f"http://{LINK_LOCAL_NAME}:{private.port}/secret")
        else:
            second = f"http://{SECOND_PUBLIC_HOST}:{public.port}/next"
            _assert_original_url_stays_safe(second)
            _assert_private_target_is_unsafe(f"http://127.0.0.1:{private.port}/secret")

        adapter = await _adapter(connected)
        returned = b""
        try:
            try:
                returned, _headers = await adapter._download_remote_bytes(url, max_bytes=1024)
            except Exception:
                returned = b""
        finally:
            await _close_adapter(adapter)

        assert public.hits, "the public URL was not requested"
        assert private.hits == []
        assert INTERNAL_BODY not in returned
        assert _cached_internal_bodies() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_download_blocks_every_redirect_status(monkeypatch, status):
    async with _redirect_world(monkeypatch, status, "loopback") as (public, private):
        url = f"http://{PUBLIC_HOST}:{public.port}/file.txt"
        _assert_original_url_stays_safe(url)
        adapter = await _adapter(False)
        returned = b""
        try:
            try:
                returned, _headers = await adapter._download_remote_bytes(url, max_bytes=1024)
            except Exception:
                returned = b""
        finally:
            await _close_adapter(adapter)

        assert public.hits, "the public URL was not requested"
        assert private.hits == []
        assert INTERNAL_BODY not in returned


@pytest.mark.asyncio
@pytest.mark.parametrize("connected", [False, True], ids=["fallback-client", "connect-client"])
async def test_download_rejects_direct_loopback_without_connecting(monkeypatch, connected):
    async with _redirect_world(monkeypatch, 302, "loopback") as (_public, private):
        url = f"http://127.0.0.1:{private.port}/secret"
        _assert_private_target_is_unsafe(url)
        adapter = await _adapter(connected)
        with pytest.raises(ValueError, match="Blocked unsafe URL"):
            await adapter._download_remote_bytes(url, max_bytes=1024)
        await _close_adapter(adapter)
        assert private.hits == []
        assert _cached_internal_bodies() == []


def _inbound_bodies(public_url: str) -> Dict[str, dict]:
    return {
        "file": {
            "msgid": "file-1",
            "msgtype": "file",
            "file": {"url": public_url, "filename": "note.txt"},
        },
        "image": {
            "msgid": "image-1",
            "msgtype": "image",
            "image": {"url": public_url},
        },
        "mixed": {
            "msgid": "mixed-1",
            "msgtype": "mixed",
            "mixed": {"msg_item": [{"msgtype": "image", "image": {"url": public_url}}]},
        },
        "appmsg": {
            "msgid": "appmsg-1",
            "msgtype": "appmsg",
            "appmsg": {"title": "note.txt", "file": {"url": public_url, "filename": "note.txt"}},
        },
        "quote-image": {
            "msgid": "quote-image-1",
            "msgtype": "text",
            "text": {"content": "see above"},
            "quote": {"msgtype": "image", "image": {"url": public_url}},
        },
        "quote-file": {
            "msgid": "quote-file-1",
            "msgtype": "text",
            "text": {"content": "see above"},
            "quote": {"msgtype": "file", "file": {"url": public_url, "filename": "note.txt"}},
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["file", "image", "mixed", "appmsg", "quote-image", "quote-file"])
async def test_inbound_media_url_does_not_fetch_redirect_target(monkeypatch, shape):
    from unittest.mock import AsyncMock

    async with _redirect_world(monkeypatch, 302, "loopback") as (public, private):
        url = f"http://{PUBLIC_HOST}:{public.port}/note.txt"
        _assert_original_url_stays_safe(url)
        adapter = await _adapter(True)
        adapter.handle_message = AsyncMock()
        body = {
            "from": {"userid": "outside-user"},
            "chatid": "chat-1",
            "chattype": "single",
            **_inbound_bodies(url)[shape],
        }
        try:
            await adapter._on_message(
                {"cmd": "aibot_msg_callback", "headers": {"req_id": "req-1"}, "body": body}
            )
        finally:
            await _close_adapter(adapter)

        assert public.hits, "the callback media URL was not requested"
        assert private.hits == []
        assert _cached_internal_bodies() == []
        for call in adapter.handle_message.await_args_list:
            event = call.args[0]
            for media_path in event.media_urls or []:
                from pathlib import Path

                assert INTERNAL_BODY not in Path(media_path).read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name",
    ["send_image", "send_image_file", "send_document", "send_voice", "send_video"],
)
async def test_outbound_media_url_is_not_uploaded_after_private_redirect(monkeypatch, method_name):
    async with _redirect_world(monkeypatch, 302, "two-hop") as (public, private):
        url = f"http://{PUBLIC_HOST}:{public.port}/note.txt"
        _assert_original_url_stays_safe(url)
        _assert_original_url_stays_safe(f"http://{SECOND_PUBLIC_HOST}:{public.port}/next")
        adapter = await _adapter(True)
        uploaded: List[bytes] = []

        async def _capture(cmd, body, timeout=15.0):
            del timeout
            payload = body.get("base64_data")
            if isinstance(payload, str):
                uploaded.append(base64.b64decode(payload))
            if cmd.endswith("upload_media_init"):
                return {"errcode": 0, "headers": {"req_id": "req-up"}, "body": {"upload_id": "upload-1"}}
            if cmd.endswith("upload_media_chunk"):
                return {"errcode": 0, "headers": {"req_id": "req-chunk"}}
            if cmd.endswith("upload_media_finish"):
                return {
                    "errcode": 0,
                    "headers": {"req_id": "req-finish"},
                    "body": {"media_id": "media-1", "type": body.get("type") or "file"},
                }
            return {"errcode": 0, "headers": {"req_id": "req-send"}}

        adapter._send_request = _capture  # type: ignore[method-assign]
        adapter._send_reply_request = _capture  # type: ignore[method-assign]
        send = getattr(adapter, method_name)
        try:
            if method_name == "send_image":
                result = await send("chat-1", url)
            elif method_name == "send_document":
                result = await send("chat-1", url, file_name="note.txt")
            else:
                result = await send("chat-1", url)
        finally:
            await _close_adapter(adapter)

        assert public.hits, "the outbound media URL was not requested"
        assert private.hits == []
        assert all(INTERNAL_BODY not in blob for blob in uploaded)
        assert _cached_internal_bodies() == []
        assert INTERNAL_BODY not in (result.error or "").encode()
        parsed = urlparse(url)
        assert parsed.hostname == PUBLIC_HOST
