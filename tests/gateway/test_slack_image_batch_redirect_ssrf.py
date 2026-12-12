"""Redirect targets must be rejected before a private host is contacted.

Assistant replies that contain image URLs are delivered by the gateway.
The initial URL is checked with ``is_safe_url``. These tests fail while a
public URL is allowed and a redirect to a loopback, link-local, or private
address is then followed and the response body is kept. They pass once every
redirect hop is rejected before that host is requested.

A second check of the original URL does not satisfy these tests: the original
URL stays public for the whole request. Reading the private body and then
discarding it does not satisfy them either: the private server must see no
request.

Left untested, because they are not this fetch path:
- Telegram image sends hand the URL to Telegram. The gateway fallback client
  does not enable redirect following.
- QQ outbound image sends hand the URL to QQ.
- DingTalk and email image sends do not download the URL.
- Yuanbao ``download_url`` never calls ``is_safe_url`` (a different bug).
- Slack ``_download_slack_file`` and ``_download_slack_file_bytes`` download
  Slack file URLs with the bot token, not assistant image markdown.
- Inbound attachment downloads (Discord document fallback, BlueBubbles).
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, quote, urlparse

import pytest

from gateway.config import Platform, PlatformConfig

PUBLIC_IP = "11.0.0.1"
RFC1918_IP = "10.66.66.66"
LINK_LOCAL_IP = "169.254.169.254"
LOOPBACK_IP = "127.0.0.1"
IPV6_LOOPBACK = "::1"
INTERNAL_HOST = "ssrf-internal.test"

# Obvious placeholder body. PNG magic so image-cache callers accept it when
# the redirect is followed. Not a credential.
PUBLIC_BODY = b"\x89PNG\r\n\x1a\npublic-image-placeholder"
PRIVATE_BODY = b"\x89PNG\r\n\x1a\ninternal-response-placeholder"

_PROXY_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HERMES_ALLOW_PRIVATE_URLS",
)


def _ensure_local_address(ip: str) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((ip, 0))
        return
    except OSError:
        pass
    finally:
        probe.close()
    subprocess.run(
        ["sudo", "-n", "ip", "addr", "add", f"{ip}/32", "dev", "lo"],
        check=False,
        capture_output=True,
    )
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((ip, 0))
    finally:
        probe.close()


def _ensure_internal_host() -> None:
    line = f"127.0.0.1 {INTERNAL_HOST}\n"
    try:
        with open("/etc/hosts", encoding="utf-8") as handle:
            if INTERNAL_HOST in handle.read():
                return
    except OSError:
        pass
    subprocess.run(
        ["sudo", "-n", "tee", "-a", "/etc/hosts"],
        input=line.encode(),
        check=True,
        capture_output=True,
    )


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):  # noqa: N802
        server = self.server
        parsed = urlparse(self.path)
        if server.is_private:
            server.hits += 1
            body = PRIVATE_BODY
            self._reply(200, body, "image/png")
            return
        server.hits += 1
        query = parse_qs(parsed.query)
        if "to" in query:
            status = int(query.get("status", ["302"])[0])
            location = query["to"][0]
            self.send_response(status)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._reply(200, PUBLIC_BODY, "image/png")

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _Server(ThreadingHTTPServer):
    def __init__(self, address, is_private: bool):
        self.is_private = is_private
        self.hits = 0
        if ":" in address[0] and address[0] != LOOPBACK_IP:
            self.address_family = socket.AF_INET6
        super().__init__(address, _Handler)
        self.daemon_threads = True


class RedirectNet:
    def __init__(self):
        self.servers: list[_Server] = []
        self.public = self._listen(PUBLIC_IP, False)
        self.loopback = self._listen(LOOPBACK_IP, True)
        self.rfc1918 = self._listen(RFC1918_IP, True)
        self.link_local = self._listen(LINK_LOCAL_IP, True)
        self.ipv6 = self._listen(IPV6_LOOPBACK, True)
        self._targets = {
            "link_local": self.link_local,
            "loopback": self.loopback,
            "rfc1918": self.rfc1918,
            "ipv6": self.ipv6,
        }

    def _listen(self, ip: str, is_private: bool) -> _Server:
        server = _Server((ip, 0), is_private)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append(server)
        return server

    def close(self) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def reset(self) -> None:
        for server in self.servers:
            server.hits = 0

    def private_hits(self) -> int:
        return sum(server.hits for server in self.servers if server.is_private)

    def _origin(self, server: _Server) -> str:
        host, port = server.server_address[:2]
        if ":" in str(host):
            return f"http://[{host}]:{port}"
        return f"http://{host}:{port}"

    def public_url(self, path: str) -> str:
        return f"{self._origin(self.public)}{path}"

    def private_url(self, target: str, path: str = "/secret.png") -> str:
        if target == "hostname":
            return f"http://{INTERNAL_HOST}:{self.loopback.server_address[1]}{path}"
        return f"{self._origin(self._targets[target])}{path}"

    def redirect_url(self, target: str, status: int = 302, path: str = "/r.png") -> str:
        destination = quote(self.private_url(target), safe="")
        return f"{self.public_url(path)}?status={status}&to={destination}"


@pytest.fixture(scope="session", autouse=True)
def _local_redirect_addresses():
    for key in _PROXY_VARS:
        os.environ.pop(key, None)
    for ip in (PUBLIC_IP, RFC1918_IP, LINK_LOCAL_IP):
        _ensure_local_address(ip)
    _ensure_internal_host()
    from tools.url_safety import _reset_allow_private_cache

    _reset_allow_private_cache()


@pytest.fixture
def net():
    redirect_net = RedirectNet()
    try:
        yield redirect_net
    finally:
        redirect_net.close()


def _file_bytes(file_obj) -> bytes:
    data = getattr(file_obj, "data", None)
    if isinstance(data, bytes):
        return data
    handle = getattr(file_obj, "fp", None)
    if handle is None:
        return b""
    try:
        handle.seek(0)
    except Exception:
        pass
    payload = handle.read()
    if isinstance(payload, str):
        return payload.encode()
    return payload or b""


def _read_paths(value) -> list[bytes]:
    blobs: list[bytes] = []
    if isinstance(value, bytes):
        blobs.append(value)
    elif isinstance(value, str) and os.path.isfile(value):
        with open(value, "rb") as handle:
            blobs.append(handle.read())
    elif isinstance(value, (tuple, list)):
        for item in value:
            blobs.extend(_read_paths(item))
    return blobs


async def _blobs_from_call(awaitable) -> list[bytes]:
    try:
        result = await awaitable
    except Exception:
        return []
    return _read_paths(result)


def _assert_private_not_touched(redirect_net: RedirectNet, blobs: list[bytes]) -> None:
    """The public URL is fetched. The redirect target is not."""
    assert redirect_net.public.hits >= 1
    assert redirect_net.private_hits() == 0
    for blob in blobs:
        assert blob is None or PRIVATE_BODY not in blob


@pytest.fixture
def slack_adapter():
    from gateway.platforms.slack import SlackAdapter

    adapter = SlackAdapter(PlatformConfig(enabled=True, token="placeholder"))
    adapter._app = MagicMock()
    adapter._resolve_thread_ts = MagicMock(return_value=None)
    adapter._record_uploaded_file_thread = MagicMock()
    client = MagicMock()
    client.files_upload_v2 = AsyncMock(return_value={"ok": True})
    client.chat_postMessage = AsyncMock(return_value={"ts": "1"})
    adapter._get_client = MagicMock(return_value=client)
    return adapter


def _uploaded_blobs(adapter) -> list[bytes]:
    blobs: list[bytes] = []
    client = adapter._get_client("C123")
    for call in client.files_upload_v2.await_args_list:
        content = call.kwargs.get("content")
        if isinstance(content, bytes):
            blobs.append(content)
        for item in call.kwargs.get("file_uploads") or []:
            payload = item.get("content")
            if isinstance(payload, bytes):
                blobs.append(payload)
    return blobs


async def _send_batch_from_reply(adapter, reply: str) -> None:
    from gateway.platforms.slack import SlackAdapter

    images, _cleaned = SlackAdapter.extract_images(reply)
    assert images, "assistant image markup did not reach the batch sender"
    await adapter.send_multiple_images("C123", images)


class TestSlackImageBatchRedirect:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("target", ["link_local", "loopback", "rfc1918", "ipv6", "hostname"])
    async def test_two_image_reply_does_not_fetch_redirect(self, slack_adapter, net, target):
        net.reset()
        safe = net.public_url("/ok.png")
        evil = net.redirect_url(target)
        reply = f"charts\n![safe]({safe})\n![other]({evil})"
        await _send_batch_from_reply(slack_adapter, reply)
        blobs = _uploaded_blobs(slack_adapter)
        _assert_private_not_touched(net, blobs)
        assert any(PUBLIC_BODY in blob for blob in blobs)

    @pytest.mark.asyncio
    async def test_307_redirect_is_not_fetched(self, slack_adapter, net):
        net.reset()
        reply = (
            f"![safe]({net.public_url('/ok.png')})\n"
            f"![other]({net.redirect_url('link_local', status=307)})"
        )
        await _send_batch_from_reply(slack_adapter, reply)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_multi_hop_redirect_is_not_fetched(self, slack_adapter, net):
        """The first hop stays on the public host. The next hop is private."""
        net.reset()
        private = quote(net.private_url("link_local"), safe="")
        middle = quote(net.public_url(f"/mid.png?status=302&to={private}"), safe="")
        first = net.public_url(f"/hop.png?status=302&to={middle}")
        reply = f"![safe]({net.public_url('/ok.png')})\n![other]({first})"
        await _send_batch_from_reply(slack_adapter, reply)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_single_image_batch_does_not_fetch_redirect(self, slack_adapter, net):
        net.reset()
        reply = f"![other]({net.redirect_url('loopback')})"
        await _send_batch_from_reply(slack_adapter, reply)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_html_image_without_extension_does_not_fetch_redirect(self, slack_adapter, net):
        net.reset()
        destination = quote(net.private_url("rfc1918", "/secret"), safe="")
        src = net.public_url(f"/redirect?status=302&to={destination}")
        reply = f'<img src="{src}">'
        await _send_batch_from_reply(slack_adapter, reply)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_second_upload_chunk_does_not_fetch_redirect(self, slack_adapter, net, tmp_path):
        net.reset()
        images = []
        for index in range(10):
            path = tmp_path / f"img_{index}.png"
            path.write_bytes(PUBLIC_BODY)
            images.append((f"file://{path}", ""))
        images.append((net.redirect_url("link_local"), "late"))
        await slack_adapter.send_multiple_images("C123", images)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_send_image_does_not_fetch_redirect(self, slack_adapter, net):
        net.reset()
        await slack_adapter.send_image("C123", net.redirect_url("link_local"), caption="see")
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_direct_private_url_is_not_requested(self, slack_adapter, net):
        net.reset()
        reply = f"![safe]({net.public_url('/ok.png')})\n![bad]({net.private_url('link_local')})"
        await _send_batch_from_reply(slack_adapter, reply)
        _assert_private_not_touched(net, _uploaded_blobs(slack_adapter))
        assert any(PUBLIC_BODY in blob for blob in _uploaded_blobs(slack_adapter))

    @pytest.mark.asyncio
    async def test_safe_redirect_is_still_uploaded(self, slack_adapter, net):
        net.reset()
        destination = quote(net.public_url("/ok.png"), safe="")
        redirected = net.public_url(f"/via.png?status=302&to={destination}")
        reply = f"![via]({redirected})"
        await _send_batch_from_reply(slack_adapter, reply)
        assert net.private_hits() == 0
        assert any(PUBLIC_BODY in blob for blob in _uploaded_blobs(slack_adapter))


def _install_fake_discord_if_needed() -> None:
    import sys

    if "discord" in sys.modules and getattr(sys.modules["discord"], "__file__", None):
        return
    try:
        import discord  # noqa: F401
        return
    except ImportError:
        pass

    class _File:
        def __init__(self, fp, filename=None, **_kwargs):
            self.filename = filename
            payload = fp.read() if hasattr(fp, "read") else fp
            self.data = payload.encode() if isinstance(payload, str) else payload

    module = SimpleNamespace(File=_File, ForumChannel=None)
    sys.modules["discord"] = module


@pytest.fixture
def discord_adapter():
    _install_fake_discord_if_needed()
    from gateway.platforms.discord import DiscordAdapter

    adapter = object.__new__(DiscordAdapter)
    adapter.platform = Platform.DISCORD
    captured: list = []

    async def _send(*_args, **kwargs):
        if kwargs.get("file") is not None:
            captured.append(kwargs["file"])
        captured.extend(kwargs.get("files") or [])
        return SimpleNamespace(id=1)

    channel = SimpleNamespace(send=AsyncMock(side_effect=_send), type=SimpleNamespace(value=0))
    client = MagicMock()
    client.get_channel.return_value = channel
    client.fetch_channel = AsyncMock(return_value=channel)
    adapter._client = client
    adapter._captured = captured
    return adapter


def _discord_blobs(adapter) -> list[bytes]:
    return [_file_bytes(item) for item in adapter._captured]


@pytest.fixture
def mattermost_adapter():
    from gateway.platforms.mattermost import MattermostAdapter

    adapter = object.__new__(MattermostAdapter)
    adapter.platform = Platform.MATTERMOST
    adapter._reply_mode = "off"
    adapter._base_url = "http://127.0.0.1"
    adapter._token = "placeholder"
    adapter.uploaded = []

    async def _upload_file(_chat_id, file_data, _fname, _ct):
        adapter.uploaded.append(file_data)
        return "fid"

    adapter._upload_file = _upload_file
    adapter._api_post = AsyncMock(return_value={"id": "post"})
    adapter.send = AsyncMock()
    return adapter


async def _with_mattermost_session(adapter, call):
    import aiohttp

    adapter._session = aiohttp.ClientSession(trust_env=False)
    try:
        await call()
    finally:
        await adapter._session.close()


@pytest.fixture
def matrix_adapter():
    from gateway.platforms.matrix import MatrixAdapter

    adapter = object.__new__(MatrixAdapter)
    adapter._proxy_url = None
    adapter.uploaded = []

    async def _upload_and_send(_chat_id, data, *_args, **_kwargs):
        adapter.uploaded.append(data)
        return SimpleNamespace(success=True)

    adapter._upload_and_send = _upload_and_send
    return adapter


class TestSharedImageRedirectFetches:
    @pytest.mark.asyncio
    async def test_discord_batch_does_not_fetch_redirect(self, discord_adapter, net):
        net.reset()
        images = [
            (net.public_url("/ok.png"), "safe"),
            (net.redirect_url("link_local"), "other"),
        ]
        await discord_adapter.send_multiple_images("123", images)
        _assert_private_not_touched(net, _discord_blobs(discord_adapter))

    @pytest.mark.asyncio
    async def test_discord_send_image_does_not_fetch_redirect(self, discord_adapter, net):
        net.reset()
        await discord_adapter.send_image("123", net.redirect_url("loopback"))
        _assert_private_not_touched(net, _discord_blobs(discord_adapter))

    @pytest.mark.asyncio
    async def test_discord_send_animation_does_not_fetch_redirect(self, discord_adapter, net):
        net.reset()
        await discord_adapter.send_animation("123", net.redirect_url("rfc1918", path="/a.gif"))
        _assert_private_not_touched(net, _discord_blobs(discord_adapter))

    @pytest.mark.asyncio
    async def test_mattermost_batch_does_not_fetch_redirect(self, mattermost_adapter, net):
        net.reset()
        images = [
            (net.public_url("/ok.png"), "safe"),
            (net.redirect_url("link_local"), "other"),
        ]

        async def _call():
            await mattermost_adapter.send_multiple_images("channel", images)

        await _with_mattermost_session(mattermost_adapter, _call)
        _assert_private_not_touched(net, list(mattermost_adapter.uploaded))

    @pytest.mark.asyncio
    async def test_mattermost_send_image_does_not_fetch_redirect(self, mattermost_adapter, net):
        net.reset()

        async def _call():
            await mattermost_adapter.send_image("channel", net.redirect_url("loopback"))

        await _with_mattermost_session(mattermost_adapter, _call)
        _assert_private_not_touched(net, list(mattermost_adapter.uploaded))

    @pytest.mark.asyncio
    async def test_matrix_send_image_does_not_fetch_redirect(self, matrix_adapter, net):
        net.reset()
        await matrix_adapter.send_image("!room:example", net.redirect_url("link_local"))
        _assert_private_not_touched(net, list(matrix_adapter.uploaded))

    @pytest.mark.asyncio
    async def test_image_cache_does_not_fetch_redirect(self, net):
        from gateway.platforms.base import cache_image_from_url

        net.reset()
        blobs = await _blobs_from_call(cache_image_from_url(net.redirect_url("link_local")))
        _assert_private_not_touched(net, blobs)

    @pytest.mark.asyncio
    async def test_audio_cache_does_not_fetch_redirect(self, net):
        from gateway.platforms.base import cache_audio_from_url

        net.reset()
        blobs = await _blobs_from_call(cache_audio_from_url(net.redirect_url("rfc1918")))
        _assert_private_not_touched(net, blobs)

    @pytest.mark.asyncio
    async def test_wecom_download_does_not_fetch_redirect(self, net):
        from gateway.platforms.wecom import WeComAdapter

        adapter = object.__new__(WeComAdapter)
        adapter._http_client = None
        net.reset()
        blobs = await _blobs_from_call(
            adapter._download_remote_bytes(net.redirect_url("loopback"), 1_000_000)
        )
        _assert_private_not_touched(net, blobs)

    @pytest.mark.asyncio
    async def test_weixin_download_does_not_fetch_redirect(self, net):
        import aiohttp
        from gateway.platforms.weixin import WeixinAdapter

        adapter = object.__new__(WeixinAdapter)
        adapter._send_session = aiohttp.ClientSession(trust_env=False)
        net.reset()
        try:
            blobs = await _blobs_from_call(
                adapter._download_remote_media(net.redirect_url("link_local"))
            )
            _assert_private_not_touched(net, blobs)
        finally:
            await adapter._send_session.close()

    @pytest.mark.asyncio
    async def test_feishu_document_download_does_not_fetch_redirect(self, net):
        from gateway.platforms.feishu import FeishuAdapter

        adapter = object.__new__(FeishuAdapter)
        net.reset()
        blobs = await _blobs_from_call(
            adapter._download_remote_document(
                net.redirect_url("rfc1918"),
                default_ext=".png",
                preferred_name="image.png",
            )
        )
        _assert_private_not_touched(net, blobs)

    @pytest.mark.asyncio
    async def test_vision_image_download_does_not_fetch_redirect(self, net, tmp_path):
        from tools.vision_tools import _download_image

        destination = tmp_path / "img.png"
        net.reset()
        blobs = await _blobs_from_call(
            _download_image(net.redirect_url("link_local"), destination, max_retries=1)
        )
        if destination.exists():
            blobs.append(destination.read_bytes())
        _assert_private_not_touched(net, blobs)

    @pytest.mark.asyncio
    async def test_vision_video_download_does_not_fetch_redirect(self, net, tmp_path):
        from tools.vision_tools import _download_video

        destination = tmp_path / "clip.mp4"
        net.reset()
        blobs = await _blobs_from_call(
            _download_video(net.redirect_url("loopback"), destination, max_retries=1)
        )
        if destination.exists():
            blobs.append(destination.read_bytes())
        _assert_private_not_touched(net, blobs)
