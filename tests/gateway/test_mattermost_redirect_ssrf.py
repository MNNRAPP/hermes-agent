"""Mattermost outbound downloads must not follow redirects to blocked targets.

``is_safe_url`` runs on the URL the assistant emits. ``aiohttp`` then
follows redirects by default, and these tests pin the required behavior
for every Mattermost method that downloads that URL:

* ``send_image`` (``_send_url_as_file``)
* ``send_animation`` (base implementation delegates to ``send_image``)
* ``send_multiple_images`` (batch path used for images extracted from a reply)

A passing run requests the public URL, never connects to the redirect
target, and never uploads that target's body. Re-checking the original
URL is not enough: the fixture keeps that URL allowed and only the hop
after it is blocked. These tests fail while the client still follows
the redirect.
"""

from __future__ import annotations

import os
import socket
import subprocess
from contextlib import asynccontextmanager
from typing import AsyncIterator

import aiohttp
import pytest
from aiohttp import web

from gateway.config import PlatformConfig
from gateway.platforms.mattermost import MattermostAdapter
from tools.url_safety import _reset_allow_private_cache, is_safe_url

# Addresses is_safe_url treats differently. 1.2.3.4 is a public unicast
# address assigned to the loopback interface so the test never leaves the
# host. The other two are targets the safety check rejects.
_PUBLIC_IP = "1.2.3.4"
_LOOPBACK_IP = "127.0.0.1"
_METADATA_IP = "169.254.169.254"

_LOOPBACK_MARKER = b"loopback-internal-body"
_METADATA_MARKER = b"link-local-metadata-body"


def _can_bind(ip: str) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((ip, 0))
    except OSError:
        return False
    else:
        return True
    finally:
        sock.close()


def _ensure_local_ipv4(ip: str) -> None:
    """Assign *ip* to loopback so a real client can connect without leaving the host.

    Raising before any request is issued avoids falling through to a
    network route for an address this process does not own.
    """
    if _can_bind(ip):
        return
    ip_bin = "/usr/sbin/ip"
    if not os.path.exists(ip_bin):
        ip_bin = "/sbin/ip"
    add = [ip_bin, "addr", "add", f"{ip}/32", "dev", "lo"]
    subprocess.run(add, check=False, capture_output=True)
    if _can_bind(ip):
        return
    subprocess.run(["sudo", "-n", *add], check=False, capture_output=True)
    if not _can_bind(ip):
        raise RuntimeError(f"{ip} is not a local address; refusing to dial it")


def _bound_socket(host: str, port: int = 0, family: int = socket.AF_INET) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((host, port))
    sock.setblocking(False)
    return sock


@pytest.fixture(scope="module", autouse=True)
def _pin_local_redirect_targets():
    _ensure_local_ipv4(_PUBLIC_IP)
    _ensure_local_ipv4(_METADATA_IP)


def _block_private_urls(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_ALLOW_PRIVATE_URLS", "false")
    _reset_allow_private_cache()


class _Lab:
    def __init__(self) -> None:
        self.public_gets = 0
        self.secret_gets = 0
        self.metadata_gets = 0
        self.uploads: list[bytes] = []
        self.public_base = ""
        self.loopback_secret = ""
        self.localhost_secret = ""
        self.metadata_url = ""
        self.adapter: MattermostAdapter | None = None


@asynccontextmanager
async def _redirect_lab(monkeypatch) -> AsyncIterator[_Lab]:
    """Serve the public URL, the blocked targets, and the Mattermost upload API.

    The adapter's ``ClientSession`` is constructed the same way
    ``MattermostAdapter.connect`` constructs it, and ``session.get`` is the
    real client. Only the bytes the adapter uploads are captured.
    """
    _block_private_urls(monkeypatch)
    lab = _Lab()
    public_sock = _bound_socket(_PUBLIC_IP)
    loop_sock = _bound_socket(_LOOPBACK_IP)
    loop_port = loop_sock.getsockname()[1]
    try:
        v6_sock = _bound_socket("::1", loop_port, socket.AF_INET6)
    except OSError:
        v6_sock = None
    meta_sock = _bound_socket(_METADATA_IP)
    public_port = public_sock.getsockname()[1]
    meta_port = meta_sock.getsockname()[1]

    lab.public_base = f"http://{_PUBLIC_IP}:{public_port}"
    lab.loopback_secret = f"http://{_LOOPBACK_IP}:{loop_port}/secret.png"
    lab.localhost_secret = f"http://localhost:{loop_port}/secret.png"
    lab.metadata_url = f"http://{_METADATA_IP}:{meta_port}/latest/meta-data/iam"

    def _host(request: web.Request) -> str:
        sockname = request.transport.get_extra_info("sockname")
        return sockname[0] if sockname else ""

    async def handle(request: web.Request) -> web.StreamResponse:
        host = _host(request)
        if request.method == "POST" and request.path == "/api/v4/files":
            lab.uploads.append(await request.read())
            return web.json_response({"file_infos": [{"id": "file-1"}]})
        if request.method == "POST" and request.path == "/api/v4/posts":
            await request.read()
            return web.json_response({"id": "post-1"})

        if request.method == "GET" and host == _PUBLIC_IP:
            lab.public_gets += 1
            locations = {
                "/cat.png": (302, lab.loopback_secret),
                "/hop.png": (302, f"{lab.public_base}/cat.png"),
                "/anim.gif": (302, lab.loopback_secret),
                "/to-localhost.png": (307, lab.localhost_secret),
                "/to-metadata.png": (302, lab.metadata_url),
            }
            chosen = locations.get(request.path)
            if chosen is not None:
                status, location = chosen
                return web.Response(status=status, headers={"Location": location})

        if request.method == "GET" and request.path == "/secret.png" and host in {
            _LOOPBACK_IP,
            "::1",
        }:
            lab.secret_gets += 1
            return web.Response(body=_LOOPBACK_MARKER, content_type="text/plain")

        if request.method == "GET" and host == _METADATA_IP:
            lab.metadata_gets += 1
            return web.Response(body=_METADATA_MARKER, content_type="text/plain")

        return web.Response(status=404, text="not found")

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    sockets = [public_sock, loop_sock, meta_sock]
    if v6_sock is not None:
        sockets.append(v6_sock)
    for sock in sockets:
        await web.SockSite(runner, sock).start()

    adapter = MattermostAdapter(
        PlatformConfig(enabled=True, token="test-token", extra={"url": f"http://{_LOOPBACK_IP}:{loop_port}"})
    )
    # Same session construction as MattermostAdapter.connect.
    adapter._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    lab.adapter = adapter
    try:
        yield lab
    finally:
        await adapter._session.close()
        await runner.cleanup()


def _assert_redirect_not_followed(lab: _Lab, *, internal_hits: int, marker: bytes) -> None:
    assert lab.public_gets >= 1, "the allowed URL was not requested"
    assert internal_hits == 0, "redirect target was requested"
    assert all(marker not in body for body in lab.uploads), "redirect body was uploaded"


class TestMattermostRedirectSsrf:
    @pytest.mark.asyncio
    async def test_send_image_does_not_follow_redirect_to_loopback(self, monkeypatch):
        async with _redirect_lab(monkeypatch) as lab:
            url = f"{lab.public_base}/cat.png"
            assert is_safe_url(url) is True
            assert is_safe_url(lab.loopback_secret) is False
            await lab.adapter.send_image("channel-1", url, caption="chart")
            _assert_redirect_not_followed(lab, internal_hits=lab.secret_gets, marker=_LOOPBACK_MARKER)

    @pytest.mark.asyncio
    async def test_send_image_does_not_follow_second_hop_to_loopback(self, monkeypatch):
        """The intermediate hop stays on the allowed address. Only the last hop is blocked."""
        async with _redirect_lab(monkeypatch) as lab:
            url = f"{lab.public_base}/hop.png"
            intermediate = f"{lab.public_base}/cat.png"
            assert is_safe_url(url) is True
            assert is_safe_url(intermediate) is True
            assert is_safe_url(lab.loopback_secret) is False
            await lab.adapter.send_image("channel-1", url)
            _assert_redirect_not_followed(lab, internal_hits=lab.secret_gets, marker=_LOOPBACK_MARKER)

    @pytest.mark.asyncio
    async def test_send_image_does_not_follow_307_to_localhost_name(self, monkeypatch):
        async with _redirect_lab(monkeypatch) as lab:
            url = f"{lab.public_base}/to-localhost.png"
            assert is_safe_url(url) is True
            assert is_safe_url(lab.localhost_secret) is False
            await lab.adapter.send_image("channel-1", url)
            _assert_redirect_not_followed(lab, internal_hits=lab.secret_gets, marker=_LOOPBACK_MARKER)

    @pytest.mark.asyncio
    async def test_send_animation_does_not_follow_redirect_to_loopback(self, monkeypatch):
        async with _redirect_lab(monkeypatch) as lab:
            url = f"{lab.public_base}/anim.gif"
            assert is_safe_url(url) is True
            assert is_safe_url(lab.loopback_secret) is False
            await lab.adapter.send_animation("channel-1", url)
            _assert_redirect_not_followed(lab, internal_hits=lab.secret_gets, marker=_LOOPBACK_MARKER)

    @pytest.mark.asyncio
    async def test_extracted_images_do_not_follow_redirect_to_metadata(self, monkeypatch):
        """Reply markdown is the gateway entry point for send_multiple_images."""
        async with _redirect_lab(monkeypatch) as lab:
            url = f"{lab.public_base}/to-metadata.png"
            assert is_safe_url(url) is True
            assert is_safe_url(lab.metadata_url) is False
            images, _cleaned = lab.adapter.extract_images(f"![chart]({url})")
            assert images == [(url, "chart")]
            await lab.adapter.send_multiple_images("channel-1", images)
            _assert_redirect_not_followed(
                lab, internal_hits=lab.metadata_gets, marker=_METADATA_MARKER
            )
