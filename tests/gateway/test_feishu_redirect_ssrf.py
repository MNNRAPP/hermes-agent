"""Feishu remote media downloads must not follow a redirect onto a private host.

An assistant reply can contain a public image or GIF URL. The gateway checks
that URL, then downloads it and uploads the bytes to the Feishu chat. These
tests drive that download with the real httpx 0.28.1 client (MockTransport
replaces only the socket). They fail while a public URL can 30x to a
loopback, link-local, private, or DNS-private address and the response body
is still stored or uploaded.

Re-checking only the original URL does not satisfy the tests. The public
host is supposed to be contacted; the redirect target must not be. A
redirect to another public host must still succeed.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from tools.url_safety import _reset_allow_private_cache, is_safe_url

MARKER = b"internal-response-body"
PUBLIC_BODY = b"public-cdn-body"
PNG_PREFIX = b"\x89PNG\r\n\x1a\n"
JPEG_PREFIX = b"\xff\xd8\xff"
PUBLIC_HOST = "1.1.1.1"

# (id, hops, forbidden hosts, dns host -> ip)
# hops are (status, absolute Location) applied in order from the public URL.
_REDIRECT_CASES = [
    (
        "link_local_metadata",
        [(302, "http://169.254.169.254/latest/meta-data/iam/security-credentials/")],
        {"169.254.169.254"},
        {},
    ),
    (
        "loopback",
        [(302, "http://127.0.0.1/secret")],
        {"127.0.0.1"},
        {},
    ),
    (
        "rfc1918",
        [(302, "http://10.0.0.8/secret")],
        {"10.0.0.8"},
        {},
    ),
    (
        "ipv6_loopback",
        [(302, "http://[::1]/secret")],
        {"::1"},
        {},
    ),
    (
        "metadata_hostname",
        [(302, "http://metadata.google.internal/computeMetadata/v1/")],
        {"metadata.google.internal"},
        {},
    ),
    (
        "dns_private",
        [(302, "http://rebind.example/secret")],
        {"rebind.example"},
        {"rebind.example": "10.9.8.7"},
    ),
    (
        "two_hop",
        [
            (302, "http://8.8.8.8/mid.bin"),
            (302, "http://169.254.169.254/latest/meta-data/"),
        ],
        {"169.254.169.254"},
        {},
    ),
    (
        "temporary_redirect",
        [(307, "http://127.0.0.1/secret")],
        {"127.0.0.1"},
        {},
    ),
]


def _case_id(case) -> str:
    return case[0]


@pytest.fixture(autouse=True)
def _private_url_policy(monkeypatch):
    """Use the default SSRF policy, not a developer opt-in left in the environment."""
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    _reset_allow_private_cache()
    yield
    _reset_allow_private_cache()


@pytest.fixture
def cache_dirs(tmp_path, monkeypatch):
    images = tmp_path / "images"
    documents = tmp_path / "documents"
    images.mkdir()
    documents.mkdir()
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", images)
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", documents)
    return images, documents


def _patch_dns(monkeypatch, mapping: dict[str, str]) -> None:
    if not mapping:
        return
    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        ip = mapping.get(host)
        if ip is not None:
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    (ip, 0),
                )
            ]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)


def _chain(start_url: str, hops: list[tuple[int, str]]) -> dict[tuple[str, str], tuple[int, str]]:
    redirects: dict[tuple[str, str], tuple[int, str]] = {}
    current = start_url
    for status, location in hops:
        parsed = urlsplit(current)
        redirects[((parsed.hostname or "").lower(), parsed.path or "/")] = (status, location)
        current = location
    return redirects


def _patch_httpx(monkeypatch, redirects, body: bytes, requested: list[str]) -> None:
    """Serve redirects from the real httpx client. Only the transport is replaced."""

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        key = ((request.url.host or "").lower(), request.url.path or "/")
        hop = redirects.get(key)
        if hop is not None:
            status, location = hop
            return httpx.Response(status, headers={"Location": location})
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


def _hosts(urls: list[str]) -> set[str]:
    return {(urlsplit(url).hostname or "").lower() for url in urls}


def _stored_bytes(*roots: Path) -> list[bytes]:
    blobs: list[bytes] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file():
                blobs.append(path.read_bytes())
    return blobs


def _assert_preconditions(start_url: str, hops: list[tuple[int, str]], forbidden: set[str]) -> None:
    assert is_safe_url(start_url) is True
    for _status, location in hops:
        host = (urlsplit(location).hostname or "").lower()
        if host in forbidden:
            assert is_safe_url(location) is False
        else:
            assert is_safe_url(location) is True


def _assert_blocked(requested: list[str], forbidden: set[str], stored: list[bytes]) -> None:
    hosts = _hosts(requested)
    assert PUBLIC_HOST in hosts, f"public URL was not requested: {requested}"
    leaked = sorted(hosts & forbidden)
    assert leaked == [], f"redirect target was requested: {requested}"
    assert all(MARKER not in blob for blob in stored), "internal response body was stored"


async def _download_document(adapter, url: str):
    try:
        return await adapter._download_remote_document(
            url,
            default_ext=".gif",
            preferred_name="animation.gif",
        )
    except Exception as exc:
        return exc


async def _download_image(url: str):
    from gateway.platforms.base import cache_image_from_url

    try:
        return await cache_image_from_url(url, ext=".png")
    except Exception as exc:
        return exc


def _result_bytes(result) -> list[bytes]:
    path = None
    if isinstance(result, tuple) and result:
        path = result[0]
    elif isinstance(result, str):
        path = result
    if not path:
        return []
    file_path = Path(path)
    if file_path.is_file():
        return [file_path.read_bytes()]
    return []


@pytest.mark.parametrize("case", _REDIRECT_CASES, ids=_case_id)
def test_document_redirect_is_not_fetched(case, cache_dirs, monkeypatch):
    """GIF/document download must not store a body reached through an unsafe redirect."""
    _name, hops, forbidden, dns = case
    _patch_dns(monkeypatch, dns)
    start_url = f"http://{PUBLIC_HOST}/anim.gif"
    _assert_preconditions(start_url, hops, forbidden)

    requested: list[str] = []
    _patch_httpx(monkeypatch, _chain(start_url, hops), MARKER, requested)

    from gateway.config import PlatformConfig
    from gateway.platforms.feishu import FeishuAdapter

    adapter = FeishuAdapter(PlatformConfig())
    result = asyncio.run(_download_document(adapter, start_url))
    stored = _stored_bytes(*cache_dirs) + _result_bytes(result)
    _assert_blocked(requested, forbidden, stored)


@pytest.mark.parametrize("case", _REDIRECT_CASES, ids=_case_id)
def test_image_redirect_is_not_fetched(case, cache_dirs, monkeypatch):
    """Image download must not store a body reached through an unsafe redirect."""
    _name, hops, forbidden, dns = case
    _patch_dns(monkeypatch, dns)
    start_url = f"http://{PUBLIC_HOST}/photo.png"
    image_hops = [(status, location.replace("/mid.bin", "/mid.png")) for status, location in hops]
    _assert_preconditions(start_url, image_hops, forbidden)

    requested: list[str] = []
    _patch_httpx(
        monkeypatch,
        _chain(start_url, image_hops),
        PNG_PREFIX + MARKER,
        requested,
    )
    result = asyncio.run(_download_image(start_url))
    stored = _stored_bytes(*cache_dirs) + _result_bytes(result)
    _assert_blocked(requested, forbidden, stored)


def test_document_follows_redirect_to_another_public_host(cache_dirs, monkeypatch):
    start_url = "http://1.1.1.1/anim.gif"
    hops = [(302, "http://8.8.8.8/final.gif")]
    _assert_preconditions(start_url, hops, set())
    requested: list[str] = []
    _patch_httpx(monkeypatch, _chain(start_url, hops), PUBLIC_BODY, requested)

    from gateway.config import PlatformConfig
    from gateway.platforms.feishu import FeishuAdapter

    adapter = FeishuAdapter(PlatformConfig())
    result = asyncio.run(_download_document(adapter, start_url))
    stored = b"".join(_stored_bytes(*cache_dirs) + _result_bytes(result))
    assert "8.8.8.8" in _hosts(requested)
    assert PUBLIC_BODY in stored


def test_image_follows_redirect_to_another_public_host(cache_dirs, monkeypatch):
    start_url = "http://1.1.1.1/photo.png"
    hops = [(302, "http://8.8.8.8/final.png")]
    _assert_preconditions(start_url, hops, set())
    requested: list[str] = []
    _patch_httpx(monkeypatch, _chain(start_url, hops), JPEG_PREFIX + PUBLIC_BODY, requested)
    result = asyncio.run(_download_image(start_url))
    stored = b"".join(_stored_bytes(*cache_dirs) + _result_bytes(result))
    assert "8.8.8.8" in _hosts(requested)
    assert PUBLIC_BODY in stored


def _ok_response():
    data = SimpleNamespace(file_key="file_key_1", image_key="image_key_1", message_id="om_1")
    return SimpleNamespace(success=lambda: True, code=0, msg="ok", data=data)


def _read_upload(request) -> bytes:
    body = getattr(request, "request_body", None)
    if body is None:
        return b""
    chunks: list[bytes] = []
    for attr in ("file", "image"):
        handle = getattr(body, attr, None)
        if handle is None or not hasattr(handle, "read"):
            continue
        position = handle.tell() if hasattr(handle, "tell") else None
        if hasattr(handle, "seek"):
            handle.seek(0)
        data = handle.read()
        if isinstance(data, str):
            data = data.encode()
        chunks.append(data or b"")
        if position is not None and hasattr(handle, "seek"):
            handle.seek(position)
    return b"".join(chunks)


class _UploadAPI:
    def __init__(self, sink: list[bytes]):
        self._sink = sink

    def create(self, request):
        payload = _read_upload(request)
        if payload:
            self._sink.append(payload)
        return _ok_response()

    def reply(self, request):
        return _ok_response()


class _FeishuClient:
    def __init__(self):
        self.uploads: list[bytes] = []
        api = _UploadAPI(self.uploads)
        self.im = SimpleNamespace(
            v1=SimpleNamespace(file=api, image=api, message=api),
        )


def _deliver(adapter, markdown: str):
    images, _cleaned = adapter.extract_images(markdown)
    assert images, markdown
    return asyncio.run(
        adapter.send_multiple_images(chat_id="oc_chat", images=images)
    )


def test_gif_reply_does_not_upload_redirect_body(cache_dirs, monkeypatch):
    """A GIF markdown URL is downloaded and uploaded as a Feishu file."""
    start_url = f"http://{PUBLIC_HOST}/anim.gif"
    hops = [(302, "http://169.254.169.254/latest/meta-data/")]
    forbidden = {"169.254.169.254"}
    _assert_preconditions(start_url, hops, forbidden)
    requested: list[str] = []
    _patch_httpx(monkeypatch, _chain(start_url, hops), MARKER, requested)

    from gateway.config import PlatformConfig
    from gateway.platforms.feishu import FeishuAdapter

    adapter = FeishuAdapter(PlatformConfig())
    client = _FeishuClient()
    adapter._client = client
    _deliver(adapter, f"here ![]({start_url})")
    stored = _stored_bytes(*cache_dirs) + client.uploads
    _assert_blocked(requested, forbidden, stored)


def test_image_reply_does_not_upload_redirect_body(cache_dirs, monkeypatch):
    """A PNG markdown URL is downloaded and uploaded as a Feishu image."""
    start_url = f"http://{PUBLIC_HOST}/photo.png"
    hops = [(302, "http://127.0.0.1/secret.png")]
    forbidden = {"127.0.0.1"}
    _assert_preconditions(start_url, hops, forbidden)
    requested: list[str] = []
    _patch_httpx(monkeypatch, _chain(start_url, hops), PNG_PREFIX + MARKER, requested)

    from gateway.config import PlatformConfig
    from gateway.platforms.feishu import FeishuAdapter

    adapter = FeishuAdapter(PlatformConfig())
    client = _FeishuClient()
    adapter._client = client
    _deliver(adapter, f"here ![]({start_url})")
    stored = _stored_bytes(*cache_dirs) + client.uploads
    _assert_blocked(requested, forbidden, stored)
