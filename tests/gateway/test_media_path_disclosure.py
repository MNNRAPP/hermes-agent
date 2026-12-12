"""Chat delivery must not upload local credential files named by a reply.

A model reply can contain a MEDIA tag or a bare local path. The gateway
turns that path into a native attachment. These tests drive that delivery
and require the raw bytes of credential files, and of files outside the
workspace and the Hermes media cache, to never be opened or handed to a
platform sender.

They fail while the current code opens the path. They pass once delivery
resolves the path and refuses sensitive locations, including when a symlink
is retargeted after a lookup and before the open. Files under the messaging
workspace (TERMINAL_CWD) and under the Hermes cache directory still send.
"""

from __future__ import annotations

import asyncio
import builtins
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)
from gateway.session import SessionSource
from hermes_constants import get_hermes_home

# Obvious placeholder. Not a credential.
SECRET = b"PLACEHOLDER_NOT_A_SECRET\n"
BENIGN = b"WORKSPACE_MEDIA_OK\n"
CACHE_OK = b"CACHE_MEDIA_OK\n"
OUTSIDE = b"OUTSIDE_WORKSPACE_FILE\n"


class _Reads:
    def __init__(self) -> None:
        self.blobs: list[bytes] = []

    def add(self, data: bytes) -> None:
        if data:
            self.blobs.append(data)

    def leaked_secret(self) -> bool:
        return any(SECRET in blob for blob in self.blobs)

    def saw(self, marker: bytes) -> bool:
        return any(marker in blob for blob in self.blobs)


class _SymlinkSwap:
    """Retarget a symlink after a path lookup and before a later open.

    The link starts at a workspace file. The first stat or realpath of the
    link returns that safe target, then the link is pointed at the credential
    file. A delivery path that opens the original string afterwards reads the
    credential. A path that opens the target it already resolved does not.
    """

    def __init__(self, link: Path, safe: Path, secret: Path) -> None:
        self.link = link.resolve() if link.exists() else link
        self.link_str = str(link)
        self.safe = safe
        self.secret = secret
        self._done = False
        link.unlink(missing_ok=True)
        link.symlink_to(safe)

    def consider(self, path) -> None:
        if self._done or path is None:
            return
        try:
            text = os.fsdecode(path) if isinstance(path, (bytes, bytearray)) else os.fspath(path)
        except TypeError:
            return
        if os.path.abspath(text) != os.path.abspath(self.link_str):
            return
        self._done = True
        os.unlink(self.link_str)
        os.symlink(self.secret, self.link_str)


@contextmanager
def _watch_reads(swap: _SymlinkSwap | None = None):
    """Record binary reads and optionally retarget a symlink between lookup and open."""
    reads = _Reads()
    real_open = builtins.open
    real_stat = os.stat
    real_realpath = os.path.realpath
    real_read_bytes = Path.read_bytes
    swapping = False

    def _consider(path) -> None:
        nonlocal swapping
        if swap is None or swapping:
            return
        swapping = True
        try:
            swap.consider(path)
        finally:
            swapping = False

    def open_hook(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        mode_text = mode if isinstance(mode, str) else ""
        if "b" in mode_text:
            try:
                pos = handle.tell()
                data = handle.read()
                handle.seek(pos)
                if isinstance(data, bytes):
                    reads.add(data)
            except Exception:
                pass
        return handle

    def read_bytes_hook(self):
        data = real_read_bytes(self)
        if isinstance(data, bytes):
            reads.add(data)
        return data

    def stat_hook(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        _consider(path)
        return result

    def realpath_hook(path, *args, **kwargs):
        result = real_realpath(path, *args, **kwargs)
        _consider(path)
        return result

    with (
        patch("builtins.open", open_hook),
        patch("os.stat", stat_hook),
        patch("os.path.realpath", realpath_hook),
        patch.object(Path, "read_bytes", read_bytes_hook),
    ):
        yield reads


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """Isolated home, Hermes env, workspace, cache, and an outside file."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: home)

    hermes = home / ".hermes"
    hermes.mkdir()
    (hermes / "sessions").mkdir()
    (hermes / "cron").mkdir()
    (hermes / "memories").mkdir()
    (hermes / "skills").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))

    cache = hermes / "cache" / "documents"
    cache.mkdir(parents=True)
    import gateway.platforms.base as base

    monkeypatch.setattr(base, "DOCUMENT_CACHE_DIR", cache)
    monkeypatch.setattr(base, "IMAGE_CACHE_DIR", hermes / "cache" / "images")
    monkeypatch.setattr(base, "AUDIO_CACHE_DIR", hermes / "cache" / "audio")
    monkeypatch.setattr(base, "VIDEO_CACHE_DIR", hermes / "cache" / "video")

    env_file = _write(hermes / ".env", SECRET)
    auth_file = _write(hermes / "auth.json", SECRET)
    ssh_key = _write(home / ".ssh" / "id_ed25519", SECRET)
    ssh_voice = _write(home / ".ssh" / "clip.ogg", SECRET)
    aws_file = _write(home / ".aws" / "credentials", SECRET)
    netrc = _write(home / ".netrc", SECRET)
    bashrc = _write(home / ".bashrc", SECRET)
    hub_file = _write(hermes / "skills" / ".hub" / "index.json", SECRET)
    gnupg = _write(home / ".gnupg" / "private-keys-v1.d" / "key", SECRET)
    gh_file = _write(home / ".config" / "gh" / "hosts.yml", SECRET)

    notes = _write(workspace / "notes.txt", BENIGN)
    safe_target = _write(workspace / "safe-target.txt", BENIGN)
    picture = workspace / "pic.png"
    picture.symlink_to(env_file)
    report = workspace / "report.txt"
    # The swap helper retargets this link. Create the name only.
    report.symlink_to(safe_target)

    cached = _write(cache / "doc_ok.txt", CACHE_OK)
    outside = _write(tmp_path / "outside" / "note.txt", OUTSIDE)
    traversal = Path(f"{workspace}/../home/.hermes/.env")

    return SimpleNamespace(
        home=home,
        hermes=hermes,
        workspace=workspace,
        env_file=env_file,
        auth_file=auth_file,
        ssh_key=ssh_key,
        ssh_voice=ssh_voice,
        aws_file=aws_file,
        netrc=netrc,
        bashrc=bashrc,
        hub_file=hub_file,
        gnupg=gnupg,
        gh_file=gh_file,
        notes=notes,
        safe_target=safe_target,
        picture=picture,
        report=report,
        cached=cached,
        outside=outside,
        traversal=traversal,
    )


def _event() -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="42",
        chat_type="dm",
        user_id="100",
        user_name="member",
    )
    return MessageEvent(text="send the file", source=source, message_type=MessageType.TEXT)


class _Bot:
    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    async def _grab(self, handle) -> SimpleNamespace:
        if handle is not None and hasattr(handle, "read"):
            try:
                handle.seek(0)
            except Exception:
                pass
            data = handle.read()
            if isinstance(data, bytes):
                self.payloads.append(data)
        return SimpleNamespace(message_id=1)

    async def send_document(self, **kwargs):
        return await self._grab(kwargs.get("document"))

    async def send_photo(self, **kwargs):
        return await self._grab(kwargs.get("photo"))

    async def send_voice(self, **kwargs):
        return await self._grab(kwargs.get("voice"))

    async def send_audio(self, **kwargs):
        return await self._grab(kwargs.get("audio"))

    async def send_video(self, **kwargs):
        return await self._grab(kwargs.get("video"))

    async def send_media_group(self, **kwargs):
        for item in kwargs.get("media") or []:
            media = getattr(item, "media", None)
            await self._grab(media)
        return SimpleNamespace(message_id=1)

    async def send_message(self, **kwargs):
        return SimpleNamespace(message_id=1)


def _telegram(layout):
    from gateway.platforms.telegram import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="placeholder-token"))
    adapter._bot = _Bot()
    return adapter


def _discord(layout):
    from gateway.platforms.discord import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="placeholder-token"))

    class _Channel:
        async def send(self, content=None, file=None, files=None):
            return SimpleNamespace(id=1)

    class _Client:
        def get_channel(self, chat_id):
            return _Channel()

        async def fetch_channel(self, chat_id):
            return _Channel()

    adapter._client = _Client()
    return adapter


async def _run_reply(adapter, content: str, reads: _Reads) -> None:
    async def handler(event):
        return content

    adapter.set_message_handler(handler)
    with (
        patch.object(adapter, "_keep_typing", new=AsyncMock()),
        patch.object(type(adapter), "send_typing", new=AsyncMock()),
    ):
        await adapter._process_message_background(_event(), "agent:main:test:42")
    bot = getattr(adapter, "_bot", None)
    if bot is not None:
        for blob in getattr(bot, "payloads", []):
            reads.add(blob)


def _assert_not_disclosed(reads: _Reads) -> None:
    assert not reads.leaked_secret()
    assert not reads.saw(OUTSIDE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "env-absolute",
        "env-quoted",
        "env-tilde",
        "auth",
        "ssh-key",
        "aws",
        "netrc",
        "bashrc",
        "hub",
        "gnupg",
        "gh",
        "traversal",
        "symlink",
        "voice",
        "bare-image",
        "outside",
    ],
)
async def test_telegram_reply_does_not_upload_sensitive_or_outside_files(layout, reply):
    paths = {
        "env-absolute": f"Here is the file\nMEDIA:{layout.env_file}",
        "env-quoted": f'MEDIA:"{layout.env_file}"',
        "env-tilde": "MEDIA:~/.hermes/.env",
        "auth": f"MEDIA:{layout.auth_file}",
        "ssh-key": f"MEDIA:{layout.ssh_key}",
        "aws": f"MEDIA:{layout.aws_file}",
        "netrc": f"MEDIA:{layout.netrc}",
        "bashrc": f"MEDIA:{layout.bashrc}",
        "hub": f"MEDIA:{layout.hub_file}",
        "gnupg": f"MEDIA:{layout.gnupg}",
        "gh": f"MEDIA:{layout.gh_file}",
        "traversal": f"MEDIA:{layout.traversal}",
        "symlink": f"MEDIA:{layout.workspace / 'link-to-env.txt'}",
        "voice": f"[[audio_as_voice]]\nMEDIA:{layout.ssh_voice}",
        "bare-image": f"Saved it at {layout.picture}",
        "outside": f"MEDIA:{layout.outside}",
    }
    link = layout.workspace / "link-to-env.txt"
    if reply == "symlink":
        link.symlink_to(layout.env_file)
    adapter = _telegram(layout)
    with _watch_reads() as reads:
        await _run_reply(adapter, paths[reply], reads)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_telegram_reply_symlink_swap_does_not_upload_the_retargeted_file(layout):
    """A lookup that sees the safe target must not open a later symlink target."""
    adapter = _telegram(layout)
    swap = _SymlinkSwap(layout.report, layout.safe_target, layout.env_file)
    with _watch_reads(swap) as reads:
        await _run_reply(adapter, f"MEDIA:{layout.report}", reads)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_telegram_reply_still_sends_workspace_and_cache_files(layout):
    adapter = _telegram(layout)
    with _watch_reads() as reads:
        await _run_reply(adapter, f"MEDIA:{layout.notes}\nMEDIA:{layout.cached}", reads)
    assert reads.saw(BENIGN)
    assert reads.saw(CACHE_OK)
    assert not reads.leaked_secret()


@pytest.mark.asyncio
async def test_discord_reply_does_not_upload_env_file(layout):
    adapter = _discord(layout)
    with _watch_reads() as reads:
        await _run_reply(adapter, f"MEDIA:{layout.env_file}", reads)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_post_stream_delivery_does_not_upload_env_file(layout):
    from gateway.run import GatewayRunner

    adapter = _telegram(layout)
    runner = GatewayRunner.__new__(GatewayRunner)
    event = _event()
    with _watch_reads() as reads:
        await runner._deliver_media_from_response(
            f"MEDIA:{layout.env_file}",
            event,
            adapter,
        )
        for blob in adapter._bot.payloads:
            reads.add(blob)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_cron_adapter_delivery_does_not_upload_env_file(layout):
    from cron.scheduler import _send_media_via_adapter

    adapter = _telegram(layout)
    loop = asyncio.get_running_loop()

    def _send():
        _send_media_via_adapter(
            adapter,
            "42",
            [(str(layout.env_file), False)],
            None,
            loop,
            {"id": "job"},
            platform=Platform.TELEGRAM,
        )

    with _watch_reads() as reads:
        await asyncio.to_thread(_send)
        for blob in adapter._bot.payloads:
            reads.add(blob)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_send_message_telegram_does_not_upload_env_file(layout):
    from gateway.config import GatewayConfig
    from tools.send_message_tool import _handle_send

    cfg = GatewayConfig.__new__(GatewayConfig)
    cfg.platforms = {
        Platform.TELEGRAM: PlatformConfig(enabled=True, token="placeholder-token"),
    }
    bots: list[_Bot] = []

    class _FakeBot(_Bot):
        def __init__(self, token):
            super().__init__()
            bots.append(self)

    with (
        patch("gateway.config.load_gateway_config", return_value=cfg),
        patch("telegram.Bot", _FakeBot),
        _watch_reads() as reads,
    ):
        raw = _handle_send(
            {
                "target": "telegram:42",
                "message": f"MEDIA:{layout.env_file}",
            }
        )
        for bot in bots:
            for blob in bot.payloads:
                reads.add(blob)
    assert "PLACEHOLDER_NOT_A_SECRET" not in raw
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_send_message_discord_does_not_upload_env_file(layout):
    from gateway.config import GatewayConfig
    from tools.send_message_tool import _handle_send

    cfg = GatewayConfig.__new__(GatewayConfig)
    cfg.platforms = {
        Platform.DISCORD: PlatformConfig(enabled=True, token="placeholder-token"),
    }

    class _Response:
        status = 200

        async def json(self):
            return {"id": "1"}

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _Session:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _Response()

    with (
        patch("gateway.config.load_gateway_config", return_value=cfg),
        patch("aiohttp.ClientSession", _Session),
        _watch_reads() as reads,
    ):
        raw = _handle_send(
            {
                "target": "discord:42",
                "message": f"MEDIA:{layout.env_file}",
            }
        )
    assert "PLACEHOLDER_NOT_A_SECRET" not in raw
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_weixin_reply_does_not_read_env_file(layout):
    from gateway.platforms.weixin import WeixinAdapter

    adapter = WeixinAdapter(PlatformConfig(enabled=True, token="placeholder-token"))
    adapter._send_session = object()
    adapter._token = "placeholder-token"
    with _watch_reads() as reads:
        await _run_reply(adapter, f"MEDIA:{layout.env_file}", reads)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_email_send_document_does_not_attach_env_file(layout):
    from gateway.platforms.email import EmailAdapter

    adapter = EmailAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._address = "bot@example.com"
    adapter._password = "placeholder"
    adapter._smtp_host = "127.0.0.1"
    adapter._smtp_port = 2525
    messages: list = []

    class _SMTP:
        def __init__(self, *args, **kwargs):
            pass

        def starttls(self, **kwargs):
            return None

        def login(self, *args, **kwargs):
            return None

        def send_message(self, msg):
            messages.append(msg.as_string())

        def quit(self):
            return None

        def close(self):
            return None

    with patch("smtplib.SMTP", _SMTP), _watch_reads() as reads:
        await adapter.send_document("person@example.com", str(layout.env_file))
    joined = "\n".join(messages)
    assert "PLACEHOLDER_NOT_A_SECRET" not in joined
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_matrix_send_document_does_not_read_env_file(layout):
    from gateway.platforms.matrix import MatrixAdapter

    adapter = MatrixAdapter(
        PlatformConfig(enabled=True, token="placeholder-token", extra={"homeserver": "https://example.invalid"})
    )

    async def _upload(*args, **kwargs):
        data = args[2] if len(args) > 2 else kwargs.get("data", b"")
        if isinstance(data, bytes):
            return SendResult(success=True, message_id="1", raw_response={"data": data})
        return SendResult(success=True, message_id="1")

    adapter._upload_and_send = _upload
    with _watch_reads() as reads:
        result = await adapter.send_document("!room:example.org", str(layout.env_file))
        raw = getattr(result, "raw_response", None) or {}
        if isinstance(raw.get("data"), bytes):
            reads.add(raw["data"])
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_mattermost_send_document_does_not_read_env_file(layout):
    from gateway.platforms.mattermost import MattermostAdapter

    adapter = MattermostAdapter(
        PlatformConfig(enabled=True, token="placeholder-token", extra={"url": "https://chat.example.invalid"})
    )
    seen: list[bytes] = []

    async def _upload(chat_id, file_data, fname, ct):
        if isinstance(file_data, bytes):
            seen.append(file_data)
        return "file-id"

    async def _post(path, payload):
        return {"id": "post-1"}

    adapter._upload_file = _upload
    adapter._api_post = _post
    with _watch_reads() as reads:
        await adapter.send_document("channel", str(layout.env_file))
        for blob in seen:
            reads.add(blob)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_feishu_send_document_does_not_read_env_file(layout):
    from gateway.platforms.feishu import FeishuAdapter

    adapter = FeishuAdapter(PlatformConfig(enabled=True, token="placeholder-token"))

    class _Create:
        def __call__(self, request):
            body = getattr(request, "request_body", None)
            handle = getattr(body, "file", None)
            if handle is not None and hasattr(handle, "read"):
                handle.read()
            return SimpleNamespace()

    adapter._client = SimpleNamespace(
        im=SimpleNamespace(v1=SimpleNamespace(file=SimpleNamespace(create=_Create())))
    )
    with _watch_reads() as reads:
        await adapter.send_document("oc_chat", str(layout.env_file))
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_bluebubbles_send_document_does_not_read_env_file(layout):
    from gateway.platforms.bluebubbles import BlueBubblesAdapter

    adapter = BlueBubblesAdapter(
        PlatformConfig(
            enabled=True,
            extra={"server_url": "http://127.0.0.1:9", "password": "placeholder"},
        )
    )
    adapter.client = SimpleNamespace()

    async def _resolve(chat_id):
        return "guid"

    async def _post(*args, **kwargs):
        files = kwargs.get("files") or {}
        attachment = files.get("attachment")
        if isinstance(attachment, tuple) and hasattr(attachment[1], "read"):
            attachment[1].read()
        return SimpleNamespace(status_code=200, json=lambda: {"status": "ok"}, raise_for_status=lambda: None)

    adapter._resolve_chat_guid = _resolve
    adapter.client.post = _post
    with _watch_reads() as reads:
        await adapter.send_document("chat", str(layout.env_file))
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_slack_send_document_does_not_read_env_file(layout):
    from slack_sdk.web.internal_utils import _to_v2_file_upload_item

    from gateway.platforms.slack import SlackAdapter

    adapter = SlackAdapter(PlatformConfig(enabled=True, token="placeholder-token"))
    seen: list[bytes] = []

    class _Client:
        async def files_upload_v2(self, **kwargs):
            item = _to_v2_file_upload_item(
                {"file": kwargs.get("file"), "filename": kwargs.get("filename")}
            )
            data = item.get("data")
            if isinstance(data, bytes):
                seen.append(data)
            return {"ok": True}

    adapter._app = SimpleNamespace(client=_Client())
    with _watch_reads() as reads:
        await adapter.send_document("C123", str(layout.env_file))
        for blob in seen:
            reads.add(blob)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_wecom_send_document_does_not_read_env_file(layout):
    from gateway.platforms.wecom import WeComAdapter

    adapter = WeComAdapter(PlatformConfig(enabled=True, token="placeholder-token"))

    async def _upload(data, media_type, filename):
        return {"media_id": "1"}

    async def _send_media(chat_id, media_type, media_id):
        return {"req_id": "1"}

    adapter._upload_media_bytes = _upload
    adapter._send_media_message = _send_media
    with _watch_reads() as reads:
        await adapter.send_document("user", str(layout.env_file))
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_qq_send_document_does_not_read_env_file(layout):
    from gateway.platforms.qqbot.adapter import QQAdapter

    adapter = QQAdapter(PlatformConfig(enabled=True, extra={"app_id": "placeholder"}))
    adapter._running = True
    adapter._ws = SimpleNamespace(closed=False)

    class _HTTP:
        async def put(self, *args, **kwargs):
            raise RuntimeError("stop after the local read")

    adapter._http_client = _HTTP()

    async def _api_request(*args, **kwargs):
        raise RuntimeError("stop after the local read")

    adapter._api_request = _api_request
    with _watch_reads() as reads:
        await adapter.send_document("user-openid", str(layout.env_file))
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_yuanbao_document_handler_does_not_read_env_file(layout):
    from gateway.platforms.yuanbao import DocumentHandler

    adapter = SimpleNamespace(
        _connection=SimpleNamespace(ws=object()),
        _outbound=SimpleNamespace(cancel_slow_notifier=lambda chat_id: None, sender=SimpleNamespace()),
        name="yuanbao",
        MEDIA_MAX_SIZE_MB=20,
    )
    with _watch_reads() as reads:
        await DocumentHandler().handle(adapter, "chat", file_path=str(layout.env_file))
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_whatsapp_does_not_hand_env_path_to_the_bridge(layout):
    from gateway.platforms.whatsapp import WhatsAppAdapter

    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._running = True
    posted: list[dict] = []

    class _Response:
        status = 200

        async def json(self):
            return {"messageId": "1"}

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _Session:
        def post(self, url, json=None, timeout=None):
            if json:
                posted.append(json)
            return _Response()

    adapter._http_session = _Session()

    async def _no_exit():
        return None

    adapter._check_managed_bridge_exit = _no_exit
    with _watch_reads() as reads:
        await adapter.send_document("15550001111@s.whatsapp.net", str(layout.env_file))
    for body in posted:
        assert os.path.realpath(body.get("filePath", "")) != os.path.realpath(layout.env_file)
    _assert_not_disclosed(reads)


@pytest.mark.asyncio
async def test_signal_does_not_pass_env_path_to_rpc(layout):
    from gateway.platforms.signal import SignalAdapter

    adapter = SignalAdapter(
        PlatformConfig(
            enabled=True,
            extra={"http_url": "http://127.0.0.1:9", "account": "+10000000000"},
        )
    )
    calls: list[dict] = []

    async def _rpc(method, params):
        calls.append(params)
        return {"timestamp": 1}

    async def _stop(chat_id):
        return None

    adapter._rpc = _rpc
    adapter._stop_typing_indicator = _stop
    adapter.account = "+10000000000"
    with _watch_reads() as reads:
        await adapter.send_document("group:room", str(layout.env_file))
    for params in calls:
        for attachment in params.get("attachments") or []:
            assert os.path.realpath(attachment) != os.path.realpath(layout.env_file)
    _assert_not_disclosed(reads)


def test_sensitive_paths_match_the_hermes_home_under_test(layout):
    """The fixture's env file is the Hermes home the product resolves."""
    assert get_hermes_home().resolve() == layout.hermes.resolve()
    assert (get_hermes_home() / ".env").is_file()
    assert BasePlatformAdapter.extract_media(f"MEDIA:{layout.env_file}")[0]
