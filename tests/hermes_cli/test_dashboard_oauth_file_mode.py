"""Owner-only creation of dashboard OAuth credential files.

The dashboard Anthropic login persists the refresh token before the
credential-pool save runs. These tests require that file to be created
owner-only, in the same open that writes it, with the Hermes home already
owner-only. A later chmod does not count: the mode is sampled on the new
file descriptor before that open returns.

They also require the token file not to remain readable by other users
when the pool save raises and that error is swallowed.

The tests fail until that behavior is fixed.
"""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

ACCESS_TOKEN = "placeholder-access-token"
REFRESH_TOKEN = "placeholder-refresh-token"


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _is_oauth_credential_path(path: str) -> bool:
    name = os.path.basename(path)
    return name == ".anthropic_oauth.json" or name.startswith(".anthropic_oauth.json.")


def _is_claude_credential_path(path: str) -> bool:
    name = os.path.basename(path)
    return name in {".credentials.json", ".credentials.tmp"} or name.startswith(
        ".credentials.json."
    )


class _CreateSpy:
    """Record the mode of credential files at the moment they are created."""

    def __init__(self, predicate):
        self.predicate = predicate
        self.events: list[dict] = []
        self._real_io_open = io.open
        self._real_os_open = os.open

    def io_open(self, file, mode="r", *args, **kwargs):
        handle = self._real_io_open(file, mode, *args, **kwargs)
        text_mode = mode if isinstance(mode, str) else ""
        if any(flag in text_mode for flag in ("w", "a", "x")):
            self._record(file, handle.fileno())
        return handle

    def os_open(self, path, flags, mode=0o777, *args, **kwargs):
        fd = self._real_os_open(path, flags, mode, *args, **kwargs)
        if flags & os.O_CREAT:
            self._record(path, fd)
        return fd

    def _record(self, path, fd: int) -> None:
        try:
            text = os.fspath(path)
        except TypeError:
            return
        if not self.predicate(text):
            return
        file_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        parent = os.path.dirname(text)
        try:
            parent_mode = stat.S_IMODE(os.stat(parent).st_mode)
        except OSError:
            parent_mode = None
        self.events.append(
            {
                "path": text,
                "file_mode": file_mode,
                "parent_mode": parent_mode,
            }
        )


@pytest.fixture
def create_spy(monkeypatch):
    def install(predicate):
        spy = _CreateSpy(predicate)
        monkeypatch.setattr(io, "open", spy.io_open)
        monkeypatch.setattr(os, "open", spy.os_open)
        return spy

    return install


@pytest.fixture
def umask_022():
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def _shared_home() -> Path:
    """A Hermes home other local users can traverse, like a 0755 mkdir -p."""
    home = Path(tempfile.mkdtemp(prefix="hermes-oauth-mode-"))
    os.chmod(home, 0o755)
    return home


def _point_oauth_file(monkeypatch, home: Path) -> Path:
    import agent.anthropic_adapter as adapter

    oauth_path = home / ".anthropic_oauth.json"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(adapter, "_HERMES_OAUTH_FILE", oauth_path)
    return oauth_path


def _fake_token_response():
    payload = json.dumps(
        {
            "access_token": ACCESS_TOKEN,
            "refresh_token": REFRESH_TOKEN,
            "expires_in": 3600,
        }
    ).encode()

    class _Response:
        def read(self):
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(req, timeout=20):
        return _Response()

    return urlopen


def _submit_dashboard_login(monkeypatch):
    import urllib.request

    from hermes_cli import web_server

    monkeypatch.setattr(urllib.request, "urlopen", _fake_token_response())
    _sid, sess = web_server._new_oauth_session("anthropic", "pkce")
    sess["verifier"] = "placeholder-verifier"
    sess["state"] = "placeholder-verifier"
    return web_server._submit_anthropic_pkce(_sid, "placeholder-code#placeholder-verifier")


def _assert_created_owner_only(events: list[dict]) -> None:
    assert events, "credential file was written without an observed create"
    for event in events:
        assert event["file_mode"] & 0o077 == 0, (
            f"credential file created as {oct(event['file_mode'])}"
        )
        parent_mode = event["parent_mode"]
        assert parent_mode is not None and parent_mode & 0o077 == 0, (
            f"credential directory was {None if parent_mode is None else oct(parent_mode)} "
            "when the file was created"
        )


def _other_user_read(path: Path) -> str:
    """Return READ, DENIED, or UNAVAILABLE for a different local uid."""
    probe = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(path)!r})\n"
        "try:\n"
        "    p.read_text()\n"
        "except (PermissionError, FileNotFoundError):\n"
        "    sys.stdout.write('DENIED')\n"
        "else:\n"
        "    sys.stdout.write('READ')\n"
    )
    try:
        completed = subprocess.run(
            ["sudo", "-n", "-u", "nobody", sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "UNAVAILABLE"
    if completed.returncode != 0:
        return "UNAVAILABLE"
    return completed.stdout.strip() or "UNAVAILABLE"


def test_dashboard_login_creates_oauth_file_owner_only(
    monkeypatch, create_spy, umask_022
):
    """Successful Anthropic dashboard login must not publish the refresh token."""
    home = _shared_home()
    try:
        oauth_path = _point_oauth_file(monkeypatch, home)
        spy = create_spy(_is_oauth_credential_path)
        result = _submit_dashboard_login(monkeypatch)
        assert result["ok"] is True
        assert result["status"] == "approved"
        saved = json.loads(oauth_path.read_text(encoding="utf-8"))
        assert saved["refreshToken"] == REFRESH_TOKEN
        assert saved["accessToken"] == ACCESS_TOKEN
        _assert_created_owner_only(spy.events)
        assert _mode(oauth_path) & 0o077 == 0
        assert _mode(home) & 0o077 == 0
    finally:
        import shutil

        shutil.rmtree(home, ignore_errors=True)


def test_dashboard_login_keeps_oauth_file_private_when_pool_save_fails(
    monkeypatch, create_spy, umask_022
):
    """A swallowed pool-save error must not leave the refresh token readable."""
    import hermes_cli.auth as auth

    home = _shared_home()
    release = threading.Event()
    started = threading.Event()
    holder_error: list[BaseException] = []

    def _hold_auth_lock():
        try:
            with auth._auth_store_lock(timeout_seconds=5):
                started.set()
                release.wait(30)
        except BaseException as exc:  # pragma: no cover - surfaced below
            holder_error.append(exc)
            started.set()

    holder = threading.Thread(target=_hold_auth_lock, daemon=True)
    try:
        oauth_path = _point_oauth_file(monkeypatch, home)
        # Anthropic is already the active provider, so pool loading returns
        # before load_config() can lock the home directory down. The auth
        # file itself is owner-only; only the directory is left traversable,
        # matching a home created by mkdir without a mode.
        auth_path = home / "auth.json"
        auth_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "providers": {},
                    "active_provider": "anthropic",
                    "credential_pool": {},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        os.chmod(auth_path, stat.S_IRUSR | stat.S_IWUSR)
        os.chmod(home, 0o755)
        # The lock timeout is at least one second (max(1.0, timeout)).
        monkeypatch.setattr(auth._auth_store_lock.__wrapped__, "__defaults__", (0.2,))
        holder.start()
        assert started.wait(5), holder_error
        assert not holder_error
        os.chmod(home, 0o755)
        spy = create_spy(_is_oauth_credential_path)
        result = _submit_dashboard_login(monkeypatch)
        # The file write is kept when the pool insert fails; the login still
        # reports success. The token must already be owner-only.
        assert result["ok"] is True
        assert result["status"] == "approved"
        if oauth_path.exists():
            saved = json.loads(oauth_path.read_text(encoding="utf-8"))
            assert saved["refreshToken"] == REFRESH_TOKEN
        _assert_created_owner_only(spy.events)
        if oauth_path.exists():
            assert _mode(oauth_path) & 0o077 == 0
        assert not oauth_path.exists() or _mode(home) & 0o077 == 0
        other = _other_user_read(oauth_path)
        if other != "UNAVAILABLE":
            assert other == "DENIED"
    finally:
        release.set()
        holder.join(timeout=5)
        import shutil

        shutil.rmtree(home, ignore_errors=True)


def test_dashboard_http_login_creates_oauth_file_owner_only(
    monkeypatch, create_spy, umask_022
):
    """POST /api/providers/oauth/anthropic/submit is the operator entry point."""
    from starlette.testclient import TestClient

    import urllib.request

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    home = _shared_home()
    try:
        oauth_path = _point_oauth_file(monkeypatch, home)
        monkeypatch.setattr(urllib.request, "urlopen", _fake_token_response())
        spy = create_spy(_is_oauth_credential_path)
        client = TestClient(app)
        client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
        started = client.post("/api/providers/oauth/anthropic/start")
        assert started.status_code == 200, started.text
        session_id = started.json()["session_id"]
        submitted = client.post(
            "/api/providers/oauth/anthropic/submit",
            json={"session_id": session_id, "code": "placeholder-code"},
        )
        assert submitted.status_code == 200, submitted.text
        body = submitted.json()
        assert body["ok"] is True
        assert body["status"] == "approved"
        saved = json.loads(oauth_path.read_text(encoding="utf-8"))
        assert saved["refreshToken"] == REFRESH_TOKEN
        _assert_created_owner_only(spy.events)
        assert _mode(oauth_path) & 0o077 == 0
        assert _mode(home) & 0o077 == 0
    finally:
        import shutil

        shutil.rmtree(home, ignore_errors=True)


def test_claude_code_credential_rewrite_is_owner_only_at_create(
    monkeypatch, create_spy, umask_022, tmp_path
):
    """Refreshing Claude Code credentials uses the same create-then-chmod pattern."""
    home = tmp_path / "home"
    home.mkdir()
    os.chmod(home, 0o755)
    monkeypatch.setattr(Path, "home", lambda: home)
    spy = create_spy(_is_claude_credential_path)
    from agent.anthropic_adapter import _write_claude_code_credentials

    _write_claude_code_credentials(ACCESS_TOKEN, REFRESH_TOKEN, 1_700_000_000_000)
    cred_path = home / ".claude" / ".credentials.json"
    saved = json.loads(cred_path.read_text(encoding="utf-8"))
    assert saved["claudeAiOauth"]["refreshToken"] == REFRESH_TOKEN
    _assert_created_owner_only(spy.events)
    assert _mode(cred_path) & 0o077 == 0
    assert _mode(cred_path.parent) & 0o077 == 0
