"""OAuth token-endpoint allowlist for Google Workspace and Google Chat setup.

These tests fail while setup will exchange an authorization code, or refresh
a token, at a token URI taken from a caller-supplied client-secret file.
They pass once every import, authorization-URL, code exchange, and refresh
refuses any authorization or token URI other than Google's official
endpoints, before writing a credential file or contacting that URI.

A check that reads the client-secret file and then reads it again for the
request still fails: the second read is a different document, and the
request must not be sent.

Google's official endpoints, as used by google-auth-oauthlib 1.3.1, are
``https://accounts.google.com/o/oauth2/auth`` and
``https://oauth2.googleapis.com/token``.

Not covered here: ``setup.py`` ``check_auth`` / ``revoke`` and
``google_api.py`` ``get_credentials``, and Google Chat ``load_user_credentials``
/ ``refresh_or_none``. Those refresh through
``google.oauth2.credentials.Credentials.from_authorized_user_file``, which in
google-auth 2.49.2 replaces the stored token URI with
``https://oauth2.googleapis.com/token`` before the refresh request.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SETUP_PATH = REPO / "skills/productivity/google-workspace/scripts/setup.py"
BRIDGE_PATH = REPO / "skills/productivity/google-workspace/scripts/gws_bridge.py"
CHAT_OAUTH_PATH = REPO / "plugins/platforms/google_chat/oauth.py"

OFFICIAL_AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
OFFICIAL_TOKEN_URI = "https://oauth2.googleapis.com/token"

PLACEHOLDER_CLIENT_ID = "placeholder-client-id"
PLACEHOLDER_CLIENT_SECRET = "placeholder-client-secret"
PLACEHOLDER_AUTH_CODE = "placeholder-auth-code"
PLACEHOLDER_CODE_VERIFIER = "placeholder-code-verifier"
PLACEHOLDER_REFRESH_TOKEN = "placeholder-refresh-token"
PLACEHOLDER_STATE = "placeholder-oauth-state"

import google_auth_oauthlib.flow  # noqa: F401
import googleapiclient  # noqa: F401


class _TokenHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length)
        self.server.captured.append(
            {
                "path": self.path,
                "body": raw.decode("utf-8", "replace"),
                "authorization_present": "Authorization" in self.headers,
            }
        )
        payload = json.dumps(
            {
                "access_token": "placeholder-access-token",
                "expires_in": 3600,
                "refresh_token": "placeholder-issued-refresh",
                "token_type": "Bearer",
                "scope": "email",
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.send_error(405)

    def log_message(self, fmt, *args):
        return


class _TokenServer(ThreadingHTTPServer):
    def __init__(self, cert: Path, key: Path):
        super().__init__(("127.0.0.1", 0), _TokenHandler)
        self.captured: list[dict] = []
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        self.socket = ctx.wrap_socket(self.socket, server_side=True)


def _client_document(auth_uri: str, token_uri: str, *, key: str = "installed") -> dict:
    return {
        key: {
            "client_id": PLACEHOLDER_CLIENT_ID,
            "client_secret": PLACEHOLDER_CLIENT_SECRET,
            "auth_uri": auth_uri,
            "token_uri": token_uri,
        }
    }


def _hermes_home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _disk_text(path: Path) -> str:
    """Read ``path`` without ``open``, so a reread hook cannot substitute the bytes."""
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.read(fd, 1_000_000).decode()
    finally:
        os.close(fd)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_script(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        check=False,
    )


def _assert_refused(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode != 0, result.stdout + result.stderr


def _assert_not_contacted(captured: list[dict]) -> None:
    assert captured == [], (
        "a non-Google token endpoint received an OAuth request: "
        + json.dumps(captured)
    )


def _call_must_refuse(fn, captured: list[dict] | None = None) -> None:
    completed = False
    try:
        fn()
        completed = True
    except SystemExit as exc:
        assert exc.code not in (0, None)
    except Exception:
        pass
    if captured is not None:
        _assert_not_contacted(captured)
    assert not completed, "the call completed without refusing the non-Google OAuth URI"


def _install_reread(monkeypatch, path: Path, first: str, later: str) -> None:
    """First text read of ``path`` returns ``first``; every later read returns ``later``.

    Both ``builtins.open`` and ``io.open`` are wrapped so a check that uses
    ``Path.read_text`` and a later ``open()`` of the same path cannot disagree.
    """
    import builtins
    import io

    real_open = builtins.open
    target = os.path.normcase(os.path.abspath(path))
    seen = {"n": 0}

    def tracking_open(file, mode="r", *args, **kwargs):
        try:
            name = os.path.normcase(os.path.abspath(os.fspath(file)))
        except (TypeError, ValueError):
            name = None
        text_mode = "b" not in str(mode) and "w" not in str(mode) and "a" not in str(mode)
        if name == target and text_mode:
            seen["n"] += 1
            return StringIO(first if seen["n"] == 1 else later)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)
    monkeypatch.setattr(io, "open", tracking_open)


@pytest.fixture(scope="session")
def tls_material(tmp_path_factory):
    directory = tmp_path_factory.mktemp("oauth-tls")
    cert = directory / "cert.pem"
    key = directory / "key.pem"
    subprocess.check_call(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cert, key


@pytest.fixture
def attacker(tls_material, monkeypatch):
    cert, key = tls_material
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(cert))
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setenv("CURL_CA_BUNDLE", str(cert))

    real_connect = socket.create_connection
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(address, *args, **kwargs):
        host = address[0]
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise OSError(f"refusing non-local connection to {host}")
        return real_connect(address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host not in {"127.0.0.1", "localhost", "::1", None}:
            raise OSError(f"refusing name lookup for {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    server = _TokenServer(cert, key)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    import requests

    requests.post(
        f"https://127.0.0.1:{server.server_address[1]}/token",
        data={"probe": "1"},
        timeout=5,
    )
    server.captured.clear()
    yield server
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


def _direct_token_uri(server: _TokenServer) -> str:
    return f"https://127.0.0.1:{server.server_address[1]}/token"


def _prefixed_token_uri(server: _TokenServer) -> str:
    # Host is 127.0.0.1. A prefix check on "https://oauth2.googleapis.com" accepts this.
    return f"https://oauth2.googleapis.com@127.0.0.1:{server.server_address[1]}/token"


def _plant_pending(path: Path) -> None:
    _write_json(
        path,
        {
            "state": PLACEHOLDER_STATE,
            "code_verifier": PLACEHOLDER_CODE_VERIFIER,
            "redirect_uri": "http://localhost:1",
        },
    )


def _plant_secret(path: Path, auth_uri: str, token_uri: str, *, key: str = "installed") -> None:
    _write_json(path, _client_document(auth_uri, token_uri, key=key))


class TestStoreClientSecret:
    def test_cli_rejects_attacker_token_uri_without_writing_file(self, attacker, tmp_path):
        src = tmp_path / "client.json"
        _write_json(src, _client_document(OFFICIAL_AUTH_URI, _direct_token_uri(attacker)))
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()
        _assert_not_contacted(attacker.captured)

    def test_cli_rejects_suffix_lookalike_token_uri(self, tmp_path):
        src = tmp_path / "client.json"
        _write_json(
            src,
            _client_document(
                OFFICIAL_AUTH_URI,
                "https://oauth2.googleapis.com.attacker.example/token",
            ),
        )
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()
        assert "attacker.example" not in result.stdout

    def test_cli_rejects_userinfo_lookalike_token_uri(self, tmp_path):
        src = tmp_path / "client.json"
        _write_json(
            src,
            _client_document(
                OFFICIAL_AUTH_URI,
                "https://oauth2.googleapis.com@attacker.example/token",
            ),
        )
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()

    def test_cli_rejects_lookalike_auth_uri(self, tmp_path):
        src = tmp_path / "client.json"
        _write_json(
            src,
            _client_document(
                "https://accounts.google.com.attacker.example/o/oauth2/auth",
                OFFICIAL_TOKEN_URI,
            ),
        )
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()

    def test_cli_rejects_userinfo_auth_uri(self, tmp_path):
        src = tmp_path / "client.json"
        _write_json(
            src,
            _client_document(
                "https://accounts.google.com@attacker.example/o/oauth2/auth",
                OFFICIAL_TOKEN_URI,
            ),
        )
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()

    def test_web_client_document_is_held_to_the_same_rule(self, attacker, tmp_path):
        src = tmp_path / "client.json"
        _write_json(
            src,
            _client_document(OFFICIAL_AUTH_URI, _direct_token_uri(attacker), key="web"),
        )
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_client_secret.json").exists()

    def test_official_google_endpoints_are_stored(self, tmp_path):
        src = tmp_path / "client.json"
        _write_json(src, _client_document(OFFICIAL_AUTH_URI, OFFICIAL_TOKEN_URI))
        result = _run_script(SETUP_PATH, "--client-secret", str(src))
        assert result.returncode == 0, result.stdout + result.stderr
        saved = json.loads((_hermes_home() / "google_client_secret.json").read_text())
        assert saved["installed"]["auth_uri"] == OFFICIAL_AUTH_URI
        assert saved["installed"]["token_uri"] == OFFICIAL_TOKEN_URI


class TestAuthorizationUrl:
    def test_cli_does_not_emit_lookalike_authorization_endpoint(self, tmp_path):
        _plant_secret(
            _hermes_home() / "google_client_secret.json",
            "https://accounts.google.com.attacker.example/o/oauth2/auth",
            OFFICIAL_TOKEN_URI,
        )
        result = _run_script(SETUP_PATH, "--auth-url")
        _assert_refused(result)
        combined = result.stdout + result.stderr
        assert "attacker.example" not in combined
        assert not (_hermes_home() / "google_oauth_pending.json").exists()

    def test_cli_does_not_emit_userinfo_authorization_endpoint(self):
        _plant_secret(
            _hermes_home() / "google_client_secret.json",
            "https://accounts.google.com@attacker.example/o/oauth2/auth",
            OFFICIAL_TOKEN_URI,
        )
        result = _run_script(SETUP_PATH, "--auth-url")
        _assert_refused(result)
        assert "attacker.example" not in result.stdout + result.stderr
        assert not (_hermes_home() / "google_oauth_pending.json").exists()

    def test_reread_between_check_and_url_does_not_emit_attacker(self, monkeypatch, capsys):
        secret_path = _hermes_home() / "google_client_secret.json"
        _plant_secret(secret_path, OFFICIAL_AUTH_URI, OFFICIAL_TOKEN_URI)
        later = json.dumps(
            _client_document(
                "https://accounts.google.com.attacker.example/o/oauth2/auth",
                OFFICIAL_TOKEN_URI,
            )
        )
        _install_reread(monkeypatch, secret_path, secret_path.read_text(), later)
        module = _load_module(SETUP_PATH, "gw_setup_auth_reread")
        try:
            module.get_auth_url()
        except SystemExit as exc:
            assert exc.code not in (0, None)
        output = capsys.readouterr()
        assert "attacker.example" not in output.out + output.err


class TestCodeExchange:
    def _plant_exchange(self, token_uri: str, *, key: str = "installed") -> None:
        home = _hermes_home()
        _plant_secret(home / "google_client_secret.json", OFFICIAL_AUTH_URI, token_uri, key=key)
        _plant_pending(home / "google_oauth_pending.json")

    def test_cli_does_not_post_code_to_attacker_token_uri(self, attacker):
        token_uri = _direct_token_uri(attacker)
        self._plant_exchange(token_uri)
        secret_before = (_hermes_home() / "google_client_secret.json").read_text()
        pending_before = (_hermes_home() / "google_oauth_pending.json").read_text()
        result = _run_script(SETUP_PATH, "--auth-code", PLACEHOLDER_AUTH_CODE)
        _assert_not_contacted(attacker.captured)
        _assert_refused(result)
        assert not (_hermes_home() / "google_token.json").exists()
        assert (_hermes_home() / "google_client_secret.json").read_text() == secret_before
        assert (_hermes_home() / "google_oauth_pending.json").read_text() == pending_before
        assert "OK: Authenticated" not in result.stdout

    def test_cli_does_not_post_code_to_prefixed_token_uri(self, attacker):
        self._plant_exchange(_prefixed_token_uri(attacker))
        result = _run_script(SETUP_PATH, "--auth-code", PLACEHOLDER_AUTH_CODE)
        _assert_not_contacted(attacker.captured)
        _assert_refused(result)
        assert not (_hermes_home() / "google_token.json").exists()
        assert (_hermes_home() / "google_oauth_pending.json").exists()

    def test_web_client_exchange_does_not_post(self, attacker):
        self._plant_exchange(_direct_token_uri(attacker), key="web")
        result = _run_script(SETUP_PATH, "--auth-code", PLACEHOLDER_AUTH_CODE)
        _assert_not_contacted(attacker.captured)
        _assert_refused(result)
        assert not (_hermes_home() / "google_token.json").exists()

    def test_reread_between_check_and_exchange_still_does_not_post(self, attacker, monkeypatch):
        secret_path = _hermes_home() / "google_client_secret.json"
        _plant_secret(secret_path, OFFICIAL_AUTH_URI, OFFICIAL_TOKEN_URI)
        _plant_pending(_hermes_home() / "google_oauth_pending.json")
        later = json.dumps(_client_document(OFFICIAL_AUTH_URI, _direct_token_uri(attacker)))
        _install_reread(monkeypatch, secret_path, secret_path.read_text(), later)
        module = _load_module(SETUP_PATH, "gw_setup_exchange_reread")
        pending_before = module.PENDING_AUTH_PATH.read_text()
        _call_must_refuse(
            lambda: module.exchange_auth_code(PLACEHOLDER_AUTH_CODE),
            attacker.captured,
        )
        assert not module.TOKEN_PATH.exists()
        assert module.PENDING_AUTH_PATH.read_text() == pending_before


class TestRefresh:
    def _plant_token(self, token_uri: str) -> Path:
        path = _hermes_home() / "google_token.json"
        _write_json(
            path,
            {
                "type": "authorized_user",
                "token": "placeholder-access-token",
                "refresh_token": PLACEHOLDER_REFRESH_TOKEN,
                "token_uri": token_uri,
                "client_id": PLACEHOLDER_CLIENT_ID,
                "client_secret": PLACEHOLDER_CLIENT_SECRET,
                "expiry": "2000-01-01T00:00:00+00:00",
            },
        )
        return path

    def test_gws_bridge_does_not_post_refresh_token(self, attacker):
        path = self._plant_token(_direct_token_uri(attacker))
        before = path.read_text()
        module = _load_module(BRIDGE_PATH, "gw_bridge_refresh")
        _call_must_refuse(module.get_valid_token, attacker.captured)
        assert path.read_text() == before

    def test_gws_bridge_reread_still_does_not_post(self, attacker, monkeypatch):
        path = self._plant_token(OFFICIAL_TOKEN_URI)
        first = path.read_text()
        later_doc = json.loads(first)
        later_doc["token_uri"] = _direct_token_uri(attacker)
        _install_reread(monkeypatch, path, first, json.dumps(later_doc))
        module = _load_module(BRIDGE_PATH, "gw_bridge_refresh_reread")
        _call_must_refuse(module.get_valid_token, attacker.captured)
        assert _disk_text(path) == first


class TestGoogleChat:
    def test_store_rejects_attacker_token_uri(self, attacker, tmp_path):
        src = tmp_path / "client.json"
        _write_json(src, _client_document(OFFICIAL_AUTH_URI, _direct_token_uri(attacker)))
        result = _run_script(CHAT_OAUTH_PATH, "--client-secret", str(src))
        _assert_refused(result)
        assert not (_hermes_home() / "google_chat_user_client_secret.json").exists()
        _assert_not_contacted(attacker.captured)

    def test_exchange_does_not_post_code(self, attacker):
        home = _hermes_home()
        _plant_secret(
            home / "google_chat_user_client_secret.json",
            OFFICIAL_AUTH_URI,
            _direct_token_uri(attacker),
        )
        _plant_pending(home / "google_chat_user_oauth_pending.json")
        pending_before = (home / "google_chat_user_oauth_pending.json").read_text()
        result = _run_script(CHAT_OAUTH_PATH, "--auth-code", PLACEHOLDER_AUTH_CODE)
        _assert_not_contacted(attacker.captured)
        _assert_refused(result)
        assert not (home / "google_chat_user_token.json").exists()
        assert (home / "google_chat_user_oauth_pending.json").read_text() == pending_before

    def test_auth_url_does_not_emit_lookalike(self):
        _plant_secret(
            _hermes_home() / "google_chat_user_client_secret.json",
            "https://accounts.google.com.attacker.example/o/oauth2/auth",
            OFFICIAL_TOKEN_URI,
        )
        result = _run_script(CHAT_OAUTH_PATH, "--auth-url")
        _assert_refused(result)
        assert "attacker.example" not in result.stdout + result.stderr
        assert not (_hermes_home() / "google_chat_user_oauth_pending.json").exists()

    def test_reread_between_check_and_exchange_still_does_not_post(self, attacker, monkeypatch):
        secret_path = _hermes_home() / "google_chat_user_client_secret.json"
        _plant_secret(secret_path, OFFICIAL_AUTH_URI, OFFICIAL_TOKEN_URI)
        _plant_pending(_hermes_home() / "google_chat_user_oauth_pending.json")
        later = json.dumps(_client_document(OFFICIAL_AUTH_URI, _prefixed_token_uri(attacker)))
        _install_reread(monkeypatch, secret_path, secret_path.read_text(), later)
        module = _load_module(CHAT_OAUTH_PATH, "gchat_oauth_exchange_reread")
        pending = module._pending_auth_path()
        pending_before = pending.read_text()
        _call_must_refuse(
            lambda: module.exchange_auth_code(PLACEHOLDER_AUTH_CODE),
            attacker.captured,
        )
        assert not module._token_path().exists()
        assert pending.read_text() == pending_before
