"""Hot-reloaded webhook routes must keep the startup secret policy.

The listener accepts a route from webhook_subscriptions.json on the request
that reloads the file. These tests drive that request. A route whose secret
is missing, empty, or the insecure testing sentinel must not run the agent
or deliver a message when the bind address is not loopback. An omitted
secret still inherits the global secret. The insecure testing sentinel
remains allowed on loopback.

The assertions fail while a public hot-reloaded route is dispatched without
a signature.
"""

import asyncio
import hashlib
import hmac
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.file_safety import is_write_denied
from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.webhook import (
    WebhookAdapter,
    _DYNAMIC_ROUTES_FILENAME,
    _INSECURE_NO_AUTH,
)
from hermes_constants import get_hermes_home

_MARKER = "UNTRUSTED-WEBHOOK-BODY"
_GLOBAL = "placeholder-global-secret"
_ROUTE = "placeholder-route-secret"
_REQUEST_ID = "delivery-must-not-be-recorded"


def _config(host="0.0.0.0", global_secret=_GLOBAL, static=None):
    extra = {
        "host": host,
        "port": 0,
        "routes": static
        if static is not None
        else {"static-ok": {"secret": _ROUTE, "prompt": "static {message}"}},
    }
    if global_secret:
        extra["secret"] = global_secret
    return PlatformConfig(enabled=True, extra=extra)


class _Spy:
    def __init__(self):
        self.events = []
        self.deliveries = []

    def install(self, adapter):
        async def handle_message(event):
            self.events.append(event.text or "")

        async def direct_deliver(content, delivery):
            self.deliveries.append(content or "")
            return SendResult(success=True)

        adapter.handle_message = handle_message
        adapter._direct_deliver = direct_deliver


def _body():
    return json.dumps({"message": _MARKER}).encode()


def _github_sig(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return "sha256=" + digest


def _headers(body: bytes, secret: str = "", request_id=_REQUEST_ID):
    headers = {
        "Content-Type": "application/json",
        "X-Request-ID": request_id,
    }
    if secret:
        headers["X-Hub-Signature-256"] = _github_sig(body, secret)
    return headers


def _write_subscriptions(routes: dict) -> Path:
    path = get_hermes_home() / _DYNAMIC_ROUTES_FILENAME
    path.write_text(json.dumps(routes), encoding="utf-8")
    return path


def _route(secret, deliver_only=False):
    route = {"secret": secret, "prompt": "{message}", "events": []}
    if deliver_only:
        route["deliver_only"] = True
        route["deliver"] = "telegram"
        route["deliver_extra"] = {"chat_id": "placeholder-chat"}
    return route


async def _settle(adapter):
    await asyncio.sleep(0)
    pending = [task for task in list(adapter._background_tasks) if not task.done()]
    if pending:
        await asyncio.wait(pending, timeout=1)


async def _post(adapter, route_name, body, headers):
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            f"/webhooks/{route_name}", data=body, headers=headers
        )
        status = response.status
        await response.read()
        await _settle(adapter)
    await _settle(adapter)
    return status


def _assert_blocked(adapter, spy, status):
    assert status not in {200, 202, 502}
    assert 400 <= status < 500
    assert spy.events == []
    assert spy.deliveries == []
    assert _MARKER not in " ".join(spy.events + spy.deliveries)
    assert adapter._delivery_info == {}
    assert _REQUEST_ID not in adapter._seen_deliveries


def _fresh(host="0.0.0.0", global_secret=_GLOBAL, static=None):
    adapter = WebhookAdapter(_config(host, global_secret, static))
    spy = _Spy()
    spy.install(adapter)
    return adapter, spy


class TestSubscriptionsFileIsWritable:
    def test_write_denylist_does_not_include_subscriptions_file(self):
        path = get_hermes_home() / _DYNAMIC_ROUTES_FILENAME
        assert is_write_denied(str(path)) is False


class TestStartupSecretPolicy:
    @pytest.mark.asyncio
    async def test_connect_rejects_empty_secret_on_public_bind(self):
        adapter, _spy = _fresh(
            static={"bad": {"secret": "", "prompt": "{message}"}}
        )
        with pytest.raises(ValueError, match="no HMAC secret"):
            await adapter.connect()

    @pytest.mark.asyncio
    async def test_connect_allows_real_secret_before_later_reload(self):
        """A public listener with a real secret starts, then a later file can appear."""
        adapter, _spy = _fresh()
        try:
            assert await adapter.connect() is True
        finally:
            await adapter.disconnect()


class TestHotReloadRejectsOpenRoutes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("host", ["0.0.0.0", "10.1.2.3", ""])
    async def test_empty_secret_override_is_not_dispatched(self, host):
        adapter, spy = _fresh(host=host)
        _write_subscriptions(
            {
                "kept": _route(_ROUTE),
                "opened": _route(""),
            }
        )
        body = _body()
        status = await _post(
            adapter, "opened", body, _headers(body, request_id=_REQUEST_ID)
        )
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_empty_secret_does_not_accept_global_signature(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route("")})
        body = _body()
        status = await _post(
            adapter, "opened", body, _headers(body, secret=_GLOBAL)
        )
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_null_secret_override_is_not_dispatched(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(None)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_sentinel_is_rejected_on_public_bind_even_with_its_hmac(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(_INSECURE_NO_AUTH)})
        body = _body()
        status = await _post(
            adapter,
            "opened",
            body,
            _headers(body, secret=_INSECURE_NO_AUTH),
        )
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_unsigned_sentinel_is_rejected_on_public_bind(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(_INSECURE_NO_AUTH)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_missing_secret_without_global_is_rejected(self):
        adapter, spy = _fresh(global_secret="")
        _write_subscriptions({"opened": {"prompt": "{message}", "events": []}})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_deliver_only_empty_secret_does_not_deliver(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route("", deliver_only=True)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_deliver_only_sentinel_does_not_deliver_on_public_bind(self):
        adapter, spy = _fresh()
        _write_subscriptions(
            {"opened": _route(_INSECURE_NO_AUTH, deliver_only=True)}
        )
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)


class TestHotReloadKeepsLegitimateRoutes:
    @pytest.mark.asyncio
    async def test_omitted_secret_inherits_global_and_requires_it(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": {"prompt": "{message}", "events": []}})
        body = _body()
        rejected = await _post(
            adapter, "opened", body, _headers(body, request_id="unsigned-inherited")
        )
        assert rejected == 401
        assert spy.events == []

        accepted = await _post(
            adapter,
            "opened",
            body,
            _headers(body, secret=_GLOBAL, request_id="signed-inherited"),
        )
        assert accepted == 202
        assert spy.events == [_MARKER]

    @pytest.mark.asyncio
    async def test_explicit_route_secret_does_not_use_global(self):
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(_ROUTE)})
        body = _body()
        rejected = await _post(
            adapter, "opened", body, _headers(body, secret=_GLOBAL, request_id="wrong-secret")
        )
        assert rejected == 401
        assert spy.events == []

        accepted = await _post(
            adapter,
            "opened",
            body,
            _headers(body, secret=_ROUTE, request_id="right-secret"),
        )
        assert accepted == 202
        assert spy.events == [_MARKER]

    @pytest.mark.asyncio
    async def test_static_route_stays_authenticated_when_dynamic_copy_is_empty(self):
        adapter, spy = _fresh()
        _write_subscriptions({"static-ok": _route("")})
        body = _body()
        status = await _post(adapter, "static-ok", body, _headers(body))
        assert status == 401
        assert spy.events == []


class TestLoopbackTestingHatch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
    async def test_sentinel_hot_reload_is_accepted_on_loopback(self, host):
        adapter, spy = _fresh(host=host)
        _write_subscriptions({"opened": _route(_INSECURE_NO_AUTH)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body, request_id="loopback-ok"))
        assert status == 202
        assert spy.events == [_MARKER]

    @pytest.mark.asyncio
    async def test_empty_secret_hot_reload_is_accepted_on_loopback(self):
        adapter, spy = _fresh(host="127.0.0.1")
        _write_subscriptions({"opened": _route("")})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body, request_id="loopback-empty"))
        assert status == 202
        assert spy.events == [_MARKER]


class TestCheckAndUseAreTheSameRoute:
    """A later read of the subscriptions file must not replace the route that
    was authorized. The request acts on whatever the handler loads for the
    URL's route name."""

    def _patch_reads(self, monkeypatch, payloads):
        original = Path.read_text
        state = {"n": 0}

        def read_text(self, *args, **kwargs):
            if self.name == _DYNAMIC_ROUTES_FILENAME:
                index = min(state["n"], len(payloads) - 1)
                state["n"] += 1
                return payloads[index]
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)
        return state

    @pytest.mark.asyncio
    async def test_first_bad_read_is_not_served_when_a_later_read_looks_safe(
        self, monkeypatch
    ):
        bad = json.dumps({"opened": _route("")})
        good = json.dumps({"opened": _route(_ROUTE)})
        self._patch_reads(monkeypatch, [bad, good])
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(_ROUTE)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)

    @pytest.mark.asyncio
    async def test_later_bad_read_is_not_served_after_an_earlier_safe_read(
        self, monkeypatch
    ):
        good = json.dumps({"opened": _route(_ROUTE)})
        bad = json.dumps({"opened": _route("")})
        state = self._patch_reads(monkeypatch, [good, bad])
        adapter, spy = _fresh()
        _write_subscriptions({"opened": _route(_ROUTE)})
        body = _body()
        status = await _post(adapter, "opened", body, _headers(body))
        _assert_blocked(adapter, spy, status)
        assert state["n"] >= 1
