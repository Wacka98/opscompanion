"""Staying signed in: session tokens, the cookie routes, and the sign-in page.

Real Redis (REDIS_URL), own key prefix per test; accounts are a stand-in dict
(accounts.active_account has its own test in test_accounts.py). Skipped without
Redis, unless REQUIRE_REDIS=1 (CI).
"""
import asyncio
import os
import time
import uuid

import jwt
import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from starlette.requests import Request

from opscompanion.auth import accounts, sessions
from opscompanion.usage import limits

URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SECRET = "s" * 48
ALICE = accounts.Account("alice", str(uuid.uuid4()))
BOB = accounts.Account("bob", str(uuid.uuid4()))


def _reachable() -> bool:
    try:
        return redis.Redis.from_url(URL, socket_connect_timeout=2).ping()
    except redis.RedisError:
        return False


if not _reachable():
    if os.getenv("REQUIRE_REDIS") == "1":
        raise RuntimeError("REQUIRE_REDIS=1 but Redis is not reachable at REDIS_URL")
    pytestmark = pytest.mark.skip(reason="needs Redis (REDIS_URL)")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Own key prefix, a session secret, and alice and bob as the active accounts."""
    if not _reachable():
        yield None
        return
    client = redis.Redis.from_url(URL, decode_responses=True)
    prefix = f"test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(limits, "PREFIX", prefix)
    monkeypatch.setattr(limits, "connect", lambda: client)
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    monkeypatch.delenv("SESSION_HOURS", raising=False)
    active = {"alice": ALICE, "bob": BOB}
    monkeypatch.setattr(accounts, "active_account", lambda uid: active.get(uid))
    yield active
    for key in client.scan_iter(f"{prefix}:*"):
        client.delete(key)


def _signed_in(account=ALICE, **kw):
    code, token = sessions.start(account, **kw)
    assert sessions.redeem(code) == token
    return token


# ---------- tokens ----------
def test_a_valid_token_restores_its_account():
    token = _signed_in()
    assert sessions.restore(token) == ALICE
    claims = jwt.decode(token, SECRET, algorithms=["HS256"])
    assert claims["sub"] == ALICE.tenant_id and claims["uid"] == "alice"
    assert claims["exp"] - claims["iat"] == 8 * 3600


def test_the_code_is_single_use_and_short_lived(isolated):
    code, token = sessions.start(ALICE)
    assert 0 < limits.connect().ttl(sessions._code_key(code)) <= 30
    assert sessions.redeem(code) == token
    assert sessions.redeem(code) is None
    assert sessions.redeem("made-up-code") is None


def test_an_expired_token_does_not_restore():
    token = _signed_in(now=time.time() - 9 * 3600)
    assert sessions.restore(token) is None


@pytest.mark.parametrize("tamper", ["payload", "signature", "other secret", "alg none"])
def test_a_tampered_token_does_not_restore(tamper):
    token = _signed_in()
    claims = jwt.decode(token, SECRET, algorithms=["HS256"])
    if tamper == "payload":  # bob's tenant in alice's signed token
        head, body, sig = token.split(".")
        forged = jwt.encode({**claims, "sub": BOB.tenant_id}, SECRET, algorithm="HS256")
        bad = ".".join([head, forged.split(".")[1], sig])
    elif tamper == "signature":
        bad = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    elif tamper == "other secret":
        bad = jwt.encode(claims, "x" * 48, algorithm="HS256")
    else:
        bad = jwt.encode(claims, None, algorithm="none")
    assert sessions.restore(bad) is None


def test_a_token_never_restores_another_tenant(isolated):
    """Even signed with the real secret and vouched for in Redis, a token whose tenant
    isn't its user's own is refused (the account lookup must agree)."""
    jti = uuid.uuid4().hex
    now = int(time.time())
    forged = jwt.encode({"sub": BOB.tenant_id, "uid": "alice", "jti": jti, "iat": now,
                         "exp": now + 3600}, SECRET, algorithm="HS256")
    limits.connect().set(sessions._session_key(jti), BOB.tenant_id, ex=3600)
    assert sessions.restore(forged) is None


def test_signing_out_revokes_the_token():
    token = _signed_in()
    sessions.end(token)
    assert sessions.restore(token) is None


def test_other_sessions_survive_a_sign_out():
    laptop, phone = _signed_in(), _signed_in()
    sessions.end(laptop)
    assert sessions.restore(laptop) is None and sessions.restore(phone) == ALICE


def test_a_disabled_account_is_not_restored(isolated):
    token = _signed_in()
    del isolated["alice"]  # active_account no longer returns it (disabled or deleted)
    assert sessions.restore(token) is None


def test_off_without_a_secret(monkeypatch):
    token = _signed_in()
    monkeypatch.setenv("SESSION_SECRET", "too-short")
    assert not sessions.enabled()
    assert sessions.start(ALICE) is None and sessions.restore(token) is None


def test_fail_closed_without_redis(monkeypatch):
    token = _signed_in()
    dead = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.5,
                       decode_responses=True, retry=Retry(NoBackoff(), 0))
    monkeypatch.setattr(limits, "connect", lambda: dead)
    assert sessions.restore(token) is None  # must sign in again
    assert sessions.start(ALICE) is None    # this browser session still works; no cookie
    sessions.end(token)                     # logged, not raised


# ---------- the cookie routes ----------
@pytest.fixture
def client():
    """Calls each route's handler directly with a real Starlette request (no HTTP
    client or extra test dependency); returns the handler's Response."""

    class Client:
        def get(self, url, headers=None):
            path, _, query = url.partition("?")
            (route,) = [r for r in sessions.routes() if r.path == path]
            assert route.methods >= {"GET"}
            scope = {"type": "http", "method": "GET", "scheme": "http", "path": path,
                     "query_string": query.encode(), "server": ("localhost", 8501),
                     "headers": [(k.lower().encode(), v.encode())
                                 for k, v in (headers or {}).items()]}
            return asyncio.run(route.endpoint(Request(scope)))

    return Client()


def test_route_swaps_the_code_for_an_httponly_cookie(client):
    code, token = sessions.start(ALICE)
    r = client.get(f"/oc-auth/session?code={code}")
    assert r.status_code == 204 and r.headers["cache-control"] == "no-store"
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{sessions.COOKIE}={token};")
    for part in ("HttpOnly", "Path=/", "SameSite=lax", f"Max-Age={8 * 3600}"):
        assert part in cookie
    assert "Secure" not in cookie  # plain http (localhost)
    again = client.get(f"/oc-auth/session?code={code}")
    assert again.status_code == 204 and "set-cookie" not in again.headers


def test_route_marks_the_cookie_secure_behind_https(client):
    code, _ = sessions.start(ALICE)
    r = client.get(f"/oc-auth/session?code={code}", headers={"x-forwarded-proto": "https"})
    assert "Secure" in r.headers["set-cookie"]


def test_clear_route_removes_the_cookie(client):
    r = client.get("/oc-auth/clear")
    assert r.status_code == 204
    assert r.headers["set-cookie"].startswith(f'{sessions.COOKIE}="";')
    assert "Max-Age=0" in r.headers["set-cookie"]


# ---------- the sign-in page ----------
def _page():
    import streamlit as st
    from ui.login import render_login, restore_session, session_cookie_tags, sign_out
    restore_session()
    session_cookie_tags()
    if st.session_state.get("tenant_id"):
        st.write(f"signed in as {st.session_state.user_id}")
        st.button("Sign out", on_click=sign_out)
    else:
        render_login()


def test_sign_in_issues_a_cookie_code_and_sign_out_revokes(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from opscompanion.actions import drafts

    monkeypatch.setattr(accounts, "sign_in", lambda u, p: accounts.SignIn(ALICE, 0))
    monkeypatch.setattr(drafts, "ensure_schema", lambda: None)   # what the sign-in page calls
    monkeypatch.setattr(accounts, "has_accounts", lambda: True)
    at = AppTest.from_function(_page, default_timeout=30).run()
    at.text_input[0].input("alice")
    at.text_input[1].input("right-password")
    at.button[0].click().run()

    token = at.session_state["session_token"]
    assert sessions.restore(token) == ALICE
    # The page loaded the cookie route with a single-use code, never the token.
    (img,) = [h.proto.body for h in at.get("html")]
    assert "/oc-auth/session?code=" in img and token not in img
    code = img.split("code=")[1].split('"')[0]
    assert sessions.redeem(code) == token

    at.button[0].click().run()  # Sign out
    assert sessions.restore(token) is None  # revoked, though this session never saw the cookie
    assert any("/oc-auth/clear" in h.proto.body for h in at.get("html"))
    assert "tenant_id" not in at.session_state
