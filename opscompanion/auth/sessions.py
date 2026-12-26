"""Staying signed in: a signed session token in an HttpOnly cookie.

The password is checked once, at sign-in (accounts.py). The app then issues a
JWT (HS256, secret SESSION_SECRET; claims sub = tenant_id, uid = user_id, jti,
iat, exp after SESSION_HOURS, default 8) and records its jti in Redis with the
same lifetime. A new browser session (a page refresh, a new tab) is signed in
again if its cookie's token has a valid signature, hasn't expired, its jti is
still in Redis, and the account still exists, isn't disabled and owns that
tenant. Signing out deletes the jti, so the token is dead even if a copy of the
cookie survives. If Redis can't be reached, no session is restored (fail
closed: sign in again).

Setting the cookie: Streamlit pages can't set HttpOnly cookies, so server.py
serves two small routes next to the app (Streamlit's st.App). After sign-in the
page loads a hidden image from /oc-auth/session?code=..., where code is
single-use and lives 30 s in Redis; the route swaps it for the token and sets
the cookie. The token itself never appears in a URL, and page scripts can't
read it. /oc-auth/clear removes the cookie after sign-out.

Without SESSION_SECRET (at least 32 characters) all of this is off: sign-in
lasts as long as the browser session, as before. Run with `streamlit run
server.py` for the routes; with `streamlit run app.py` the cookie is never set.
"""
import logging
import os
import secrets
import time
import uuid

import jwt
import redis
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from opscompanion.auth import accounts
from opscompanion.usage import limits

log = logging.getLogger(__name__)

COOKIE = "oc_session"
CODE_SECONDS = 30
ALGORITHM = "HS256"


def _secret() -> str | None:
    s = os.getenv("SESSION_SECRET", "")
    return s if len(s) >= 32 else None


def enabled() -> bool:
    return _secret() is not None


def lifetime() -> int:
    try:
        return max(60, int(float(os.getenv("SESSION_HOURS", "8")) * 3600))
    except ValueError:
        return 8 * 3600


def _session_key(jti: str) -> str:
    return f"{limits.PREFIX}:session:{jti}"


def _code_key(code: str) -> str:
    return f"{limits.PREFIX}:session_code:{code}"


def start(account: accounts.Account, now: float | None = None) -> tuple[str, str] | None:
    """Issue a token for this account; returns (single-use code for the cookie
    route, token), or None (sessions off, or Redis unavailable: the sign-in still
    holds for this browser session)."""
    secret = _secret()
    if not secret:
        return None
    now = int(time.time() if now is None else now)
    ttl, jti = lifetime(), uuid.uuid4().hex
    token = jwt.encode({"sub": account.tenant_id, "uid": account.user_id, "jti": jti,
                        "iat": now, "exp": now + ttl}, secret, algorithm=ALGORITHM)
    code = secrets.token_urlsafe(24)
    try:
        r = limits.connect()
        r.pipeline().set(_session_key(jti), account.tenant_id, ex=ttl) \
            .set(_code_key(code), token, ex=CODE_SECONDS).execute()
    except redis.RedisError as e:
        log.warning("session not stored (%s): staying signed in is off for now", type(e).__name__)
        return None
    return code, token


def redeem(code: str) -> str | None:
    """The token for a code, once (the code is deleted as it is read)."""
    if not code or len(code) > 64:
        return None
    try:
        return limits.connect().getdel(_code_key(code))
    except redis.RedisError:
        return None


def _claims(token: str, verify_exp: bool = True) -> dict | None:
    secret = _secret()
    if not secret or not token:
        return None
    try:
        return jwt.decode(token, secret, algorithms=[ALGORITHM],
                          options={"require": ["sub", "uid", "jti", "iat", "exp"],
                                   "verify_exp": verify_exp})
    except jwt.InvalidTokenError:
        return None


def restore(token: str | None) -> accounts.Account | None:
    """The account this cookie's token signs in, or None."""
    claims = _claims(token)
    if claims is None:
        return None
    try:
        if limits.connect().get(_session_key(claims["jti"])) != claims["sub"]:
            return None  # signed out, expired in Redis, or Redis doesn't vouch for it
    except redis.RedisError:
        return None  # fail closed
    try:
        account = accounts.active_account(claims["uid"])
    except Exception:
        return None
    if account is None or account.tenant_id != claims["sub"]:
        return None  # disabled, deleted, or a token that names someone else's tenant
    return account


def end(token: str | None) -> None:
    """Sign out: the token's jti is deleted, so the token no longer restores anything."""
    claims = _claims(token, verify_exp=False)
    if claims is None:
        return
    try:
        limits.connect().delete(_session_key(claims["jti"]))
    except redis.RedisError:
        log.warning("session not revoked in Redis; it expires on its own")


# ---------- the two routes server.py serves next to the app ----------
def _no_store(status: int = 204) -> Response:
    return Response(status_code=status, headers={"Cache-Control": "no-store"})


async def set_cookie(request: Request) -> Response:
    token = redeem(request.query_params.get("code", ""))
    response = _no_store()
    if token:
        https = (request.url.scheme == "https"
                 or request.headers.get("x-forwarded-proto", "") == "https")
        response.set_cookie(COOKIE, token, max_age=lifetime(), path="/",
                            httponly=True, samesite="lax", secure=https)
    return response


async def clear_cookie(request: Request) -> Response:
    response = _no_store()
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="lax")
    return response


def routes() -> list[Route]:
    return [Route("/oc-auth/session", set_cookie, methods=["GET"]),
            Route("/oc-auth/clear", clear_cookie, methods=["GET"])]
