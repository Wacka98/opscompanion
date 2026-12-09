import time

import streamlit as st

from opscompanion import accounts, limits
from ui.styles import logo

ss = st.session_state

FAILED = "Sign-in failed. Check your user ID and password."
NO_ACCOUNTS = (
    "**No accounts yet.** Create the demo accounts (alice, bob, carol), then reload this page:\n\n"
    "- local: `uv run python scripts/seed_users.py`\n"
    "- Docker: `docker compose exec opscompanion python scripts/seed_users.py`\n\n"
    "Each password is printed once, or taken from `DEMO_PASSWORD_<USER>` in `.env`.")


@st.cache_resource(show_spinner=False)
def _schema_ready() -> bool:
    accounts.ensure_schema()
    return True


@st.fragment(run_every=1)
def _lockout_countdown():
    """Time left before this user ID may try again, updated every second."""
    left = int(ss.get("login_retry_at", 0) - time.time())
    if left > 0:
        st.error(f"Too many failed sign-in attempts. Try again in {left // 60}:{left % 60:02d}.")
    else:
        ss.pop("login_retry_at", None)
        st.rerun()  # full rerun: the countdown disappears


def render_login() -> None:
    """The sign-in form. On success sets ss.user_id and ss.tenant_id and reruns."""
    st.markdown(
        f"<div class='hero'><div class='hero-mark'>{logo(44)}</div>"
        "<div class='hero-title'>Sign in to OpsCompanion</div>"
        "<div class='hero-sub'>Each account has its own memory and conversations.</div></div>",
        unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    try:
        _schema_ready()
        empty = not accounts.has_accounts()
    except Exception:
        empty = False  # database unreachable: the form reports it on submit
    if empty:
        mid.info(NO_ACCOUNTS)
    with mid, st.form("login", border=True):
        user_id = st.text_input("User ID", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", width="stretch", type="primary")
    if submitted:
        ip = st.context.ip_address  # None for localhost
        # Redis rate limit per client IP and per typed user ID, before the password
        # is even checked; the Postgres lockout below applies as well.
        wait = limits.login_wait(ip, user_id)
        if wait:
            ss.login_retry_at = time.time() + wait
        else:
            try:
                _schema_ready()
                result = accounts.sign_in(user_id, password)
            except Exception:
                mid.error("Sign-in is unavailable: the account database can't be reached.")
                return
            if result.account:
                limits.login_succeeded(user_id)
                ss.pop("login_retry_at", None)
                ss.user_id, ss.tenant_id = result.account.user_id, result.account.tenant_id
                st.rerun()
            wait = max(result.retry_after or 0, limits.login_failed(ip, user_id))
            if wait:
                ss.login_retry_at = time.time() + wait
            else:
                ss.pop("login_retry_at", None)
                mid.error(FAILED)
    if ss.get("login_retry_at"):
        with mid:
            _lockout_countdown()


def sign_out() -> None:
    """Sign-out button callback: forget everything in this browser session.
    The open conversation stays in Postgres for this account."""
    for key in list(ss.keys()):
        del ss[key]