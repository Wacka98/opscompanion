import time

import streamlit as st

from opscompanion import accounts
from ui.styles import logo

ss = st.session_state

FAILED = "Sign-in failed. Check your user ID and password."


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
    with mid, st.form("login", border=True):
        user_id = st.text_input("User ID", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", width="stretch", type="primary")
    if submitted:
        try:
            _schema_ready()
            result = accounts.sign_in(user_id, password)
        except Exception:
            mid.error("Sign-in is unavailable: the account database can't be reached.")
            return
        if result.account:
            ss.pop("login_retry_at", None)
            ss.user_id, ss.tenant_id = result.account.user_id, result.account.tenant_id
            st.rerun()
        if result.retry_after:
            ss.login_retry_at = time.time() + result.retry_after
        else:
            ss.pop("login_retry_at", None)
            mid.error(FAILED)
    if ss.get("login_retry_at"):
        with mid:
            _lockout_countdown()


def sign_out() -> None:
    """Forget everything in this browser session, including the conversation."""
    for key in list(ss.keys()):
        del ss[key]
    st.rerun()