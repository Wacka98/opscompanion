# app.py
import streamlit as st

st.set_page_config(page_title="OpsCompanion", page_icon="✦", layout="wide")

# Importing agent runs setup_tracing() and compiles GRAPH once (module cache).
from agent import BACKEND, GROQ_MODEL, OLLAMA_MODEL
from opscompanion.storage.db import _default_engine, use_engine
from ui.styles import inject_styles, logo
from ui.chat_view import render_chat
from ui.data_view import render_data
from ui.login import render_login, restore_session, session_cookie_tags
from ui.requests import render_requests, render_requests_view, team_member
from ui.threads import (new_chat, render_personal_data, render_thread_list, sign_out,
                        summarize_left_behind)
from opscompanion.memory.memory_store import use_tenant

st.set_page_config(page_title="OpsCompanion", page_icon=":material/warehouse:", layout="wide")

# ---------- session state (initialized once, before any view runs) ----------
ss = st.session_state
ss.setdefault("thread_id", None)  # the open conversation (None until its first question)
ss.setdefault("turns", [])      # what the UI shows (always user/assistant pairs)
ss.setdefault("job", None)      # the in-flight agent run, if any
ss.setdefault("editing", None)  # index of the user turn being edited, if any
use_engine(ss.get("engine", _default_engine))  # contextvars reset every rerun
restore_session()  # a reload with a valid session cookie is signed in again
use_tenant(ss.get("tenant_id"))  # memory reads/writes are scoped to this tenant

inject_styles()
session_cookie_tags()   # sets the cookie after sign-in, removes it after sign-out
busy = ss.job is not None

# ---------- sign-in gate: nothing below runs without a signed-in tenant ----------
if not ss.get("tenant_id"):
    render_login()
    st.stop()
summarize_left_behind()  # conversations left by closing the tab, once per sign-in

# ---------- sidebar ----------
with st.sidebar:
    st.markdown(f"<div class='brand'>{logo(24)} OpsCompanion</div>", unsafe_allow_html=True)
    model = f"{GROQ_MODEL} · Groq" if BACKEND == "groq" else f"{OLLAMA_MODEL} · Ollama"
    st.markdown(f"<div class='pill'>{model}</div>", unsafe_allow_html=True)
    st.caption(f"Signed in as **{ss.user_id}**")
    st.write("")
    # Leaving a conversation (new chat, opening another, signing out) summarizes
    # its new part into long-term memory in the background.
    st.button("✚  New chat", width="stretch", disabled=busy, on_click=new_chat)
    render_thread_list(busy)
    render_requests()
    st.divider()
    st.toggle("🧠 Thinking mode", key="thinking", disabled=busy,
              help="Higher reasoning effort. Slower; changes citation behavior.")
    st.toggle("Show tool trace", value=True, key="show_trace", disabled=busy)
    st.divider()
    render_personal_data(busy)
    st.button("Sign out", width="stretch", disabled=busy, on_click=sign_out)
    st.caption("Theme: top-right ⋮ → Settings → Theme")

# ---------- view switch (always enabled: the run continues in the background) ----------
views = ["Chat", "Data"] + (["Requests"] if team_member() else [])
view = st.segmented_control("View", views, default="Chat",
                            label_visibility="collapsed") or "Chat"

if view == "Chat":
    render_chat()
elif view == "Requests":
    render_requests_view()
else:
    render_data()