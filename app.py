# app.py
import streamlit as st

st.set_page_config(page_title="OpsCompanion", page_icon="✦", layout="wide")

# Importing agent runs setup_tracing() and compiles GRAPH once (module cache).
from agent import BACKEND, GROQ_MODEL, OLLAMA_MODEL, close_session
from opscompanion.db import _default_engine, use_engine
from ui.styles import inject_styles, logo
from ui.chat_view import render_chat
from ui.data_view import render_data
from ui.login import render_login, sign_out
from opscompanion.memory_store import use_tenant

st.set_page_config(page_title="OpsCompanion", page_icon=":material/warehouse:", layout="wide")

# ---------- session state (initialized once, before any view runs) ----------
ss = st.session_state
ss.setdefault("history", [])    # what the agent sees (Human/AI text only)
ss.setdefault("turns", [])      # what the UI shows (always user/assistant pairs)
ss.setdefault("job", None)      # the in-flight agent run, if any
ss.setdefault("editing", None)  # index of the user turn being edited, if any
use_engine(ss.get("engine", _default_engine))  # contextvars reset every rerun
use_tenant(ss.get("tenant_id"))  # memory reads/writes are scoped to this tenant

inject_styles()
busy = ss.job is not None

# ---------- sign-in gate: nothing below runs without a signed-in tenant ----------
if not ss.get("tenant_id"):
    render_login()
    st.stop()

# ---------- sidebar ----------
with st.sidebar:
    st.markdown(f"<div class='brand'>{logo(24)} OpsCompanion</div>", unsafe_allow_html=True)
    model = f"{GROQ_MODEL} · Groq" if BACKEND == "groq" else f"{OLLAMA_MODEL} · Ollama"
    st.markdown(f"<div class='pill'>{model}</div>", unsafe_allow_html=True)
    st.caption(f"Signed in as **{ss.user_id}**")
    st.write("")
    if st.button("✚  New chat", width="stretch", disabled=busy):
        ss.history, ss.turns, ss.editing = [], [], None
        st.rerun()
    st.divider()
    st.toggle("🧠 Thinking mode", key="thinking", disabled=busy,
              help="Higher reasoning effort. Slower; changes citation behavior.")
    st.toggle("Show tool trace", value=True, key="show_trace", disabled=busy)
    st.divider()
    if st.button("Save session to memory", width="stretch", disabled=busy):
        with st.spinner("Saving…"):
            try:
                close_session(ss.history)
                st.success("Session saved.")
            except Exception as e:
                st.error(f"Could not save memory: {e}")
        ss.history, ss.turns, ss.editing = [], [], None
    if st.button("Sign out", width="stretch", disabled=busy):
        sign_out()
    st.caption("Theme: top-right ⋮ → Settings → Theme")

# ---------- view switch (always enabled: the run continues in the background) ----------
view = st.segmented_control("View", ["Chat", "Data"], default="Chat",
                            label_visibility="collapsed") or "Chat"

if view == "Chat":
    render_chat()
else:
    render_data()