# ui/threads.py
# Conversations in the UI: the sidebar list, opening, renaming and deleting, and the
# automatic summary into long-term memory when the user leaves a conversation (or, for
# a conversation left by closing the tab, at the next sign-in).
import streamlit as st
from langchain_core.messages import AIMessage

import opscompanion.graph as graph
from opscompanion.storage import pii_vault, threads
from opscompanion.memory.memory_store import use_tenant
from ui import login
from ui.helpers import clean_content, extract_steps, shown

ss = st.session_state
GONE = "That conversation no longer exists."


@st.cache_resource(show_spinner=False)
def store() -> threads.ThreadStore:
    """One checkpointer (connection pool) and one checkpointed graph per process."""
    threads.ensure_schema()
    pii_vault.ensure_schema()
    if not pii_vault.enabled():
        print(pii_vault.OFF_NOTICE)
    return threads.ThreadStore(graph.build_graph(checkpointer=threads.make_checkpointer()))


def _scope():
    use_tenant(ss.get("tenant_id"))  # callbacks run before the page body sets it


def _clear_chat():
    ss.thread_id = None
    ss.turns, ss.editing = [], None
    ss.pop("mem_sugg", None)  # memory chips are cached per conversation length


def leave_current():
    """Summarize what's new in the conversation being left, without waiting for it."""
    if ss.get("thread_id"):
        threads.summarize_in_background(store(), ss.thread_id, graph.close_session)


def summarize_left_behind():
    """Once per sign-in (or session restore): summarize, in the background, the
    conversations this account left by closing the tab. Never blocks or breaks the page."""
    if ss.get("left_behind_checked"):
        return
    ss.left_behind_checked = True
    _scope()
    try:
        threads.summarize_left_behind(store(), graph.close_session)
    except Exception as e:
        print(f"[threads] left-behind summaries skipped: {type(e).__name__}: {e}")


def ui_turns(thread_id: str) -> list[dict]:
    """A stored conversation as the chat view draws it (user/assistant pairs)."""
    out = []
    for rec, msgs in store().turns(thread_id):
        final = next((clean_content(str(m.content)) for m in reversed(msgs)
                      if isinstance(m, AIMessage) and m.content), "")
        out.append({"role": "user", "content": str(msgs[0].content) if msgs else ""})
        out.append({"role": "assistant", "content": final, "steps": extract_steps(msgs[1:]),
                    "elapsed": rec.get("elapsed", 0.0), "error": None,
                    "thinking": rec.get("thinking", False), "checkpoint_id": rec["checkpoint_id"],
                    "span_id": rec.get("span_id"), "feedback": rec.get("feedback")})
    return out


# ---------- sidebar callbacks ----------
def sign_out():
    """Sign-out button callback: summarize the open conversation, then forget the session."""
    _scope()
    leave_current()
    login.sign_out()


def new_chat():
    _scope()
    leave_current()
    _clear_chat()


def open_thread(thread_id: str):
    _scope()
    if thread_id == ss.get("thread_id"):
        return
    try:
        turns = ui_turns(thread_id)  # owner check
    except threads.ThreadNotFound:
        ss.thread_notice = GONE
        return
    leave_current()
    _clear_chat()
    ss.thread_id, ss.turns = thread_id, turns


def rename_thread(thread_id: str):
    _scope()
    try:
        store().rename(thread_id, pii_vault.tokenize(ss.get(f"title_{thread_id}", ""), ss.get("tenant_id")))
    except ValueError:
        ss.thread_notice = "A title can't be empty."
    except threads.ThreadNotFound:
        ss.thread_notice = GONE


def delete_thread(thread_id: str):
    _scope()
    try:
        # checkpoints and row (no summary for a deleted conversation), then the personal
        # data only it used; memories still using a value keep it
        store().delete(thread_id, memories=graph._memory_store.texts)
    except threads.ThreadNotFound:
        pass
    if thread_id == ss.get("thread_id"):
        _clear_chat()


ERASED = ("Your personal data was erased: {n} kept value(s). Conversations and memories "
          "keep placeholders such as [phone:1].")
ERASE_FAILED = "Nothing was erased: the database can't be reached. Try again later."


def erase_personal_data():
    """Erase every phone number and email kept for this account (pii_vault.erase)."""
    try:
        n = pii_vault.erase(ss.get("tenant_id"))
    except Exception as e:
        print(f"[pii_vault] erase failed: {type(e).__name__}")
        ss.thread_notice = ERASE_FAILED
        return
    ss.thread_notice = ERASED.format(n=n)


def render_personal_data(busy: bool):
    """Sidebar: what the vault keeps for this account, and a way to erase it."""
    if not pii_vault.enabled():
        return
    with st.popover("Personal data", icon=":material/shield_person:", width="stretch",
                    disabled=busy):
        n = pii_vault.kept(ss.get("tenant_id"))
        st.caption(f"Phone numbers and emails you type are kept encrypted so that only you see "
                   f"them; everything else sees placeholders such as [phone:1]. Kept now: {n}. "
                   f"Deleting a conversation also erases the values only it used.")
        st.button("Erase my personal data", key="erase_pii", type="primary", width="stretch",
                  disabled=n == 0, on_click=erase_personal_data,
                  help="Erases every kept value for good. Conversations and memories keep "
                       "the placeholders.")


# ---------- sidebar ----------
def render_thread_list(busy: bool):
    try:
        items = store().list_threads()
    except Exception:
        st.caption("Conversations are unavailable: the database can't be reached.")
        return
    notice = ss.pop("thread_notice", None)
    if notice:
        st.caption(notice)
    st.markdown("<div class='sugg-label'>Conversations</div>", unsafe_allow_html=True)
    if not items:
        st.caption("Your conversations will appear here.")
        return
    for t in items:
        current = t.thread_id == ss.get("thread_id")
        name, menu = st.columns([6, 1], vertical_alignment="center", gap="small")
        title = shown(t.title)
        name.button(title, key=f"open_{t.thread_id}", width="stretch", disabled=busy,
                    type="secondary" if current else "tertiary", help=title,
                    on_click=open_thread, args=(t.thread_id,))
        with menu.popover("", icon=":material/more_vert:", type="tertiary", disabled=busy,
                          help="Rename or delete"):
            st.text_input("Title", value=title, key=f"title_{t.thread_id}",
                          max_chars=threads.MAX_TITLE_CHARS)
            st.button("Rename", key=f"rename_{t.thread_id}", width="stretch",
                      on_click=rename_thread, args=(t.thread_id,))
            st.button("Delete conversation", key=f"delete_{t.thread_id}", width="stretch",
                      type="primary", on_click=delete_thread, args=(t.thread_id,))
