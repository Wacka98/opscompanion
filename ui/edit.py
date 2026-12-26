import streamlit as st

from opscompanion.storage import threads
from opscompanion.memory.memory_store import use_tenant
from ui.helpers import shown
from ui.jobs import admit, start_job
from ui.threads import store

ss = st.session_state


def begin_edit(i: int):
    if ss.get("job"):
        return
    ss.editing = i
    ss[f"edit_text_{i}"] = shown(ss.turns[i]["content"])


def cancel_edit():
    ss.editing = None


def confirm_edit(i: int):
    """Truncate the conversation back to turn i and rerun with the edited text.
    The stored conversation forks at the end of the last completed turn before i
    (or at its empty start), so later turns are dropped there too."""
    if ss.get("job"):
        return
    new = (ss.get(f"edit_text_{i}") or "").strip()
    if not new:
        return
    use_tenant(ss.get("tenant_id"))  # callbacks run before the page body sets it
    ss.editing = None
    if not admit(new):  # over a usage limit: the conversation is left as it was
        return
    fork = next((t["checkpoint_id"] for t in reversed(ss.turns[:i]) if t.get("checkpoint_id")),
                None)
    if ss.get("thread_id"):
        try:
            store().truncate_to(ss.thread_id, fork)
        except threads.ThreadNotFound:  # deleted or changed in another tab
            ss.thread_id = None
    ss.turns = ss.turns[:i] if ss.get("thread_id") else []
    start_job(new, ss.get("thinking", False), admitted=True)
