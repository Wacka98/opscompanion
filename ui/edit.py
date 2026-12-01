import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from ui.config import MAX_HISTORY
from ui.jobs import start_job

ss = st.session_state


def rebuild_history(turns: list) -> list:
    """Agent history = only the successful user/assistant pairs among the given turns."""
    hist = []
    for u, a in zip(turns[0::2], turns[1::2]):
        if a.get("content") and not a.get("error") and not a.get("stopped"):
            hist += [HumanMessage(content=u["content"]), AIMessage(content=a["content"])]
    return hist[-MAX_HISTORY:]


def begin_edit(i: int):
    if ss.get("job"):
        return
    ss.editing = i
    ss[f"edit_text_{i}"] = ss.turns[i]["content"]


def cancel_edit():
    ss.editing = None


def confirm_edit(i: int):
    """Truncate the conversation back to turn i and rerun with the edited text."""
    if ss.get("job"):
        return
    new = (ss.get(f"edit_text_{i}") or "").strip()
    if not new:
        return
    ss.turns = ss.turns[:i]
    ss.history = rebuild_history(ss.turns)
    ss.editing = None
    start_job(new, ss.get("thinking", False))