"""Thumbs up / down under each saved answer. A thumbs down asks "What was wrong?"
(optional). The vote is kept with the turn and sent to Phoenix (opscompanion.telemetry.feedback)."""
import streamlit as st

from opscompanion.telemetry import feedback
from opscompanion.storage import threads
from opscompanion.memory.memory_store import use_tenant
from ui.threads import store

ss = st.session_state
WIDGET_VOTE = {1: "up", 0: "down", None: "withdrawn"}
VOTE_WIDGET = {"up": 1, "down": 0}


def save(i: int, vote: str, comment: str = "", commented: bool = False) -> None:
    """Send the vote to Phoenix and keep it with the turn (both, whatever Phoenix says)."""
    use_tenant(ss.get("tenant_id"))  # callbacks run before the page body sets it
    t = ss.turns[i]
    rec = {"vote": vote, "comment": feedback.clean_comment(comment) if vote == "down" else "",
           "commented": commented, "sent": feedback.send(t.get("span_id"), vote, comment)}
    t["feedback"] = rec
    try:
        store().set_feedback(ss.thread_id, t["checkpoint_id"], rec)
    except threads.ThreadNotFound:  # deleted or edited away in another tab
        pass


def _on_vote(i: int, key: str) -> None:
    save(i, WIDGET_VOTE.get(ss.get(key)))


def _on_comment(i: int, key: str) -> None:
    save(i, "down", ss.get(key, ""), commented=True)


def render_feedback(i: int, t: dict, disabled: bool = False) -> None:
    """Only for answers saved with a span (those from before feedback existed have none)."""
    cp, span_id = t.get("checkpoint_id"), t.get("span_id")
    if not cp or not span_id:
        return
    fb = t.get("feedback") or {}
    key = f"fb_{cp}"
    st.feedback("thumbs", key=key, default=VOTE_WIDGET.get(fb.get("vote")), disabled=disabled,
                on_change=_on_vote, args=(i, key))
    if fb.get("vote") == "down" and not fb.get("commented"):
        text_key = f"fb_text_{cp}"
        with st.form(f"fb_form_{cp}", border=False):
            st.text_input("What was wrong? (optional)", key=text_key, max_chars=feedback.COMMENT_MAX,
                          placeholder="For example: a number doesn't match the data")
            st.form_submit_button("Send", on_click=_on_comment, args=(i, text_key), disabled=disabled)
    elif fb.get("vote") in ("up", "down"):
        st.caption("Thanks for the feedback." if fb.get("sent")
                   else "Feedback saved; it couldn't be sent to Phoenix just now.")
