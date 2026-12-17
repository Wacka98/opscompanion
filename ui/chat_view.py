import streamlit as st

from ui.config import AVATAR
from ui.edit import begin_edit, cancel_edit, confirm_edit
from ui.feedback import render_feedback
from ui.helpers import render_steps, shown, trace_label, typewriter
from ui.jobs import run_job_ui, submit
from ui.styles import logo
from ui.suggestions import suggest_prompts

ss = st.session_state


def render_chat():
    busy = ss.job is not None
    show_trace = ss.get("show_trace", True)

    typed = st.chat_input(
        "Working… press Stop to cancel" if busy else "Ask about stock risk, sellers, delivery delays…",
        disabled=busy)
    if typed and not busy:
        submit(typed)

    # Always a placeholder here, so the elements below keep their places when a run
    # starts: otherwise the first question's old suggestion chips linger, faded,
    # under the new ones for the whole run.
    hero = st.empty()
    if not ss.turns and not busy:
        hero.markdown(
            f"<div class='hero'><div class='hero-mark'>{logo(44)}</div>"
            "<div class='hero-title'>What should we look into?</div>"
            "<div class='hero-sub'>An ops assistant that cites every number it gives you.</div></div>",
            unsafe_allow_html=True)

    animate_last = ss.pop("animate", False)
    last_idx = len(ss.turns) - 1

    for i, t in enumerate(ss.turns):
        is_user = t["role"] == "user"
        with st.chat_message(t["role"], avatar=None if is_user else AVATAR):
            if is_user and ss.editing == i:
                st.text_area("Edit your question", key=f"edit_text_{i}", height=100,
                             label_visibility="collapsed")
                later = len(ss.turns) - (i + 2)
                st.caption(
                    f"Rerunning from here will also remove {later} later message(s)."
                    if later > 0 else "The previous answer will be replaced.")
                c1, c2, _ = st.columns([1.4, 1, 3])
                c1.button("Save & rerun", key=f"save_{i}", type="primary",
                          disabled=busy, on_click=confirm_edit, args=(i,))
                c2.button("Cancel", key=f"cancel_{i}", on_click=cancel_edit)
            elif t.get("stopped"):
                st.caption("⏹ Stopped before an answer was produced. Edit your question or ask something new.")
            elif t.get("error"):
                st.warning(t["error"])
            elif animate_last and not is_user and i == last_idx:
                st.write_stream(typewriter(shown(t["content"])))
            else:
                st.markdown(shown(t["content"]))

            if is_user and ss.editing != i:
                st.button("✎ Edit", key=f"edit_btn_{i}", type="tertiary",
                          disabled=busy, on_click=begin_edit, args=(i,))
            if not is_user and t.get("content") and not t.get("error"):
                render_feedback(i, t, disabled=busy)
            if not is_user and show_trace and t.get("steps"):
                with st.expander(trace_label(len(t["steps"]), t["elapsed"], t.get("thinking", False))):
                    render_steps(t["steps"])

    # Two slots in display order. The suggestion slot is filled BEFORE the live run starts
    # blocking, so the chips show (disabled) while the agent reasons.
    live_slot = st.container()
    sugg_slot = st.container()

    with sugg_slot:
        if busy:
            label = "Suggestions unlock when the answer is ready"
        elif not ss.turns:
            label = "Try asking"
        else:
            label = "Suggested follow-ups"
        st.markdown(f"<div class='sugg-label'>{label}</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        for i, s in enumerate(suggest_prompts(busy, 4)):
            if cols[i % 2].button(s["label"], key=f"sg_{len(ss.turns)}_{i}",
                                  width="stretch", disabled=busy):
                submit(s["prompt"])

    if busy:
        with live_slot:
            with st.chat_message("user"):
                st.markdown(shown(ss.job["prompt"]))
            with st.chat_message("assistant", avatar=AVATAR):
                run_job_ui(ss.job)