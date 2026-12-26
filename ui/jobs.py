import contextvars
import queue
import threading
import time

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from agent import RECURSION_LIMIT
from opscompanion.usage import limits
from opscompanion.storage import pii_vault, threads
from opscompanion.storage.db import _default_engine, use_engine
from opscompanion.actions.actor import use_actor
from opscompanion.memory.memory_store import use_tenant
from opscompanion.telemetry.observability import trace_ids, turn_span
from ui.config import UI_TIMEOUT, TOOL_LABELS, TIPS
from ui.helpers import clean_content, extract_steps, short_args
from ui.threads import store

ss = st.session_state


# ---------- progress text ----------
def progress_lines(msgs: list) -> list[str]:
    lines, idx = [], {}
    for m in msgs:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                label = TOOL_LABELS.get(tc["name"], tc["name"])
                args = short_args(tc["args"])
                lines.append(f"⏳ **{label}**" + (f" · `{args}`" if args else ""))
                idx[tc["id"]] = len(lines) - 1
        elif isinstance(m, ToolMessage):
            i = idx.get(m.tool_call_id)
            if i is not None:
                lines[i] = lines[i].replace("⏳", "✅", 1)
    return lines


def phase_label(msgs: list) -> str:
    if not msgs:
        return "Reading your question"
    last = msgs[-1]
    if isinstance(last, ToolMessage):
        return "Reading the results"
    if isinstance(last, AIMessage):
        if getattr(last, "tool_calls", None):
            name = last.tool_calls[-1]["name"]
            return TOOL_LABELS.get(name, name)
        return "Writing the answer"
    return "Working"


# ---------- worker thread ----------
def _worker(q: queue.Queue, cancel: threading.Event, graph, state_input: dict, config: dict,
            n_in: int):
    """Runs one turn with the account (tenant GUID) and the conversation (thread id) on
    its trace spans, as Phoenix's user.id and session.id, and counts its model tokens
    against the account's usage limits. The turn's spans nest under one chat.turn span,
    whose id is reported first, so feedback on the answer can be attached to it."""
    ids = config.get("configurable", {})
    with trace_ids(user_id=ids.get("tenant_id"), session_id=ids.get("thread_id")), \
            limits.count_tokens(ids.get("tenant_id")), \
            turn_span(ids.get("tenant_id"), ids.get("thread_id")) as span_id:
        q.put(("span", span_id))
        _run(q, cancel, graph, state_input, config, n_in)


def _run(q: queue.Queue, cancel: threading.Event, graph, state_input: dict, config: dict,
         n_in: int):
    """Runs the graph off the main thread. Checks the cancel flag between graph steps.
    Reports the checkpoint the run ended at, so only a completed turn moves the head."""
    try:
        seen, end = n_in, None
        stream = graph.stream(state_input, config=config, stream_mode=["values", "checkpoints"])
        try:
            for mode, ev in stream:
                if cancel.is_set():
                    break
                if mode == "checkpoints":
                    if not ev["next"]:  # the run reached the end of the graph
                        end = (ev["config"]["configurable"]["checkpoint_id"],
                               len(ev["values"].get("messages", [])))
                    continue
                msgs = ev["messages"]
                for m in msgs[seen:]:
                    q.put(("msg", m))
                seen = max(seen, len(msgs))
        finally:
            getattr(stream, "close", lambda: None)()
        q.put(("done", None if cancel.is_set() else end))
    except Exception as e:
        q.put(("error", e))


# ---------- job lifecycle ----------
def admit(prompt: str) -> bool:
    """Check and count the question against the account's usage limits (Redis).
    Refused: the question and the reason are shown in the chat, not stored, and
    nothing is sent to the model."""
    decision = limits.admit_question(ss.get("tenant_id"))
    if not decision.allowed:
        ss.turns.append({"role": "user", "content": prompt})
        ss.turns.append({"role": "assistant", "content": "", "steps": [], "elapsed": 0.0,
                         "error": decision.message, "thinking": ss.get("thinking", False)})
    return decision.allowed


def start_job(prompt: str, thinking: bool, admitted: bool = False):
    if ss.get("job"):
        return
    if not admitted and not admit(prompt):
        return
    use_engine(ss.get("engine", _default_engine))  # callbacks run before the page body
    use_tenant(ss.get("tenant_id"))
    use_actor(ss.get("user_id"))   # who may be offered propose_reorder (ACTION_PROPOSALS)
    # Personal data becomes this tenant's tokens before anything stores or sends it: the
    # conversation, its title, memory, traces and the model see "[phone:1]", only the
    # owner's screen shows the number (opscompanion/storage/pii_vault.py).
    stored = pii_vault.tokenize(prompt, ss.get("tenant_id"))
    convs = store()
    if ss.get("thread_id"):
        try:
            config, parent, n_prev = convs.run_config(ss.thread_id)  # owner check
        except threads.ThreadNotFound:  # deleted in another tab: start afresh
            ss.thread_id, ss.turns = None, []
    if not ss.get("thread_id"):
        ss.thread_id = convs.create(stored).thread_id
        config, parent, n_prev = convs.run_config(ss.thread_id)
    config["recursion_limit"] = RECURSION_LIMIT
    # Only the new question: the checkpointer holds the rest of the conversation,
    # tool calls and results included (the same history the eval passes).
    state_input = {"messages": [HumanMessage(content=stored)], "thinking": thinking}
    q, cancel = queue.Queue(), threading.Event()
    now = time.time()
    ss.job = {"prompt": prompt, "stored": stored, "thinking": thinking, "q": q, "cancel": cancel,
              "msgs": [], "state": "running", "error": None, "start": now, "last_event": now,
              "thread_id": ss.thread_id, "parent": parent, "end": None, "span_id": None}
    ctx = contextvars.copy_context()  # carries the active database, tenant and user into the thread
    threading.Thread(
        target=ctx.run,
        args=(_worker, q, cancel, convs.graph, state_input, config, n_prev + 1),
        daemon=True,
    ).start()


def submit(prompt: str):
    """Start a run from a typed prompt or a clicked suggestion."""
    ss.editing = None
    start_job(prompt, ss.get("thinking", False))
    st.rerun()  # redraw immediately in busy mode


def stop_job():
    """Stop-button callback: flag the worker to halt, free the UI, keep what already ran."""
    job = ss.get("job")
    if not job:
        return
    job["cancel"].set()
    ss.turns.append({"role": "user", "content": job["prompt"]})
    ss.turns.append({"role": "assistant", "content": "", "stopped": True,
                     "steps": extract_steps(job["msgs"]),
                     "elapsed": time.time() - job["start"], "error": None,
                     "thinking": job["thinking"]})
    ss.job = None


def finish_job(job: dict):
    msgs = job["msgs"]
    steps = extract_steps(msgs)
    elapsed = time.time() - job["start"]
    err = None
    if job["state"] == "error":
        e = job["error"]
        name = type(e).__name__
        if name == "GraphRecursionError":
            err = "The agent got stuck in a loop and was stopped. Try rephrasing or narrowing the question."
        elif isinstance(e, TimeoutError):
            err = "The backend took too long to respond. Please try again."
        else:
            err = f"Backend error: {name}: {e}"
    final = None
    if not err:
        for m in reversed(msgs):
            if isinstance(m, AIMessage) and m.content:
                final = clean_content(m.content)
                break
        if not final:
            err = "I wasn't able to generate a response. Please try rephrasing."
    checkpoint_id = None
    if final:  # a completed turn: its last checkpoint becomes the conversation's head
        try:
            if not job["end"]:
                raise threads.ThreadChanged("the run ended without a final checkpoint")
            cp, n = job["end"]
            store().record_turn(job["thread_id"], job["parent"], cp, n, question=job.get("stored", job["prompt"]),
                                elapsed=elapsed, thinking=job["thinking"], span_id=job["span_id"])
            checkpoint_id = cp
        except (threads.ThreadChanged, threads.ThreadNotFound):
            final, err = None, ("This conversation changed or was deleted in another tab, "
                                "so this answer wasn't saved. Open it again from the sidebar.")

    ss.turns.append({"role": "user", "content": job["prompt"]})
    ss.turns.append({"role": "assistant", "content": final or "", "steps": steps,
                     "elapsed": elapsed, "error": err, "thinking": job["thinking"],
                     "checkpoint_id": checkpoint_id,
                     "span_id": job["span_id"] if checkpoint_id else None})
    if final:
        ss.animate = True
    ss.job = None
    st.rerun()  # redraw in idle mode: input, suggestions and edit buttons unlock


def run_job_ui(job: dict):
    """Attach to the running job and draw live progress. Safe to re-attach after a rerun
    (for example after the user visited the Data tab and came back)."""
    status = st.status("Reasoning deeply…" if job["thinking"] else "Working on it…", expanded=True)
    with status:
        log = st.empty()
    tip = st.empty()
    st.button("⏹  Stop", key="stop_btn", on_click=stop_job)

    def draw():
        lines = progress_lines(job["msgs"])
        log.markdown("\n\n".join(lines) if lines else "⏳ Reading your question…")

    draw()
    while job["state"] == "running":
        try:
            kind, payload = job["q"].get(timeout=0.4)
        except queue.Empty:
            kind, payload = None, None
        now = time.time()

        if kind == "span":
            job["span_id"] = payload
        elif kind == "msg":
            job["msgs"].append(payload)
            job["last_event"] = now
            draw()
        elif kind == "done":
            job["state"], job["end"] = "done", payload
        elif kind == "error":
            job["state"], job["error"] = "error", payload
        elif now - job["start"] > UI_TIMEOUT:
            job["cancel"].set()
            job["state"] = "error"
            job["error"] = TimeoutError(f"No response after {UI_TIMEOUT}s")

        if job["state"] != "running":
            break

        elapsed = now - job["start"]
        status.update(label=f"{phase_label(job['msgs'])} · {elapsed:.0f}s")
        idle = now - job["last_event"]
        if idle > 6:
            msg = TIPS[int(elapsed // 7) % len(TIPS)]
            if idle > 25:
                msg = "Still working. Free-tier providers sometimes pause for a rate-limit window, which is normal."
            tip.markdown(f"<div class='tip'>💡 {msg}</div>", unsafe_allow_html=True)
        else:
            tip.empty()

    tip.empty()
    finish_job(job)