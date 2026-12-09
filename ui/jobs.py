import contextvars
import queue
import threading
import time

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from agent import GRAPH, RECURSION_LIMIT
from opscompanion.db import _default_engine, use_engine
from opscompanion.memory_store import use_tenant
from ui.config import MAX_HISTORY, UI_TIMEOUT, TOOL_LABELS, TIPS
from ui.helpers import clean_content, extract_steps, short_args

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
def _worker(q: queue.Queue, cancel: threading.Event, state_input: dict, n_in: int):
    """Runs the graph off the main thread. Checks the cancel flag between graph steps."""
    try:
        seen = n_in
        stream = GRAPH.stream(state_input,
                              config={"recursion_limit": RECURSION_LIMIT},
                              stream_mode="values")
        try:
            for state in stream:
                if cancel.is_set():
                    break
                msgs = state["messages"]
                for m in msgs[seen:]:
                    q.put(("msg", m))
                seen = max(seen, len(msgs))
        finally:
            getattr(stream, "close", lambda: None)()
        q.put(("done", None))
    except Exception as e:
        q.put(("error", e))


# ---------- job lifecycle ----------
def start_job(prompt: str, thinking: bool):
    if ss.get("job"):
        return
    use_engine(ss.get("engine", _default_engine))  # callbacks run before the page body
    use_tenant(ss.get("tenant_id"))
    input_messages = ss.history + [HumanMessage(content=prompt)]
    q, cancel = queue.Queue(), threading.Event()
    now = time.time()
    ss.job = {"prompt": prompt, "thinking": thinking, "q": q, "cancel": cancel,
              "msgs": [], "state": "running", "error": None, "start": now, "last_event": now}
    ctx = contextvars.copy_context()  # carries the active database and tenant into the thread
    threading.Thread(
        target=ctx.run,
        args=(_worker, q, cancel, {"messages": input_messages, "thinking": thinking},
              len(input_messages)),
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

    ss.turns.append({"role": "user", "content": job["prompt"]})
    ss.turns.append({"role": "assistant", "content": final or "", "steps": steps,
                     "elapsed": elapsed, "error": err, "thinking": job["thinking"]})
    if final:
        ss.history += [HumanMessage(content=job["prompt"]), AIMessage(content=final)]
        ss.history = ss.history[-MAX_HISTORY:]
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

        if kind == "msg":
            job["msgs"].append(payload)
            job["last_event"] = now
            draw()
        elif kind == "done":
            job["state"] = "done"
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