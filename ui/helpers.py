import json
import re
import time

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage


def shown(text: str) -> str:
    """Stored text as its owner sees it: the signed-in tenant's personal data tokens
    ([phone:1], [email:2]) turned back into their values (opscompanion/storage/pii_vault.py)."""
    from opscompanion.storage import pii_vault
    return pii_vault.detokenize(text, st.session_state.get("tenant_id"))


def clean_content(content: str) -> str:
    if "<think>" in content:
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    return content.strip()


def extract_steps(new_messages: list) -> list[dict]:
    """Pair each tool call with its result, in order."""
    steps, by_id = [], {}
    for msg in new_messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                step = {"tool": tc["name"], "args": tc["args"], "result": None}
                steps.append(step)
                by_id[tc["id"]] = step
        elif isinstance(msg, ToolMessage):
            step = by_id.get(msg.tool_call_id)
            if step is None:
                continue
            try:
                step["result"] = json.loads(msg.content)
            except Exception:
                step["result"] = msg.content
    return steps


def render_steps(steps: list[dict]):
    if not steps:
        st.caption("No tools called.")
        return
    for i, s in enumerate(steps, 1):
        st.markdown(f"**{i}. `{s['tool']}`**")
        st.json(s["args"], expanded=False)
        r = s["result"]
        if isinstance(r, list):
            st.caption(f"↳ returned {len(r)} records")
            st.json(r[:5], expanded=False)
        elif isinstance(r, dict):
            st.json(r, expanded=False)
        else:
            st.caption(f"↳ {str(r)[:300]}")


def short_args(args: dict) -> str:
    shown = {k: v for k, v in args.items() if v not in ("", None)}
    return ", ".join(f"{k}={v!r}" for k, v in shown.items())[:80]


def typewriter(text: str):
    for word in re.split(r"(\s+)", text):
        yield word
        time.sleep(0.008)


def trace_label(n: int, secs: float, thinking: bool) -> str:
    return f"🔍 Tool trace · {n} calls · {secs:.1f}s" + (" · 🧠" if thinking else "")