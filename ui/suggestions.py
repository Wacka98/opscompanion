# ui/suggestions.py
# Suggestion chips: memory first, then follow-ups for the tools just used, then starters.
import streamlit as st

from opscompanion.memory.session_summary import SAVED_NOTE
from opscompanion.tools.tools import _memory_store  # the one MemoryStore instance the agent already uses
from ui.config import EXAMPLES, FOLLOWUPS, GENERIC
from ui.helpers import shown

ss = st.session_state


def memory_suggestions(busy: bool, n: int = 2) -> list[dict]:
    """Suggestions built from long-term (Qdrant) memory, searched with the last question.
    Cached per conversation length, and never queried while a run is in flight."""
    key = len(ss.turns)
    cached = ss.get("mem_sugg")
    if busy:
        return list(cached[1]) if cached else []
    if cached and cached[0] == key:
        return list(cached[1])

    last_user = next((t["content"] for t in reversed(ss.turns) if t["role"] == "user"), None)
    try:
        if last_user:
            hits = _memory_store.retrieve_relevant(last_user, k=4, min_score=0.3)
        else:
            hits = _memory_store.recent(k=4)   # empty screen: show latest saved notes
    except Exception:
        hits = []

    asked = {t["content"] for t in ss.turns if t["role"] == "user"}
    out = []
    for h in hits:
        fact = str(h).strip()
        if not fact:
            continue
        prompt = SAVED_NOTE + fact
        if prompt in asked:
            continue
        short = fact if len(fact) <= 70 else fact[:67].rstrip() + "…"
        out.append({"label": f"🧠 {shown(short)}", "prompt": prompt})
        if len(out) >= n:
            break
    ss.mem_sugg = (key, out)
    return list(out)


def suggest_prompts(busy: bool, n: int = 4) -> list[dict]:
    asked = {t["content"] for t in ss.turns if t["role"] == "user"}
    items = memory_suggestions(busy)                      # 1) vector memory first
    seen = {i["prompt"] for i in items}

    last = next((t for t in reversed(ss.turns) if t["role"] == "assistant"), None)
    pool = []
    if last:                                              # 2) follow-ups for the tools just used
        for s in last.get("steps") or []:
            pool += FOLLOWUPS.get(s["tool"], [])
    pool += EXAMPLES + GENERIC                            # 3) starters
    for p in pool:
        if p not in asked and p not in seen:
            items.append({"label": p, "prompt": p})
            seen.add(p)
    return items[:n]