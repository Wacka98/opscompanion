import re
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

WINDOW_TURNS = 3
KEY_ARGS = ("category", "seller_id", "state", "days_lookback")
IMPORTANT = re.compile(
    r"\b(i prefer|we prefer|from now on|always|never|remind me|follow up|"
    r"my (business|personal|company|team|region|store)\b|"
    r"our (main|primary|core|key|biggest) \w+|"
    r"we (mainly|mostly|primarily|usually|only) (sell|stock|buy|focus|work)|"
    r"(i|we) (am|are|'m|'re) responsible for)",
    re.IGNORECASE)

def split_turns(messages):
    """Group messages into turns; each turn starts at a HumanMessage."""
    turns, cur = [], []
    for m in messages:
        if isinstance(m, HumanMessage) and cur:
            turns.append(cur)
            cur = []
        cur.append(m)
    if cur:
        turns.append(cur)
    return turns


def compact_turn(turn):
    """Old turn: keep the question and the final answer, drop tool calls and results."""
    final = next((m for m in reversed(turn)
                  if isinstance(m, AIMessage) and m.content and not m.tool_calls), None)
    return [turn[0]] + ([AIMessage(content=final.content)] if final else [])


def build_digest(old_messages):
    """Deterministic: latest value of each key argument used in earlier turns."""
    latest = {}
    for m in old_messages:
        for tc in getattr(m, "tool_calls", None) or []:
            for k in KEY_ARGS:
                if tc["args"].get(k) not in (None, ""):
                    latest[k] = tc["args"][k]
    if not latest:
        return ""
    return ("Established context from earlier in this conversation "
            "(re-run tools for figures; these are arguments, not results): "
            + ", ".join(f"{k}={v}" for k, v in latest.items()))


def prepare_context(messages, n=WINDOW_TURNS):
    """Returns (messages_for_the_llm, digest_text). State is never modified."""
    turns = split_turns(messages)
    if len(turns) <= n:
        return messages, ""
    old, recent = turns[:-n], turns[-n:]
    out = []
    for t in old:
        if IMPORTANT.search(str(t[0].content)):     # importance filter
            out += compact_turn(t)
    out += [m for t in recent for m in t]
    return out, build_digest([m for t in old for m in t])


REPAIR_PREFIX = "[automatic check]"   # graph's guardrail repair note; not a user turn


def _stub(tool_name, args):
    shown = ", ".join(f"{k}={v}" for k, v in (args or {}).items() if v not in (None, ""))
    return (f"Earlier turn: {tool_name}({shown}) was run. Its result is not shown here and "
            f"its tag can't be cited in this turn. Call the tool again if you need its figures.")


def stub_earlier_results(messages, is_memory_tool=lambda name: False):
    """OLD_RESULT_STUBS: data-tool results from turns before the latest user question
    become a one-line stub (tool and arguments, no figures and no tag), so the model
    can't copy uncitable figures from them. Current-turn results and memory results
    are kept. Returns a new list; the messages themselves are never modified."""
    last_q = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)
                  and not str(m.content).startswith(REPAIR_PREFIX)), default=-1)
    calls = {tc["id"]: tc for m in messages[:last_q] if isinstance(m, AIMessage)
             for tc in (m.tool_calls or [])}
    out = []
    for i, m in enumerate(messages):
        if i < last_q and isinstance(m, ToolMessage) and not is_memory_tool(m.name):
            tc = calls.get(m.tool_call_id, {})
            m = ToolMessage(content=_stub(m.name or tc.get("name", "tool"), tc.get("args")),
                            tool_call_id=m.tool_call_id, name=m.name)
        out.append(m)
    return out
