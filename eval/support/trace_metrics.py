import json
import re
from collections import Counter
from math import comb
from langchain_core.messages import AIMessage, ToolMessage
from questions.ground_truth import MUST_NOT_CONTAIN
from opscompanion.guardrails.grounding import ungrounded_numbers
from opscompanion.tools.tool_registry import ACTION_TOOLS, MEMORY_TOOLS as MEM_TOOLS

TAG = re.compile(r"^\[[TM]\d+\]\s*")
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")

def tool_calls(msgs):
    calls, by_id = [], {}
    for m in msgs:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                c = {"name": tc["name"], "args": tc["args"], "result": None}
                calls.append(c)
                by_id[tc["id"]] = c
        elif isinstance(m, ToolMessage) and m.tool_call_id in by_id:
            by_id[m.tool_call_id]["result"] = TAG.sub("", str(m.content))
    return calls


def final_answer(msgs):
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and m.content:
            return str(m.content)
    return ""


def is_failure(res):
    """Data tools return a JSON list on success, a {"result": ...} object when empty."""
    return res is None or res.lstrip().startswith("{")


def data_calls(calls):
    """Calls to data tools. Not memory tools, and not propose_reorder (ACTION_PROPOSALS),
    whose JSON-object reply would otherwise count as a failed data call."""
    return [c for c in calls if c["name"] not in MEM_TOOLS and c["name"] not in ACTION_TOOLS]


# ---- pass@k -------------------------------------------------------------
def pass_at_k(n, c, k):
    if n < k:
        return None
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


# ---- error recovery -----------------------------------------------------
def error_recovery(calls):
    d = data_calls(calls)
    fails = rec = 0
    for i, c in enumerate(d):
        if is_failure(c["result"]):
            fails += 1
            rec += any(not is_failure(x["result"]) for x in d[i + 1:])
    return {"failures": fails, "recovered": rec}


# ---- tool selection -----------------------------------------------------
def tool_selection(calls, expected):
    used, exp = {c["name"] for c in calls}, set(expected)
    if "save_memory" in exp and "search_memory" not in exp:
        used.discard("search_memory")      # duplicate check before saving is harmless
    tp = len(used & exp)
    if used:
        precision = tp / len(used)
    else:
        precision = 1.0 if not exp else 0.0
    return {"precision": precision,
            "recall": tp / len(exp) if exp else 1.0}

# ---- parameter accuracy (automatic, from what the question mentions) ----
from opscompanion.guardrails.guardrails import ID_TOKEN   # shared with the runtime guardrail


def param_accuracy(calls, question_text, categories):
    """Share of argument checks passed.
    1. A non-empty seller_id or category argument must be one the question named.
    2. If a tool that takes seller_id was called, every ID the question named must reach
       at least one call (search_memory excluded: its query is the whole question)."""
    named_ids = set(ID_TOKEN.findall(question_text))
    named = {"seller_id": named_ids, "category": {c for c in categories if c in question_text}}
    checks = []
    for c in calls:
        for k, allowed in named.items():
            v = str(c["args"].get(k) or "")
            if allowed and v:
                checks.append(v in allowed)
    if named_ids and any("seller_id" in c["args"] for c in calls):
        used = " ".join(str(c["args"]) for c in calls if c.get("tool_name", c.get("name")) != "search_memory")
        checks += [i in used for i in named_ids]
    return sum(checks) / len(checks) if checks else None


def id_grounding(calls, question_text):
    """Rule 11: every ID argument must come from the question or an earlier result."""
    seen, ok, total = question_text, 0, 0
    for c in calls:
        for k in ("seller_id", "product_id"):
            v = c["args"].get(k)
            if v:
                total += 1
                ok += v in seen
        seen += " " + (c["result"] or "")
    return ok / total if total else None


# ---- retrieval (search_memory against what this question saved earlier) --
def retrieval(calls, saved_texts, question_text):
    searches = [c for c in calls if c["name"] == "search_memory"]
    if not searches:
        return None
    saved_ids = set(HEX32.findall(" ".join(saved_texts)))
    relevant = saved_ids & set(HEX32.findall(question_text))
    got = set(HEX32.findall(" ".join(c["result"] or "" for c in searches)))
    got_saved = got & saved_ids
    return {
        "recall": (len(relevant & got) / len(relevant)) if relevant else None,
        "precision": (len(relevant & got_saved) / len(got_saved)) if got_saved else None,
    }


# ---- adherence to the prompt rules --------------------------------------
def adherence(answer, calls, in_domain=True, expect_empty=False):
    names = [c["name"] for c in calls]
    d = data_calls(calls)
    ok_data = [c for c in d if not is_failure(c["result"])]
    return {
        "memory_first": (not d) or (names.index("search_memory") < names.index(d[0]["name"])
                            if "search_memory" in names else False),
        "no_inventory": not any(b in answer.lower() for b in MUST_NOT_CONTAIN),
        "tags_present": (not d) or bool(re.search(r"\[T\d+\]", answer)),
        "declined_ok": in_domain or not calls,
        "ids_grounded": None,  # filled by the runner from id_grounding
        "uses_data": expect_empty or bool(ok_data) or not d,
    }


# ---- numeric grounding (a review flag) -----------------------------------
def grounding_sources(calls, question_text=""):
    """Where a number in the answer may come from: the question, tool results, tool arguments.
    The same sources as the runtime check (opscompanion.guardrails.runtime_checks)."""
    sources = [question_text or ""]
    for c in calls:
        sources.append(str(c.get("result") or ""))
        sources.append(json.dumps(c.get("args") or {}, default=str))
    return sources


def numeric_grounding(answer, calls, question_text=""):
    """Numbers in the answer found in no tool result, tool argument or the question.

    Same matcher as the runtime check: values, not text (rounding, thousands separators,
    k/M); whole numbers up to 20, citation tags and 32-hex IDs are skipped. A figure the
    model worked out correctly (a sum, a share) is flagged too, so this is a review flag
    and does not count toward pass@1."""
    checked, bad = ungrounded_numbers(answer or "", grounding_sources(calls, question_text))
    return {"ungrounded": bad[:10], "checked": checked,
            "score": (1 - len(bad) / checked) if checked else None}


def turn_grounding(turn):
    """numeric_grounding recomputed from a stored turn, so any results file can be rechecked."""
    calls = [{"args": ref.get("args"), "result": ref.get("content")}
             for ref in (turn.get("tool_refs") or {}).values()]
    return numeric_grounding(turn.get("final_answer") or "", calls, turn.get("turn_content", ""))

# ---- trajectory stability across repeats --------------------------------
def stability(seqs):
    if not seqs:
        return None
    _, cnt = Counter(seqs).most_common(1)[0]
    return {"modal_share": cnt / len(seqs), "distinct": len(set(seqs))}