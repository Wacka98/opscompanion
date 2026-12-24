"""ROW_REPAIR (off by default): a table row that names a seller or product ID must carry
figures from the tool result that lists that ID.

The case is q38 turn 12 of the 12 Dec `head` sweep: an RJ supplier ranking (T2) padded
with sellers and figures from the same turn's reorder result (T4).
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from opscompanion import graph as graph_module
from opscompanion.guardrails.guardrails import mismatched_rows, verify_response
from opscompanion.settings import SWITCHES

QUESTION = "Cross-check the top supplier quality rankings against what's in memory, then suggest a reorder for ferramentas_jardim."
RJ = [("83e197e95a1bbabc8c75e883ed016c47", 46, -13.5, 2.2, 4.8), ("5bffbafbb22daf6d3bfc216a46db8708", 21, -16.2, 0.0, 4.76),
      ("516e7738a1b2c3d4e5f60718293a4b5c", 74, -18.4, 5.4, 4.64), ("1caf2832a1b2c3d4e5f60718293a4b5c", 33, -11.1, 9.1, 4.61),
      ("e882b2a2a1b2c3d4e5f60718293a4b5c", 57, -18.5, 0.0, 4.58)]
REORDER = [("37eb69aca8718e843d897aa7b82f462d", "0b36063d5818f81ccb94b54adfaebbf5", 15, 20.0, -20.5),
           ("913eefa4eb54c8a9bcb9871dfd94a0ca", "71dc18fd8cbf5fd77f45dd8b427abb34", 9, 12.0, -17.8),
           ("9766505cde62429c3629bb6411cd9dc4", "9c690ceacd5c66731bf443ea810195cb", 7, 9.0, -14.4)]
REFS = {
    "M1": {"tool_name": "search_memory", "args": {"query_text": QUESTION}, "content": "No relevant memories found."},
    "T2": {"tool_name": "analyze_supplier_quality", "args": {"min_orders": 20, "state": "RJ", "top_n": 5},
           "content": json.dumps([{"seller_id": s, "state": "RJ", "total_orders": o, "avg_delay_days": d, "late_pct": l,
                                   "avg_review_score": rv, "quality_tier": "TIER_1"} for s, o, d, l, rv in RJ])},
    "T4": {"tool_name": "suggest_reorder", "args": {"category": "ferramentas_jardim", "days_lookback": 3650},
           "content": json.dumps([{"product_id": p, "best_seller_id": s, "units_sold_lookback": u, "recommended_qty": q,
                                   "seller_review_score": 5.0, "seller_avg_delay": d} for p, s, u, q, d in REORDER])},
}
HEADER = "| Rank | Seller ID | Total orders | Avg. delay (days) | Late-pct | Avg. review | Tier |\n|------|-----|---|---|---|---|---|\n"
# The answer as given (minus signs as the model wrote them): rows 2-5 are wrong.
PADDED = HEADER + (
    "| 1 | 83e197e95a1bbabc8c75e883ed016c47 | 46 | \u201313.5 | 2.2 % | 4.8 | TIER_1 |\n"
    "| 2 | 5bffbafbb22daf6d3bfc216a46db8708 | 21 | \u201316.2 | 1.9 % | 4.7 | TIER_1 |\n"
    "| 3 | 0b36063d5818f81ccb94b54adfaebbf5 | 18 | \u201320.5 | 1.7 % | 5.0 | TIER_1 |\n"
    "| 4 | 71dc18fd8cbf5fd77f45dd8b427abb34 | 17 | \u201317.8 | 2.4 % | 5.0 | TIER_1 |\n"
    "| 5 | 9c690ceacd5c66731bf443ea810195cb | 15 | \u201314.4 | 2.0 % | 5.0 | TIER_1 |\n\nSource: [T2]\n")
CORRECT = HEADER + "".join(f"| {i} | {s} | {o} | {d} | {l} % | {rv} | TIER_1 |\n" for i, (s, o, d, l, rv) in enumerate(RJ, 1)) + (
    "\nSource: [T2]\n\n| Product | Best seller | Qty | Avg delay |\n|---|---|---|---|\n"
    + "".join(f"| {p} | {s} | {q:g} | {d} |\n" for p, s, _, q, d in REORDER) + "\nSource: [T4]\n")


def test_off_by_default():
    assert SWITCHES["ROW_REPAIR"] is False


def test_padded_supplier_table_is_flagged_row_by_row():
    rows = mismatched_rows(PADDED, REFS, QUESTION)
    assert [(r["id"][:8], r["tags"], r["numbers"]) for r in rows] == [
        ("5bffbafb", ["T2"], ["1.9", "4.7"]),      # a T2 seller with wrong figures
        ("0b36063d", ["T4"], ["1.7"]),             # reorder sellers dressed up as supplier rows
        ("71dc18fd", ["T4"], ["2.4"]),
        ("9c690cea", ["T4"], ["2.0"]),
    ]


def test_correct_rows_pass_even_when_one_answer_uses_two_tools():
    assert mismatched_rows(CORRECT, REFS, QUESTION) == []
    two_tools_one_table = ("| Seller | Orders or qty |\n|---|---|\n| 83e197e95a1bbabc8c75e883ed016c47 | 46 |\n"
                           "| 37eb69aca8718e843d897aa7b82f462d | 20 |\n")
    assert mismatched_rows(two_tools_one_table, REFS, QUESTION) == []


def test_ignores_rows_without_known_ids_memory_and_arguments():
    # only the tool that lists the row's ID counts: 3,650 is the reorder call's argument
    assert mismatched_rows("| 83e197e95a1bbabc8c75e883ed016c47 | 3,650 |", REFS)[0]["numbers"] == ["3650"]
    text = ("| ID | Figures |\n|---|---|\n| ffffffffffffffffffffffffffffffff | 999 |\n"   # ID in no tool result
            "| 37eb69aca8718e843d897aa7b82f462d | 15 sold over 3,650 days |\n")             # its call's argument counts
    assert mismatched_rows(text, REFS, QUESTION) == []
    memory_only = {"M1": {"tool_name": "search_memory", "args": {},
                          "content": "Seller 83e197e95a1bbabc8c75e883ed016c47 had 46 orders"}}
    assert mismatched_rows("| 83e197e95a1bbabc8c75e883ed016c47 | 99 |", memory_only) == []


def names(r):
    return [v["name"] for v in r.contract_violations]


def test_contract_only_with_the_switch_on(monkeypatch):
    monkeypatch.setenv("ROW_REPAIR", "0")
    assert "row_figures_match_tool" not in names(verify_response(PADDED + " [T4]", REFS, QUESTION))
    monkeypatch.setenv("ROW_REPAIR", "1")
    r = verify_response(PADDED + " [T4]", REFS, QUESTION)
    (v,) = [v for v in r.contract_violations if v["name"] == "row_figures_match_tool"]
    assert "5bffbafbb22daf6d3bfc216a46db8708 ([T2]: 1.9, 4.7)" in v["repair"]
    assert "0b36063d5818f81ccb94b54adfaebbf5 ([T4]: 1.7)" in v["repair"]
    assert "9c690cea" not in v["repair"]                       # at most three rows are listed
    assert "row_figures_match_tool" not in names(verify_response(CORRECT, REFS, QUESTION))


# ---------- the repair in agent_node ----------
class _Model:
    def __init__(self, seen, answers):
        self.seen, self.answers = seen, answers

    def invoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content=self.answers[min(len(self.seen) - 1, len(self.answers) - 1)])


@pytest.fixture
def run_turn(monkeypatch):
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")
    monkeypatch.setattr(graph_module, "BACKEND_MODE", "ollama")
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", True)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)

    def run(switch):
        monkeypatch.setenv("ROW_REPAIR", switch)
        monkeypatch.setenv("RANKING_TABLE_FIX", "0")   # it would fix this table before the check sees it
        monkeypatch.setenv("NUMBER_REPAIR", "0")   # its own check would also catch these rows
        seen = []
        model = _Model(seen, [PADDED + " [T4]", CORRECT])
        monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: model)
        calls = [{"name": REFS[tag]["tool_name"], "args": REFS[tag]["args"], "id": f"c{tag}", "type": "tool_call"}
                 for tag in ("M1", "T2", "T4")]
        messages = [HumanMessage(QUESTION), AIMessage(content="", tool_calls=calls)] + [
            ToolMessage(content=f"[{tag}] {REFS[tag]['content']}", tool_call_id=f"c{tag}") for tag in ("M1", "T2", "T4")]
        out = graph_module.agent_node({"messages": messages, "thinking": False, "tool_refs": REFS})
        return seen, str(out["messages"][-1].content)
    return run


def test_on_a_wrong_row_gets_one_repair_and_the_corrected_answer_is_kept(run_turn):
    seen, final = run_turn("1")
    assert len(seen) == 2
    note = seen[1][-1]
    assert isinstance(note, HumanMessage) and note.content.startswith("[automatic check]")
    assert "5bffbafbb22daf6d3bfc216a46db8708" in note.content
    assert final == CORRECT


def test_off_the_first_answer_stands(run_turn):
    seen, final = run_turn("0")
    assert len(seen) == 1 and final == PADDED + " [T4]"
