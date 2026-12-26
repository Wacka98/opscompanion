"""Eval number check: eval/trace_metrics.numeric_grounding uses the runtime check's matcher,
and eval/metrics_v2.review_numbers lists the flagged answers for a hand check.

The cases are the two slips of 12 Dec (q38 turn 10): RJ "\u224824%" in `head` and the made-up
MG row in `share2`; both were found by hand at first.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import metrics_v2  # noqa: E402
from support import trace_metrics as tm  # noqa: E402

QUESTION = "Given regional demand for cama_mesa_banho and its stock risk, should we reorder?"
ARGS = {"category": "cama_mesa_banho", "group_by": "state"}
ROWS = json.dumps([
    {"region": "SP", "total_orders": 4347, "order_share_pct": 46.9, "total_revenue": 472238.07,
     "revenue_share_pct": 46.1, "avg_delivery_days": 9.2},
    {"region": "RJ", "total_orders": 1357, "order_share_pct": 14.6, "total_revenue": 144251.79,
     "revenue_share_pct": 14.1, "avg_delivery_days": 16.6},
    {"region": "MG", "total_orders": 1120, "order_share_pct": 12.1, "total_revenue": 128760.49,
     "revenue_share_pct": 12.6, "avg_delivery_days": 13.4},
])
CALLS = [{"name": "get_regional_demand", "args": ARGS, "result": ROWS}]
MG_ROW = ("| SP | 4,347 | 46.9\u202f% | 9.2\u202fdays |\n| RJ | 1,357 | 14.6\u202f% | 16.6\u202fdays |\n"
          "| MG | 1,245 | 13.5\u202f% | 9.8\u202fdays |")
RJ_24 = "RJ accounts for 1,357 orders (\u2248 24 % of all cama_mesa_banho orders) [T2]"


def test_made_up_row_is_flagged_and_the_true_rows_are_not():
    g = tm.numeric_grounding(MG_ROW, CALLS, QUESTION)
    assert g["ungrounded"] == ["1245", "13.5", "9.8"]
    assert g["checked"] == 9 and round(g["score"], 3) == round(1 - 3 / 9, 3)


def test_share_worked_out_from_the_top_rows_is_flagged():
    g = tm.numeric_grounding(RJ_24, CALLS, QUESTION)
    assert g["ungrounded"] == ["24"]


def test_numbers_from_the_tool_arguments_and_the_question_count_as_grounded():
    calls = [{"name": "check_stock_risk", "args": {"category": "x", "days_lookback": 3650}, "result": "[]"}]
    assert tm.numeric_grounding("Over the last 3,650 days.", calls, "")["ungrounded"] == []
    assert tm.numeric_grounding("You asked about 365 days.", [], "Sales over 365 days?")["ungrounded"] == []


def test_nothing_to_check_gives_no_score():
    g = tm.numeric_grounding("Reorder 10 units of the top product [T2].", CALLS, QUESTION)
    assert g == {"ungrounded": [], "checked": 0, "score": None}


def test_turn_grounding_reads_a_stored_turn():
    turn = {"turn_content": QUESTION, "final_answer": MG_ROW,
            "tool_refs": {"T2": {"tool_name": "get_regional_demand", "args": ARGS, "content": ROWS}}}
    assert tm.turn_grounding(turn)["ungrounded"] == ["1245", "13.5", "9.8"]


def _rec(qid, thinking, run, answer):
    turn = {"turn_content": QUESTION, "final_answer": answer,
            "tool_refs": {"T2": {"tool_name": "get_regional_demand", "args": ARGS, "content": ROWS}}}
    no_tools = {"turn_content": "Hello", "final_answer": "Hi, 12,345 things.", "tool_refs": {}}
    return {"id": qid, "thinking": thinking, "run": run, "turns": [no_tools, turn]}


def test_review_list_counts_answers_and_groups_identical_runs(capsys):
    recs = ([_rec("q38", False, r, RJ_24) for r in range(3)]
            + [_rec("q38", True, r, MG_ROW) for r in (0, 2)]
            + [_rec("q38", True, 1, "SP has 4,347 orders [T2].")])
    metrics_v2.review_numbers(recs)
    out = capsys.readouterr().out
    assert "thinking off: 3 of 3 answers flagged (100.0%)" in out
    assert "thinking on : 2 of 3 answers flagged (66.7%)" in out
    assert "q38 off turn  2, runs 0,1,2: 24" in out
    assert "q38 on  turn  2, runs 0,2: 1245, 13.5, 9.8" in out
    assert "12345" not in out          # turns without tool results are not checked
