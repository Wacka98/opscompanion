"""NUMBER_REPAIR (on by default since 21 Dec): every figure in a table row must appear in some tool
result, tool argument or the question; otherwise the model gets one repair note naming
the rows.

The cases are real answers from the 20 Dec `base20` sweep: q38/q39 turn 10 gave RS as
12.8 days (the regional result says 16.7), q13 gave RS as R$66,000 and 12.1 days
(R$60,040.95 and 16.7), and a made-up stock table from `refsave` q47 turn 1.
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from opscompanion import graph as graph_module
from opscompanion.guardrails.guardrails import ungrounded_rows, verify_response
from opscompanion.settings import SWITCHES

QUESTION = "Given regional demand for cama_mesa_banho and its stock risk, should we reorder?"
REGIONS = [("SP", 4347, 472238.12, 9.2), ("RJ", 1357, 144251.79, 16.6), ("MG", 1120, 128760.49, 13.4),
           ("RS", 537, 60040.95, 16.7), ("PR", 398, 45396.67, 12.3)]
REFS = {
    "M1": {"tool_name": "search_memory", "args": {"query_text": QUESTION}, "content": "No relevant memories found."},
    "T2": {"tool_name": "get_regional_demand", "args": {"category": "cama_mesa_banho", "days_lookback": 3650},
           "content": json.dumps([{"region": r, "total_orders": o, "total_revenue": v, "avg_delivery_days": d}
                                  for r, o, v, d in REGIONS])},
}
HEADER = "| State | Orders | Revenue (R$) | Avg delivery days |\n|---|---|---|---|\n"
CORRECT = HEADER + "".join(f"| {r} | {o:,} | {round(v):,} | {d} |\n" for r, o, v, d in REGIONS) + "\nSource: [T2]\n"
WRONG = CORRECT.replace("| RS | 537 | 60,041 | 16.7 |", "| RS | 537 | 66 000 | 12.1 |")


def test_on_by_default():
    assert SWITCHES["NUMBER_REPAIR"] is True


def test_the_wrong_rs_row_is_flagged():
    assert WRONG != CORRECT
    assert ungrounded_rows(WRONG, REFS, QUESTION) == [{"row": "RS", "numbers": ["66000", "12.1"]}]


def test_correct_tables_rounding_and_arguments_pass():
    assert ungrounded_rows(CORRECT, REFS, QUESTION) == []
    # rounded values, a k suffix and the call's own lookback (3,650 days) are fine
    assert ungrounded_rows("| SP | 472k | 9 | last 3,650 days |", REFS, QUESTION) == []


def test_uuid_style_ids_and_approximate_figures_are_not_checked():
    row = "| f25b4b41\u2011194b\u20113701\u201120c4\u20112e1b19bd2a8a | RJ | \u2248 31 % | ~ 1,500 |"
    assert ungrounded_rows(row, REFS, QUESTION) == []


def test_prose_figures_are_left_alone():
    prose = CORRECT + "\nA drop below 3.5 in reviews, on a 1.0-5.0 scale, over the next 30 days would matter.\n"
    assert ungrounded_rows(prose, REFS, QUESTION) == []


def test_a_made_up_table_is_flagged_and_ids_are_shortened():
    made_up = ("| Product ID | Units Sold | Risk |\n|---|---|---|\n| 12345 | 8,200 | High |\n"
               "| ffffffffffffffffffffffffffffffff | 999 | High |\n")
    assert ungrounded_rows(made_up, REFS, QUESTION) == [
        {"row": "12345", "numbers": ["12345", "8200"]}, {"row": "ffffffff…", "numbers": ["999"]}]


def names(r):
    return [v["name"] for v in r.contract_violations]


def test_contract_only_with_the_switch_on(monkeypatch):
    monkeypatch.setenv("NUMBER_REPAIR", "0")
    assert "table_figures_from_tools" not in names(verify_response(WRONG, REFS, QUESTION))
    monkeypatch.setenv("NUMBER_REPAIR", "1")
    (v,) = [v for v in verify_response(WRONG, REFS, QUESTION).contract_violations
            if v["name"] == "table_figures_from_tools"]
    assert "RS (66000, 12.1)" in v["repair"]
    assert "table_figures_from_tools" not in names(verify_response(CORRECT, REFS, QUESTION))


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

    def run(switch, answers):
        monkeypatch.setenv("NUMBER_REPAIR", switch)
        seen = []
        model = _Model(seen, answers)
        monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: model)
        calls = [{"name": REFS[tag]["tool_name"], "args": REFS[tag]["args"], "id": f"c{tag}", "type": "tool_call"}
                 for tag in ("M1", "T2")]
        messages = [HumanMessage(QUESTION), AIMessage(content="", tool_calls=calls)] + [
            ToolMessage(content=f"[{tag}] {REFS[tag]['content']}", tool_call_id=f"c{tag}") for tag in ("M1", "T2")]
        out = graph_module.agent_node({"messages": messages, "thinking": False, "tool_refs": REFS})
        return seen, str(out["messages"][-1].content)
    return run


def test_on_a_wrong_row_gets_one_repair_and_the_corrected_answer_is_kept(run_turn):
    seen, final = run_turn("1", [WRONG, CORRECT])
    assert len(seen) == 2
    note = seen[1][-1]
    assert isinstance(note, HumanMessage) and note.content.startswith("[automatic check]")
    assert "RS (66000, 12.1)" in note.content
    assert final == CORRECT


def test_only_one_repair_per_turn(run_turn):
    seen, final = run_turn("1", [WRONG, WRONG, CORRECT])
    assert len(seen) == 2 and final == WRONG


def test_a_correct_answer_costs_no_extra_call(run_turn):
    seen, final = run_turn("1", [CORRECT])
    assert len(seen) == 1 and final == CORRECT


def test_off_the_first_answer_stands(run_turn):
    seen, final = run_turn("0", [WRONG, CORRECT])
    assert len(seen) == 1 and final == WRONG


def test_an_empty_repair_keeps_the_first_answer(run_turn):
    # q38 turn 10 with thinking on: the repair spent its whole output budget thinking and
    # came back with no text, which used to replace the first answer with nothing
    seen, final = run_turn("1", [WRONG, ""])
    assert len(seen) == 2 and final == WRONG
    seen, final = run_turn("1", [WRONG, "  \n"])
    assert final == WRONG
