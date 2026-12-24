"""RANKING_TABLE_FIX: a supplier ranking table with a seller or figure the ranking didn't return
is filled in from the tool result, by code.

The wrong tables are real answers from the 24 Dec runs: q38 turn 13 (`savefix2`: three sellers
from the previous answer in the RJ top five, and a made-up late rate) and q16 (`actions23`: the
reorder result's best sellers in the overall ranking, one of them twice, with made-up counts).
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from opscompanion import graph as graph_module
from opscompanion.guardrails.guardrails import mismatched_rows, ungrounded_rows
from opscompanion.guardrails.ranking_tables import NOTE, fix_ranking_tables
from opscompanion.settings import SWITCHES
from opscompanion.tools.contracts import TRUNCATION_MARK

QUESTION = ("Cross-check the top supplier quality rankings against what's in memory, then suggest a reorder "
            "for ferramentas_jardim if needed.")
A, B, C, D, E, F = ("83e197e95a1bbabc8c75e883ed016c47", "5bffbafbb22daf6d3bfc216a46db8708",
                    "516e7738bd8f735ac19a010ee5450d8d", "1caf283236cd69af44cbc09a0a1e7d32",
                    "e882b2a25a10b9c057cc49695f222c19", "4869f7a5dfa277a7dca6462dcf3b52b2")
OTHER, BIG, BIGGEST = ("1f50f920176fa81dab994f9023523100", "4a3ca9315b744ce9f8e9374361493884",
                       "6560211a19b47992c3666cc44a7e94c0")
PRODUCT = "422879e10f46682990de24d770e7f83d"


def metrics(seller, orders, delay, late, review, tier="TIER_1", state="RJ"):
    return {"seller_id": seller, "state": state, "total_orders": orders, "avg_delay_days": delay, "late_pct": late,
            "avg_review_score": review, "reviewed_orders": orders, "quality_tier": tier}


RANKING = [metrics(A, 46, -13.5, 2.2, 4.8), metrics(B, 21, -16.2, 0.0, 4.76), metrics(C, 74, -18.4, 5.4, 4.64),
           metrics(D, 33, -11.1, 9.1, 4.61), metrics(E, 57, -18.5, 0.0, 4.58)]
DELIVERY = metrics(BIGGEST, 1819, -10.8, 6.4, 3.98, "TIER_2", "SP")


def ref(tool, rows, **args):
    return {"tool_name": tool, "args": args, "content": json.dumps(rows)}


REFS = {
    "M1": {"tool_name": "search_memory", "args": {"query_text": QUESTION}, "content": "No relevant memories found."},
    "T2": ref("analyze_supplier_quality", RANKING, min_orders=20, seller_id="", state="RJ", top_n=5),
    "T3": ref("suggest_reorder", [{"product_id": PRODUCT, "category": "ferramentas_jardim", "best_seller_id": OTHER,
                                   "units_sold_lookback": 97, "recommended_qty": 126.0, "seller_review_score": 4.19,
                                   "seller_avg_delay": -15.3, "confidence": "HIGH_CONFIDENCE"}],
              category="ferramentas_jardim", days_lookback=180),
}
HEAD = ("| Rank | Seller ID | Total orders | Avg delay (days) | Late‑delivery % | Avg review score | Quality tier |\n"
        "|------|-----------|--------------|------------------|-----------------|------------------|--------------|\n")
FIRST = f"| 1 | {A} | 46 | –13.5 | 2.2 % | 4.8 | TIER_1 |\n"
REORDER = ("\n### Reorder recommendation\n\n| Product ID | Units sold | Recommended qty | Best seller ID | Seller review |\n"
           f"|---|---|---|---|---|\n| {PRODUCT} | 97 | **126** | {OTHER} | 4.19 |\n\n"
           f"Reorder 126 units from seller {OTHER} [T3].\n")
WRONG = ("**Top supplier‑quality rankings for RJ (top 5)**\n\n" + HEAD + FIRST
         + f"| 2 | {B} | 21 | –16.2 | 1.9 % | 4.7 | TIER_1 |\n"
         + f"| 3 | {OTHER} | 1,399 | –9.6 | 10.6 % | 4.14 | TIER_1 |\n"
         + f"| 4 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n"
         + f"| 5 | {BIGGEST} | 1,819 | –10.8 | 6.4 % | 3.98 | TIER_2 |\n" + REORDER)
RIGHT_ROWS = [f"| 1 | {A} | 46 | -13.5 | 2.2% | 4.8 | TIER_1 |", f"| 2 | {B} | 21 | -16.2 | 0.0% | 4.76 | TIER_1 |",
              f"| 3 | {C} | 74 | -18.4 | 5.4% | 4.64 | TIER_1 |", f"| 4 | {D} | 33 | -11.1 | 9.1% | 4.61 | TIER_1 |",
              f"| 5 | {E} | 57 | -18.5 | 0.0% | 4.58 | TIER_1 |"]
CORRECT = ("**Top supplier‑quality rankings for RJ (top 5)**\n\n" + HEAD + FIRST
           + f"| 2 | {B} | 21 | –16.2 | 0 % | 4.8 | TIER 1 |\n| 3 | {C} | 74 | –18.4 | 5.4 % | 4.64 | TIER 1 |\n" + REORDER)
SAID = NOTE["en"].format(tag="T2")


def rows(answer):
    return [line for line in answer.split("\n") if line.startswith("|")][2:]


def fix(table, refs=REFS, question=QUESTION, title="**Top suppliers**\n\n"):
    return fix_ranking_tables(title + table, refs, question)


def test_on_by_default():
    assert SWITCHES["RANKING_TABLE_FIX"] is True


def test_sellers_from_an_earlier_answer_are_replaced_by_the_ranking():
    fixed, tags = fix_ranking_tables(WRONG, REFS, QUESTION)
    assert tags == ["T2"] and rows(fixed)[:5] == RIGHT_ROWS
    assert BIG not in fixed and BIGGEST not in fixed
    assert SAID in fixed
    assert fixed.endswith(REORDER) and fixed.startswith("**Top supplier‑quality rankings for RJ (top 5)**\n\n" + HEAD)
    assert ungrounded_rows(fixed, REFS, QUESTION) == [] and mismatched_rows(fixed, REFS, QUESTION) == []
    assert fix_ranking_tables(fixed, REFS, QUESTION) == (fixed, [])          # nothing left to fix


def test_best_sellers_of_the_reorder_result_are_not_ranked_suppliers():
    # q16: the same seller twice, with 20 orders and no late ones: both made up
    table = HEAD + FIRST + "".join(f"| {n} | {OTHER} | 20 | –15.3 | 0.0 % | 4.19 | TIER_1 |\n" for n in (2, 3))
    fixed, _ = fix(table)
    assert rows(fixed) == RIGHT_ROWS[:3]


def test_a_correct_table_is_left_exactly_as_it_is():
    assert fix_ranking_tables(CORRECT, REFS, QUESTION) == (CORRECT, [])


@pytest.mark.parametrize("cells", [
    "46 | –13.5 | 2.2 % | 4.8 | TIER 1", "46 | −14 days | 2 | 4.80 | Tier 1", "**46** | 13.5 days early | 2,2 % | 4,8 | 1",
    "46 | – | N/A | 4.8 | …",
])
def test_ways_of_writing_a_correct_figure(cells):
    table = HEAD + f"| 1 | `{A}` | {cells} |\n"
    assert fix(table)[1] == []


@pytest.mark.parametrize("orders", ["1,819", "1 819", "1\u202f819", "1.819"])
def test_thousands(orders):
    refs = {"T2": ref("analyze_supplier_quality", [DELIVERY])}
    assert fix(HEAD + f"| 1 | {BIGGEST} | {orders} | –10.8 | 6.4 % | 3.98 | TIER_2 |\n", refs)[1] == []


@pytest.mark.parametrize("cells", [
    "47 | –13.5 | 2.2 % | 4.8 | TIER_1", "46 | 13.5 | 2.2 % | 4.8 | TIER_1", "46 | –13.5 | 2.9 % | 4.8 | TIER_1",
    "46 | –13.5 | 2.2 % | 4.7 | TIER_1", "46 | –13.5 | 2.2 % | 4.8 | TIER_2",
])
def test_one_wrong_figure_is_enough(cells):
    assert rows(fix(HEAD + f"| 1 | {A} | {cells} |\n")[0]) == RIGHT_ROWS[:1]


def test_made_up_and_shortened_ids():
    table = HEAD + FIRST.replace(A, A[:8] + "…") + "| 2 | 7a8b9c0d1e2f3g4h5i6j7k8l9m0n1o2p | 35 | –9.4 | 3.0 | 4.70 | TIER_1 |\n"
    assert rows(fix(table)[0]) == RIGHT_ROWS[:2]
    assert fix(HEAD + FIRST.replace(A, A[:8] + "…"))[1] == []


def test_a_result_cut_short_gives_the_rows_that_are_there():
    refs = {"T2": {**REFS["T2"], "content": json.dumps(RANKING[:2]) + TRUNCATION_MARK + " for context budget]"}}
    assert rows(fix_ranking_tables(WRONG, refs, QUESTION)[0])[:2] == RIGHT_ROWS[:2]
    assert C not in fix_ranking_tables(WRONG, refs, QUESTION)[0]


def test_a_seller_the_delivery_tool_returned_stays_below_the_ranking():
    # q39 turn 9: "Check delivery performance for seller X, and show me the overall top supplier rankings"
    refs = {"T1": ref("get_delivery_performance", [DELIVERY], seller_id=BIGGEST), **REFS}
    asked = f"| 2 | {BIGGEST} | 1,819 | –10.8 | 6.4 % | 3.98 | TIER_2 |\n"
    assert fix(HEAD + FIRST + asked, refs)[1] == []                          # nothing wrong: untouched
    fixed, _ = fix(HEAD + FIRST + asked + f"| 3 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n", refs)
    assert rows(fixed) == RIGHT_ROWS[:2] + [asked.replace("| 2 |", "| – |").strip()]


def test_a_seller_the_user_named_is_never_dropped():
    named = f"| 2 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n"
    question = f"How do the best RJ suppliers compare with {BIG}?"
    assert fix(HEAD + FIRST + named, question=question)[1] == []
    fixed, _ = fix(HEAD + FIRST + named + f"| 3 | {OTHER} | 9 | –1.0 | 1 % | 4.0 | TIER_1 |\n", question=question)
    assert rows(fixed) == RIGHT_ROWS[:2] + [named.replace("| 2 |", "| – |").strip()]


def test_a_selection_or_another_order_keeps_it():
    chosen = f"| 1 | {D} | 33 | –11.1 | 9.1 % | 4.61 | TIER_1 |\n| 2 | {C} | 74 | –18.4 | 5.4 % | 4.64 | TIER_1 |\n"
    assert fix(HEAD + chosen)[1] == []
    fixed, _ = fix(HEAD + chosen.replace("5.4", "8.4") + f"| 3 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n")
    assert rows(fixed) == [RIGHT_ROWS[3].replace("| 4 |", "| 1 |"), RIGHT_ROWS[2].replace("| 3 |", "| 2 |")]


def test_only_a_table_presented_as_the_ranking_is_filled_in():
    unranked = (HEAD + FIRST + f"| 2 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n").replace("| Rank ", "").replace(
        "|------|---", "|---", 1).replace(f"| 1 | {A}", f"| {A}").replace(f"| 2 | {BIG}", f"| {BIG}")
    assert fix(unranked, title="### Supplier‑quality ranking (live data)\n\n")[1] == ["T2"]
    assert fix(unranked, title="### The two sellers side by side\n\n")[1] == []


def test_other_tables_and_turns_without_a_ranking_are_left_alone():
    assert fix(REORDER)[1] == []
    assert fix_ranking_tables(WRONG, {k: v for k, v in REFS.items() if k != "T2"}, QUESTION) == (WRONG, [])
    one = {"T2": ref("analyze_supplier_quality", RANKING[:1], seller_id=A)}   # one seller looked up: not a ranking
    assert fix_ranking_tables(WRONG, one, QUESTION) == (WRONG, [])
    empty = {"T2": ref("analyze_supplier_quality", {"result": "No seller data found for the given parameters."})}
    assert fix_ranking_tables(WRONG, empty, QUESTION) == (WRONG, [])
    none_ranked = HEAD + f"| 1 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n"
    assert fix(none_ranked)[1] == []                                         # shares no seller with the ranking


def test_untidy_rows():
    foreign = f"| 2 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |"
    assert rows(fix(HEAD + FIRST + foreign + " [T2] |\n")[0]) == RIGHT_ROWS[:2]            # a tag after the last cell
    assert rows(fix(HEAD + FIRST + f"| 2 | {BIG} | 1,772 |")[0]) == RIGHT_ROWS[:2]        # cut off inside the table
    more = "| … | … | … | … | … | … | … |\n"
    assert rows(fix(HEAD + FIRST + foreign + "\n" + more)[0]) == RIGHT_ROWS[:2] + [more.strip()]
    short = HEAD + f"| 1 | {A} | 46 |\n" + foreign + "\n"                                  # cells don't line up
    assert fix(short)[1] == []


def test_columns_of_another_kind():
    table = ("| # | Supplier | Orders | Late orders | Review | Note | Source |\n|---|---|---|---|---|---|---|\n"
             f"| 1 | {A} | 46 | 1 | 4.8 | steady | [T2] |\n| 2 | {BIG} | 1,772 | 195 | 3.85 | large | [T2] |\n")
    assert rows(fix(table)[0]) == [f"| 1 | {A} | 46 | 1 | 4.8 | steady | [T2] |", f"| 2 | {B} | 21 | – | 4.76 | – | [T2] |"]


def test_portuguese():
    table = ("| Posição | Vendedor | Pedidos | Atraso médio | % atrasados | Nota média |\n|---|---|---|---|---|---|\n"
             f"| 1 | {A} | 46 | –13,5 dias | 2,2 % | 4,8 |\n| 2 | {BIG} | 1.772 | –8,8 dias | 11,0 % | 3,85 |\n")
    fixed, tags = fix(table)
    assert tags == ["T2"] and rows(fixed)[1] == f"| 2 | {B} | 21 | -16.2 dias | 0.0% | 4.76 |"
    assert NOTE["pt"].format(tag="T2") in fixed


def test_two_rankings_in_one_turn():
    sp = [metrics(BIG, 1772, -8.8, 11.0, 3.85, "TIER_2", "SP"), DELIVERY]
    refs = {**REFS, "T4": ref("analyze_supplier_quality", sp, state="SP")}
    second = HEAD + f"| 1 | {BIG} | 1,772 | –8.8 | 11.0 % | 3.85 | TIER_2 |\n| 2 | {F} | 9 | –1.0 | 1 % | 4.0 | TIER_1 |\n"
    fixed, tags = fix_ranking_tables(WRONG + "\n**Top SP suppliers**\n\n" + second, refs, QUESTION)
    assert tags == ["T2", "T4"] and f"| 2 | {BIGGEST} | 1,819 | -10.8 | 6.4% | 3.98 | TIER_2 |" in fixed


# ---------- in agent_node ----------
@pytest.fixture
def run_turn(monkeypatch):
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")
    monkeypatch.setattr(graph_module, "BACKEND_MODE", "ollama")
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", True)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)

    def run(answers, switch="1"):
        monkeypatch.setenv("RANKING_TABLE_FIX", switch)
        seen = []

        def fake(make_llm, messages, budget=False):
            seen.append(messages)
            return AIMessage(content=answers[len(seen) - 1], usage_metadata={
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})

        monkeypatch.setattr(graph_module, "_agent_model_call", fake)
        calls = [{"name": r["tool_name"], "args": r["args"], "id": f"c{t}", "type": "tool_call"} for t, r in REFS.items()]
        messages = [HumanMessage(QUESTION), AIMessage(content="", tool_calls=calls)] + [
            ToolMessage(content=f"[{t}] {r['content']}", tool_call_id=f"c{t}") for t, r in REFS.items()]
        out = graph_module.agent_node({"messages": messages, "thinking": True, "tool_refs": REFS})
        return seen, out["messages"][-1]
    return run


CITED = "Sources: [T2], [T3].\n\n"


def test_the_table_is_fixed_without_asking_the_model_again(run_turn):
    # with thinking on, that second ask came back empty in 5 of 5 runs and the wrong table went out
    seen, final = run_turn([CITED + WRONG])
    assert len(seen) == 1 and rows(final.content)[:5] == RIGHT_ROWS
    assert final.usage_metadata["input_tokens"] == 10                        # the call still counts


def test_an_answer_that_cites_nothing_is_still_asked_again(run_turn):
    # the note cites the ranking; it must not stand in for the answer's own citations
    uncited = WRONG.replace("[T3]", "")
    seen, final = run_turn([uncited, CITED + WRONG])
    assert len(seen) == 2 and seen[1][-1].content.startswith("[automatic check]")
    assert rows(final.content)[:5] == RIGHT_ROWS                             # the correction is fixed too
    seen, final = run_turn([uncited, ""])                                    # ... and so is an answer kept as it was
    assert len(seen) == 2 and rows(final.content)[:5] == RIGHT_ROWS


def test_off_the_model_is_asked_and_the_answer_goes_out_as_it_was(run_turn):
    seen, final = run_turn([CITED + WRONG, ""], switch="0")
    assert len(seen) == 2 and final.content == CITED + WRONG


def test_a_failing_check_never_costs_the_answer(run_turn, monkeypatch):
    def broken(*a):
        raise RuntimeError("no")
    monkeypatch.setattr(graph_module, "fix_ranking_tables", broken)
    assert run_turn([CITED + CORRECT])[1].content == CITED + CORRECT
