"""Tool output contracts (opscompanion/tools/contracts.py), checked on the test
database in CI and on data/olist.db when it exists."""
import json

import pytest
from langchain_core.messages import AIMessage

import opscompanion.graph as graph_module
from opscompanion.tools import tools as T
from opscompanion.tools.data import regional_demand
from opscompanion.tools.contracts import ROW_MODELS, check_output

DATA_TOOLS = {"check_stock_risk", "get_delivery_performance", "analyze_supplier_quality",
              "get_regional_demand", "suggest_reorder"}


def _rows(tool, args):
    text = tool.invoke(args)
    assert check_output(tool.name, text) == [], text[:300]
    return json.loads(text)


def test_every_data_tool_has_a_contract():
    assert set(ROW_MODELS) == DATA_TOOLS
    assert DATA_TOOLS < set(graph_module.TOOLS_BY_NAME)


# ---------- every call shape meets its contract (test DB, and real DB if present) ----------
CALLS = [
    ("check_stock_risk", {}),
    ("check_stock_risk", {"category": "beleza_saude"}),
    ("check_stock_risk", {"category": "beleza saude", "days_lookback": 30}),
    ("get_delivery_performance", {}),
    ("get_delivery_performance", {"state": "SP"}),
    ("get_delivery_performance", {"state": "XX"}),
    ("analyze_supplier_quality", {}),
    ("analyze_supplier_quality", {"min_orders": 1, "top_n": 20}),
    ("get_regional_demand", {}),
    ("get_regional_demand", {"category": "beleza_saude", "group_by": "city"}),
    ("suggest_reorder", {"category": "beleza_saude"}),
    ("suggest_reorder", {"category": "ferramentas"}),
    ("check_stock_risk", {"category": "nonexistent-cat-1"}),
]


@pytest.mark.parametrize("name, args", CALLS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CALLS)])
def test_tool_results_meet_their_contract(olist_db, name, args):
    text = T.__dict__[name].invoke(args)
    assert check_output(name, text) == [], text[:300]


# ---------- the awkward rows, on the test database ----------
def _seller(rows, seller_id):
    return next(r for r in rows if r["seller_id"] == seller_id)


def test_unreviewed_seller_is_unrated_with_null_score(fixture_db):
    row = _seller(_rows(T.get_delivery_performance, {}), "S_RJ_NOREV")
    assert row["avg_review_score"] is None and row["reviewed_orders"] == 0
    assert row["quality_tier"] == "UNRATED" and row["late_pct"] == 50.0


def test_undelivered_and_undated_orders_are_not_counted(fixture_db):
    row = _seller(_rows(T.get_delivery_performance, {"seller_id": "S_SP1_LATE"}), "S_SP1_LATE")
    assert row["total_orders"] == 14 and row["late_pct"] == round(100 * 9 / 14, 1)
    assert row["quality_tier"] == "TIER_3"


def test_order_reviewed_twice_counts_once(fixture_db):
    row = _seller(_rows(T.analyze_supplier_quality, {"min_orders": 1}), "S_SP3_MID")
    assert row["total_orders"] == 25 and row["reviewed_orders"] == 25
    assert row["avg_review_score"] == 3.0 and row["quality_tier"] == "TIER_2"


def test_product_without_category_name_has_null_category(fixture_db):
    rows = _rows(T.check_stock_risk, {})
    assert {"product_id": "P_NOCAT", "category": None, "units_sold": 12, "risk_level": "LOW"} in rows
    assert rows[0]["product_id"] == "P_BEL_2" and rows[0]["risk_level"] == "HIGH"


def test_reorder_delay_is_null_when_no_order_has_a_delivery_date(fixture_db):
    rows = _rows(T.suggest_reorder, {"category": "beleza_saude"})
    undated = next(r for r in rows if r["product_id"] == "P_BEL_3")
    assert undated["seller_avg_delay"] is None and undated["seller_review_score"] == 4.0


def test_region_with_only_undated_deliveries_has_null_average(fixture_db):
    rows = _rows(T.get_regional_demand, {})
    assert next(r for r in rows if r["region"] == "AC")["avg_delivery_days"] is None


# ---------- the exact no-data and error replies ----------
def test_category_without_sales_gives_the_no_data_reply(fixture_db):
    assert json.loads(T.check_stock_risk.invoke({"category": "artes"})) == {
        "result": "No data found for the given parameters."}


def test_unreviewed_category_has_no_reorder_rows(fixture_db):
    text = T.suggest_reorder.invoke({"category": "moveis_decoracao"})
    assert check_output("suggest_reorder", text) == []
    assert json.loads(text) == {"result": "No reorder data found for category "
                                          "'moveis_decoracao' in the last 3650 days."}


def test_unknown_state_gives_the_no_data_reply(fixture_db):
    assert json.loads(T.get_delivery_performance.invoke({"state": "XX"})) == {
        "result": "No seller data found for the given parameters."}


def test_unknown_category_suggests_close_matches(fixture_db):
    reply = json.loads(T.suggest_reorder.invoke({"category": "belezza_saude"}))
    assert set(reply) == {"result", "did_you_mean"} and "beleza_saude" in reply["did_you_mean"]
    assert check_output("suggest_reorder", json.dumps(reply)) == []


def test_tool_errors_reach_the_model_as_error_replies(fixture_db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(regional_demand, "query", boom)   # the tool's own module reads it
    call = {"name": "get_regional_demand", "args": {}, "id": "c1", "type": "tool_call"}
    out = graph_module.tool_node({"messages": [AIMessage(content="", tool_calls=[call])]})
    content = out["tool_refs"]["T1"]["content"]
    assert json.loads(content) == {"error": "database is locked"}
    assert check_output("get_regional_demand", content) == []


# ---------- results cut for the context budget still parse ----------
@pytest.mark.parametrize("fit", ["1", "0"])
def test_cut_result_still_parses_and_meets_the_contract(fixture_db, monkeypatch, fit):
    monkeypatch.setenv("TOOL_RESULT_FIT", fit)
    rows = _rows(T.analyze_supplier_quality, {"min_orders": 1, "top_n": 20})
    long_text = json.dumps(rows * 6)            # well over both caps (1,500 and 2,500)
    cut = graph_module._truncate_tool_content(long_text)
    assert len(cut) < len(long_text) and "[... truncated" in cut
    assert check_output("analyze_supplier_quality", cut) == []
    kept = json.loads(cut.split("\n[... truncated", 1)[0])
    assert 0 < len(kept) < len(rows) * 6


# ---------- the contracts catch breakage ----------
GOOD = {"seller_id": "S1", "state": "SP", "total_orders": 12, "avg_delay_days": -1.5,
        "late_pct": 25.0, "avg_review_score": 4.2, "reviewed_orders": 10, "quality_tier": "TIER_1"}


@pytest.mark.parametrize("change, expect", [
    ({"late_pct": None}, "late_pct"),                                        # unexpected null
    ({"avg_review_score": None}, "null exactly when"),                       # null without UNRATED
    ({"quality_tier": "TIER_4"}, "quality_tier"),                            # outside the fixed list
    ({"total_orders": "12"}, "total_orders"),                                # number as text
    ({"late_pct": 140.0}, "late_pct"),                                       # out of range
    ({"reviewed_orders": 20}, "greater than total_orders"),
])
def test_contract_catches_bad_values(change, expect):
    problems = check_output("get_delivery_performance", json.dumps([{**GOOD, **change}]))
    assert problems and expect in " ".join(problems), problems


def test_contract_catches_renamed_and_added_columns():
    renamed = {k if k != "late_pct" else "late_percent": v for k, v in GOOD.items()}
    problems = " ".join(check_output("get_delivery_performance", json.dumps([renamed])))
    assert "late_pct" in problems and "late_percent" in problems
    assert check_output("get_delivery_performance", json.dumps([{**GOOD, "extra": 1}]))


@pytest.mark.parametrize("text, expect", [
    ("[]", "empty list"),
    ('[{"seller_id": "S1"', "not valid JSON"),
    ('{"result": "none", "hint": "x"}', "no-data reply"),
    ('{"error": 42}', "error reply"),
    ('"just text"', "expected a list"),
])
def test_contract_catches_bad_replies(text, expect):
    assert expect in " ".join(check_output("get_delivery_performance", text))


def test_good_row_and_memory_tools_pass():
    assert check_output("get_delivery_performance", json.dumps([GOOD])) == []
    assert check_output("search_memory", "No relevant memories found.") == []
