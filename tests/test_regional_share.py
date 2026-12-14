"""REGIONAL_SHARE (off by default): get_regional_demand returns each region's share
of the whole category, so the model never has to guess a total from the top 10 rows.

Without the switch the rows are exactly as before. The tool description is the same
either way, so everything the model sees before it calls the tool is unchanged
(a longer description flipped unrelated tool choices in the 12 Dec `share` sweep).
"""
import json
import sqlite3

import pytest

from opscompanion.settings import SWITCHES
from opscompanion.tools import tools as T
from opscompanion.tools.data import regional_demand
from opscompanion.tools.contracts import check_output

# Before the switch existed, on the test database (tests/olist_fixture.py).
BEFORE = ('[{"region":"SP","total_orders":65,"total_revenue":2850.0,"avg_delivery_days":8.4},'
          '{"region":"RJ","total_orders":26,"total_revenue":880.0,"avg_delivery_days":9.7},'
          '{"region":"MG","total_orders":25,"total_revenue":2000.0,"avg_delivery_days":8.4},'
          '{"region":"AC","total_orders":1,"total_revenue":40.0,"avg_delivery_days":null}]')


def _demand(args=None) -> list[dict]:
    text = T.get_regional_demand.invoke(args or {})
    assert check_output("get_regional_demand", text) == [], text[:300]
    return json.loads(text)


def _totals(path, category=None):
    """Orders and revenue of the whole category over every region, counted apart from the tool."""
    cat = "AND LOWER(p.product_category_name) LIKE ?" if category else ""
    with sqlite3.connect(path) as con:
        return con.execute(f"""
            SELECT COUNT(DISTINCT o.order_id), SUM(oi.price)
            FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.order_status = 'delivered' {cat}""",
            (f"%{category}%",) if category else ()).fetchone()


def test_off_by_default():
    assert SWITCHES["REGIONAL_SHARE"] is False


def test_without_the_switch_the_rows_are_unchanged(fixture_db, monkeypatch):
    monkeypatch.setenv("REGIONAL_SHARE", "0")
    assert T.get_regional_demand.invoke({}) == BEFORE


@pytest.mark.parametrize("args, category", [
    ({}, None),
    ({"category": "beleza_saude"}, "beleza_saude"),
    ({"category": "beleza_saude", "group_by": "city"}, "beleza_saude"),
])
def test_shares_are_of_the_whole_category(fixture_db, monkeypatch, args, category):
    monkeypatch.setenv("REGIONAL_SHARE", "1")
    orders, revenue = _totals(fixture_db, category)
    rows = _demand(args)
    assert [list(r) for r in rows][0] == ["region", "total_orders", "order_share_pct",
                                          "total_revenue", "revenue_share_pct", "avg_delivery_days"]
    for r in rows:
        assert r["order_share_pct"] == round(100 * r["total_orders"] / orders, 1)
        assert r["revenue_share_pct"] == round(100 * r["total_revenue"] / revenue, 1)


def test_known_values(fixture_db, monkeypatch):
    monkeypatch.setenv("REGIONAL_SHARE", "1")
    rj = next(r for r in _demand() if r["region"] == "RJ")
    assert (rj["total_orders"], rj["order_share_pct"], rj["revenue_share_pct"]) == (26, 22.2, 15.3)


def test_shares_count_regions_past_the_top_n(fixture_db, monkeypatch):
    """The slip this fixes: the top rows are not the whole category."""
    monkeypatch.setenv("REGIONAL_SHARE", "1")
    monkeypatch.setattr(regional_demand, "REGIONAL_TOP_N", 2)   # read by the tool's own module
    rows = _demand()
    assert [r["region"] for r in rows] == ["SP", "RJ"]
    assert [r["order_share_pct"] for r in rows] == [55.6, 22.2]     # of 117 orders, not of 91
    assert sum(r["order_share_pct"] for r in rows) < 100


def test_contract_wants_both_shares_or_neither():
    row = {"region": "SP", "total_orders": 65, "total_revenue": 2850.0, "avg_delivery_days": 8.4}
    assert check_output("get_regional_demand", json.dumps([row])) == []
    both = {**row, "order_share_pct": 55.6, "revenue_share_pct": 49.4}
    assert check_output("get_regional_demand", json.dumps([both])) == []
    assert check_output("get_regional_demand", json.dumps([{**row, "order_share_pct": 55.6}]))
    assert check_output("get_regional_demand", json.dumps([{**both, "order_share_pct": 101.0}]))


def test_the_switch_leaves_the_description_alone():
    """The schema snapshot (tool_schema.json) holds with the switch on or off."""
    assert not hasattr(T, "REGIONAL_DEMAND_DESCRIPTION_SHARE")
    assert "share" not in T.get_regional_demand.description
