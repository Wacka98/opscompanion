import json


def test_tools_agree_on_shared_figures(olist_db):
    """Runs on the test database (always, so in CI) and on data/olist.db when it exists."""
    from opscompanion.tools.tools import get_delivery_performance, analyze_supplier_quality
    rows = json.loads(get_delivery_performance.invoke({"seller_id": "", "state": "SP"}))
    assert rows and isinstance(rows, list), "no SP sellers returned"
    for a in rows[:5]:
        b = json.loads(analyze_supplier_quality.invoke(
            {"min_orders": 1, "top_n": 5, "seller_id": a["seller_id"], "state": ""}))
        assert b and isinstance(b, list), a["seller_id"]
        b = b[0]
        for k in ("total_orders", "avg_delay_days", "late_pct", "avg_review_score"):
            assert a[k] == b[k], (a["seller_id"], k, a[k], b[k])
