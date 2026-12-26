"""REORDER_BEST_SELLERS (on by default since 23 Dec): suggest_reorder lists best sellers first over the
last 180 days and leaves out products reviewed below 3.0. The version
before it, best reviews first over ten years, is still there with the switch off."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from opscompanion.storage import db
from opscompanion.settings import SWITCHES
from opscompanion.tools import data
from opscompanion.tools.contracts import check_output

NEW, OLD = data.suggest_reorder_best_sellers, data.suggest_reorder_by_review


def _rows(tool, **args):
    text = tool.invoke(args)
    assert check_output("suggest_reorder", text) == [], text[:300]
    return json.loads(text)


@pytest.fixture
def shop(fixture_db_path, tmp_path):
    """The test database with its own category, "teste": sale(product, days ago, scores)."""
    path = tmp_path / "shop.db"
    shutil.copy(fixture_db_path, path)
    con = sqlite3.connect(path)
    n = 0

    def sale(product, days_ago, *scores, status="delivered"):
        nonlocal n
        n += 1
        con.execute("INSERT OR IGNORE INTO products VALUES (?, 'teste')", (product,))
        con.execute("""INSERT INTO orders SELECT ?, 'C0001', ?, d, d, d FROM
                       (SELECT DATETIME(MAX(order_purchase_timestamp), ?) AS d FROM orders)""",
                    (f"X{n}", status, f"-{days_ago} days"))
        con.execute("INSERT INTO order_items VALUES (?, 1, ?, 'S1', 10.0, 1.0)", (f"X{n}", product))
        for k, s in enumerate(scores):
            con.execute("INSERT INTO order_reviews VALUES (?, ?, ?)", (f"XR{n}_{k}", f"X{n}", s))
        con.commit()

    engine = db.make_engine(str(path))
    token = db.use_engine(engine)
    yield sale
    db._current.reset(token)
    engine.dispose()
    con.close()


def test_on_by_default():
    assert SWITCHES["REORDER_BEST_SELLERS"] is True


def test_best_sellers_come_first(shop):
    for _ in range(2):
        shop("FEW_BUT_PERFECT", 5, 5)
    for _ in range(10):
        shop("MANY", 5, 4)
    assert [r["product_id"] for r in _rows(OLD, category="teste")] == ["FEW_BUT_PERFECT", "MANY"]
    rows = _rows(NEW, category="teste")
    assert [r["product_id"] for r in rows] == ["MANY", "FEW_BUT_PERFECT"]
    assert (rows[0]["units_sold_lookback"], rows[0]["recommended_qty"]) == (10, 13)


def test_only_the_last_180_days_count_unless_asked(shop):
    shop("P", 10, 5)
    shop("P", 170, 5)
    shop("P", 200, 5)
    assert _rows(NEW, category="teste")[0]["units_sold_lookback"] == 2
    assert _rows(NEW, category="teste", days_lookback=365)[0]["units_sold_lookback"] == 3


def test_poorly_reviewed_and_unreviewed_products_are_left_out(shop):
    for _ in range(9):
        shop("BAD", 5, 2)
        shop("UNREVIEWED", 5)
    shop("JUST_ENOUGH", 5, 3)
    assert [r["product_id"] for r in _rows(NEW, category="teste")] == ["JUST_ENOUGH"]


def test_the_limit_is_on_the_exact_average(shop):
    """2.996 is shown as 3.0 but is still below it."""
    for _ in range(249):
        shop("P", 5, 3)
    shop("P", 5, 2)
    assert _rows(NEW, category="teste") == {
        "result": "No reorder data found for category 'teste' in the last 180 days."}


def test_each_unit_counts_once_whatever_its_reviews(shop):
    shop("P", 5, 5, 5, 5)          # one order reviewed three times
    shop("P", 5)                   # one never reviewed
    shop("P", 5, 5, status="canceled")
    assert _rows(NEW, category="teste")[0]["units_sold_lookback"] == 2


@pytest.mark.parametrize("category", ["beleza_saude", "ferramentas", "cama_mesa_banho"])
def test_results_meet_the_contract(olist_db, category):
    text = NEW.invoke({"category": category})
    assert check_output("suggest_reorder", text) == [], text[:300]


@pytest.mark.parametrize("on, days", [("0", 3650), ("1", 180)])
def test_the_switch_picks_the_tool_everywhere(on, days):
    """Read at import, so in a fresh process: the agent, MCP and the request check agree."""
    code = ("from opscompanion import graph, mcp_server\n"
            "from opscompanion.actions import checks\n"
            "t = graph.TOOLS_BY_NAME['suggest_reorder']\n"
            "assert mcp_server._BY_NAME['suggest_reorder'] is t\n"
            "print('DAYS', t.args['days_lookback']['default'], checks.DEFAULT_LOOKBACK, "
            "f\"{t.args['days_lookback']['default']}\" in t.description)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "REORDER_BEST_SELLERS": on})
    assert f"DAYS {days} {days} True" in out.stdout, out.stderr[-500:]
