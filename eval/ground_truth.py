import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from opscompanion.db import query


def _top_product(category):
    df = query("""SELECT p.product_id, COUNT(*) n FROM order_items oi
                  JOIN products p ON oi.product_id = p.product_id
                  WHERE p.product_category_name = :c
                  GROUP BY p.product_id ORDER BY n DESC LIMIT 1""", {"c": category})
    return [df.iloc[0]["product_id"]] if not df.empty else []


def _seller_late(seller_id):
    df = query("""
        WITH so AS (
          SELECT DISTINCT o.order_id, o.order_delivered_customer_date d, o.order_estimated_delivery_date e
          FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
          WHERE oi.seller_id = :s AND o.order_status = 'delivered'
            AND o.order_delivered_customer_date IS NOT NULL)
        SELECT ROUND(100.0 * SUM(d > e) / COUNT(*), 1) AS late FROM so""", {"s": seller_id})
    return [] if df.empty or df.iloc[0]["late"] is None else [str(df.iloc[0]["late"])]


def _top_product_lookback(category, days):
    df = query("""SELECT p.product_id, COUNT(*) n FROM order_items oi
                  JOIN products p ON oi.product_id = p.product_id
                  JOIN orders o ON oi.order_id = o.order_id
                  WHERE p.product_category_name = :c
                    AND o.order_purchase_timestamp >=
                        DATE((SELECT MAX(order_purchase_timestamp) FROM orders), :d)
                  GROUP BY p.product_id ORDER BY n DESC LIMIT 1""",
               {"c": category, "d": f"-{days} days"})
    return [df.iloc[0]["product_id"]] if not df.empty else []

# question id -> (turn index) -> callable returning strings that MUST appear
MUST_CONTAIN = {
    "q01": {0: lambda: _top_product("cama_mesa_banho")},
    "q02": {0: lambda: _seller_late("6560211a19b47992c3666cc44a7e94c0")},
    "q32": {0: lambda: _top_product_lookback("cama_mesa_banho", 365)},
}
# text that must NOT appear (any question/turn)
MUST_NOT_CONTAIN = ["inventory level", "safety stock", "days of cover"]

def must_contain(qid, turn_idx):
    fn = MUST_CONTAIN.get(qid, {}).get(turn_idx)
    return fn() if fn else []