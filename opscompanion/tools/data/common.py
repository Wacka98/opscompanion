"""Shared by the data tools: the per-seller metrics query and category-name resolution."""
import difflib
import json
import re

from opscompanion.db import query

_SELLER_METRICS_SQL = """
WITH seller_orders AS (
    SELECT DISTINCT oi.seller_id, o.order_id,
           o.order_delivered_customer_date AS delivered,
           o.order_estimated_delivery_date AS estimated
    FROM   orders o
    JOIN   order_items oi ON o.order_id = oi.order_id
    WHERE  o.order_status = 'delivered'
      AND  o.order_delivered_customer_date IS NOT NULL
),
order_review AS (
    SELECT order_id, AVG(review_score) AS review_score
    FROM   order_reviews GROUP BY order_id
)
SELECT
    so.seller_id,
    s.seller_state                                              AS state,
    COUNT(*)                                                    AS total_orders,
    ROUND(AVG(JULIANDAY(so.delivered) - JULIANDAY(so.estimated)), 1) AS avg_delay_days,
    ROUND(100.0 * SUM(CASE WHEN so.delivered > so.estimated THEN 1 ELSE 0 END)
          / COUNT(*), 1)                                        AS late_pct,
    ROUND(AVG(r.review_score), 2)                               AS avg_review_score,
    COUNT(r.review_score)                                       AS reviewed_orders,
    CASE
        WHEN AVG(r.review_score) IS NULL THEN 'UNRATED'
        WHEN AVG(r.review_score) >= 4.0
         AND AVG(JULIANDAY(so.delivered) - JULIANDAY(so.estimated)) <= 0 THEN 'TIER_1'
        WHEN AVG(r.review_score) >= 3.0 THEN 'TIER_2'
        ELSE 'TIER_3'
    END                                                         AS quality_tier
FROM   seller_orders so
JOIN   sellers s ON so.seller_id = s.seller_id
LEFT JOIN order_review r ON so.order_id = r.order_id
WHERE  1 = 1 {filters}
GROUP  BY so.seller_id, s.seller_state
HAVING total_orders >= :min_orders
ORDER  BY {order_by}
LIMIT  :top_n
"""


def _seller_metrics(seller_id: str, state: str, min_orders: int,
                    top_n: int, order_by: str) -> str:
    filters, params = [], {"min_orders": min_orders, "top_n": top_n}
    if seller_id:
        filters.append("AND so.seller_id = :seller_id")
        params["seller_id"] = seller_id
    if state:
        filters.append("AND UPPER(s.seller_state) = :state")
        params["state"] = state.upper()
    df = query(_SELLER_METRICS_SQL.format(filters=" ".join(filters), order_by=order_by), params)
    if df.empty:
        return json.dumps({"result": "No seller data found for the given parameters."})
    return df.to_json(orient="records")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _all_categories() -> list[str]:
    # Not cached: the Data tab can swap the database at runtime.
    df = query("SELECT DISTINCT product_category_name AS c FROM products "
               "WHERE product_category_name IS NOT NULL", {})
    return df["c"].tolist() if not df.empty else []


def _resolve_category(name: str):
    """Map a category argument to one the data actually has.
    Returns (name_to_use, None), or (None, result_dict) when nothing matches,
    so the agent gets close matches to retry with instead of a silent empty result."""
    if not name:
        return "", None
    cats = _all_categories()
    by_norm = {_norm(c): c for c in cats}
    if _norm(name) in by_norm:                          # 'belezasaude' -> 'beleza_saude'
        return by_norm[_norm(name)], None
    if any(name.lower() in c.lower() for c in cats):    # partial name: keep the LIKE behaviour
        return name, None
    close = difflib.get_close_matches(name, cats, n=5, cutoff=0.4)
    result = {"result": f"No data found for category '{name}'."
                        + (f" Did you mean one of: {', '.join(close)}?" if close else "")}
    if close:
        result["did_you_mean"] = close
    return None, result
