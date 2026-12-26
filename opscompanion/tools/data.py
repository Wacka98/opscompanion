"""The five read-only data tools, in one module. They need only the Olist database
(opscompanion.storage.db) and the input checks: importing this module loads neither Qdrant nor
the embedding model, so the MCP server (opscompanion/mcp_server.py) can serve them on
their own. The agent binds them through opscompanion.tools.tools, which re-exports them
next to the memory tools."""
import difflib
import json
import re
from typing import Union

from langchain_core.tools import tool

from opscompanion.storage.db import query
from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.settings import enabled


# ---------- shared: the per-seller metrics query and category-name resolution ----------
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


# ---------- check_stock_risk: products ranked by recent units sold, with a risk level ----------
@tool
@validate_tool_input
def check_stock_risk(category: Union[str, int] = "", days_lookback: int = 3650) -> str:
    """
    Find products at risk of stockout based on recent order velocity.
    Joins order_items → products → orders.
    Args:
        category    : product category name filter (empty = all categories)
        days_lookback: how many recent days to analyse (default 3650, ~10 years,
                       since the Olist dataset spans 2016-2018)
    Returns a JSON list of products ranked by units sold, with risk level.
    """
    category, problem = _resolve_category(str(category) if category else "")
    if problem:
        return json.dumps(problem)

    cat_filter = "AND LOWER(p.product_category_name) LIKE :cat" if category else ""
    df = query(f"""
        SELECT
            p.product_id,
            p.product_category_name AS category,
            COUNT(oi.order_id)      AS units_sold,
            CASE
                WHEN COUNT(oi.order_id) >= 50 THEN 'HIGH'
                WHEN COUNT(oi.order_id) >= 20 THEN 'MEDIUM'
                ELSE 'LOW'
            END AS risk_level
        FROM   order_items oi
        JOIN   products p  ON oi.product_id  = p.product_id
        JOIN   orders   o  ON oi.order_id    = o.order_id
        WHERE  o.order_purchase_timestamp >= DATE((SELECT MAX(order_purchase_timestamp) FROM orders), :days)
          {cat_filter}
        GROUP  BY p.product_id, p.product_category_name
        ORDER  BY units_sold DESC
        LIMIT  10
    """, {
        "days": f"-{days_lookback} days",
        "cat":  f"%{category.lower()}%" if category else None
    })

    if df.empty:
        return json.dumps({"result": "No data found for the given parameters."})
    return df.to_json(orient="records")

# ---------- get_delivery_performance: per-seller delay, late % and reviews, worst first ----------
@tool
@validate_tool_input
def get_delivery_performance(seller_id: Union[str, int] = "", state: Union[str, int] = "") -> str:
    """
    Delivery performance per seller: delay vs estimated date, late-order %, and review
    score. Each delivered order is counted once. Orders without a review stay in the
    delay figures; avg_review_score covers only reviewed_orders.
    Args:
        seller_id: a specific seller (empty = all). Must be a real ID copied from a
                   prior tool result, never a rank or list position.
        state    : Brazilian state code e.g. 'SP' (empty = all)
    Returns sellers ranked by late-order % (worst first), minimum 10 orders.
    """
    return _seller_metrics(str(seller_id or ""), str(state or ""),
                           min_orders=10, top_n=10,
                           order_by="late_pct DESC, total_orders DESC")


# ---------- analyze_supplier_quality: sellers ranked by review score and delay ----------
@tool
@validate_tool_input
def analyze_supplier_quality(min_orders: int = 20, top_n: int = 10,
                             seller_id: Union[str, int] = "",
                             state: Union[str, int] = "") -> str:
    """
    Rank suppliers by review score and delivery delay, using the same per-order
    metrics as get_delivery_performance. Unreviewed orders still count toward delay
    and late %; avg_review_score covers only reviewed_orders (UNRATED if none).
    Args:
        min_orders: minimum delivered orders (default 20; use 5 or less for a
                    specific seller or small state)
        top_n     : sellers to return (default 10, max 20)
        seller_id : a specific seller. Must be a real ID, never a list position.
        state     : state code e.g. 'SP'
    """
    return _seller_metrics(str(seller_id or ""), str(state or ""),
                           min_orders=min_orders, top_n=min(top_n, 20),
                           order_by="avg_review_score DESC, avg_delay_days ASC")


# ---------- get_regional_demand: orders, revenue and delivery days by state or city ----------
REGIONAL_TOP_N = 10


@tool
@validate_tool_input
def get_regional_demand(category: Union[str, int] = "", group_by: str = "state") -> str:
    """
    Map demand volume and revenue by customer location for a product category.
    Joins customers → orders → order_items → products.
    Args:
        category: product category to filter (empty = all categories)
        group_by : 'state' or 'city' (default 'state')
    Returns demand volume, revenue, and average delivery days per region.
    """
    category, problem = _resolve_category(str(category) if category else "")
    if problem:
        return json.dumps(problem)

    if group_by not in ("state", "city"):
        group_by = "state"

    region_col  = "c.customer_state" if group_by == "state" else "c.customer_city"
    cat_filter  = "AND LOWER(p.product_category_name) LIKE :cat" if category else ""
    # REGIONAL_SHARE: shares of the whole category; the window sums run before LIMIT
    order_share = revenue_share = ""
    if enabled("REGIONAL_SHARE"):
        order_share = """
            ROUND(100.0 * COUNT(DISTINCT o.order_id)
                  / SUM(COUNT(DISTINCT o.order_id)) OVER (), 1) AS order_share_pct,"""
        revenue_share = """
            ROUND(100.0 * SUM(oi.price) / SUM(SUM(oi.price)) OVER (), 1) AS revenue_share_pct,"""

    df = query(f"""
        SELECT
            {region_col}              AS region,
            COUNT(DISTINCT o.order_id) AS total_orders,{order_share}
            ROUND(SUM(oi.price), 2)    AS total_revenue,{revenue_share}
            ROUND(AVG(
                JULIANDAY(o.order_delivered_customer_date) -
                JULIANDAY(o.order_purchase_timestamp)
            ), 1)                      AS avg_delivery_days
        FROM   orders      o
        JOIN   order_items oi ON o.order_id    = oi.order_id
        JOIN   customers   c  ON o.customer_id = c.customer_id
        JOIN   products    p  ON oi.product_id = p.product_id
        WHERE  o.order_status = 'delivered'
          {cat_filter}
        GROUP  BY {region_col}
        ORDER  BY total_orders DESC
        LIMIT  :top_n
    """, {"cat": f"%{category.lower()}%" if category else None, "top_n": REGIONAL_TOP_N})

    if df.empty:
        return json.dumps({"result": "No regional demand data found."})
    return df.to_json(orient="records")


# ---------- suggest_reorder: reorder quantities and the best supplier for a category ----------
@tool
@validate_tool_input
def suggest_reorder(category: Union[str, int], days_lookback: int = 3650) -> str:
    """
    Recommend reorder quantities and the best supplier for a product category.
    Synthesises stock velocity (check_stock_risk) + supplier quality data.
    Args:
        category: product category name to generate reorder suggestions for.
                  Use the exact category name as returned by check_stock_risk
                  (e.g. 'ferramentas_jardim', not a shortened guess like
                  'ferramentas') — this avoids a wasted lookup.
        days_lookback: how many recent days to analyse (default 3650, ~10 years,
                       since the Olist dataset spans 2016-2018)
    Returns reorder recommendations with suggested quantity and best seller.
    """
    category, problem = _resolve_category(str(category) if category else "")
    if problem:
        return json.dumps(problem)

    df = query("""
        SELECT
            p.product_id,
            p.product_category_name                                  AS category,
            oi.seller_id                                             AS best_seller_id,
            COUNT(oi.order_id)                                       AS units_sold_lookback,
            ROUND(COUNT(oi.order_id) * 1.3)                         AS recommended_qty,
            ROUND(AVG(r.review_score), 2)                            AS seller_review_score,
            ROUND(AVG(
                JULIANDAY(o.order_delivered_customer_date) -
                JULIANDAY(o.order_estimated_delivery_date)
            ), 1)                                                    AS seller_avg_delay,
            CASE
                WHEN AVG(r.review_score) >= 4.0
                 AND COUNT(oi.order_id) >= 20 THEN 'HIGH_CONFIDENCE'
                WHEN AVG(r.review_score) >= 3.0 THEN 'MEDIUM_CONFIDENCE'
                ELSE 'LOW_CONFIDENCE'
            END AS confidence
        FROM   order_items  oi
        JOIN   products     p  ON oi.product_id = p.product_id
        JOIN   orders       o  ON oi.order_id   = o.order_id
        JOIN   order_reviews r  ON o.order_id   = r.order_id
        WHERE  LOWER(p.product_category_name) LIKE :cat
          AND  o.order_purchase_timestamp >= DATE((SELECT MAX(order_purchase_timestamp) FROM orders), :days)
          AND  o.order_status = 'delivered'
        GROUP  BY p.product_id, oi.seller_id
        ORDER  BY seller_review_score DESC, units_sold_lookback DESC
        LIMIT  5
    """, {"cat": f"%{category.lower()}%", "days": f"-{days_lookback} days"})

    if df.empty:
        return json.dumps({"result": f"No reorder data found for category '{category}' "
                                     f"in the last {days_lookback} days."})
    return df.to_json(orient="records")


# REORDER_BEST_SELLERS: best sellers first over a recent window. The version above sorts by
# review score, so a product with 8 sales and a 5.0 beats one with 284 sales and a 4.4.
# It has its own description because the model copies the default lookback from it.
REORDER_DAYS = 180
REORDER_MIN_REVIEW = 3.0      # below this the tool already calls a row LOW_CONFIDENCE


@tool("suggest_reorder")
@validate_tool_input
def suggest_reorder_best_sellers(category: Union[str, int], days_lookback: int = REORDER_DAYS) -> str:
    """
    Recommend reorder quantities and the best supplier for a product category.
    Synthesises stock velocity (check_stock_risk) + supplier quality data.
    Args:
        category: product category name to generate reorder suggestions for.
                  Use the exact category name as returned by check_stock_risk
                  (e.g. 'ferramentas_jardim', not a shortened guess like
                  'ferramentas') — this avoids a wasted lookup.
        days_lookback: how many recent days to analyse (default 180, about
                       six months of recent sales)
    Returns reorder recommendations, best sellers first, with suggested quantity and best seller.
    """
    category, problem = _resolve_category(str(category) if category else "")
    if problem:
        return json.dumps(problem)

    # Reviews are averaged per order first: joined directly, an order reviewed twice counts its
    # units twice and an unreviewed one counts none.
    df = query("""
        WITH order_review AS (
            SELECT order_id, AVG(review_score) AS review_score
            FROM   order_reviews GROUP BY order_id
        )
        SELECT
            p.product_id,
            p.product_category_name                                  AS category,
            oi.seller_id                                             AS best_seller_id,
            COUNT(*)                                                 AS units_sold_lookback,
            ROUND(COUNT(*) * 1.3)                                    AS recommended_qty,
            ROUND(AVG(r.review_score), 2)                            AS seller_review_score,
            ROUND(AVG(
                JULIANDAY(o.order_delivered_customer_date) -
                JULIANDAY(o.order_estimated_delivery_date)
            ), 1)                                                    AS seller_avg_delay,
            CASE
                WHEN AVG(r.review_score) >= 4.0
                 AND COUNT(*) >= 20 THEN 'HIGH_CONFIDENCE'
                ELSE 'MEDIUM_CONFIDENCE'
            END AS confidence
        FROM   order_items  oi
        JOIN   products     p  ON oi.product_id = p.product_id
        JOIN   orders       o  ON oi.order_id   = o.order_id
        LEFT JOIN order_review r ON o.order_id  = r.order_id
        WHERE  LOWER(p.product_category_name) LIKE :cat
          AND  o.order_purchase_timestamp >= DATE((SELECT MAX(order_purchase_timestamp) FROM orders), :days)
          AND  o.order_status = 'delivered'
        GROUP  BY p.product_id, oi.seller_id
        HAVING AVG(r.review_score) >= :min_review
        ORDER  BY units_sold_lookback DESC, AVG(r.review_score) DESC, p.product_id, oi.seller_id
        LIMIT  5
    """, {"cat": f"%{category.lower()}%", "days": f"-{days_lookback} days",
          "min_review": REORDER_MIN_REVIEW})

    if df.empty:
        return json.dumps({"result": f"No reorder data found for category '{category}' "
                                     f"in the last {days_lookback} days."})
    return df.to_json(orient="records")


# Read once at import, like the graph's own switches: the model's tool schema is built then.
suggest_reorder_by_review = suggest_reorder
if enabled("REORDER_BEST_SELLERS"):
    suggest_reorder = suggest_reorder_best_sellers


DATA_TOOLS = [check_stock_risk, get_delivery_performance, analyze_supplier_quality,
              get_regional_demand, suggest_reorder]
