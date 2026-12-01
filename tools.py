import json
import difflib
import uuid
from typing import Union
import pandas as pd
from langchain_core.tools import tool
from db import query
from memory_store import MemoryStore
from guardrails import validate_tool_input


_memory_store = MemoryStore()
SESSION_ID = str(uuid.uuid4())  # one ID per agent.py run, shared across this run


@tool
@validate_tool_input
def search_memory(query_text: str) -> str:
    """Search long-term memory for relevant past decisions or facts,
    without saving anything. Use this when you need to check whether
    something was previously decided or recorded — do NOT use save_memory
    for checking, only for recording new facts."""
    hits = _memory_store.retrieve_relevant(query_text, k=3, min_score=0.3)
    if not hits:
        return "No relevant memories found."
    return "Relevant memories:\n" + "\n".join(f"- {h}" for h in hits)


@tool
@validate_tool_input
def save_memory(fact: str) -> str:
    """Save an important fact or decision to long-term memory so it can be
    recalled in future sessions. Use this ONLY for durable facts worth
    remembering across conversations (e.g. a decision made, a recurring
    issue flagged, a user preference stated) — NOT for routine tool
    results, which are already in this session's history.

    Keep `fact` to one or two sentences, self-contained (it will be read
    with no other context later). Example: "User decided to hold off
    reordering 'ferramentas_jardim' until Q3 due to seasonal demand."
    """
    saved = _memory_store.add_memory_if_new(fact, session_id=SESSION_ID, source="explicit_save")
    if saved:
        return f"Saved to long-term memory: {fact}"
    return f"Already remembered (skipped duplicate): {fact}"


def _suggest_close_categories(category: str, limit: int = 5) -> list[str]:
    """When a category filter matches nothing, look up the real distinct
    category names in the data and return the closest matches, so the
    caller (the LLM) can retry with a name that will actually work
    instead of guessing blind — each blind guess costs a full TPM-wait
    cycle on the free tier, so this avoids wasted round-trips."""
    df = query("SELECT DISTINCT product_category_name FROM products", {})
    if df.empty:
        return []
    all_categories = df["product_category_name"].dropna().tolist()

    substring_matches = [c for c in all_categories if category.lower() in c.lower()]
    if substring_matches:
        return substring_matches[:limit]

    return difflib.get_close_matches(category, all_categories, n=limit, cutoff=0.4)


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
    category = str(category) if category else ""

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
        suggestions = _suggest_close_categories(category) if category else []
        result = {"result": "No data found for the given parameters."}
        if suggestions:
            result["did_you_mean"] = suggestions
        return json.dumps(result)
    return df.to_json(orient="records")


@tool
@validate_tool_input
def get_delivery_performance(seller_id: Union[str, int] = "", state: Union[str, int] = "") -> str:
    """
    Analyse delivery performance — compare estimated vs actual delivery dates.
    Joins orders → order_items → sellers → geolocation.
    Args:
        seller_id: filter by a specific seller ID (empty = all sellers).
                   Must be a real seller ID string copied from a prior tool
                   result — never a rank or list position number.
        state    : filter by Brazilian state code e.g. 'SP' (empty = all states)
    Returns delivery stats per seller including average delay and late order %.
    """
    seller_id = str(seller_id) if seller_id else ""
    state = str(state) if state else ""

    filters = []
    params  = {}
    if seller_id:
        filters.append("AND oi.seller_id = :seller_id")
        params["seller_id"] = seller_id
    if state:
        filters.append("AND UPPER(s.seller_state) = :state")
        params["state"] = state.upper()

    filter_sql = " ".join(filters)

    df = query(f"""
        SELECT
            oi.seller_id,
            s.seller_state                                          AS state,
            COUNT(*)                                                AS total_orders,
            ROUND(AVG(
                JULIANDAY(o.order_delivered_customer_date) -
                JULIANDAY(o.order_estimated_delivery_date)
            ), 1)                                                   AS avg_delay_days,
            ROUND(100.0 * SUM(
                CASE WHEN o.order_delivered_customer_date
                          > o.order_estimated_delivery_date
                     THEN 1 ELSE 0 END
            ) / COUNT(*), 1)                                        AS late_pct
        FROM   orders o
        JOIN   order_items oi ON o.order_id    = oi.order_id
        JOIN   sellers     s  ON oi.seller_id  = s.seller_id
        WHERE  o.order_status = 'delivered'
          AND  o.order_delivered_customer_date IS NOT NULL
          {filter_sql}
        GROUP  BY oi.seller_id, s.seller_state
        HAVING total_orders >= 10
        ORDER  BY late_pct DESC
        LIMIT  10
    """, params)

    if df.empty:
        return json.dumps({"result": "No delivery data found for the given parameters."})
    return df.to_json(orient="records")


@tool
@validate_tool_input
def analyze_supplier_quality(min_orders: int = 20, top_n: int = 10,
                             seller_id: Union[str, int] = "",
                             state: Union[str, int] = "") -> str:
    """
    Rank suppliers by combining delivery delay rate and customer review scores.
    Joins sellers → order_items → order_reviews → orders.
    Args:
        min_orders: minimum orders for a seller to be included (default 20).
                    Use a lower value (e.g. 5) when looking up specific sellers.
        top_n     : how many sellers to return (default 10, max 20)
        seller_id : only this seller. Must be a real seller ID copied from a
                    prior tool result, never a rank or list position.
        state     : only sellers in this Brazilian state code, e.g. 'SP'
    Returns suppliers ranked by a composite quality score (review + delay).
    """
    top_n = min(top_n, 20)
    seller_id = str(seller_id) if seller_id else ""
    state = str(state) if state else ""

    filters, params = [], {"min_orders": min_orders, "top_n": top_n}
    if seller_id:
        filters.append("AND oi.seller_id = :seller_id")
        params["seller_id"] = seller_id
    if state:
        filters.append("AND UPPER(s.seller_state) = :state")
        params["state"] = state.upper()
    filter_sql = " ".join(filters)

    df = query(f"""
        SELECT
            oi.seller_id,
            s.seller_state                                           AS state,
            COUNT(DISTINCT o.order_id)                               AS total_orders,
            ROUND(AVG(r.review_score), 2)                            AS avg_review_score,
            ROUND(AVG(
                JULIANDAY(o.order_delivered_customer_date) -
                JULIANDAY(o.order_estimated_delivery_date)
            ), 1)                                                    AS avg_delay_days,
            ROUND(100.0 * SUM(
                CASE WHEN o.order_delivered_customer_date
                          > o.order_estimated_delivery_date
                     THEN 1 ELSE 0 END
            ) / COUNT(*), 1)                                         AS late_pct,
            CASE
                WHEN AVG(r.review_score) >= 4.0
                 AND AVG(JULIANDAY(o.order_delivered_customer_date) -
                         JULIANDAY(o.order_estimated_delivery_date)) <= 0
                THEN 'TIER_1'
                WHEN AVG(r.review_score) >= 3.0 THEN 'TIER_2'
                ELSE 'TIER_3'
            END AS quality_tier
        FROM   orders       o
        JOIN   order_items  oi ON o.order_id    = oi.order_id
        JOIN   sellers      s  ON oi.seller_id  = s.seller_id
        JOIN   order_reviews r  ON o.order_id   = r.order_id
        WHERE  o.order_status = 'delivered'
          AND  o.order_delivered_customer_date IS NOT NULL
          {filter_sql}
        GROUP  BY oi.seller_id, s.seller_state
        HAVING total_orders >= :min_orders
        ORDER  BY avg_review_score DESC, avg_delay_days ASC
        LIMIT  :top_n
    """, params)

    if df.empty:
        return json.dumps({"result": "No supplier data found."})
    return df.to_json(orient="records")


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
    category = str(category) if category else ""

    if group_by not in ("state", "city"):
        group_by = "state"

    region_col  = "c.customer_state" if group_by == "state" else "c.customer_city"
    cat_filter  = "AND LOWER(p.product_category_name) LIKE :cat" if category else ""

    df = query(f"""
        SELECT
            {region_col}              AS region,
            COUNT(DISTINCT o.order_id) AS total_orders,
            ROUND(SUM(oi.price), 2)    AS total_revenue,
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
        LIMIT  10
    """, {"cat": f"%{category.lower()}%" if category else None})

    if df.empty:
        return json.dumps({"result": "No regional demand data found."})
    return df.to_json(orient="records")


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
    category = str(category)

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
        suggestions = _suggest_close_categories(category)
        result = {"result": f"No reorder data found for category '{category}'."}
        if suggestions:
            result["did_you_mean"] = suggestions
            result["result"] += f" Did you mean one of: {', '.join(suggestions)}?"
        else:
            result["result"] += " Try a broader category name."
        return json.dumps(result)
    return df.to_json(orient="records")