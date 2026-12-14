"""get_regional_demand: orders, revenue and delivery days by state or city."""
import json
from typing import Union

from langchain_core.tools import tool

from opscompanion.db import query
from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.settings import enabled
from opscompanion.tools.data.common import _resolve_category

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
