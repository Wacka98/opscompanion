"""check_stock_risk: products ranked by recent units sold, with a risk level."""
import json
from typing import Union

from langchain_core.tools import tool

from opscompanion.db import query
from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.settings import enabled
from opscompanion.tools.data.common import _resolve_category

STOCK_DESC_V2 = enabled("STOCK_DESC_V2")
STOCK_RISK_DESCRIPTION_V2 = (
    "Rank products in a category by recent sales velocity (units sold) and label each "
    "HIGH, MEDIUM or LOW. There is no inventory data: this measures demand, not stock levels.\n"
    "Args:\n"
    "    category: product category name filter (empty = all categories)\n"
    "    days_lookback: how many recent days to analyse (default 3650, about 10 years, "
    "since the Olist dataset spans 2016-2018)\n"
    "Returns a JSON list of products ranked by units sold, with risk level."
)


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

if STOCK_DESC_V2:
    check_stock_risk.description = STOCK_RISK_DESCRIPTION_V2
