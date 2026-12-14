"""suggest_reorder: reorder quantities and the best supplier for a category."""
import json
from typing import Union

from langchain_core.tools import tool

from opscompanion.db import query
from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.tools.data.common import _resolve_category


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
