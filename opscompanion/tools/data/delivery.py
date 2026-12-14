"""get_delivery_performance: per-seller delay, late % and reviews, worst first."""
from typing import Union

from langchain_core.tools import tool

from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.tools.data.common import _seller_metrics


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
