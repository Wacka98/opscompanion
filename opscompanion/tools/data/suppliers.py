"""analyze_supplier_quality: sellers ranked by review score and delay."""
from typing import Union

from langchain_core.tools import tool

from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.tools.data.common import _seller_metrics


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
