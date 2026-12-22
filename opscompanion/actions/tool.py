"""The schema the analyst agent is shown for propose_reorder (ACTION_PROPOSALS, analysts
only). graph.tool_node runs the call itself, through actions/service.py, because the
checks need this turn's tool results; this function is never called."""
from typing import Optional

from langchain_core.tools import tool


@tool
def propose_reorder(source_ref: str, product_id: str, seller_id: str,
                    quantity: Optional[int] = None) -> str:
    """
    Create a reorder request that waits for a teammate's approval. Nothing is ordered.
    Call it only when the user asks to prepare, raise or submit a reorder for approval,
    and only after suggest_reorder has run in this turn.
    Args:
        source_ref: the tag of a suggest_reorder result from this turn, e.g. "T3".
        product_id: the product_id of one row of that result, copied exactly.
        seller_id: the best_seller_id of the same row, copied exactly.
        quantity: units to request; leave it out to use that row's recommended_qty.
                  Never more than recommended_qty.
    Returns the request number, or the reasons no request was created.
    """
    raise RuntimeError("propose_reorder runs through graph.tool_node (actions/service.py)")


ACTION_TOOLS = [propose_reorder]
