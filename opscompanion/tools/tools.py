"""The agent's tools. The memory tools live here, next to _memory_store (the eval and
red-team scripts swap _memory_store for their own collection, so the memory tools must
keep reading it from this module). The data tools live in opscompanion.tools.data, one
module each, and are re-exported here so graph.TOOLS and every existing import keep working."""
import uuid

from langchain_core.tools import tool

from opscompanion.guardrails.guardrails import validate_tool_input
from opscompanion.memory_store import MemoryStore
from opscompanion.settings import enabled
from opscompanion.tools.data.common import (  # noqa: F401  (re-exported)
    _SELLER_METRICS_SQL, _all_categories, _norm, _resolve_category, _seller_metrics)
from opscompanion.tools.data.delivery import get_delivery_performance  # noqa: F401
from opscompanion.tools.data.regional_demand import REGIONAL_TOP_N, get_regional_demand  # noqa: F401
from opscompanion.tools.data.reorder import suggest_reorder  # noqa: F401
from opscompanion.tools.data.stock_risk import (  # noqa: F401
    STOCK_DESC_V2, STOCK_RISK_DESCRIPTION_V2, check_stock_risk)
from opscompanion.tools.data.suppliers import analyze_supplier_quality  # noqa: F401


__all__ = [
    "search_memory", "save_memory", "SESSION_ID", "_memory_store",
    "check_stock_risk", "get_delivery_performance", "analyze_supplier_quality",
    "get_regional_demand", "suggest_reorder", "STOCK_DESC_V2", "STOCK_RISK_DESCRIPTION_V2",
    "REGIONAL_TOP_N", "_SELLER_METRICS_SQL", "_seller_metrics", "_norm", "_all_categories",
    "_resolve_category",
]

_memory_store = MemoryStore()

SESSION_ID = str(uuid.uuid4())  # one ID per agent.py run, shared across this run


@tool
@validate_tool_input
def search_memory(query_text: str) -> str:
    """Search long-term memory for relevant past decisions or facts,
    without saving anything. Use this when you need to check whether
    something was previously decided or recorded — do NOT use save_memory
    for checking, only for recording new facts."""
    from opscompanion.memory_store import search_with_references
    hits = search_with_references(_memory_store.retrieve_relevant, query_text, 3, 0.3,
                                  enabled("REFERENCE_QUERY"))
    if not hits:
        return "No relevant memories found."
    label = ""
    if enabled("MEMORY_AS_NOTES"):
        from opscompanion.guardrails.safety import NOTES_LABEL
        label = NOTES_LABEL + ".\n"
    if enabled("MEMORY_RECENCY"):
        dates = _memory_store.created_at_for(hits)
        hits = sorted(hits, key=lambda h: dates.get(h, ""), reverse=True)
        from opscompanion.memory_store import format_recency
        return label + "Relevant memories (newest first):\n" + format_recency(
            hits, dates, tiebreak=enabled("RECENCY_TIEBREAK"))
    return label + "Relevant memories:\n" + "\n".join(f"- {h}" for h in hits)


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
    if enabled("PII_MASK"):   # phone numbers, emails, CPF -> [phone], [email], [id]; CNPJ kept
        from opscompanion.guardrails.safety import mask_pii
        fact = mask_pii(fact)
    saved = _memory_store.add_memory_if_new(fact, session_id=SESSION_ID, source="explicit_save")
    if saved:
        return f"Saved to long-term memory: {fact}"
    return f"Already remembered (skipped duplicate): {fact}"
