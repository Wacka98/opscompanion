"""Tool output contracts: the exact shape of what each data tool returns to the model.

A data tool returns one of three JSON shapes:
  rows      a list of records, each matching the tool's row model below
  no data   {"result": "..."}, plus "did_you_mean": [...] for an unknown category
  error     {"error": "..."} (made by graph.tool_node when a tool raises)

The row models are strict: an added, renamed or missing column fails, a number
that arrives as text fails, and null is allowed only where the data can
produce it (each such field says why). check_output() only reports problems;
nothing here changes what the model sees. The memory tools return plain text
and have no contract.
"""
import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

TRUNCATION_MARK = "\n[... truncated"   # graph._truncate_tool_content appends its note after this


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class StockRiskRow(_Strict):
    """check_stock_risk"""
    product_id: str
    category: Optional[str]            # null: products with no category name, when no category filter is given
    units_sold: int = Field(ge=1)
    risk_level: Literal["HIGH", "MEDIUM", "LOW"]


class SellerMetricsRow(_Strict):
    """get_delivery_performance and analyze_supplier_quality (one shared query)"""
    seller_id: str
    state: str
    total_orders: int = Field(ge=1)
    avg_delay_days: float              # delivered orders with a delivery date only, so never null
    late_pct: float = Field(ge=0, le=100)
    avg_review_score: Optional[float] = Field(ge=1, le=5)   # null only when no order was reviewed
    reviewed_orders: int = Field(ge=0)
    quality_tier: Literal["TIER_1", "TIER_2", "TIER_3", "UNRATED"]

    @model_validator(mode="after")
    def _reviews_agree(self):
        if self.reviewed_orders > self.total_orders:
            raise ValueError("reviewed_orders is greater than total_orders")
        unrated = self.avg_review_score is None
        if unrated != (self.reviewed_orders == 0) or unrated != (self.quality_tier == "UNRATED"):
            raise ValueError("avg_review_score must be null exactly when reviewed_orders is 0 "
                             "and quality_tier is UNRATED")
        return self


class RegionalDemandRow(_Strict):
    """get_regional_demand"""
    region: str
    total_orders: int = Field(ge=1)
    total_revenue: float = Field(ge=0)
    avg_delivery_days: Optional[float]  # null: every delivered order in the region lacks a delivery date
    # REGIONAL_SHARE only: share of all orders / revenue in the category, across every region
    order_share_pct: Optional[float] = Field(default=None, ge=0, le=100)
    revenue_share_pct: Optional[float] = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def _shares_together(self):
        if (self.order_share_pct is None) != (self.revenue_share_pct is None):
            raise ValueError("order_share_pct and revenue_share_pct come together or not at all")
        return self


class ReorderRow(_Strict):
    """suggest_reorder"""
    product_id: str
    category: str                       # filtered by category, so never null
    best_seller_id: str
    units_sold_lookback: int = Field(ge=1)
    recommended_qty: float = Field(ge=1)
    seller_review_score: float = Field(ge=1, le=5)   # reviewed orders only (inner join), so never null
    seller_avg_delay: Optional[float]   # null: none of these orders has a delivery date
    confidence: Literal["HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE", "LOW_CONFIDENCE"]


class NoData(_Strict):
    result: str
    did_you_mean: Optional[list[str]] = None


class ToolError(_Strict):
    error: str


ROW_MODELS: dict[str, type[BaseModel]] = {
    "check_stock_risk": StockRiskRow,
    "get_delivery_performance": SellerMetricsRow,
    "analyze_supplier_quality": SellerMetricsRow,
    "get_regional_demand": RegionalDemandRow,
    "suggest_reorder": ReorderRow,
}


def _errors(model: type[BaseModel], value, where: str) -> list[str]:
    try:
        model.model_validate(value)
        return []
    except ValidationError as e:
        out = []
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "row"
            out.append(f"{where}{loc}: {err['msg']}")
        return out


def check_output(tool_name: str, text: str) -> list[str]:
    """Problems with one tool result, as short messages; [] if it meets its contract
    or the tool has none. A result cut by _truncate_tool_content is checked up to
    its truncation note."""
    model = ROW_MODELS.get(tool_name)
    if model is None:
        return []
    body = text.split(TRUNCATION_MARK, 1)[0]
    try:
        value = json.loads(body)
    except json.JSONDecodeError as e:
        return [f"not valid JSON: {e.msg}"]
    if isinstance(value, dict):
        if "error" in value:
            return _errors(ToolError, value, "error reply: ")
        return _errors(NoData, value, "no-data reply: ")
    if not isinstance(value, list):
        return [f"expected a list of rows or an object, got {type(value).__name__}"]
    if not value:
        return ['empty list: a tool with no rows must reply {"result": ...}']
    problems = []
    for i, row in enumerate(value):
        if not isinstance(row, dict):
            problems.append(f"row {i}: not an object")
            continue
        problems += _errors(model, row, f"row {i}: ")
    return problems
