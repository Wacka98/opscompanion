"""The five read-only data tools, one module each. They need only the Olist database
(opscompanion.db) and the input checks: importing them loads neither Qdrant nor the
embedding model, so an MCP server can serve them on their own. The agent binds them
through opscompanion.tools.tools, which re-exports them next to the memory tools."""
from opscompanion.tools.data.delivery import get_delivery_performance
from opscompanion.tools.data.regional_demand import get_regional_demand
from opscompanion.tools.data.reorder import suggest_reorder
from opscompanion.tools.data.stock_risk import check_stock_risk
from opscompanion.tools.data.suppliers import analyze_supplier_quality

DATA_TOOLS = [check_stock_risk, get_delivery_performance, analyze_supplier_quality,
              get_regional_demand, suggest_reorder]
