import os
from opscompanion.settings import enabled
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from opscompanion.guardrails.guardrail_rules import load_contracts
from opscompanion.tools.tool_registry import prompt_tool_list

TOOLS = prompt_tool_list()

from opscompanion.paths import TEMPLATES_DIR as TEMPLATE_DIR

_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    undefined=StrictUndefined,   # fail loudly on missing variables
    trim_blocks=True,            # drop the newline after {% ... %} tags
    lstrip_blocks=True,          # strip indentation before {% ... %} tags
    autoescape=False,            # this is a prompt, not HTML
)

TOOLS = [
    {"name": "check_stock_risk",         "description": "Find products at risk of stockout by category"},
    {"name": "get_delivery_performance", "description": "Analyse delivery delays by seller or state"},
    {"name": "analyze_supplier_quality", "description": "Rank suppliers by review score and delay rate"},
    {"name": "get_regional_demand",      "description": "Map demand volume by state or city"},
    {"name": "suggest_reorder",          "description": "Recommend reorder quantities and best supplier"},
    {"name": "save_memory",              "description": "Save a durable fact or decision for future sessions"},
    {"name": "search_memory",            "description": "Check long-term memory for prior decisions (read-only)"},
]

if enabled("STOCK_DESC_V2"):
    for t in TOOLS:
        if t["name"] == "check_stock_risk":
            t["description"] = "Rank products by sales velocity (units sold) by category"

def build_system_prompt(
    assistant_name: str = "OpsCompanion",
    domain: str = "supply chain operation planning",
    tools: list[dict] | None = None,
    max_categories: str = "2-3",
) -> str:
    template = _env.get_template("system_prompt.j2")
    return template.render(
        assistant_name=assistant_name,
        domain=domain,
        tools=tools if tools is not None else TOOLS,
        max_categories=max_categories,
        contracts=load_contracts(),
        sales_velocity_wording=enabled("STOCK_DESC_V2"),
        context_ack=enabled("CONTEXT_ACK"),
        memory_recency=enabled("MEMORY_RECENCY"),
    ).strip()


# Backwards-compatible constant if other modules still import SYSTEM_PROMPT
SYSTEM_PROMPT = build_system_prompt()