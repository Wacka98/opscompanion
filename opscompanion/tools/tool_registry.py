"""Tool registry: what the project knows about each tool (kind, prompt summary),
loaded from templates/tool_registry.yaml. graph.TOOLS must match it (tested)."""
import os
from opscompanion.settings import enabled
from pathlib import Path

import yaml

from opscompanion.paths import CONFIG_DIR
REGISTRY_PATH = CONFIG_DIR / "tool_registry.yaml"
REGISTRY = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["tools"]

TOOL_NAMES = [t["name"] for t in REGISTRY]
MEMORY_TOOLS = {t["name"] for t in REGISTRY if t["kind"] == "memory"}
DATA_TOOLS = {t["name"] for t in REGISTRY if t["kind"] == "data"}


def prompt_tool_list(sales_velocity_wording: bool | None = None) -> list[dict]:
    """[{"name", "description"}] for the system prompt, in registry order."""
    if sales_velocity_wording is None:
        sales_velocity_wording = enabled("STOCK_DESC_V2")
    return [{"name": t["name"],
             "description": (t.get("summary_sales_velocity")
                             if sales_velocity_wording and t.get("summary_sales_velocity")
                             else t["summary"])}
            for t in REGISTRY]


def is_memory_tool(name: str) -> bool:
    return name in MEMORY_TOOLS
