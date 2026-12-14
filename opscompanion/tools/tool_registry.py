"""Tool registry: what the project knows about each tool (kind, prompt summary),
loaded from config/tool_registry.yaml. graph.TOOLS is built from it (tools_in_bind_order)."""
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


def bind_order() -> list[str]:
    """The order the agent binds its tools in, which is the order of the tool schema the
    model receives: memory tools first, then data tools, each in registry order. It
    differs from the system prompt's list (registry order) and is kept as shipped:
    tests/snapshots/tool_schema.json fails on any change, since order reaches the model."""
    return ([t["name"] for t in REGISTRY if t["kind"] == "memory"]
            + [t["name"] for t in REGISTRY if t["kind"] == "data"])


def tools_in_bind_order(module) -> list:
    """The tool objects for every registry entry, taken from module, in bind order."""
    missing = [name for name in bind_order() if not hasattr(module, name)]
    if missing:
        raise LookupError(f"registered tools not found in {module.__name__}: {', '.join(missing)}")
    return [getattr(module, name) for name in bind_order()]


def is_memory_tool(name: str) -> bool:
    return name in MEMORY_TOOLS
