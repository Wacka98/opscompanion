"""Tool registry: what the project knows about each tool (kind, prompt summary),
loaded from config/tool_registry.yaml. graph.TOOLS is built from it (tools_in_bind_order)."""
import os
from pathlib import Path

import yaml

from opscompanion.paths import CONFIG_DIR
REGISTRY_PATH = CONFIG_DIR / "tool_registry.yaml"
REGISTRY = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["tools"]

TOOL_NAMES = [t["name"] for t in REGISTRY]
MEMORY_TOOLS = {t["name"] for t in REGISTRY if t["kind"] == "memory"}
DATA_TOOLS = {t["name"] for t in REGISTRY if t["kind"] == "data"}
ACTION_TOOLS = {t["name"] for t in REGISTRY if t["kind"] == "action"}


def prompt_tool_list(actions: bool = False) -> list[dict]:
    """[{"name", "description"}] for the system prompt, in registry order. Action tools
    are listed only when offered (actions=True)."""
    return [{"name": t["name"], "description": t["summary"]} for t in REGISTRY
            if actions or t["kind"] != "action"]


def bind_order() -> list[str]:
    """The order the agent binds its tools in, which is the order of the tool schema the
    model receives: memory tools first, then data tools, each in registry order. It
    differs from the system prompt's list (registry order) and is kept as shipped:
    tests/snapshots/tool_schema.json fails on any change, since order reaches the model.
    Action tools are not here: when offered, they are bound after these (graph.build_llm)."""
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


def is_action_tool(name: str) -> bool:
    return name in ACTION_TOOLS
