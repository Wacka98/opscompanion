import os
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from opscompanion.guardrails.guardrail_rules import load_contracts
from opscompanion.tools.tool_registry import prompt_tool_list

TOOLS = prompt_tool_list()   # from config/tool_registry.yaml

from opscompanion.paths import TEMPLATES_DIR as TEMPLATE_DIR

_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    undefined=StrictUndefined,   # fail loudly on missing variables
    trim_blocks=True,            # drop the newline after {% ... %} tags
    lstrip_blocks=True,          # strip indentation before {% ... %} tags
    autoescape=False,            # this is a prompt, not HTML
)

def build_system_prompt(
    assistant_name: str = "OpsCompanion",
    domain: str = "supply chain operation planning",
    tools: list[dict] | None = None,
    max_categories: str = "2-3",
    actions: bool = False,
) -> str:
    """actions=True: the prompt for a model offered propose_reorder (ACTION_PROPOSALS,
    analysts in a team): the tool in the list, and rule 16."""
    template = _env.get_template("system_prompt.j2")
    return template.render(
        assistant_name=assistant_name,
        domain=domain,
        tools=tools if tools is not None else prompt_tool_list(actions),
        max_categories=max_categories,
        contracts=load_contracts(),
        actions=actions,
    ).strip()


# Backwards-compatible constant if other modules still import SYSTEM_PROMPT
SYSTEM_PROMPT = build_system_prompt()
SYSTEM_PROMPT_ACTIONS = build_system_prompt(actions=True)