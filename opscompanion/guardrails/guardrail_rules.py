"""Loads tool contracts from templates/guardrail_rules.yaml (or GUARDRAIL_RULES).
Text fields are Jinja2 templates, rendered with {{ tool }} = the required tool."""
import os
import re
from pathlib import Path

import yaml
from jinja2 import Template

from opscompanion.paths import CONFIG_DIR
DEFAULT_PATH = CONFIG_DIR / "guardrail_rules.yaml"

def load_contracts(path: str | Path | None = None) -> list[dict]:
    path = Path(path or os.getenv("GUARDRAIL_RULES", DEFAULT_PATH))
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    contracts = []
    for c in data.get("tool_contracts", []):
        ctx = {"tool": c["requires_tool"]}
        contracts.append({
            "name": c["name"],
            "requires_tool": c["requires_tool"],
            "claim_re": re.compile(c["claim"], re.IGNORECASE),
            "prompt_rule": Template(c.get("prompt_rule", "")).render(**ctx),
            "repair": Template(c["repair"]).render(**ctx),
        })
    return contracts


def load_argument_contracts(path=None) -> list[dict]:
    """argument_contracts from the rules file: name, parameter, repair (Jinja, rendered with ids=, parameter=)."""
    import yaml
    from jinja2 import Template
    path = Path(path or os.getenv("GUARDRAIL_RULES", DEFAULT_PATH))
    data = yaml.safe_load(path.read_text()) or {}
    return [{"name": c["name"], "parameter": c["parameter"], "repair": Template(c["repair"])}
            for c in data.get("argument_contracts", [])]


def load_section(section: str, path=None) -> list[dict]:
    """Any contract section from the rules file; each entry's `repair` becomes a Jinja template."""
    import yaml
    from jinja2 import Template
    path = Path(path or os.getenv("GUARDRAIL_RULES", DEFAULT_PATH))
    data = yaml.safe_load(path.read_text()) or {}
    return [{**c, "repair": Template(c["repair"])} for c in data.get(section, [])]
