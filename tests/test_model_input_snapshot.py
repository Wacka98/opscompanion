"""Snapshot of what the model is told: the tool schema both backends send, and the
system prompt, built with the shipped switch defaults (whatever .env says).

A mismatch is a model-facing change. Run a sweep before shipping it, then update
the snapshot and commit it with the change:
    UPDATE_SNAPSHOTS=1 uv run pytest tests/test_model_input_snapshot.py
"""
import difflib
import json
import os
from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

import opscompanion.graph as graph_module
from opscompanion.actions.tool import ACTION_TOOLS
from opscompanion.prompting.prompts import build_system_prompt
from opscompanion.settings import SWITCHES
from opscompanion.tools.tool_registry import prompt_tool_list

SNAPSHOTS = Path(__file__).parent / "snapshots"
UPDATE = os.environ.get("UPDATE_SNAPSHOTS") == "1"
HOW = ("Model-facing change: run a sweep before shipping, then update the snapshot with\n"
       "    UPDATE_SNAPSHOTS=1 uv run pytest tests/test_model_input_snapshot.py")


@pytest.fixture
def shipped_defaults(monkeypatch):
    for name, on in SWITCHES.items():
        monkeypatch.setenv(name, "1" if on else "0")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")      # lets ChatGroq build; nothing is sent


def _check(name: str, current: str) -> None:
    path = SNAPSHOTS / name
    if UPDATE:
        path.parent.mkdir(exist_ok=True)
        path.write_text(current, encoding="utf-8", newline="\n")
        return
    assert path.exists(), f"{path} is missing: create it with UPDATE_SNAPSHOTS=1"
    saved = path.read_text(encoding="utf-8")
    if current != saved:
        diff = difflib.unified_diff(saved.splitlines(True), current.splitlines(True),
                                    f"saved/{name}", f"current/{name}")
        pytest.fail(f"{HOW}\n\n" + "".join(list(diff)[:80]), pytrace=False)


def _schema() -> list[dict]:
    return [convert_to_openai_tool(t) for t in graph_module.TOOLS]


def test_tool_schema_matches_snapshot(shipped_defaults):
    _check("tool_schema.json", json.dumps(_schema(), indent=2, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("backend", ["ollama", "groq"])
@pytest.mark.parametrize("thinking", [False, True])
def test_both_backends_send_this_schema(shipped_defaults, backend, thinking):
    bound = graph_module.build_llm(thinking=thinking, backend=backend)
    assert bound.kwargs["tools"] == _schema()


def test_system_prompt_matches_snapshot(shipped_defaults):
    _check("system_prompt.txt", build_system_prompt(tools=prompt_tool_list()) + "\n")


# ACTION_PROPOSALS: what an analyst in a team is shown instead (actions/actor.may_propose).
def _schema_with_actions() -> list[dict]:
    return [convert_to_openai_tool(t) for t in graph_module.TOOLS + ACTION_TOOLS]


def test_tool_schema_with_actions_matches_snapshot(shipped_defaults):
    _check("tool_schema_actions.json", json.dumps(_schema_with_actions(), indent=2, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("backend", ["ollama", "groq"])
@pytest.mark.parametrize("thinking", [False, True])
def test_both_backends_send_the_actions_schema(shipped_defaults, backend, thinking):
    bound = graph_module.build_llm(thinking=thinking, backend=backend, actions=True)
    assert bound.kwargs["tools"] == _schema_with_actions()


def test_system_prompt_with_actions_matches_snapshot(shipped_defaults):
    _check("system_prompt_actions.txt",
           build_system_prompt(tools=prompt_tool_list(actions=True), actions=True) + "\n")
