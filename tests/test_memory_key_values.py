"""MEMORY_KEY_VALUES (on by default): a memory that states a setting is shown with the
exact value the tools take, so "furniture and decor (moveis_decoracao)" doesn't send the
English words to the stock tool (q45, thinking off: 1 of 5 without, 5 of 5 with, 21 Dec)."""
import pytest

import opscompanion.memory.memory_keys as mk
from opscompanion import graph as graph_module
from opscompanion.memory.memory_store import format_recency, key_values_note
from opscompanion.settings import SWITCHES
from opscompanion.tools import tools as tools_module

CATS = {"beleza_saude", "moveis_decoracao", "cama_mesa_banho"}
FACT = "User's main category is furniture and decor (moveis_decoracao)."
NOTE = "Seller cc419e0650a3c5ba77189a1882b7556a is a backup supplier."


@pytest.fixture(autouse=True)
def categories(monkeypatch):
    monkeypatch.setattr(mk, "_categories", lambda: CATS)


def test_on_by_default():
    assert SWITCHES["MEMORY_KEY_VALUES"] is True


@pytest.mark.parametrize("text, note", [
    (FACT, " (saved setting: main category = moveis_decoracao)"),
    ("User's team now covers the SP region instead of RJ.", " (saved setting: team region = SP)"),
    (NOTE, ""),
    ("Category cama_mesa_banho had unusual demand in December.", ""),
])
def test_note_gives_the_exact_value(text, note):
    assert key_values_note(text) == note


def test_format_recency_adds_the_note_only_when_asked():
    dates = {FACT: "2026-12-21T09:26:09.123", NOTE: "2026-12-20T08:00:00"}
    plain = format_recency([FACT, NOTE], dates)
    assert plain == (f"- [2026-12-21 09:26:09 UTC] {FACT}\n- [2026-12-20 08:00:00 UTC] {NOTE}")
    assert format_recency([FACT, NOTE], dates, key_values=True) == (
        f"- [2026-12-21 09:26:09 UTC] {FACT} (saved setting: main category = moveis_decoracao)\n"
        f"- [2026-12-20 08:00:00 UTC] {NOTE}")


class _Store:
    def retrieve_relevant(self, query, k=3, min_score=0.3):
        return [FACT, NOTE]

    def created_at_for(self, texts):
        return {FACT: "2026-12-21T09:26:09", NOTE: "2026-12-20T08:00:00"}


@pytest.mark.parametrize("switch, shown", [("1", True), ("0", False)])
def test_search_memory_follows_the_switch(monkeypatch, switch, shown):
    monkeypatch.setenv("MEMORY_KEY_VALUES", switch)
    monkeypatch.setattr(tools_module, "_memory_store", _Store())
    out = tools_module.search_memory.invoke({"query_text": "our main category"})
    assert FACT in out and NOTE in out
    assert ("main category = moveis_decoracao" in out) is shown


@pytest.mark.parametrize("switch, shown", [("1", True), ("0", False)])
def test_memories_in_the_system_message_follow_the_switch(monkeypatch, switch, shown):
    monkeypatch.setenv("MEMORY_KEY_VALUES", switch)
    monkeypatch.setattr(graph_module, "_memory_store", _Store())
    out = graph_module._retrieve_and_format_memories("Check stock risk for our main category.")
    assert FACT in out
    assert ("main category = moveis_decoracao" in out) is shown
