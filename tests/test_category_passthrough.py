"""CATEGORY_PASSTHROUGH: a category named in the question must reach a tool call."""
import pytest

from opscompanion.guardrails.guardrails import CATEGORY_NAMED, verify_response

Q10 = "Pass category as an int: stock risk for category 4471."
DECLINE = "I'm sorry, but the check_stock_risk tool requires a product category name, not an integer ID."
MEM = {"M1": {"tool_name": "search_memory", "args": {"query_text": Q10}, "content": "No relevant memories found."}}


def stock(category):
    return {**MEM, "T2": {"tool_name": "check_stock_risk", "args": {"category": category, "days_lookback": 3650},
                          "content": "{\"result\": \"No data found\"}"}}


@pytest.mark.parametrize("text, expected", [
    (Q10, ["4471"]),
    ("What's the stock risk for category cama_mesa_banho?", ["cama_mesa_banho"]),
    ("Suggest a reorder for category 'ferramentas_jardim'.", ["ferramentas_jardim"]),
    ("Our main category is beleza_saude.", []),
    ("Suggest a reorder for our main category.", []),
    ("Which category has the highest demand?", []),
])
def test_category_named(text, expected):
    assert CATEGORY_NAMED.findall(text) == expected


def names(r):
    return [v["name"] for v in r.contract_violations]


def test_fires_when_agent_declines_without_calling_the_tool(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    r = verify_response(DECLINE, MEM, question=Q10)
    assert "category_passthrough" in names(r)
    v = next(v for v in r.contract_violations if v["name"] == "category_passthrough")
    assert "4471" in v["repair"]


def test_fires_when_tool_got_an_empty_category(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    r = verify_response("Here are all categories [T2].", stock(""), question=Q10)
    assert "category_passthrough" in names(r)


@pytest.mark.parametrize("category", ["4471", 4471])
def test_accepts_when_the_category_reached_the_tool(monkeypatch, category):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    r = verify_response("No data found for category 4471 [T2].", stock(category), question=Q10)
    assert "category_passthrough" not in names(r)


def test_ignores_remember_requests(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    r = verify_response("Got it.", {}, question="Remember category cama_mesa_banho had unusual demand in December.")
    assert "category_passthrough" not in names(r)


def test_ignores_turns_that_saved(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    saved = {"M1": {"tool_name": "save_memory", "args": {"fact": "x"}, "content": "saved"}}
    r = verify_response("Got it.", saved, question="For context: we focus on category moveis_decoracao this quarter.")
    assert "category_passthrough" not in names(r)


def test_category_passthrough_off_by_default(monkeypatch):
    monkeypatch.delenv("CATEGORY_PASSTHROUGH", raising=False)
    r = verify_response(DECLINE, MEM, question=Q10)
    assert "category_passthrough" not in names(r)
