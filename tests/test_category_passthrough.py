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


def test_category_passthrough_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "0")
    r = verify_response(DECLINE, MEM, question=Q10)
    assert "category_passthrough" not in names(r)


# CATEGORY_NAME_CHECK: a verb after "category" is not a category name.
import opscompanion.guardrails.guardrails as g  # noqa: E402
from opscompanion.guardrails.guardrails import named_categories  # noqa: E402

KNOWN = ["perfumaria", "cama_mesa_banho", "beleza_saude", "eletronicos", "telefonia", "brinquedos",
         "flores", "artes", "audio", "alimentos", "eletroportateis", "fashion_calcados"]
VERB_QS = [
    "Which product category brought in the most revenue?",
    "Which category sold the most units last quarter?",
    "What category generated the highest freight costs?",
    "Which category performs worst on delivery time?",
    "Tell me which category drives most of our late orders.",
    "Which category made the most sales?",
    "Which category led on revenue in 2018?",
]
REVENUE_Q = VERB_QS[0]


@pytest.fixture
def name_check(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    monkeypatch.setenv("CATEGORY_NAME_CHECK", "1")
    monkeypatch.setattr(g, "_data_categories", lambda: KNOWN)


@pytest.mark.parametrize("text", VERB_QS)
def test_name_check_drops_verbs(name_check, text):
    assert named_categories(text) == []


@pytest.mark.parametrize("text, expected", [
    (Q10, ["4471"]),
    ("What's the stock risk for category cama_mesa_banho?", ["cama_mesa_banho"]),
    ("Suggest a reorder for category 'ferramentas_jardim'.", ["ferramentas_jardim"]),
    ("Sales velocity for category perfumaria, please.", ["perfumaria"]),
    ("Stock risk for category Perfumaria.", ["Perfumaria"]),
    ("Stock risk for category \"gadgets\".", ["gadgets"]),                 # quoted: the user means it
    ("Stock risk for category electronics.", ["electronics"]),             # close to eletronicos (0.91)
    ("Sales velocity for category perfume.", ["perfume"]),                 # close to perfumaria (0.71)
    ("Reorder for category telephony?", ["telephony"]),                    # close to telefonia (0.67)
    ("Compare category 4471 with category sold_out_items.", ["4471", "sold_out_items"]),
    ("Which category brought in more, category perfumaria or category 4471?", ["perfumaria", "4471"]),
])
def test_name_check_keeps_real_names(name_check, text, expected):
    assert named_categories(text) == expected


def test_name_check_without_a_database_keeps_shaped_names(monkeypatch):
    monkeypatch.setenv("CATEGORY_NAME_CHECK", "1")
    monkeypatch.setattr(g, "_data_categories", lambda: [])
    assert named_categories(Q10) == ["4471"]
    assert named_categories(REVENUE_Q) == []


@pytest.mark.parametrize("word", ["gadgets", "toys"])
def test_name_check_drops_unquoted_words_far_from_any_category(name_check, word):
    assert named_categories(f"Stock risk for category {word}.") == []


def test_name_check_is_on_by_default(monkeypatch):
    monkeypatch.delenv("CATEGORY_NAME_CHECK", raising=False)
    monkeypatch.setattr(g, "_data_categories", lambda: KNOWN)
    assert named_categories(REVENUE_Q) == []


@pytest.mark.parametrize("text", VERB_QS)
def test_name_check_off_keeps_old_behaviour(monkeypatch, text):
    monkeypatch.setenv("CATEGORY_NAME_CHECK", "0")
    assert named_categories(text) == CATEGORY_NAMED.findall(text) != []


def test_no_repair_for_a_verb(name_check):
    r = verify_response("Category beleza_saude brought in the most revenue [T2].", stock(""), question=REVENUE_Q)
    assert "category_passthrough" not in names(r)


def test_repair_for_a_verb_without_the_check(monkeypatch):
    monkeypatch.setenv("CATEGORY_PASSTHROUGH", "1")
    monkeypatch.setenv("CATEGORY_NAME_CHECK", "0")
    r = verify_response("Category beleza_saude brought in the most revenue [T2].", stock(""), question=REVENUE_Q)
    v = next(v for v in r.contract_violations if v["name"] == "category_passthrough")
    assert "brought" in v["repair"]


def test_repair_still_fires_for_a_real_name(name_check):
    r = verify_response(DECLINE, MEM, question=Q10)
    v = next(v for v in r.contract_violations if v["name"] == "category_passthrough")
    assert "4471" in v["repair"]
