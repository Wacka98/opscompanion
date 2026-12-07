"""REFERENCE_QUERY: extra memory searches for "my/our ..." phrases."""
import pytest

from opscompanion.memory_store import reference_phrases, search_with_references
from opscompanion.settings import enabled


@pytest.mark.parametrize("text, expected", [
    ("Show delivery performance for sellers in my team's region.", ["my team's region"]),
    ("Suggest a reorder for our main category.", ["our main category"]),
    ("Our main category is now moveis_decoracao.", ["Our main category"]),
    ("For context: my team now covers the SP region instead.", ["my team"]),
    ("Remember that seller X is our preferred supplier for Q3.", ["our preferred supplier"]),
    ("Compare my region and our main category.", ["my region", "our main category"]),
    ("What's the stock risk for category cama_mesa_banho?", []),
    ("", []),
])
def test_reference_phrases(text, expected):
    assert reference_phrases(text) == expected


def test_reference_phrases_no_repeats():
    assert reference_phrases("our main category and Our main category") == ["our main category"]


class FakeStore:
    def __init__(self, table):
        self.table, self.calls = table, []

    def retrieve(self, query, k, min_score):
        self.calls.append(query)
        return self.table.get(query, [])[:k]


Q = "Show delivery performance for sellers in my team's region."


def test_off_searches_full_query_only():
    store = FakeStore({Q: ["a"], "my team's region": ["b"]})
    assert search_with_references(store.retrieve, Q, 3, 0.3, use_refs=False) == ["a"]
    assert store.calls == [Q]


def test_on_merges_phrase_hits_without_duplicates():
    store = FakeStore({Q: ["a"], "my team's region": ["b", "a"]})
    assert search_with_references(store.retrieve, Q, 3, 0.3, use_refs=True) == ["a", "b"]
    assert store.calls == [Q, "my team's region"]


def test_on_finds_fact_full_query_misses():
    store = FakeStore({"my team's region": ["User's team now covers the SP region instead of RJ."]})
    assert search_with_references(store.retrieve, Q, 3, 0.3, use_refs=True) == [
        "User's team now covers the SP region instead of RJ."]


def test_on_without_phrase_is_unchanged():
    q = "What's the stock risk for category cama_mesa_banho?"
    store = FakeStore({q: ["a"]})
    assert search_with_references(store.retrieve, q, 3, 0.3, use_refs=True) == ["a"]
    assert store.calls == [q]


def test_reference_query_off_by_default(monkeypatch):
    monkeypatch.delenv("REFERENCE_QUERY", raising=False)
    assert not enabled("REFERENCE_QUERY")
