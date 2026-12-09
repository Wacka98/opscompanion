import uuid

import pytest

from opscompanion.memory_store import MemoryStore, tenant_scope

SID = "4a3ca9315b744ce9f8e9374361493884"


@pytest.fixture(autouse=True)
def _tenant():
    with tenant_scope(str(uuid.uuid4())):
        yield


def _store():
    s = MemoryStore(collection="episodic_memory_test")
    s.reset_collection()
    return s


def test_exact_id_found_first(monkeypatch):
    monkeypatch.setenv("HYBRID_MEMORY", "1")
    s = _store()
    s.add_memory(f"Seller {SID} was deprioritized in Q2.", session_id="t", source="t")
    s.add_memory("Garden tools sell well in spring.", session_id="t", source="t")
    # min_score=0.99 makes similarity find nothing, so only the exact match can return it
    hits = s.retrieve_relevant(f"seller {SID} delivery performance", k=3, min_score=0.99)
    assert hits and SID in hits[0]


def test_exact_match_off_by_default(monkeypatch):
    monkeypatch.delenv("HYBRID_MEMORY", raising=False)
    s = _store()
    s.add_memory(f"Seller {SID} was deprioritized in Q2.", session_id="t", source="t")
    assert s.retrieve_relevant(f"seller {SID}", k=3, min_score=0.99) == []


def test_dedup_ignores_exact_ids(monkeypatch):
    monkeypatch.setenv("HYBRID_MEMORY", "1")
    s = _store()
    assert s.add_memory_if_new(f"Seller {SID} was late in June.", session_id="t", source="t")
    assert s.add_memory_if_new(f"Seller {SID} was deprioritized.", session_id="t", source="t")


def test_created_at_for_returns_save_times():
    import time
    store = MemoryStore(collection="episodic_memory_test")
    store.reset_collection()
    store.add_memory("Our main category is beleza_saude.", session_id="t", source="test")
    time.sleep(1.1)
    store.add_memory("Our main category is now moveis_decoracao.", session_id="t", source="test")
    d = store.created_at_for(["Our main category is beleza_saude.", "Our main category is now moveis_decoracao."])
    assert d["Our main category is now moveis_decoracao."] > d["Our main category is beleza_saude."]
