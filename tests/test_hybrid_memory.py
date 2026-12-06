from opscompanion.memory_store import MemoryStore

SID = "4a3ca9315b744ce9f8e9374361493884"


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
