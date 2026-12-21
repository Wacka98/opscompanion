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


def test_two_facts_about_one_seller_are_not_duplicates():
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
