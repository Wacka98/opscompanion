import uuid
from datetime import datetime, timedelta, timezone

import pytest

from opscompanion.memory.memory_store import MemoryStore, tenant_scope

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


# ---------- duplicates ----------
OTHER = "cc419e0650a3c5ba77189a1882b7556a"


def _add(s, text, **said_at):
    return s.add_memory_if_new(text, session_id="t", source="t", **said_at)


@pytest.mark.parametrize("old, new", [
    (f"The backup supplier for moveis_decoracao is {SID}", f"The backup supplier for moveis_decoracao is {OTHER}"),
    ("The Q3 budget is 40 units per category", "The Q3 budget is 60 units per category"),
    ("Hold off reordering ferramentas_jardim until March", "Hold off reordering ferramentas_jardim until June"),
    (f"We buy from seller {SID}", f"We don't buy from seller {SID}"),
])
def test_a_changed_fact_is_not_a_duplicate(old, new):
    """These read almost the same (0.94 to 0.97), and used to be answered "Already remembered"
    while the old value stayed."""
    s = _store()
    assert _add(s, old) and _add(s, new)
    assert s.recent(k=1) == [new]


def test_the_same_fact_again_is_a_duplicate():
    s = _store()
    assert _add(s, "The Q3 budget is 40 units per category")
    assert not _add(s, "The Q3 budget is 40 units per category")
    assert not _add(s, "Our Q3 budget is 40 units per category.")


def test_a_fact_that_changes_back_is_saved():
    s = _store()
    assert _add(s, "The Q3 budget is 40 units") and _add(s, "The Q3 budget is 60 units")
    assert _add(s, "The Q3 budget is 40 units")
    assert s.recent(k=1) == ["The Q3 budget is 40 units"]


# ---------- a conversation summarised after it ended ----------
def test_a_fact_is_dated_when_it_was_said():
    s, now = _store(), datetime.now(timezone(timedelta(hours=8)))      # Postgres gives local time
    assert _add(s, "The Q3 budget is 60 units", said_at=now)
    assert _add(s, "The Q3 budget is 40 units", said_at=now - timedelta(days=1))   # saved later, said earlier
    assert s.recent(k=2) == ["The Q3 budget is 60 units", "The Q3 budget is 40 units"]
    assert s.created_at_for(["The Q3 budget is 60 units"])["The Q3 budget is 60 units"].endswith("+00:00")
