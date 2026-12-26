"""KEYED_MEMORY: a newer fact for the same setting replaces the older one in search."""
import uuid

import pytest

from opscompanion.memory.memory_keys import fact_keys, replaces

CATS = {"beleza_saude", "moveis_decoracao", "esporte_lazer", "cama_mesa_banho"}


# Wordings the model actually saved in past sweeps (eval/results).
@pytest.mark.parametrize("text, keys", [
    ("Our main category is beleza_saude", {"main category": "beleza_saude"}),
    ("User stated main category is moveis_decoracao", {"main category": "moveis_decoracao"}),
    ("User updated main category to moveis_decoracao", {"main category": "moveis_decoracao"}),
    ("Main category changed to esporte_lazer", {"main category": "esporte_lazer"}),
    ("We mainly sell in the moveis_decoracao category.", {"main category": "moveis_decoracao"}),
    ("User's main category is furniture and decor (moveis_decoracao), not health and beauty.",
     {"main category": "moveis_decoracao"}),
    ("Main category changed from beleza_saude to esporte_lazer", {"main category": "esporte_lazer"}),
    ("Secondary category is beleza_saude", {"secondary category": "beleza_saude"}),
    ("Team responsible for RJ region", {"team region": "RJ"}),
    ("User's team now covers the SP region instead of RJ.", {"team region": "SP"}),
    ("User's team is now responsible for the RJ region, SP region moved to another team.",
     {"team region": "RJ"}),
    ("User team responsible for SP region", {"team region": "SP"}),
    ("User's team region changed back to RJ from SP", {"team region": "RJ"}),
    ("Our region is RJ", {"region": "RJ"}),
    # the user's own words, as saved when a conversation ends
    ("For context: my team is responsible for the SP region.", {"team region": "SP"}),
    ("My team is back on the RJ region, and SP went to another team.", {"team region": "RJ"}),
    ("We mainly sell moveis_decoracao.", {"main category": "moveis_decoracao"}),
    ("We sell mostly beleza_saude, some cama_mesa_banho", {"main category": "beleza_saude"}),
    ("Seller cc419e0650a3c5ba77189a1882b7556a mostly sells beleza_saude", {}),
    ("We mainly sell in SP.", {}),
    # a note about a region, not which one is theirs: no key
    ("Seller cc419e0650a3c5ba77189a1882b7556a is slow in the RJ region", {}),
    ("We opened a warehouse in the SP region", {}),
    ("Our team lost two sellers in the SP region", {}),
    ("We handle it ourselves in the SP region", {}),
    # ordinary notes: no key
    ("Category cama_mesa_banho had unusual demand in December.", {}),
    ("User prefers to focus on the moveis_decoracao category", {}),
    ("Seller cc419e0650a3c5ba77189a1882b7556a is a backup supplier.", {}),
    ("Southeast demand spiked in Q2.", {}),
    ("We only work with sellers that have an average review score of at least 4.", {}),
    ("User plans reorders every quarter, not every month", {}),
    ("User phone number is [phone:1] and email is [email:1]", {}),
])
def test_fact_keys(text, keys):
    assert fact_keys(text, CATS) == keys


def test_category_needs_a_name_from_the_data():
    assert fact_keys("Our main category is furniture.", CATS) == {}
    assert fact_keys("Our main category is beleza_saude.", set()) == {}   # no database: no key


def test_replaces_only_facts_whose_settings_the_new_one_states():
    assert replaces({"main category": "x"}, {"main category": "y"})
    assert not replaces({"main category": "x"}, {"secondary category": "y"})
    assert not replaces({"main category": "x"}, {})
    # an older fact that also states another setting is kept, so that setting isn't lost
    assert not replaces({"team region": "SP"}, {"team region": "RJ", "main category": "y"})


# ---------- the store (needs Qdrant, like test_hybrid_memory) ----------

@pytest.fixture
def store(monkeypatch):
    import opscompanion.memory.memory_keys as mk
    from opscompanion.memory.memory_store import MemoryStore, tenant_scope
    monkeypatch.setattr(mk, "_categories", lambda: CATS)
    monkeypatch.setenv("KEYED_MEMORY", "1")
    with tenant_scope(str(uuid.uuid4())):
        s = MemoryStore(collection="episodic_memory_test")
        s.reset_collection()
        yield s


def _search(s, q):
    return s.retrieve_relevant(q, k=5, min_score=0.0)


def test_newer_fact_replaces_older(store):
    store.save_fact("User's main category is beleza_saude", "t", "t")
    saved, replaced = store.save_fact("User's main category is moveis_decoracao", "t", "t")
    assert saved and replaced == ["User's main category is beleza_saude"]
    assert _search(store, "our main category") == ["User's main category is moveis_decoracao"]


def test_change_back_is_saved_although_it_reads_like_a_duplicate(store):
    store.save_fact("User's team is responsible for the RJ region.", "t", "t")
    store.save_fact("User's team now covers the SP region instead of RJ.", "t", "t")
    saved, _ = store.save_fact("User's team covers the RJ region again.", "t", "t")
    assert saved
    assert _search(store, "my team's region") == ["User's team covers the RJ region again."]


def test_different_settings_stay_apart(store):
    store.save_fact("Main category is cama_mesa_banho", "t", "t")
    store.save_fact("Secondary category is beleza_saude", "t", "t")
    assert set(_search(store, "our category")) == {"Main category is cama_mesa_banho",
                                                   "Secondary category is beleza_saude"}


def test_notes_without_a_key_are_saved_as_before(store):
    assert store.save_fact("Southeast demand spiked in Q2.", "t", "t") == (True, [])
    assert store.save_fact("Southeast demand spiked in Q2.", "t", "t") == (False, [])   # duplicate


def test_notes_about_a_region_do_not_replace_each_other(store):
    notes = ["We opened a warehouse in the SP region", "Seller cc419e0650a3c5ba77189a1882b7556a is slow in the RJ region"]
    for note in notes:
        assert store.save_fact(note, session_id="t", source="explicit_save") == (True, [])
    assert sorted(_search(store, "region")) == sorted(notes)


def test_facts_saved_before_the_switch_are_replaced_too(store):
    store.add_memory("Our main category is beleza_saude.", session_id="t", source="t")   # no fact_keys payload
    _, replaced = store.save_fact("Our main category is now moveis_decoracao.", "t", "t")
    assert replaced == ["Our main category is beleza_saude."]


def test_replaced_facts_stay_stored_for_erasure(store):
    store.save_fact("User's main category is beleza_saude", "t", "t")
    store.save_fact("User's main category is moveis_decoracao", "t", "t")
    assert "User's main category is beleza_saude" in store.texts()


def test_switch_off_searches_everything(store, monkeypatch):
    store.save_fact("User's main category is beleza_saude", "t", "t")
    store.save_fact("User's main category is moveis_decoracao", "t", "t")
    monkeypatch.setenv("KEYED_MEMORY", "0")
    assert len(_search(store, "our main category")) == 2


def test_a_fact_never_replaces_another_accounts(store):
    from opscompanion.memory.memory_store import tenant_scope
    store.save_fact("User's main category is beleza_saude", "t", "t")
    with tenant_scope(str(uuid.uuid4())):
        assert store.save_fact("User's main category is moveis_decoracao", "t", "t") == (True, [])
    assert _search(store, "our main category") == ["User's main category is beleza_saude"]


def test_a_late_summary_does_not_undo_a_newer_setting(store):
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    store.save_fact("Main category is beleza_saude", session_id="t", source="explicit_save", said_at=now - timedelta(days=2))
    # said a day ago in a conversation that was left open: newer than the saved value, so it replaces it
    assert store.save_fact("We mainly sell esporte_lazer.", session_id="t", source="auto_summary", said_at=now - timedelta(days=1)) \
        == (True, ["Main category is beleza_saude"])
    store.save_fact("Main category is moveis_decoracao", session_id="t", source="explicit_save")
    # another one from a day ago: the value saved today stays
    assert store.save_fact("We mainly sell cama_mesa_banho.", session_id="t", source="auto_summary", said_at=now - timedelta(days=1)) \
        == (False, [])
    assert _search(store, "main category") == ["Main category is moveis_decoracao"]
