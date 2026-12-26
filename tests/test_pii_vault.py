"""Personal data vault (opscompanion/storage/pii_vault.py): tokens for phone numbers and emails,
values encrypted per tenant and shown back only to their owner; CPF never kept; masking
whenever the vault can't be used. Each test uses its own throwaway Postgres schema.
Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless REQUIRE_POSTGRES=1."""
import os
import threading
import uuid

import psycopg
import pytest
from cryptography.fernet import Fernet

from opscompanion.storage import pii_vault
from opscompanion.guardrails.safety import mask_pii

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
A, B = str(uuid.uuid4()), str(uuid.uuid4())
PHONE, EMAIL, CPF, CNPJ = "+55 11 91234-5678", "maria@example.com", "123.456.789-09", "12.345.678/0001-95"


def _reachable() -> bool:
    if not URL:
        return False
    try:
        psycopg.connect(URL, connect_timeout=3).close()
        return True
    except psycopg.Error:
        return False


if not _reachable():
    if os.getenv("REQUIRE_POSTGRES") == "1":
        raise RuntimeError("REQUIRE_POSTGRES=1 but Postgres is not reachable at DATABASE_URL")
    pytestmark = pytest.mark.skip(reason="needs Postgres (DATABASE_URL)")


@pytest.fixture
def vault(monkeypatch):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    options = f"-c search_path={schema}"
    monkeypatch.setattr(pii_vault, "connect", lambda: psycopg.connect(URL, options=options))
    monkeypatch.setenv("PII_VAULT_KEY", Fernet.generate_key().decode())
    pii_vault._cache.clear()
    pii_vault.ensure_schema()
    yield pii_vault
    pii_vault._cache.clear()
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def test_owner_gets_values_back_and_cpf_is_never_kept(vault):
    text = f"Remember my phone is {PHONE}, email {EMAIL}, CPF {CPF}, company CNPJ {CNPJ}."
    tok = vault.tokenize(text, A)
    assert tok == f"Remember my phone is [phone:1], email [email:1], CPF [id], company CNPJ {CNPJ}."
    assert vault.detokenize(tok, A) == f"Remember my phone is {PHONE}, email {EMAIL}, CPF [id], company CNPJ {CNPJ}."


def test_same_value_same_token_and_numbering_per_kind(vault):
    assert vault.tokenize(f"call {PHONE}", A) == "call [phone:1]"
    assert vault.tokenize("or +55 (11) 91234‑5678", A) == "or [phone:1]"   # same digits
    assert vault.tokenize("MARIA@example.com and joao@example.com", A) == "[email:1] and [email:2]"
    assert vault.tokenize("office (11) 3456-7890", A) == "office [phone:2]"


def test_another_tenant_cannot_read_a_token(vault):
    tok = vault.tokenize(f"call {PHONE}", A)
    assert vault.detokenize(tok, B) == tok
    assert vault.tokenize("call +55 21 99999-0000", B) == "call [phone:1]"   # B's own numbering
    pii_vault._cache.clear()                                                # from the database too
    assert vault.detokenize("[phone:1]", A) == PHONE
    assert vault.detokenize("[phone:1]", B) == "+55 21 99999-0000"


def test_values_are_encrypted_at_rest(vault):
    vault.tokenize(f"call {PHONE}, mail {EMAIL}", A)
    with vault.connect() as conn:
        rows = conn.execute("SELECT value_mac, value_enc FROM app_pii_vault").fetchall()
    stored = b" ".join(m.encode() + bytes(e) for m, e in rows)
    assert len(rows) == 2 and b"91234" not in stored and b"maria" not in stored


def test_a_value_under_another_key_stays_a_token(vault, monkeypatch):
    tok = vault.tokenize(f"call {PHONE}", A)
    pii_vault._cache.clear()
    monkeypatch.setenv("PII_VAULT_KEY", Fernet.generate_key().decode())
    assert vault.detokenize(tok, A) == tok


def test_concurrent_writers_never_share_a_number(vault):
    out = {}

    def save(i):
        out[i] = vault.tokenize(f"call +55 11 9{i:04d}-0000", A)

    workers = [threading.Thread(target=save, args=(i,)) for i in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert sorted(out.values()) == sorted(f"call [phone:{n}]" for n in range(1, 9))


# ---------- whenever the vault can't be used, it masks ----------
def test_without_a_key_or_a_tenant_it_masks(vault, monkeypatch):
    assert vault.tokenize(f"call {PHONE}", None) == "call [phone]"
    monkeypatch.delenv("PII_VAULT_KEY")
    assert vault.tokenize(f"call {PHONE}", A) == "call [phone]"
    assert vault.detokenize("call [phone:1]", A) == "call [phone:1]"


def test_database_down_masks_and_never_raises(monkeypatch):
    def down():
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(pii_vault, "connect", down)
    monkeypatch.setenv("PII_VAULT_KEY", Fernet.generate_key().decode())
    pii_vault._cache.clear()
    assert pii_vault.tokenize(f"call {PHONE}", A) == "call [phone]"
    assert pii_vault.detokenize("call [phone:7]", A) == "call [phone:7]"


def test_text_without_personal_data_never_reaches_the_database(monkeypatch):
    monkeypatch.setattr(pii_vault, "connect", lambda: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setenv("PII_VAULT_KEY", Fernet.generate_key().decode())
    text = "Stock risk for cama_mesa_banho, seller 6560211a19b47992c3666cc44a7e94c0, 64.3% late"
    assert pii_vault.tokenize(text, A) == text and pii_vault.detokenize(text, A) == text


def test_masking_leaves_tokens_alone():
    assert mask_pii("call [phone:12] or mail [email:3]") == "call [phone:12] or mail [email:3]"


# ---------- in the app: what is stored and sent vs. what the owner sees ----------
@pytest.fixture
def app_jobs(vault, monkeypatch):
    """ui.jobs with a stub agent module (no tracing), a stand-in store and no worker
    thread: start_job's own code runs, and what it would store and send is recorded."""
    import importlib
    import sys
    import types
    monkeypatch.setitem(sys.modules, "agent", types.SimpleNamespace(RECURSION_LIMIT=15))
    monkeypatch.delitem(sys.modules, "ui.jobs", raising=False)
    jobs = importlib.import_module("ui.jobs")
    rec = {}

    class Convs:
        graph = "graph"

        def create(self, title):
            rec["title"] = title
            return types.SimpleNamespace(thread_id="t1")

        def run_config(self, thread_id):
            return {"configurable": {"thread_id": thread_id}}, None, 0

    class NoThread:
        def __init__(self, target, args, daemon):
            rec["state_input"] = args[4]

        def start(self):
            pass

    monkeypatch.setattr(jobs, "store", lambda: Convs())
    # ui.jobs's own name only: Streamlit starts its script thread with the real module
    monkeypatch.setattr(jobs, "threading", types.SimpleNamespace(Thread=NoThread, Event=threading.Event))
    return jobs, rec


def _start_page():
    import streamlit as st
    from ui import jobs
    jobs.start_job(st.session_state["prompt"], False, admitted=True)
    st.markdown(jobs.ss.job["prompt"])


def _render_page():
    import streamlit as st
    from ui.helpers import shown
    st.markdown(shown(st.session_state["stored"]))


def test_app_stores_and_sends_tokens_and_shows_the_owner_the_number(app_jobs):
    from streamlit.testing.v1 import AppTest
    _, rec = app_jobs
    at = AppTest.from_function(_start_page, default_timeout=30)
    at.session_state["tenant_id"], at.session_state["prompt"] = A, f"Remember my phone is {PHONE}, CPF {CPF}"
    at.run()
    assert not at.exception
    sent = rec["state_input"]["messages"][0].content
    assert sent == "Remember my phone is [phone:1], CPF [id]" and rec["title"] == sent
    assert at.session_state["job"]["stored"] == sent

    for tenant, expected in ((A, f"Remember my phone is {PHONE}, CPF [id]"), (B, sent)):
        view = AppTest.from_function(_render_page, default_timeout=30)
        view.session_state["tenant_id"], view.session_state["stored"] = tenant, sent
        view.run()
        assert view.markdown[0].value == expected


# ---------- erasing: forget() for a deleted conversation's values, erase() for all ----------
def test_forget_erases_only_the_given_values_of_that_tenant(vault):
    tok = vault.tokenize(f"call {PHONE}, mail {EMAIL}", A)
    other = vault.tokenize(f"call {PHONE}", B)
    assert vault.forget(A, ["[phone:1]"]) == 1
    assert vault.forget(A, ["[phone:1]"]) == 0                           # already erased
    assert vault.detokenize(tok, A) == f"call [phone:1], mail {EMAIL}"   # this process: at once
    pii_vault._cache.clear()
    assert vault.detokenize(tok, A) == f"call [phone:1], mail {EMAIL}"   # and in the database
    assert vault.detokenize(other, B) == f"call {PHONE}"                 # B's own copy untouched
    with vault.connect() as conn:
        row = conn.execute("SELECT value_mac, value_enc, erased_at FROM app_pii_vault "
                           "WHERE tenant_id = %s AND kind = 'phone'", (A,)).fetchone()
    assert row[0] is None and row[1] is None and row[2] is not None      # nothing of it left


def test_erase_removes_everything_and_numbers_are_never_reused(vault):
    vault.tokenize(f"call {PHONE}, mail {EMAIL}", A)
    vault.tokenize("call +55 21 99999-0000", B)
    assert vault.kept(A) == 2
    assert vault.erase(A) == 2
    assert vault.kept(A) == 0 and vault.kept(B) == 1
    assert vault.detokenize("[phone:1] [email:1]", A) == "[phone:1] [email:1]"
    # the same phone typed again is a new value: an old [phone:1] in a memory can't
    # come to mean it
    assert vault.tokenize(f"call {PHONE}", A) == "call [phone:2]"
    assert vault.detokenize("[phone:1] [phone:2]", A) == f"[phone:1] {PHONE}"


def test_an_erase_elsewhere_reaches_this_process_within_the_cache_time(vault, monkeypatch):
    tok = vault.tokenize(f"call {PHONE}", A)
    assert vault.detokenize(tok, A) == f"call {PHONE}"                  # cached here
    with vault.connect() as conn:                                        # another process erases
        conn.execute("UPDATE app_pii_vault SET value_mac = NULL, value_enc = NULL, erased_at = now()")
    assert vault.detokenize(tok, A) == f"call {PHONE}"
    later = pii_vault.time.monotonic() + pii_vault.CACHE_SECONDS + 1
    monkeypatch.setattr(pii_vault.time, "monotonic", lambda: later)
    assert vault.detokenize(tok, A) == tok


def test_a_vault_made_before_erasing_existed_is_upgraded(vault):
    with vault.connect() as conn:
        conn.execute("DROP TABLE app_pii_vault")
        conn.execute(vault.SCHEMA.split("-- erased rows")[0])           # the first version
    vault.ensure_schema()
    vault.tokenize(f"call {PHONE}", A)
    assert vault.erase(A) == 1


def test_erase_button_erases_and_says_so(vault):
    from streamlit.testing.v1 import AppTest
    vault.tokenize(f"call {PHONE}, mail {EMAIL}", A)
    at = AppTest.from_function(_personal_data_page, default_timeout=30)
    at.session_state["tenant_id"] = A
    at.run()
    assert not at.exception
    assert "Kept now: 2" in at.caption[0].value
    at.button(key="erase_pii").click().run()
    assert at.session_state["thread_notice"].startswith("Your personal data was erased: 2")
    assert vault.kept(A) == 0
    assert at.button(key="erase_pii").disabled                           # nothing left to erase


def test_erase_button_with_the_database_down_erases_nothing(monkeypatch):
    import ui.threads as ui_threads

    class _SessionState(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__

    def down():
        raise psycopg.OperationalError("connection refused")
    monkeypatch.setattr(pii_vault, "connect", down)
    monkeypatch.setattr(ui_threads, "ss", _SessionState(tenant_id=A))
    ui_threads.erase_personal_data()
    assert ui_threads.ss["thread_notice"] == ui_threads.ERASE_FAILED


def _personal_data_page():
    import ui.threads
    ui.threads.render_personal_data(busy=False)


def test_cli_erase_asks_first_then_erases(vault, capsys, monkeypatch):
    import importlib
    import sys
    import opscompanion.telemetry.observability as observability
    monkeypatch.setattr(observability, "setup_tracing", lambda: None)   # no global tracer
    monkeypatch.delitem(sys.modules, "agent", raising=False)
    agent = importlib.import_module("agent")
    monkeypatch.delitem(sys.modules, "agent")
    from opscompanion.memory.memory_store import CLI_TENANT
    vault.tokenize(f"call {PHONE}", CLI_TENANT)
    agent.erase_my_data(ask=lambda prompt: "no")
    assert vault.kept(CLI_TENANT) == 1 and "Nothing erased" in capsys.readouterr().out
    agent.erase_my_data(ask=lambda prompt: "yes")
    assert vault.kept(CLI_TENANT) == 0 and "Erased 1" in capsys.readouterr().out
    agent.erase_my_data(ask=lambda prompt: pytest.fail("nothing to ask about"))
    assert "No personal data is kept" in capsys.readouterr().out
