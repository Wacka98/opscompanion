"""Accounts and sign-in against a real Postgres.

Each test run uses its own throwaway schema, so it never touches app data.
Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless
REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import os
import time
import uuid

import psycopg
import pytest

from opscompanion.auth import accounts

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")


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


@pytest.fixture(autouse=True)
def db(monkeypatch):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    monkeypatch.setattr(accounts, "connect",
                        lambda: psycopg.connect(URL, options=f"-c search_path={schema}"))
    accounts.ensure_schema()
    yield
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _row(user_id):
    with accounts.connect() as conn:
        return conn.execute("SELECT * FROM app_users WHERE user_id = %s", (user_id,)).fetchone()


def test_create_and_sign_in():
    a = accounts.create_user("Alice", "correct horse")
    assert a.user_id == "alice"
    uuid.UUID(a.tenant_id)  # a real GUID
    assert accounts.authenticate("alice", "correct horse") == a
    assert accounts.authenticate("  ALICE ", "correct horse") == a  # normalized


def test_tenants_are_random_and_distinct():
    a = accounts.create_user("alice", "password-a")
    b = accounts.create_user("bob", "password-b")
    assert a.tenant_id != b.tenant_id
    assert accounts.authenticate("bob", "password-b").tenant_id == b.tenant_id


def test_two_accounts_can_never_share_a_tenant():
    """The tenant ID scopes memory, conversations, the personal data vault and usage
    budgets, so a shared one would show each account the other's. Teams get their own
    team_id instead; this keeps anyone from building them by sharing a tenant."""
    a = accounts.create_user("alice", "password-a")
    with pytest.raises(psycopg.errors.UniqueViolation):
        with accounts.connect() as conn:
            conn.execute("INSERT INTO app_users (user_id, tenant_id, password_hash) VALUES (%s, %s, %s)",
                         ("bob", a.tenant_id, "x"))


def test_password_is_hashed_not_stored():
    accounts.create_user("alice", "correct horse")
    row = _row("alice")
    stored = " ".join(str(v) for v in row)
    assert "correct horse" not in stored
    assert any(str(v).startswith("$argon2") for v in row)


def test_wrong_password_and_unknown_user_look_the_same():
    accounts.create_user("alice", "correct horse")
    assert accounts.authenticate("alice", "wrong password") is None
    assert accounts.authenticate("nobody", "correct horse") is None
    assert accounts.authenticate("", "") is None
    assert accounts.authenticate("alice", None) is None


def test_unknown_user_takes_about_as_long_as_known():
    accounts.create_user("alice", "correct horse")
    accounts.authenticate("nobody", "x")  # builds the dummy hash once

    def timed(uid):
        t = time.perf_counter()
        accounts.authenticate(uid, "wrong password")
        return time.perf_counter() - t

    known = min(timed("alice") for _ in range(3))
    unknown = min(timed("nobody") for _ in range(3))
    assert unknown > known * 0.5  # a hash is verified either way


def _unlock_all():
    with accounts.connect() as conn:
        conn.execute("UPDATE login_attempts SET locked_until = now() - interval '1 second'")


def test_lockout_after_repeated_failures(monkeypatch):
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "correct horse")
    for _ in range(2):
        assert accounts.sign_in("alice", "wrong") == accounts.SignIn(None, 0)
    third = accounts.sign_in("alice", "wrong")  # the failure that reaches the limit locks
    assert third.account is None and 0 < third.retry_after <= accounts.LOCKOUT_MINUTES * 60
    # locked: even the right password fails, and the time left is reported
    locked = accounts.sign_in("alice", "correct horse")
    assert locked.account is None and 0 < locked.retry_after <= third.retry_after
    _unlock_all()
    assert accounts.authenticate("alice", "correct horse") is not None


def test_unknown_user_id_locks_exactly_like_a_real_one(monkeypatch):
    """The countdown can be shown because it reveals nothing about which IDs exist."""
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "correct horse")
    real = [accounts.sign_in("alice", "wrong") for _ in range(4)]
    fake = [accounts.sign_in("nobody", "wrong") for _ in range(4)]
    assert [(r.account, r.retry_after > 0) for r in real] == \
           [(f.account, f.retry_after > 0) for f in fake] == \
           [(None, False), (None, False), (None, True), (None, True)]
    assert abs(real[-1].retry_after - fake[-1].retry_after) <= 2


def test_lockout_is_per_user_id(monkeypatch):
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "password-a")
    accounts.create_user("bob", "password-b")
    for _ in range(3):
        accounts.sign_in("alice", "wrong")
    assert accounts.sign_in("alice", "password-a").retry_after > 0
    assert accounts.authenticate("bob", "password-b") is not None


def test_locked_attempts_are_not_counted(monkeypatch):
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "correct horse")
    for _ in range(3):
        accounts.sign_in("alice", "wrong")
    for _ in range(5):
        accounts.sign_in("alice", "wrong")  # while locked: ignored
    _unlock_all()
    for _ in range(2):
        assert accounts.sign_in("alice", "wrong").retry_after == 0  # counting restarted
    assert accounts.authenticate("alice", "correct horse") is not None


def test_success_resets_failure_count(monkeypatch):
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "correct horse")
    for _ in range(2):
        accounts.authenticate("alice", "wrong")
    assert accounts.authenticate("alice", "correct horse") is not None
    for _ in range(2):
        accounts.authenticate("alice", "wrong")
    assert accounts.authenticate("alice", "correct horse") is not None  # not locked


def test_set_password_clears_lockout(monkeypatch):
    monkeypatch.setattr(accounts, "MAX_FAILED_ATTEMPTS", 3)
    accounts.create_user("alice", "old password")
    for _ in range(3):
        accounts.sign_in("alice", "wrong")
    accounts.set_password("alice", "new password")
    assert accounts.authenticate("alice", "new password") is not None


def test_schema_upgrade_from_first_version():
    """A database created by the first version (lockout columns on app_users) upgrades."""
    with accounts.connect() as conn:
        conn.execute("ALTER TABLE app_users ADD COLUMN failed_attempts integer NOT NULL DEFAULT 0, "
                     "ADD COLUMN locked_until timestamptz")
    a = accounts.create_user("alice", "correct horse")
    accounts.ensure_schema()
    assert accounts.authenticate("alice", "correct horse") == a
    with accounts.connect() as conn:
        cols = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'app_users' "
            "AND table_schema = current_schema()")}
    assert "locked_until" not in cols


def test_disabled_account_cannot_sign_in():
    accounts.create_user("alice", "correct horse")
    with accounts.connect() as conn:
        conn.execute("UPDATE app_users SET disabled = true WHERE user_id = 'alice'")
    assert accounts.authenticate("alice", "correct horse") is None


def test_set_password_keeps_tenant():
    a = accounts.create_user("alice", "old password")
    accounts.set_password("alice", "new password")
    assert accounts.authenticate("alice", "old password") is None
    assert accounts.authenticate("alice", "new password").tenant_id == a.tenant_id


@pytest.mark.parametrize("uid,pw", [("al", "long enough"), ("alice!", "long enough"),
                                    ("alice", "short")])
def test_create_rejects_bad_input(uid, pw):
    with pytest.raises(ValueError):
        accounts.create_user(uid, pw)


def test_has_accounts():
    assert accounts.has_accounts() is False
    accounts.create_user("alice", "password-1")
    assert accounts.has_accounts() is True


def test_duplicate_user_id_rejected():
    accounts.create_user("alice", "password-1")
    with pytest.raises(ValueError):
        accounts.create_user("ALICE", "password-2")

def test_active_account():
    acct = accounts.create_user("dora", "password123")
    assert accounts.active_account(" Dora ") == acct
    assert accounts.active_account("nobody") is None
    with accounts.connect() as conn:
        conn.execute("UPDATE app_users SET disabled = true WHERE user_id = 'dora'")
    assert accounts.active_account("dora") is None
