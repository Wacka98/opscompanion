"""Accounts: who may sign in, and the tenant each account owns.

A user signs in with a user_id (login name) and a password. Each account
has a random tenant_id (UUID) that is never typed or shown; it is the key
for all per-user data (memory, conversation history, traces).

Passwords are stored only as Argon2 hashes. Sign-in never reveals whether a
user_id exists: a wrong password and an unknown user_id get the same answer
and take about as long, and failed attempts are counted for every user_id
typed (login_attempts), existing or not. After repeated failures that
user_id is locked for a while, and the time left can be shown safely,
because a made-up user_id locks exactly like a real one.
"""
import os
import re
import uuid
from dataclasses import dataclass

import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MAX_FAILED_ATTEMPTS = int(os.getenv("LOGIN_MAX_FAILED_ATTEMPTS", "5"))
LOCKOUT_MINUTES = int(os.getenv("LOGIN_LOCKOUT_MINUTES", "5"))
MIN_PASSWORD_LENGTH = 8
USER_ID_PATTERN = re.compile(r"^[a-z0-9_.-]{3,32}$")

_hasher = PasswordHasher()
_dummy_hash = None  # verified against for unknown users, so timing is the same

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_users (
    user_id         text PRIMARY KEY,
    tenant_id       uuid NOT NULL UNIQUE,
    password_hash   text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    disabled        boolean NOT NULL DEFAULT false
);
-- Keyed by the user_id as typed (normalized), whether or not the account exists.
CREATE TABLE IF NOT EXISTS login_attempts (
    user_id         text PRIMARY KEY,
    failed_attempts integer NOT NULL DEFAULT 0,
    locked_until    timestamptz
);
-- Lockout used to live on app_users (first version); it moved to login_attempts.
ALTER TABLE app_users DROP COLUMN IF EXISTS failed_attempts;
ALTER TABLE app_users DROP COLUMN IF EXISTS locked_until;
"""


@dataclass(frozen=True)
class Account:
    user_id: str
    tenant_id: str  # UUID as a string


@dataclass(frozen=True)
class SignIn:
    account: Account | None    # set only on success
    retry_after: int = 0       # seconds until this user_id may try again (0 = not locked)


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return url


def connect() -> psycopg.Connection:
    """A new connection. Tests replace this to use their own schema."""
    return psycopg.connect(database_url())


def ensure_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def normalize_user_id(user_id: str) -> str:
    return (user_id or "").strip().lower()


def create_user(user_id: str, password: str) -> Account:
    """Create an account with a fresh random tenant_id. Raises ValueError if
    the user_id is invalid or taken, or the password is too short."""
    uid = normalize_user_id(user_id)
    if not USER_ID_PATTERN.match(uid):
        raise ValueError("user_id must be 3-32 characters: a-z, 0-9, '_', '.', '-'")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    tenant_id = str(uuid.uuid4())
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO app_users (user_id, tenant_id, password_hash) VALUES (%s, %s, %s)",
                (uid, tenant_id, _hasher.hash(password)))
    except psycopg.errors.UniqueViolation:
        raise ValueError(f"user_id {uid!r} already exists") from None
    return Account(uid, tenant_id)


def set_password(user_id: str, password: str) -> None:
    """Replace a password and clear any lockout. The tenant_id is kept."""
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    uid = normalize_user_id(user_id)
    with connect() as conn:
        cur = conn.execute("UPDATE app_users SET password_hash = %s WHERE user_id = %s",
                           (_hasher.hash(password), uid))
        if cur.rowcount == 0:
            raise ValueError(f"no such user: {user_id!r}")
        conn.execute("DELETE FROM login_attempts WHERE user_id = %s", (uid,))


def user_exists(user_id: str) -> bool:
    """For admin scripts only; the sign-in path never reveals this."""
    with connect() as conn:
        return conn.execute("SELECT 1 FROM app_users WHERE user_id = %s",
                            (normalize_user_id(user_id),)).fetchone() is not None


def active_account(user_id: str) -> Account | None:
    """The account for this user ID if it exists and isn't disabled (for restoring a
    signed-in session from its cookie; the password was checked at sign-in)."""
    with connect() as conn:
        row = conn.execute("SELECT user_id, tenant_id FROM app_users "
                           "WHERE user_id = %s AND NOT disabled",
                           (normalize_user_id(user_id),)).fetchone()
    return Account(row[0], str(row[1])) if row else None


def has_accounts() -> bool:
    """True once any account exists. The sign-in page uses it to tell a first-time
    user to run the seed script; it says nothing about which accounts exist."""
    with connect() as conn:
        return conn.execute("SELECT 1 FROM app_users LIMIT 1").fetchone() is not None


def _verify(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def _seconds_left(conn, uid: str) -> int:
    row = conn.execute(
        "SELECT GREATEST(0, CEIL(EXTRACT(EPOCH FROM locked_until - now())))::int "
        "FROM login_attempts WHERE user_id = %s AND locked_until > now()", (uid,)).fetchone()
    return row[0] if row else 0


def sign_in(user_id: str, password: str) -> SignIn:
    """Check a sign-in. On success the account; otherwise no account, and
    retry_after > 0 if this user_id is locked. Identical for unknown user_ids."""
    global _dummy_hash
    uid = normalize_user_id(user_id)
    with connect() as conn:
        row = conn.execute("SELECT tenant_id, password_hash, disabled FROM app_users "
                           "WHERE user_id = %s", (uid,)).fetchone()
        if row is None:
            if _dummy_hash is None:
                _dummy_hash = _hasher.hash(uuid.uuid4().hex)
            _verify(_dummy_hash, password or "")  # same work as for a real account
            ok, tenant_id, password_hash = False, None, None
        else:
            tenant_id, password_hash, disabled = row
            ok = _verify(password_hash, password or "") and not disabled

        left = _seconds_left(conn, uid)
        if left:
            return SignIn(None, left)           # locked: not counted, same for everyone
        if ok:
            conn.execute("DELETE FROM login_attempts WHERE user_id = %s", (uid,))
            if _hasher.check_needs_rehash(password_hash):
                conn.execute("UPDATE app_users SET password_hash = %s WHERE user_id = %s",
                             (_hasher.hash(password), uid))
            return SignIn(Account(uid, str(tenant_id)))

        # One more failure for this user_id; the one that reaches the limit locks it.
        conn.execute(
            "INSERT INTO login_attempts AS a (user_id, failed_attempts) VALUES (%(uid)s, 1) "
            "ON CONFLICT (user_id) DO UPDATE SET failed_attempts = a.failed_attempts + 1",
            {"uid": uid})
        conn.execute(
            "UPDATE login_attempts SET failed_attempts = 0, "
            "       locked_until = now() + make_interval(mins => %(mins)s) "
            "WHERE user_id = %(uid)s AND failed_attempts >= %(max)s",
            {"uid": uid, "mins": LOCKOUT_MINUTES, "max": MAX_FAILED_ATTEMPTS})
        return SignIn(None, _seconds_left(conn, uid))


def authenticate(user_id: str, password: str) -> Account | None:
    """The account if user_id and password match an enabled, unlocked
    account; otherwise None, whatever the reason."""
    return sign_in(user_id, password).account