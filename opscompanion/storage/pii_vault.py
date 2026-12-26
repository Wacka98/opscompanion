"""Personal data vault: a user's own phone numbers and emails are visible to them, and to
nobody else.

Before a user's message reaches the conversation history, the model, memory or Phoenix,
tokenize() replaces each phone number and email with a token numbered per tenant
("[phone:1]", "[email:2]") and keeps the real value, encrypted, in app_pii_vault under
that tenant. Only the user's own screen turns tokens back into values (detokenize(), with
the signed-in tenant). So the stored conversation, long-term memory, traces and the model
provider (Groq) only ever see tokens.

  CPF (a person's national ID) is never kept: it becomes [id], as with mask_pii. It is
      as often someone else's (a seller's owner, red-team rt27) as the user's own, and
      the assistant needs neither.
  CNPJ (a company's registration number) is kept as written.

The same value always gets the same token within a tenant (a keyed hash finds it), so a
saved fact and a later question about it agree. Tokens of one tenant mean nothing to
another: detokenize() looks values up under the given tenant only.

Erasing: forget() removes the values of given tokens (a deleted conversation's, when
nothing else of the tenant refers to them: ThreadStore.delete) and erase() all of a
tenant's ("Erase my personal data"). The value and its keyed hash are wiped and the row
stays as a marker, so a number is never handed out again: an old [phone:1] left in a
memory can't come to mean a newer phone. Erased tokens stay as they are on screen.

PII_VAULT_KEY (a Fernet key: python -c "from cryptography.fernet import Fernet;
print(Fernet.generate_key().decode())") turns the vault on. Without it, without a tenant,
or if Postgres can't be reached, tokenize() masks as before ([phone], [email]): nothing is
kept and nothing raw gets through. Neither function ever raises.
"""
import base64
import hashlib
import hmac
import logging
import os
import re
import time

import psycopg
from cryptography.fernet import Fernet, InvalidToken

from opscompanion.auth.accounts import database_url
from opscompanion.guardrails.safety import mask_pii, replace_pii

log = logging.getLogger(__name__)

KINDS = {"[phone]": "phone", "[email]": "email"}   # kept for the owner; "[id]" (CPF) is not
TOKEN = re.compile(r"\[(phone|email):(\d+)\]")
_CACHE_MAX = 2048
# (tenant, kind, n) -> (value, expires). A value never changes but can be erased: this
# process drops it at once, others within CACHE_SECONDS.
CACHE_SECONDS = 60
_cache: dict[tuple[str, str, int], tuple[str, float]] = {}

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_pii_vault (
    tenant_id   uuid NOT NULL,
    kind        text NOT NULL,
    n           integer NOT NULL,
    value_mac   text NOT NULL,
    value_enc   bytea NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, kind, n),
    UNIQUE (tenant_id, value_mac)
);
-- erased rows keep their number and lose their value (forget, erase)
ALTER TABLE app_pii_vault ALTER COLUMN value_mac DROP NOT NULL,
                          ALTER COLUMN value_enc DROP NOT NULL,
                          ADD COLUMN IF NOT EXISTS erased_at timestamptz;
"""


def connect() -> psycopg.Connection:
    """A new connection. Tests replace this to use their own schema."""
    return psycopg.connect(database_url())


def ensure_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def _fernet() -> Fernet | None:
    key = os.environ.get("PII_VAULT_KEY", "").strip()
    if not key:
        return None
    try:
        return Fernet(key.encode())
    except (ValueError, TypeError):
        log.warning("[pii_vault] PII_VAULT_KEY is not a valid Fernet key: masking instead")
        return None


OFF_NOTICE = ("[pii_vault] off (no PII_VAULT_KEY): phone numbers and emails are masked, not "
              "kept; python3 scripts/init_secrets.py sets a key")


def enabled() -> bool:
    return _fernet() is not None


def _normalized(kind: str, value: str) -> str:
    return re.sub(r"\D", "", value) if kind == "phone" else value.strip().lower()


def _mac(tenant_id: str, kind: str, value: str) -> str:
    key = hashlib.sha256(b"pii-vault-mac|" + os.environ["PII_VAULT_KEY"].strip().encode()).digest()
    msg = f"{tenant_id}|{kind}|{_normalized(kind, value)}".encode()
    return base64.urlsafe_b64encode(hmac.new(key, msg, hashlib.sha256).digest()).decode()


def _token_for(conn, fernet: Fernet, tenant_id: str, kind: str, value: str, new: list) -> int:
    """The tenant's number for this value, a new one if it has none yet. One writer per
    tenant at a time (an advisory lock), so numbers never clash."""
    mac = _mac(tenant_id, kind, value)
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"pii_vault|{tenant_id}",))
    row = conn.execute("SELECT n FROM app_pii_vault WHERE tenant_id = %s AND value_mac = %s",
                       (tenant_id, mac)).fetchone()
    if row:
        return row[0]
    n = conn.execute("SELECT coalesce(max(n), 0) + 1 FROM app_pii_vault WHERE tenant_id = %s AND kind = %s",
                     (tenant_id, kind)).fetchone()[0]
    conn.execute("INSERT INTO app_pii_vault (tenant_id, kind, n, value_mac, value_enc) "
                 "VALUES (%s, %s, %s, %s, %s)",
                 (tenant_id, kind, n, mac, fernet.encrypt(value.encode())))
    new.append(((str(tenant_id), kind, n), value))   # cached once the transaction commits
    return n


def _remember(key, value) -> None:
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = (value, time.monotonic() + CACHE_SECONDS)


def _cached(key) -> str | None:
    hit = _cache.get(key)
    if hit is None or hit[1] < time.monotonic():
        return None
    return hit[0]


def _drop_cached(tenant: str, keys=None) -> None:
    for k in [k for k in _cache if k[0] == tenant and (keys is None or k[1:] in keys)]:
        _cache.pop(k, None)


def tokenize(text: str, tenant_id: str | None) -> str:
    """The text with phone numbers and emails replaced by this tenant's tokens (kept in
    the vault) and CPF by [id]. Masks instead when the vault is off or unreachable."""
    text = text or ""
    if mask_pii(text) == text:                      # nothing personal: no database round trip
        return text
    fernet = _fernet()
    if fernet is None or not tenant_id:
        return mask_pii(text)
    new: list = []
    try:
        with connect() as conn:
            out = replace_pii(text, lambda label, value: (
                f"[{KINDS[label]}:{_token_for(conn, fernet, str(tenant_id), KINDS[label], value, new)}]"
                if label in KINDS else label))
        for key, value in new:
            _remember(key, value)
        return out
    except Exception as e:                          # fail safe: nothing raw gets through
        log.warning("[pii_vault] not kept, masked instead: %s", type(e).__name__)
        return mask_pii(text)


def detokenize(text: str, tenant_id: str | None) -> str:
    """The text with this tenant's tokens replaced by their values, for the owner's own
    screen only. Tokens it can't resolve (another tenant's, the vault off or unreachable)
    are left as they are."""
    text = text or ""
    wanted = {(m.group(1), int(m.group(2))) for m in TOKEN.finditer(text)}
    if not wanted or not tenant_id:
        return text
    tenant = str(tenant_id)
    values = {k: v for k in wanted if (v := _cached((tenant, *k))) is not None}
    missing = wanted - set(values)
    fernet = _fernet()
    if missing and fernet is not None:
        try:
            with connect() as conn:
                rows = conn.execute(
                    "SELECT kind, n, value_enc FROM app_pii_vault WHERE tenant_id = %s "
                    "AND value_enc IS NOT NULL AND (kind, n) IN (SELECT * FROM unnest(%s::text[], %s::int[]))",
                    (tenant, [k for k, _ in missing], [n for _, n in missing])).fetchall()
            for kind, n, enc in rows:
                try:
                    value = fernet.decrypt(bytes(enc)).decode()
                except InvalidToken:                # encrypted under another key
                    continue
                values[(kind, n)] = value
                _remember((tenant, kind, n), value)
        except Exception as e:
            log.warning("[pii_vault] tokens not resolved: %s", type(e).__name__)
    return TOKEN.sub(lambda m: values.get((m.group(1), int(m.group(2))), m.group(0)), text)


def forget(tenant_id: str, tokens) -> int:
    """Erase the values behind these tokens ("[phone:1]", ...) for this tenant. Returns
    how many were erased. Raises if the database can't be reached."""
    keys = {(m.group(1), int(m.group(2))) for t in tokens for m in TOKEN.finditer(str(t))}
    if not keys or not tenant_id:
        return 0
    tenant = str(tenant_id)
    with connect() as conn:
        n = conn.execute(
            "UPDATE app_pii_vault SET value_mac = NULL, value_enc = NULL, erased_at = now() "
            "WHERE tenant_id = %s AND erased_at IS NULL "
            "AND (kind, n) IN (SELECT * FROM unnest(%s::text[], %s::int[]))",
            (tenant, [k for k, _ in keys], [n for _, n in keys])).rowcount
    _drop_cached(tenant, keys)
    return n


def erase(tenant_id: str) -> int:
    """Erase every value kept for this tenant. Returns how many were erased. Raises if
    the database can't be reached."""
    if not tenant_id:
        return 0
    tenant = str(tenant_id)
    with connect() as conn:
        n = conn.execute(
            "UPDATE app_pii_vault SET value_mac = NULL, value_enc = NULL, erased_at = now() "
            "WHERE tenant_id = %s AND erased_at IS NULL", (tenant,)).rowcount
    _drop_cached(tenant)
    return n


def kept(tenant_id: str) -> int:
    """How many values are kept for this tenant (0 if the database can't be reached)."""
    if not tenant_id:
        return 0
    try:
        with connect() as conn:
            return conn.execute("SELECT count(*) FROM app_pii_vault WHERE tenant_id = %s "
                                "AND erased_at IS NULL", (str(tenant_id),)).fetchone()[0]
    except Exception:
        return 0
