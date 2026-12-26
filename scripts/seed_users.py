"""Create the demo accounts, each with a fresh random tenant_id.

    uv run python scripts/seed_users.py                  # alice, bob, carol
    uv run python scripts/seed_users.py dana erin        # other names
    uv run python scripts/seed_users.py --reset alice    # new password, same tenant

A password comes from DEMO_PASSWORD_<USER_ID> in the environment (.env) if
set, e.g. DEMO_PASSWORD_ALICE; otherwise a random one is generated and
printed once. Passwords are stored only as hashes, so note them down.
Existing accounts are left alone unless --reset is given.
"""
import argparse
import os
import re
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from opscompanion.auth import accounts  # noqa: E402

DEFAULT_USERS = ["alice", "bob", "carol"]


def password_for(user_id: str) -> tuple[str, bool]:
    """(password, generated?)"""
    key = "DEMO_PASSWORD_" + re.sub(r"[^A-Z0-9]", "_", user_id.upper())
    pw = os.getenv(key)
    return (pw, False) if pw else (secrets.token_urlsafe(12), True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("users", nargs="*", default=DEFAULT_USERS)
    ap.add_argument("--reset", action="store_true", help="set a new password for existing users")
    args = ap.parse_args()

    accounts.ensure_schema()
    for raw in args.users:
        uid = accounts.normalize_user_id(raw)
        pw, generated = password_for(uid)
        shown = f"password: {pw}" if generated else "password: from .env"
        try:
            if accounts.user_exists(uid):
                if not args.reset:
                    print(f"{uid:<12} exists, unchanged (use --reset for a new password)")
                    continue
                accounts.set_password(uid, pw)
                print(f"{uid:<12} password reset, {shown}")
            else:
                accounts.create_user(uid, pw)
                print(f"{uid:<12} created, {shown}")
        except ValueError as e:
            print(f"{uid:<12} skipped: {e}")


if __name__ == "__main__":
    main()