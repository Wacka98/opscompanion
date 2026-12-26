"""Fill in the app's own secrets in .env, only where they are missing.

    python3 scripts/init_secrets.py            # .env in the current folder
    python3 scripts/init_secrets.py path/.env

  SESSION_SECRET  signs the stay-signed-in cookie (opscompanion/auth/sessions.py)
  PII_VAULT_KEY   encrypts the personal data vault (opscompanion/storage/pii_vault.py)

A secret that already has a value (other than a placeholder such as <choose_a_secret>) is
never replaced, so running this again is safe: replacing SESSION_SECRET would sign everyone
out, and replacing PII_VAULT_KEY would leave every kept phone number and email unreadable
for good. A value that looks wrong is left
alone and reported. Secrets are never printed. Standard library only, so it runs before
anything is installed.
"""
import base64
import binascii
import re
import secrets
import sys
from pathlib import Path


def _session_secret() -> str:
    return secrets.token_urlsafe(48)


def _vault_key() -> str:
    # The Fernet key format: 32 random bytes, URL-safe base64.
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()


def _session_secret_ok(v: str) -> bool:
    return len(v) >= 32


def _vault_key_ok(v: str) -> bool:
    try:
        return len(base64.urlsafe_b64decode(v.encode())) == 32
    except (binascii.Error, ValueError):
        return False


SECRETS = {
    "SESSION_SECRET": (_session_secret, _session_secret_ok,
                       "at least 32 characters; without it every reload signs you out"),
    "PII_VAULT_KEY": (_vault_key, _vault_key_ok,
                      "a Fernet key; without it personal data is masked, not kept"),
}


def fill(text: str) -> tuple[str, dict[str, str]]:
    """The .env text with missing secrets set, and what happened to each:
    'set', 'kept' or 'invalid' (left as it is)."""
    report = {}
    for name, (make, ok, _) in SECRETS.items():
        found = re.search(rf"(?m)^{name}=(.*)$", text)
        value = found.group(1).strip().strip("'\"") if found else ""
        if value and not re.fullmatch(r"<[^>]*>", value):   # "<choose_a_secret>" is a placeholder
            report[name] = "kept" if ok(value) else "invalid"
            continue
        line = f"{name}={make()}"
        if found:
            text = text[:found.start()] + line + text[found.end():]
        else:
            text += ("" if not text or text.endswith("\n") else "\n") + line + "\n"
        report[name] = "set"
    return text, report


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else ".env")
    if not path.exists():
        print(f"{path} not found: run `cp .env.example .env` first")
        return 1
    text, report = fill(path.read_text())
    if "set" in report.values():
        path.write_text(text)
    for name, what in report.items():
        hint = SECRETS[name][2]
        print({"set": f"{name}: set",
               "kept": f"{name}: already set, kept",
               "invalid": f"{name}: has a value that doesn't look right ({hint}); left as it is"}[what])
    if report["PII_VAULT_KEY"] == "set":
        print("Back up PII_VAULT_KEY somewhere safe: kept personal data can't be read without it.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
