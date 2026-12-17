"""scripts/init_secrets.py: fills in SESSION_SECRET and PII_VAULT_KEY only where missing,
never replaces a value, never prints one."""
import importlib.util
from pathlib import Path

from cryptography.fernet import Fernet

_spec = importlib.util.spec_from_file_location(
    "init_secrets", Path(__file__).resolve().parents[1] / "scripts" / "init_secrets.py")
init_secrets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(init_secrets)

KEY = Fernet.generate_key().decode()
SECRET = "s" * 40


def _values(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def test_fills_placeholders_and_missing_lines():
    text, report = init_secrets.fill("GROQ_API_KEY=x\nSESSION_SECRET=\n")
    assert report == {"SESSION_SECRET": "set", "PII_VAULT_KEY": "set"}
    v = _values(text)
    assert len(v["SESSION_SECRET"]) >= 32 and v["GROQ_API_KEY"] == "x"
    Fernet(v["PII_VAULT_KEY"].encode())                     # a key cryptography accepts
    assert text.startswith("GROQ_API_KEY=x\nSESSION_SECRET=") and text.endswith("\n")


def test_the_env_example_placeholders_count_as_missing():
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    text, report = init_secrets.fill(example)
    assert report == {"SESSION_SECRET": "set", "PII_VAULT_KEY": "set"}
    assert "<choose_a_secret>" not in text and len(_values(text)["SESSION_SECRET"]) >= 32


def test_never_replaces_a_value_and_running_again_changes_nothing():
    before = f"SESSION_SECRET={SECRET}\nPII_VAULT_KEY={KEY}\n"
    text, report = init_secrets.fill(before)
    assert text == before and set(report.values()) == {"kept"}
    once, _ = init_secrets.fill("A=1")
    twice, report = init_secrets.fill(once)
    assert twice == once and set(report.values()) == {"kept"}


def test_a_wrong_looking_value_is_left_alone():
    before = "SESSION_SECRET=short\nPII_VAULT_KEY=not-a-key\n"
    text, report = init_secrets.fill(before)
    assert text == before and set(report.values()) == {"invalid"}


def test_a_last_line_without_newline_is_not_glued_onto():
    text, _ = init_secrets.fill("REDIS_URL=redis://x")
    assert text.splitlines()[0] == "REDIS_URL=redis://x"


def test_main_writes_the_file_and_never_prints_a_secret(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("SESSION_SECRET=\n")
    assert init_secrets.main(["init_secrets.py", str(env)]) == 0
    out = capsys.readouterr().out
    v = _values(env.read_text())
    assert v["SESSION_SECRET"] not in out and v["PII_VAULT_KEY"] not in out
    assert "Back up PII_VAULT_KEY" in out
    assert init_secrets.main(["init_secrets.py", str(tmp_path / "missing")]) == 1
