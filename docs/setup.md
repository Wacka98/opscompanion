[← Back to the README](../README.md)

# Setup

Two ways to run it. Both need the Olist database, which isn't in the repo (see "Get the data").

## Get the data (both options)

The Olist dataset is not included (CC BY-NC-SA 4.0).

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put the CSV files in `data/raw/`.
2. Build the SQLite database once on your machine: `uv run python scripts/setup_db.py` (this needs the install in Option B, step 1).
3. Verify: `uv run python -m opscompanion.db`

The Docker container mounts `./data` read-only, so `data/olist.db` must exist on the host before you start it.

## Session secret (both options)

Staying signed in across reloads needs a secret of at least 32 characters in `.env`. Without one the app still works, but every reload signs you out. After `cp .env.example .env`, this sets one: it replaces the `SESSION_SECRET=` placeholder line, or adds a line (first making sure `.env` ends with a newline, so it isn't glued onto the last one) if there is none:

```bash
python3 -c "import pathlib, re, secrets; p = pathlib.Path('.env'); t = p.read_text(); line = 'SESSION_SECRET=' + secrets.token_urlsafe(48); u = re.sub(r'(?m)^SESSION_SECRET=.*$', lambda m: line, t, count=1); p.write_text(u if u != t else t + ('' if t.endswith(chr(10)) else chr(10)) + line + chr(10))"
```

Keep it out of git and out of chats. Changing it signs everyone out.

## Personal data vault key (both options, optional)

With `PII_VAULT_KEY` set, a phone number or email a user types is kept for them, encrypted, and shown back only on their own screen; the conversation, memory, traces and the model see `[phone:1]`. Without it they are masked as `[phone]` and not kept. This sets one the same way as the session secret:

```bash
python3 -c "import pathlib, re; from cryptography.fernet import Fernet; p = pathlib.Path('.env'); t = p.read_text(); line = 'PII_VAULT_KEY=' + Fernet.generate_key().decode(); u = re.sub(r'(?m)^PII_VAULT_KEY=.*$', lambda m: line, t, count=1); p.write_text(u if u != t else t + ('' if t.endswith(chr(10)) else chr(10)) + line + chr(10))"
```

Keep it out of git and back it up: values kept under a key can't be read without it, so changing or losing it leaves the stored ones as `[phone:1]` for good.

## Option A: Docker (app + Qdrant + Phoenix + Postgres + Redis)

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion
cp .env.example .env            # set GROQ_API_KEY, POSTGRES_PASSWORD, DATABASE_URL, REDIS_PASSWORD, REDIS_URL, QDRANT_API_KEY, PHOENIX_SECRET, PHOENIX_API_KEY; set SESSION_SECRET (see "Session secret")
# build data/olist.db first (see "Get the data"), then:
docker compose up -d --build
docker compose exec opscompanion python scripts/seed_users.py   # demo accounts
```

The seed script creates the demo accounts `alice`, `bob` and `carol` and prints each password once (or takes it from `DEMO_PASSWORD_<USER>` in `.env`). Sign in with one of them.

- App: http://localhost:8501
- Traces: http://localhost:6006 (stored in the `phoenix_storage` volume). Sign in as `admin@localhost` with the password `admin`; Phoenix asks for a new one at the first sign-in, so do that right after the first start.
- Qdrant memory starts empty and persists in the `qdrant_storage` volume.
- Accounts and conversations live in Postgres, in the `postgres_storage` volume. Choose `POSTGRES_PASSWORD` before the first start: Postgres sets it only when it creates the volume. Use letters, digits, `-` and `_` only, since it also goes into `DATABASE_URL`.
- Usage counters, sign-in rate limits and session keys live in Redis. They are all short-lived, so nothing there needs backing up.
- Redis and Qdrant need credentials from `.env`: `REDIS_PASSWORD` (also in `REDIS_URL`, as `redis://oc:<password>@localhost:6379/0`) and `QDRANT_API_KEY`. Use letters, digits, `-` and `_` only. Leave `REDIS_KEY_PREFIX` unset: the Redis user `oc` may use only keys starting with `oc:` (and `test-` for the tests). Both are read at every start, so after changing one run `docker compose up -d` (Redis users sign in again). `python -c "import secrets; print(secrets.token_urlsafe(24))"` prints a suitable value.
- Phoenix needs `PHOENIX_SECRET` (signs its sign-in sessions) and `PHOENIX_API_KEY` (sent by the app, evals and scripts as a Bearer token; Phoenix accepts it as its admin secret). Each needs at least 32 characters with a digit and a lowercase letter, and the two must differ; Phoenix refuses to start otherwise. This prints both:

  ```bash
  python3 -c "import secrets; k = lambda: next(s for s in iter(lambda: secrets.token_urlsafe(36), None) if any(c.isdigit() for c in s) and any(c.islower() for c in s)); print('PHOENIX_SECRET=' + k()); print('PHOENIX_API_KEY=' + k())"
  ```
- If `OLLAMA_REMOTE_HOST` is empty or unreachable, the app uses Groq automatically.
- The app image is about 3.5 GB. It installs the CPU-only build of PyTorch, since the container uses no GPU (the default CUDA build made it 11 GB).

Stop with `docker compose down`. Don't add `-v`, because it deletes the volumes (traces and saved memories).

Each rebuild leaves its build cache behind, which can grow to tens of GB. `docker builder prune -f` and `docker image prune -f` free it and keep the volumes.

Postgres, Qdrant, Redis and Phoenix are published on this machine only (`127.0.0.1`); only the app's port 8501 is open to other machines. Redis turns its default user off: the app signs in as `oc`, which can use only its own keys (`oc:*`, and `test-*` for the tests) and can't run admin commands such as `FLUSHALL`, `KEYS` or `CONFIG`. Phoenix needs a sign-in for the UI and the Bearer key for traces, feedback and its API; only `/healthz` and the sign-in page answer without one.

## Option B: Local with uv

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for Qdrant, Phoenix, Postgres and Redis), a [Groq](https://console.groq.com/) API key (or a reachable Ollama server), and about 10 GB of free disk space (the first install downloads several GB, mainly PyTorch).

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion

# 1. Install
uv venv --python 3.12
uv pip install -e .            # the app: the opscompanion package plus requirements.txt
# uv pip install -e ".[eval,test]"   # also the evaluation tools and pytest

# 2. Configure
cp .env.example .env            # set GROQ_API_KEY, POSTGRES_PASSWORD, DATABASE_URL, REDIS_PASSWORD, REDIS_URL, QDRANT_API_KEY, PHOENIX_SECRET, PHOENIX_API_KEY; set SESSION_SECRET (see "Session secret")

# 3. Start Qdrant, Phoenix, Postgres and Redis (memory, tracing, accounts and conversations, limits and sessions)
docker compose up -d qdrant phoenix postgres redis

# 4. Create the demo accounts (wait until Postgres shows as healthy in docker compose ps)
uv run python scripts/seed_users.py

# 5. Build the database (see "Get the data"), then run
uv run streamlit run server.py
```

It prints `OpsCompanion: open http://localhost:8501`; open that and sign in with a demo account. `server.py` runs `app.py` and also serves the two small routes that set and clear the session cookie. `uv run streamlit run app.py` still works, but without staying signed in. `REDIS_URL` in `.env` already points at the Redis started in step 3. Run it from the project root so the `opscompanion` and `ui` packages resolve, and restart Streamlit after editing files in `ui/` (the file watcher is off).

## MCP server: the data tools for other clients

`python -m opscompanion.mcp_server` serves the five read-only data tools (`check_stock_risk`, `get_delivery_performance`, `analyze_supplier_quality`, `get_regional_demand`, `suggest_reorder`) to any MCP client, such as Claude Desktop or the MCP Inspector. A client sees the same names, descriptions and parameters the agent's model is given, and a call returns what the agent's tool returns. The memory tools are not served, since they belong to an account. It needs only `data/olist.db` (opened read-only), not Qdrant, Phoenix, Postgres or Redis. Run it from the project root; `--db path` serves another Olist database.

**stdio** (the client starts the server; nothing listens on a port). Claude Desktop on Windows with the project in WSL, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "opscompanion": {
      "command": "wsl.exe",
      "args": ["-e", "bash", "-lc", "cd ~/projects/opscompanion && .venv/bin/python -m opscompanion.mcp_server"]
    }
  }
}
```

On Linux or macOS, use `"command": "/path/to/opscompanion/.venv/bin/python"` with `"args": ["-m", "opscompanion.mcp_server", "--db", "/path/to/opscompanion/data/olist.db"]`. To try it in the MCP Inspector: `npx @modelcontextprotocol/inspector .venv/bin/python -m opscompanion.mcp_server`.

**HTTP** (Streamable HTTP at `http://127.0.0.1:8765/mcp`, `--port` to change). Every request needs `Authorization: Bearer <MCP_API_KEY>`; without the right key it answers 401, and with a `Host` header other than localhost it answers 421 (DNS-rebinding protection). It listens on 127.0.0.1 only, and refuses to start without a key of at least 32 characters in `.env`. This prints one:

```bash
python3 -c "import secrets; print('MCP_API_KEY=' + secrets.token_urlsafe(36))"
```

```bash
uv run python -m opscompanion.mcp_server --http
```

MCP calls are not traced in Phoenix and don't count against any account's usage limits, since there is no account: anyone with the key (or, over stdio, anyone who can start the process) can query the data.

## Tests

```bash
uv pip install -e ".[test]"
uv run pytest
```

The tool-contract, consistency and category-resolution tests run on a small test database the tests build (`tests/olist_fixture.py`), and again on `data/olist.db` when it exists; only those real-data runs are skipped without it. `tests/test_model_input_snapshot.py` compares the tool schema and system prompt the model receives with `tests/snapshots/`; after a deliberate change that a sweep has checked, update them with `UPDATE_SNAPSHOTS=1 uv run pytest tests/test_model_input_snapshot.py` and commit the new snapshot with the change. The account, conversation and session tests need Postgres (`DATABASE_URL`), and the limit, cache and session tests need Redis (`REDIS_URL`); each is skipped without its service, and each run uses its own throwaway Postgres schema and Redis key prefix. The memory and isolation tests need Qdrant and use their own collections. The tests read `.env` first (`tests/conftest.py`). `tests/test_service_auth.py` checks that Redis, Qdrant and Phoenix refuse a client without credentials, wherever `REDIS_URL` has a password and `QDRANT_API_KEY` and `PHOENIX_API_KEY` are set. CI runs the suite on every push with Postgres, Qdrant and Redis services, and fails if the Postgres or Redis tests can't reach their service (`REQUIRE_POSTGRES`, `REQUIRE_REDIS`).

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: opscompanion` or `ui` | Run from the project root |
| Memory errors | Check Qdrant is up on port 6333 (`docker compose ps`); a 401 "Must provide an API key" or "Invalid API key" means `QDRANT_API_KEY` in `.env` is missing or differs from the one Qdrant started with (`docker compose up -d qdrant` after changing it) |
| "Sign-in is unavailable" | Postgres isn't reachable: check it's healthy (`docker compose ps`) and that `DATABASE_URL` in `.env` uses the same password as `POSTGRES_PASSWORD` |
| Changed `POSTGRES_PASSWORD` and now sign-in is unavailable | Postgres keeps the password it was created with; set the old one back, or change it inside Postgres with `ALTER USER opscompanion PASSWORD '…'` |
| Seed script: "server closed the connection unexpectedly" | Postgres was still starting; wait until it's healthy and run it again |
| "New questions are paused" | Redis isn't reachable, so usage can't be checked: check it's healthy (`docker compose ps`) and that `REDIS_URL` in `.env` is `redis://oc:<REDIS_PASSWORD>@localhost:6379/0` |
| No new traces, or `Failed to export traces ... UNAUTHENTICATED` / `[feedback] not sent to Phoenix: ... 401` | `PHOENIX_API_KEY` in `.env` is missing or differs from the one Phoenix started with: fix it, then `docker compose up -d phoenix` and restart the app |
| Phoenix keeps restarting, its log says the secret must be at least 32 characters | `PHOENIX_SECRET` or `PHOENIX_API_KEY` breaks Phoenix's rule (32+ characters, a digit and a lowercase letter, the two different); make new ones with the command under Option A |
| Tests fail with "Redis wants a password" | `REDIS_URL` in `.env` lacks the password Redis started with; without this check the Redis tests would only be skipped |
| "You've reached the limit …" or "You've used today's …" | A usage limit (see [Cost control](governance.md#-cost-control)): wait, raise it in `.env` and restart, or reset the counters |
| Signed out on every reload | `SESSION_SECRET` is missing or shorter than 32 characters, the app was started with `app.py` instead of `server.py`, or Redis is down |
| Import or config errors right after adding a line to `.env` | The line was glued onto the last one (`…=180SESSION_SECRET=…`) because `.env` had no final newline; split it |
| Data tab empty, or "unable to open database file" | `data/olist.db` is missing; build it first |
| Port already in use (`server.py` exits with "address already in use") | Stop the other copy (Docker and local both use 8501, 6333, 6006, 4317, 5432, 6379), or run on another port with `--server.port 8502` |
| Answers take about a minute | Groq's free tier rate-limits; wait or use Ollama |
| Changes in `ui/` not showing | Restart Streamlit |
| Code changes not showing in Docker | Rebuild: `docker compose up -d --build opscompanion` |
| Install fails with "No space left" | Free disk space; don't install under `/tmp` |
| Ollama "error parsing tool call" on long conversations | The prompt overflowed the context window; raise `OLLAMA_NUM_CTX` (see [Evaluation](evaluation.md)) |
