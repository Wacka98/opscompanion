# OpsCompanion

[![tests](https://github.com/Wacka98/opscompanion/actions/workflows/tests.yml/badge.svg)](https://github.com/Wacka98/opscompanion/actions/workflows/tests.yml)

**An agentic AI ops assistant for e-commerce that cites every number it gives you.**

OpsCompanion answers questions about stock risk, delivery performance, supplier quality and regional demand by calling read-only analytics tools over the [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) Brazilian e-commerce dataset. Every figure in an answer carries a citation tag (for example `[T2]`) that links back to the tool result behind it, and deterministic guardrails check those citations. It is advisory only: it has no write or action tools.

<p align="center">
  <img src="docs/01-home.png" alt="OpsCompanion home screen" width="800">
</p>

| Live progress | Answer with tool trace |
|---|---|
| <img src="docs/02-progress.png" alt="Live tool-call progress with a Stop button"> | <img src="docs/03-answer-trace.png" alt="Answer with cited numbers and expanded tool trace"> |

<p align="center">
  <img src="docs/04-data.png" alt="Data tab browsing a table" width="800">
</p>

---

## Features

- **Tool-calling ReAct agent** built with LangGraph, using five business tools plus long-term memory.
- **Citation tags and guardrails.** Deterministic checks for missing or invalid citations, false "I saved that" claims, and tool inputs.
- **Contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`", "a seller ID named in the question must reach a tool call" and "an answer built on tool results must cite them" live in `config/guardrail_rules.yaml`. When an answer breaks one, the agent is sent back once to fix it. In evaluation this removed all unbacked reorder advice (6 of 570 answers → 0) and all dropped seller IDs (23 calls → 0 of 290), and restored missing citation tags.
- **Saves are checked, not just claimed.** If an answer says it saved or will remember something ("I'll record that"), or the user asked it to remember something, and `save_memory` wasn't called, the agent is sent back once to save it.
- **Memory-first by construction.** For in-scope questions the graph calls `search_memory` itself before the model runs, so the check can't be skipped.
- **Context statements are saved, not acted on.** When the user only states context ("Our main category is beleza_saude"), the agent acknowledges it and saves it to memory instead of running data tools. In evaluation, data-tool calls on such statements fell from 15 of 40 to 0, and saves rose from 0 to 35.
- **Newest facts win.** Memory search lists saved facts newest first, with the time each was saved, and the prompt says a newer fact replaces an older one. When a user changes a fact ("our main category is now moveis_decoracao") and comes back in a new conversation, the agent uses the new one. Memory search also looks up each "my/our …" phrase in the question on its own ("my team's region"), so a fact about the user is found however it was worded when saved.
- **Rolling context window.** Long conversations keep the last three turns in full plus a digest of important earlier facts. On 15-turn threads this cut input tokens by a third and removed every failed turn (see [Evaluation](#-evaluation)).
- **Tool registry.** `config/tool_registry.yaml` records each tool's kind (data or memory) and its one-line prompt description; tests check it matches the tools the agent actually binds.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Multi-user, with nothing shared between accounts.** Users sign in with a user ID and password, and each account gets a random tenant ID that scopes everything it touches: long-term memory, stored conversations, usage budgets, its session and its traces. Passwords are stored only as Argon2 hashes, and repeated failed sign-ins lock that user ID for a few minutes with a visible countdown. Isolation is tested down to a full agent run (see [Multi-user and isolation](#-multi-user-and-isolation)).
- **Conversations kept per user.** Each conversation is stored in Postgres with its full tool history, so the agent sees earlier tool results on later turns, and the sidebar lists past conversations to reopen, rename or delete. A stopped or failed turn never becomes part of the conversation. When the user leaves a conversation, a short summary goes into their long-term memory.
- **Stay signed in.** A signed session token in an HttpOnly cookie keeps the user signed in across reloads and tabs for 8 hours; signing out revokes it on the server.
- **Cost control.** Per-account limits on questions and model tokens per minute and per day, sign-in rate limits, and an optional tool-result cache, all in Redis, with cost per user and per conversation visible in Phoenix (see [Cost control](#-cost-control)).
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry. Every request is a trace, with the token counts of each model call and the latency of each step. In evaluation, each question run is its own trace with a pass/fail annotation, every metric is attached to its span, and each sweep records the code commit, data fingerprint and models it ran against. In the app, every trace carries the account's tenant ID as `user.id` and the conversation as `session.id`, so Phoenix groups a conversation's traces and shows tokens and cost per user.
- **Evaluation harness.** Repeated-run sweeps with deterministic trajectory metrics, an LLM judge, and on/off switches for A/B testing each change (see [Evaluation](#-evaluation)).

## Tools

| Tool | What it does |
|---|---|
| `check_stock_risk` | Ranks products by recent sales velocity and assigns a risk level |
| `get_delivery_performance` | Compares estimated and actual delivery dates per seller |
| `analyze_supplier_quality` | Ranks sellers by review score and delivery delay |
| `get_regional_demand` | Demand, revenue and delivery time by state or city |
| `suggest_reorder` | Reorder quantity and best seller for a category |
| `search_memory` / `save_memory` | Read and write long-term memory |

The two seller tools share one per-order query, so their figures for the same seller always agree (checked by `tests/test_tool_consistency.py`). Tools that take a category accept small variations in the name (case, underscores, spaces) and suggest close matches when a name doesn't exist.

---

## Quick start

Two ways to run it. Both need the Olist database, which isn't in the repo (see "Get the data").

### Get the data (both options)

The Olist dataset is not included (CC BY-NC-SA 4.0).

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put the CSV files in `data/raw/`.
2. Build the SQLite database once on your machine: `uv run python scripts/setup_db.py` (this needs the install in Option B, step 1).
3. Verify: `uv run python -m opscompanion.db`

The Docker container mounts `./data` read-only, so `data/olist.db` must exist on the host before you start it.

### Session secret (both options)

Staying signed in across reloads needs a secret of at least 32 characters in `.env`. Without one the app still works, but every reload signs you out. After `cp .env.example .env`, this adds one, first making sure `.env` ends with a newline so the new line isn't glued onto the last one:

```bash
python3 -c "import pathlib, secrets; p = pathlib.Path('.env'); t = p.read_text(); p.write_text(t + ('' if t.endswith(chr(10)) else chr(10)) + 'SESSION_SECRET=' + secrets.token_urlsafe(48) + chr(10))"
```

Keep it out of git and out of chats. Changing it signs everyone out.

### Option A: Docker (app + Qdrant + Phoenix + Postgres + Redis)

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion
cp .env.example .env            # set GROQ_API_KEY, POSTGRES_PASSWORD and DATABASE_URL; add SESSION_SECRET (see "Session secret")
# build data/olist.db first (see "Get the data"), then:
docker compose up -d --build
docker compose exec opscompanion python scripts/seed_users.py   # demo accounts
```

The seed script creates the demo accounts `alice`, `bob` and `carol` and prints each password once (or takes it from `DEMO_PASSWORD_<USER>` in `.env`). Sign in with one of them.

- App: http://localhost:8501
- Traces: http://localhost:6006 (stored in the `phoenix_storage` volume)
- Qdrant memory starts empty and persists in the `qdrant_storage` volume.
- Accounts and conversations live in Postgres, in the `postgres_storage` volume. Choose `POSTGRES_PASSWORD` before the first start: Postgres sets it only when it creates the volume. Use letters, digits, `-` and `_` only, since it also goes into `DATABASE_URL`.
- Usage counters, sign-in rate limits and session keys live in Redis. They are all short-lived, so nothing there needs backing up.
- If `OLLAMA_REMOTE_HOST` is empty or unreachable, the app uses Groq automatically.
- The app image is about 3.5 GB. It installs the CPU-only build of PyTorch, since the container uses no GPU (the default CUDA build made it 11 GB).

Stop with `docker compose down`. Don't add `-v`, because it deletes the volumes (traces and saved memories).

Each rebuild leaves its build cache behind, which can grow to tens of GB. `docker builder prune -f` and `docker image prune -f` free it and keep the volumes.

Phoenix, Qdrant and Redis run without authentication, and Postgres is published on port 5432, so don't expose ports 6006, 4317, 6333, 6379 or 5432 publicly.

### Option B: Local with uv

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for Qdrant, Phoenix, Postgres and Redis), a [Groq](https://console.groq.com/) API key (or a reachable Ollama server), and about 10 GB of free disk space (the first install downloads several GB, mainly PyTorch).

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion

# 1. Install
uv venv --python 3.12
uv pip install -e .            # the app: the opscompanion package plus requirements.txt
# uv pip install -e ".[eval,test]"   # also the evaluation tools and pytest

# 2. Configure
cp .env.example .env            # set GROQ_API_KEY, POSTGRES_PASSWORD and DATABASE_URL; add SESSION_SECRET (see "Session secret")

# 3. Start Qdrant, Phoenix, Postgres and Redis (memory, tracing, accounts and conversations, limits and sessions)
docker compose up -d qdrant phoenix postgres redis

# 4. Create the demo accounts (wait until Postgres shows as healthy in docker compose ps)
uv run python scripts/seed_users.py

# 5. Build the database (see "Get the data"), then run
uv run streamlit run server.py
```

It prints `OpsCompanion: open http://localhost:8501`; open that and sign in with a demo account. `server.py` runs `app.py` and also serves the two small routes that set and clear the session cookie. `uv run streamlit run app.py` still works, but without staying signed in. `REDIS_URL` in `.env` already points at the Redis started in step 3. Run it from the project root so the `opscompanion` and `ui` packages resolve, and restart Streamlit after editing files in `ui/` (the file watcher is off).

### Tests

```bash
uv pip install -e ".[test]"
uv run pytest
```

The consistency and category-resolution tests need `data/olist.db`; they are skipped if the file is missing. The account, conversation and session tests need Postgres (`DATABASE_URL`), and the limit, cache and session tests need Redis (`REDIS_URL`); each is skipped without its service, and each run uses its own throwaway Postgres schema and Redis key prefix. The memory and isolation tests need Qdrant and use their own collections. CI runs the suite on every push with Postgres, Qdrant and Redis services, and fails if the Postgres or Redis tests can't reach their service (`REQUIRE_POSTGRES`, `REQUIRE_REDIS`).

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: opscompanion` or `ui` | Run from the project root |
| Memory errors | Check Qdrant is up on port 6333 (`docker compose ps`) |
| "Sign-in is unavailable" | Postgres isn't reachable: check it's healthy (`docker compose ps`) and that `DATABASE_URL` in `.env` uses the same password as `POSTGRES_PASSWORD` |
| Changed `POSTGRES_PASSWORD` and now sign-in is unavailable | Postgres keeps the password it was created with; set the old one back, or change it inside Postgres with `ALTER USER opscompanion PASSWORD '…'` |
| Seed script: "server closed the connection unexpectedly" | Postgres was still starting; wait until it's healthy and run it again |
| "New questions are paused" | Redis isn't reachable, so usage can't be checked: check it's healthy (`docker compose ps`) and `REDIS_URL` in `.env` |
| "You've reached the limit …" or "You've used today's …" | A usage limit (see [Cost control](#-cost-control)): wait, raise it in `.env` and restart, or reset the counters |
| Signed out on every reload | `SESSION_SECRET` is missing or shorter than 32 characters, the app was started with `app.py` instead of `server.py`, or Redis is down |
| Import or config errors right after adding a line to `.env` | The line was glued onto the last one (`…=180SESSION_SECRET=…`) because `.env` had no final newline; split it |
| Data tab empty, or "unable to open database file" | `data/olist.db` is missing; build it first |
| Port already in use (`server.py` exits with "address already in use") | Stop the other copy (Docker and local both use 8501, 6333, 6006, 4317, 5432, 6379), or run on another port with `--server.port 8502` |
| Answers take about a minute | Groq's free tier rate-limits; wait or use Ollama |
| Changes in `ui/` not showing | Restart Streamlit |
| Code changes not showing in Docker | Rebuild: `docker compose up -d --build opscompanion` |
| Install fails with "No space left" | Free disk space; don't install under `/tmp` |
| Ollama "error parsing tool call" on long conversations | The prompt overflowed the context window; raise `OLLAMA_NUM_CTX` (see "Long threads") |

---

## Architecture

**How the parts fit together**

```mermaid
flowchart LR
    U([User]) --> UI["server.py + app.py + ui/<br/>Streamlit"]
    UI --> G["graph.py<br/>LangGraph<br/>agent_node ↔ tool_node"]
    CLI["agent.py<br/>CLI"] --> G

    subgraph CORE["opscompanion package"]
        G
        P["prompting/<br/>system prompt,<br/>context window"]
        L["llm/<br/>backend selector,<br/>rate limiter"]
        TL["tools/tools.py"]
        MS["memory_store.py"]
        GR["guardrails/<br/>verify_response,<br/>contracts"]
        OB["observability.py"]
        SET["settings.py<br/>switches"]
        TC["tool_cache.py<br/>(TOOL_CACHE)"]
        ACC["accounts.py<br/>sign-in"]
        SES["sessions.py<br/>stay signed in"]
        TH["threads.py<br/>conversations"]
        LIM["limits.py<br/>usage and sign-in limits"]
    end

    subgraph CFG["config and templates"]
        TPL["templates/system_prompt.j2"]
        REG["config/tool_registry.yaml"]
        RULES["config/guardrail_rules.yaml"]
    end

    subgraph EXT["services"]
        OL[("Ollama<br/>self-hosted")]
        GQ[("Groq API")]
        DB[("SQLite<br/>data/olist.db")]
        QD[("Qdrant<br/>memory")]
        PX[("Phoenix<br/>traces")]
        PG[("Postgres<br/>accounts, conversations")]
        RD[("Redis<br/>limits, sessions, cache")]
    end

    G --> P
    G --> L
    G --> TC
    TC --> TL
    TC -.-> RD
    G --> GR
    G -.-> OB
    SET -.-> G
    TL --> DB
    TL --> MS
    MS --> QD
    L --> OL
    L -. fallback .-> GQ
    OB --> PX
    TPL --> P
    REG --> P
    RULES --> P
    RULES --> GR
    UI --> ACC
    UI --> SES
    UI --> TH
    UI --> LIM
    ACC --> PG
    TH --> PG
    G -. checkpoints .-> PG
    SES --> RD
    LIM --> RD
```

**How a question is answered** (one user turn; guardrails are shaded, and the repair retry happens at most once per turn)

```mermaid
flowchart TD
    Q(["User message"]) --> IN{"New request about the business?<br/>(topic word, not a context statement)"}
    IN -->|"yes: graph searches memory first"| AM["Automatic search_memory call<br/>(memory-first)"]
    IN -->|"no: the model decides what to call"| CTX

    subgraph TOOLS["tool_node: runs every tool call"]
        TN["🛡️ Input guardrail: validate_tool_input<br/>coerces each argument to its type"] --> RUN["Run the tool<br/>(read-only SQL or memory)"]
        RUN --> TAG["Result truncated if long,<br/>tagged T# (data) or M# (memory)"]
    end

    AM -->|"runs as a tool call"| TN
    TAG -->|"results go back to the model"| CTX

    CTX["Build the model input, every time:<br/>system prompt + digest of older turns<br/>+ last 3 turns in full (incl. this turn's tool results)<br/>+ relevant memories as background"] --> LLM["agent_node: model call"]
    LLM --> TC{"Did the model ask<br/>for tools?"}
    TC -->|"yes: tool calls"| TN
    TC -->|"no: it answered"| V["🛡️ Output guardrail: verify_response<br/>citations valid, save claims, tool contracts"]
    V --> BR{"Contract broken<br/>and no retry yet this turn?"}
    BR -->|"yes"| RP["Repair note sent to the model<br/>(one retry per turn)"]
    RP -->|"model answers again,<br/>or asks for tools"| LLM
    BR -->|"no"| A(["Final answer with T# citations<br/>anything still broken is logged, span ERROR"])

    classDef guard fill:#fff4e5,stroke:#e8a33d,color:#222
    class TN,V,BR,RP guard
```

The model is called in a loop: each call either asks for tools, which run and feed their results into the next call, or gives an answer. Every call gets the full input, rebuilt each time. The guardrails sit at two points in that loop:

- **Before a tool runs** (`guardrails/guardrails.py`, `validate_tool_input`, a decorator on every tool in `tools/tools.py`): each argument is coerced to the type the tool declares, for example a category given as the number `4471` becomes the text `"4471"`. It never raises; a value it can't coerce is passed on unchanged.
- **After the model answers** (`verify_response`, called from `agent_node` in `graph.py`): the answer is checked against the tool calls made this turn. Invalid `[T#]`/`[M#]` citations and uncited data results are logged. The contracts in `config/guardrail_rules.yaml` decide what gets repaired: reorder advice needs `suggest_reorder`, a named seller ID must reach a tool (`ID_PASSTHROUGH`), an answer built on tool results must cite one (`CITATION_REPAIR`), and a claimed or requested save needs `save_memory` (`SAVE_REPAIR`). A broken contract sends the model back once with the contract's repair note; whatever is still broken after that is logged and its span marked ERROR.
- **Inside the tools**, category names are matched loosely and an unknown one returns close suggestions instead of an empty result.

Two separate limits keep a turn bounded:

- **One repair retry per turn.** Only the output guardrail's repair counts here; if several contracts are broken, their repair notes go into that one retry together.
- **A step limit per turn** (`RECURSION_LIMIT`, 15 by default, in `graph.py`). Every run of `agent_node` (one model call) and every run of `tool_node` (one round of tool calls) is a step, so after the memory-first search a turn has room for about six rounds of tools before its answer. These are not retries: the model chooses each call. A turn that reaches the limit ends with `GraphRecursionError` and no answer.
- Each model call also has a hard timeout (`LLM_CALL_HARD_TIMEOUT`, 180 s).
- **Tool results are capped** at 2,500 characters before the model sees them (`TOOL_RESULT_FIT`, on by default; 1,500 without it), so a top-10 result fits whole. A longer result is cut at a whole row, with a note to use the rows shown rather than call the tool again (see Findings).

**Where the code lives**

```
opscompanion/        the package: graph, db, memory_store, observability, paths, settings,
                     accounts, threads, sessions, limits, tool_cache
  llm/               backend choice and rate limiting
  prompting/         system prompt and context window
  guardrails/        response checks and tool contracts
  tools/             tool definitions and registry
server.py            app entry point: app.py plus the session-cookie routes
app.py, ui/          the Streamlit app
agent.py             command-line chat (one local user; questions and answers only between turns)
config/              tool registry and tool contracts (YAML)
templates/           what is rendered into the prompt (system_prompt.j2)
eval/                evaluation harness, results and sql.py (DuckDB queries over every sweep)
tests/               pytest suite
scripts/             database setup and manual smoke scripts that call the live agent
docs/                screenshots
```

- **`config/`** holds settings the code reads: the tool registry and the tool contracts. The contracts feed both the system prompt (as rule 3a, 3b, …) and the guardrail check, so an instruction and its enforcement can't drift apart. Point `GUARDRAIL_RULES` at a different file to use other rules.
- **`opscompanion/settings.py`** is the one list of behaviour switches and their defaults (see "Switches"). Each is read through `enabled()`, so it can be overridden with an environment variable of the same name.
- **`opscompanion/paths.py`** resolves `config/`, `templates/` and `data/` from the repository root, so nothing depends on the working directory.
- **`tools/tools.py`** keeps each tool's own description (its docstring), which becomes the schema sent to the model.

---

## 👥 Multi-user and isolation

The app is built to show that several users can share it without any information passing between them. Each account has a random tenant ID, and every place that stores or shows user data is scoped by it.

```mermaid
flowchart TD
    S(["Sign-in, or a restored session cookie"]) --> T["The account's tenant ID<br/>(a random GUID, never the user name)"]
    T --> CV["use_tenant: set for the request<br/>and copied into the worker thread"]
    CV --> M["Memory: Qdrant filter on tenant_id<br/>on every read and write"]
    CV --> C["Conversations: owner check<br/>on every thread operation"]
    CV --> B["Usage budgets:<br/>Redis counters per tenant"]
    CV --> TR["Traces: user.id = tenant ID,<br/>session.id = conversation"]
    CV -.-> X{"No tenant set?"}
    X -->|"memory or conversations"| R["TenantRequired is raised:<br/>never a fallback to all users"]
```

| What | Where | How it's kept apart | Tested in |
|---|---|---|---|
| Accounts | Postgres (`app_users`) | Argon2id password hashes and a random tenant ID per account. Five failed sign-ins lock a user ID for five minutes, counted the same way for IDs that don't exist, and an unknown ID is checked against a dummy hash, so neither the reply nor its timing shows which accounts exist | `test_accounts.py` |
| Long-term memory | Qdrant, one collection | Every point carries `tenant_id`, and every read and write filters on it (a tenant payload index). Without a tenant the store raises instead of searching everyone's memory | `test_tenant_isolation.py`, down to a full agent run in which neither user's memories reach the other's model input |
| Conversations | Postgres: LangGraph checkpointer and `app_threads` | One LangGraph thread per conversation, owned by one tenant. Every operation checks the owner, and "not found" and "not yours" give the same error | `test_threads.py` |
| Usage budgets | Redis | Counters keyed by tenant | `test_limits.py` |
| Staying signed in | Browser cookie, Redis allowlist | A token is restored only to its own tenant, only while it is on the allowlist, and only if the account is still enabled | `test_sessions.py` |
| Traces | Phoenix | `user.id` is the tenant ID (not the user name) and `session.id` the conversation | `test_threads.py` |
| Tool-result cache | Redis | Holds only data-tool results over the shared, read-only Olist database, which don't depend on who asked; memory tools are never cached | `test_tool_cache.py` |

**Conversations.** Each conversation is one LangGraph thread in the Postgres checkpointer, so the full tool history (calls and results) carries over between turns, as in the eval. A turn runs from the conversation's last recorded checkpoint and is recorded only when it finishes, so a stopped or failed turn never becomes part of the conversation, and editing an earlier question forks from the turn before it. When the user switches conversation or signs out, the part not yet summarised is summarised in the background into that user's long-term memory.

**Staying signed in.** After sign-in the browser gets an HttpOnly cookie (`SameSite=Lax`, and `Secure` behind https) holding a signed token (JWT, HS256) with the tenant, the user ID, a random token ID and an 8-hour expiry (`SESSION_HOURS`). JavaScript on the page can't read it, and it never appears in a URL: the page swaps a single-use code, valid for 30 seconds, for the cookie. Redis keeps only the allowlist of token IDs and their tenants, so signing out deletes the entry and the old cookie stops working even if replayed. A reload restores the session only if the signature, expiry, allowlist entry and account all check out; if Redis is down, no session is restored and users sign in again. The secret (`SESSION_SECRET`) lives only in `.env`, and Postgres holds nothing about sessions.

**Eval check.** With memory requiring a tenant, the ten memory questions (q09, q10, q21, q24, q31, q36, q38, q41, q42, q43) were rerun twice per mode (`EVAL_LABEL=tenant`): 20/20 with thinking off and 20/20 with it on, the same as `fit`'s first two runs. The eval uses its own fixed tenant ID and its own collection.

**Not isolated:** Phoenix is an admin view and shows every user's traces, and the command-line chat (`agent.py`) is a single local user with its own fixed tenant ID.

---

## 💰 Cost control

All accounts share one Groq organization, and Groq's limits apply per organization: on the free tier, `gpt-oss-20b` allows 30 requests and 8,000 tokens per minute, and 1,000 requests and 200,000 tokens per day (Groq's rate-limit page, 9 December 2026). Without limits per account, one user or one script could spend the day's budget for everyone. Redis does four jobs here, and for each one the behaviour when Redis is down was chosen deliberately:

| Job | Default | If Redis is down |
|---|---|---|
| Usage limits per account | 1 question per minute and 15 per day; 4,000 model tokens per minute and 30,000 per day | **Fail closed:** new questions are paused, so no model spend goes uncounted |
| Sign-in rate limits | 10 failures per user ID per 60 minutes and 20 per client IP per 15 minutes, on top of the Postgres lockout | **Fail open:** sign-in still works, and the Postgres lockout still applies |
| Staying signed in | 8-hour sessions, allowlisted in Redis | **Fail closed:** users sign in again |
| Tool-result cache | off (`TOOL_CACHE`) | **Fail open:** tools run as usual |

**How the usage limits work.** A question is admitted only if every counter for that account still has room. Admitting it counts it; a refused question isn't counted. Tokens are counted after each model call, from the usage the call reports, including the summary written when the user leaves a conversation, so one long question can take a token counter past its limit; the next question then waits. Windows are fixed: each calendar minute, and each day until 00:00 UTC. The defaults are deliberately tight for a demo: six accounts using their full 30,000 tokens a day fit inside the organization's 200,000, and two at the per-minute limit fill its 8,000. In one browser tab the chat input is disabled while an answer runs, so the per-minute question limit mainly guards against several tabs or scripts; the daily and token limits are the main cost control. All four are `.env` settings (`USAGE_QUESTIONS_PER_MINUTE`, `USAGE_QUESTIONS_PER_DAY`, `USAGE_TOKENS_PER_MINUTE`, `USAGE_TOKENS_PER_DAY`; 0 means no limit); restart the app after changing them.

```bash
docker compose exec redis redis-cli --scan --pattern 'oc:usage:*'                                   # current counters
docker compose exec redis sh -c "redis-cli --scan --pattern 'oc:usage:*' | xargs -r redis-cli del"  # reset them
```

**The cache saves time, not tokens.** With `TOOL_CACHE=1`, results of the five data tools are kept for an hour (`TOOL_CACHE_TTL_SECONDS`), keyed by the tool, its arguments and the database file's size and modification time, so a rebuilt database starts afresh. Only the default Olist database is cached, and errors never are. The model sees exactly the same result either way, so a hit saves the SQL query's time, not model tokens. Each hit appears in Phoenix as its own tool span (`cache.hit`, `cache.saved_ms`), and `uv run python -m opscompanion.tool_cache` prints hits, misses, hit rate and seconds saved. It is off by default until its hit rate in real use is known.

**Cost per user and per conversation.** Phoenix prices each model call from its token counts with its built-in pricing table (`gpt-oss-20b` at $0.07 per million input tokens and $0.30 per million output; Groq lists $0.075 and $0.30). Since app traces carry `user.id` and `session.id`, the cost of each account and each conversation can be read in Phoenix. The free tier bills nothing, so the figure is what the same use would cost on Groq's paid tier; calls to Ollama have no price.

---

## 📊 Evaluation

### Evaluation v2 (current)

**Method.** 43 questions × 2 reasoning modes × 5 repeats = **430 runs per configuration** on self-hosted Ollama (`gpt-oss:20b`). The questions cover 11 single-tool, 11 compound multi-tool, 10 memory follow-up, 2 five-turn long conversations, 2 fifteen-turn long threads, 2 seven-turn fact updates, 2 fact updates followed by a new conversation, and 3 out-of-domain cases. As in the app, where each conversation's history is kept in the Postgres checkpointer, the full tool history (calls and results) is passed between turns, with an Ollama context of 16,384 tokens. A turn marked as a new session clears that history but keeps memory. Every run starts with an empty, isolated memory collection. Each sweep saves its question set, the ground truth it was graded against, and a config file with every switch and its lineage: code commit, whether the tracked files had uncommitted changes, a fingerprint of the database, and the backend and model.

The eval changed on 7 December: before then (sweeps up to `idpass`) it ran 39 questions and passed only the questions and answers between turns, with an 8k context. Results from the two versions are not directly comparable, so they are reported in separate tables below.

Two layers of scoring:

- **Deterministic metrics**, computed by code from each run's tool trace (`eval/trace_metrics.py`): rule checks, set comparison (precision and recall), regex matching, and ground truth computed with SQL from the database. Exact, repeatable, and run on every turn.
- **LLM judge**, DeepEval faithfulness and relevancy scored by `qwen3.8:27b` with thinking disabled (`eval/deepeval_score_v2.py`), on run 0 of each question. The judge sees each tool call (with its arguments) and its result. Useful but not exact; see "Reading the judge scores".

A turn counts as **completed** only if it produced an answer, called every expected tool, got data back (unless an empty result was expected), contained the required facts from ground truth, and used none of the banned phrases. A question run counts as completed only if every turn did.

**In Phoenix**, each question run is its own trace, rooted at an `eval.question` span with one `eval.turn` span per turn and the agent's LLM and tool calls nested underneath. Each code metric and judge score is attached to its turn span as an annotation, and each trace carries a `task_completed` pass/fail annotation. Span status is ERROR only when a run hit an exception or timeout; a wrong answer is recorded through `task_completed` and the `eval.completed` attribute, so the error rate isn't mixed with answer quality. Within a run, a guardrail check (`verify_response`) is marked ERROR only if a problem remains after the agent's one repair retry; a problem the retry fixed is listed in the check's `evaluator.repaired` attribute, and a check that triggered a retry carries `evaluator.repair_requested`. Filter by `eval.sweep` to compare configurations. Finished sweeps can also be published as Phoenix Experiments with `eval/phoenix_experiments.py`: the 43 questions form a versioned dataset (`opscompanion-questions-v2`), each sweep and mode is one experiment, and each question run is linked to its trace and scored for completion, adherence, tool precision and recall, and (where the sweep was judged) the judge scores. Phoenix's experiment view then compares two sweeps question by question. The script reads the stored results only, so it needs no GPU, and skips experiments already published.

**Results: shipped configuration** (sweep `fit`: memory-first, guardrail repair, context statements, the context window, ID passthrough, citation repair, memory recency, save repair, reference queries, category passthrough and tool results that fit all on)

| Shape | Mode | pass@1 | All-pass | Adherence | Tool P / R | Params | Stability | Numeric grounding |
|---|---|---|---|---|---|---|---|---|
| single_tool | think_off | **1.00** | **1.00** | 1.00 | 0.93 / 1.00 | 1.00 | 1.00 | 0.94 |
| single_tool | think_on | **1.00** | **1.00** | 1.00 | 0.93 / 1.00 | 1.00 | 0.96 | 0.97 |
| compound_multi_tool | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 0.91 |
| compound_multi_tool | think_on | **1.00** | **1.00** | 0.98 | 1.00 / 1.00 | 1.00 | 1.00 | 0.89 |
| irrelevant_memory_followup | think_off | **1.00** | **1.00** | 1.00 | 0.98 / 1.00 | 1.00 | 1.00 | 0.95 |
| irrelevant_memory_followup | think_on | **1.00** | **1.00** | 1.00 | 0.99 / 1.00 | 1.00 | 0.98 | 0.94 |
| long_conversation | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 0.93 |
| long_conversation | think_on | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 0.93 |
| long_thread | think_off | **1.00** | **1.00** | 1.00 | 0.99 / 1.00 | 1.00 | 0.80 | 0.90 |
| long_thread | think_on | **1.00** | **1.00** | 1.00 | 0.99 / 1.00 | 1.00 | 0.70 | 0.89 |
| fact_update | think_off | **1.00** | **1.00** | 1.00 | 0.71 / 1.00 | 1.00 | 1.00 | 0.92 |
| fact_update | think_on | **1.00** | **1.00** | 1.00 | 0.71 / 1.00 | 1.00 | 1.00 | 0.94 |
| fact_update_new_session | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | n/a | 1.00 | 0.96 |
| fact_update_new_session | think_on | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | n/a | 1.00 | 0.96 |
| out_of_domain | both | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | n/a | 1.00 | n/a |

Overall pass@1 is **1.000** in both modes: all 430 runs completed, against 1.000 / 0.995 for a baseline run straight before it (`base9`, the same configuration without `TOOL_RESULT_FIT`). q10, q28, q38 and q43, which each failed in some earlier sweep, pass in every run. The judge scores below include `fit`; `catpass` was not judged.

**The pre-7-December shipped configuration** (`idpass`, 39 questions, questions-and-answers history, 8k context) reached 0.949 / 0.974, with every one of 290 named seller IDs reaching a tool; see the experiments table.

**Judge scores** (run 0 of each question, out-of-domain excluded; think_off / think_on)

| Sweep | Questions | Turns | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|---|
| `final2` | q01–q37 | 108 | 0.95 / 0.96 | 0.88 / 0.86 | 0.65 / 0.63 |
| `final3` | q01–q37 | 108 | 0.95 / 0.92 | 0.88 / 0.85 | 0.65 / 0.63 |
| `final3` | long threads | 60 | 0.91 / 0.93 | 0.85 / 0.90 | 0.63 / 0.64 |
| `cand` | q01–q39 | 168 | 0.94 / 0.92 | 0.88 / 0.83 | 0.68 / 0.69 |
| `refq` (shipped 8 Dec) | q01–q39, as `cand` | 168 | 0.94 / 0.91 | 0.87 / 0.88 | 0.71 / 0.71 |
| `refq` (shipped 8 Dec) | all 43 | 208 | 0.94 / 0.90 | 0.87 / 0.88 | 0.74 / 0.73 |
| `fit` (shipped) | q01–q39, as `cand` | 168 | 0.94 / 0.93 | 0.88 / 0.88 | 0.71 / 0.72 |
| `fit` (shipped) | all 43 | 208 | 0.95 / 0.92 | 0.86 / 0.87 | 0.74 / 0.75 |

Per shape for `fit` (shipped; 208 turns):

| Shape | Mode | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|
| single_tool | think_off | 0.95 | 0.94 | 0.68 |
| single_tool | think_on | 0.94 | 0.91 | 0.69 |
| compound_multi_tool | think_off | 0.89 | 0.91 | 0.73 |
| compound_multi_tool | think_on | 0.94 | 0.79 | 0.74 |
| irrelevant_memory_followup | think_off | 0.96 | 0.86 | 0.65 |
| irrelevant_memory_followup | think_on | 0.97 | 0.92 | 0.62 |
| long_conversation | think_off | 0.99 | 0.81 | 0.78 |
| long_conversation | think_on | 0.97 | 0.90 | 0.83 |
| long_thread | think_off | 0.93 | 0.89 | 0.74 |
| long_thread | think_on | 0.88 | 0.86 | 0.77 |
| fact_update | think_off | 0.96 | 0.83 | 0.79 |
| fact_update | think_on | 0.92 | 0.84 | 0.76 |
| fact_update_new_session | think_off | 1.00 | 0.71 | 1.00 |
| fact_update_new_session | think_on | 0.82 | 0.87 | 1.00 |

`fit` was judged on 9 December (214 turns, none truncated, 1 judge error). On the questions `cand` also had, faithfulness is 0.94 / 0.93 against `refq`'s 0.94 / 0.91, and 12 turns scored below 0.7, against 14. Each was checked against the tool trace. Six were real errors, all in answers that combine several tool results: a delivery time given as 12.8 days where the tool said 16.7 (q38 turn 9, thinking on); RJ's share of orders given as about 24% where the data gives 15%, and SP's 9.2 days called the national average (q38 turn 9, thinking off); a seller from the reorder result listed as #3 in the supplier ranking (q38 turn 12, thinking on); "no late deliveries" across ten sellers, six of which were late on 2–21% of orders (q16, thinking off); an invented "30% safety buffer" rule for the reorder quantities (q40 turn 6, thinking off); and reorder suggestions described as the most-sold items when none of them were (q05, thinking on). The other six were judge errors of the kinds listed under "Reading the judge scores": three acknowledgements of context statements scored 0, ranks read off an ordered list counted as invented, a paraphrase of "saved to long-term memory", and figures that were in the tool output. pass@1 can't see such slips, because it checks only that the required facts are present; a numeric grounding check at runtime (Roadmap) would flag the numbers that appear in no tool result, such as the 12.8 days and the 24%.

Per shape for `refq` (shipped on 8 December; 208 turns):

| Shape | Mode | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|
| single_tool | think_off | 0.97 | 0.96 | 0.62 |
| single_tool | think_on | 0.97 | 0.94 | 0.63 |
| compound_multi_tool | think_off | 0.88 | 0.96 | 0.75 |
| compound_multi_tool | think_on | 0.86 | 0.90 | 0.75 |
| irrelevant_memory_followup | think_off | 0.92 | 0.86 | 0.64 |
| irrelevant_memory_followup | think_on | 0.97 | 0.87 | 0.60 |
| long_conversation | think_off | 0.95 | 0.78 | 0.76 |
| long_conversation | think_on | 0.90 | 0.86 | 0.81 |
| long_thread | think_off | 0.95 | 0.85 | 0.75 |
| long_thread | think_on | 0.86 | 0.85 | 0.76 |
| fact_update | think_off | 0.97 | 0.86 | 0.81 |
| fact_update | think_on | 0.87 | 0.89 | 0.78 |
| fact_update_new_session | think_off | 0.98 | 0.86 | 1.00 |
| fact_update_new_session | think_on | 0.83 | 0.93 | 0.94 |

The thinking-on scores for long threads and both fact-update shapes each include one acknowledgement of a context statement that the judge scored 0 (see below); the shapes have 6 to 30 turns, so one such turn moves the average by 0.03 to 0.17.

Per shape for `cand` (39 questions, before ID passthrough and the 7 December eval change):

| Shape | Mode | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|
| single_tool | think_off | 0.94 | 0.93 | 0.62 |
| single_tool | think_on | 0.89 | 0.88 | 0.64 |
| compound_multi_tool | think_off | 0.92 | 0.95 | 0.73 |
| compound_multi_tool | think_on | 0.94 | 0.90 | 0.74 |
| irrelevant_memory_followup | think_off | 0.97 | 0.86 | 0.64 |
| irrelevant_memory_followup | think_on | 0.90 | 0.87 | 0.59 |
| long_conversation | think_off | 0.99 | 0.78 | 0.65 |
| long_conversation | think_on | 0.96 | 0.81 | 0.81 |
| long_thread | think_off | 0.90 | 0.90 | 0.73 |
| long_thread | think_on | 0.91 | 0.76 | 0.72 |

`refq`, the configuration shipped on 8 December, was judged that day. On the questions `cand` also had, faithfulness is unchanged within noise (0.94 / 0.91 against 0.94 / 0.92), answer relevancy with thinking on rose from 0.83 to 0.88, and contextual relevancy rose in both modes, as reference queries now return the relevant memory where search used to return nothing. Of its 14 turns with faithfulness below 0.7, each checked against the tool trace, one was a real error: in a long thread (q38 turn 9, thinking on), the answer called the product it recommended for reorder "the top-selling product", which the stock-risk result in the same turn contradicts. The other 13 were judge errors: three acknowledgements of context statements scored 0, ranks read off an ordered list counted as invented, a citation tag counted as a claim, two misread tables, a paraphrase of "saved to long-term memory", and five answers whose figures the judge called missing although they were in the tool output it was given (see "Reading the judge scores"). `idpass`, `recency2` and `saverep2` were not judged. `final3` is the restructured code with the previous defaults; all its differences from `final2` are within judge noise (about ±0.08). Against `final3`, `cand`'s faithfulness moved by no more than that on any shape, so the context window did not lead to unsupported claims. Contextual relevancy rose on long conversations and long threads (by 0.09–0.22), as statements now return a save result rather than unrequested data and stale tool results are dropped. Long-thread answer relevancy with thinking on fell from 0.90 to 0.76; the low turns were a statement acknowledgement, one judge inconsistency on a correct answer, and two answers that dropped the seller ID the user gave, which led to the ID passthrough guardrail. There were 4 judge errors in 174 turns for `cand` (see "Reading the judge scores").

**What the columns mean**

| Column | Meaning |
|---|---|
| pass@1 | Chance a single run of a question completes (unbiased pass@k estimator over the 5 repeats) |
| All-pass | Share of questions where all 5 repeats completed |
| Adherence | Share of turns passing every prompt-rule check: memory searched before data tools, no inventory claims, `[T#]` citations present, out-of-domain questions declined, IDs grounded, data used |
| Tool P / R | Tool selection precision (no unnecessary calls) and recall (no missing calls) |
| Stability | Share of repeats that took the most common tool sequence |
| Numeric grounding | Share of numbers in the answer that appear in the tool results or the question (a flag for review, not a verdict) |
| Faithfulness | Judge: share of the answer's claims supported by the tool calls and results |
| Answer relevancy | Judge: how directly the answer addresses the question |
| Contextual relevancy | Judge: how much of the tool output was relevant to the question (noise, not answer quality) |

### Experiments: one switch at a time

Each candidate change sits behind a switch, so every configuration ran on the same code and question set. A switch becomes a default only if pass@1 holds or improves in both modes and the problem it targets improves. Since 8 December each switch is compared with a baseline run straight before it in the same job, because results drifted within one day with identical code (see Findings).

```mermaid
flowchart LR
    QS["Question set<br/>43 questions"] --> RUN["run_eval_v2.py<br/>2 modes × 5 runs"]
    SW["Baseline, then switch on<br/>back to back"] --> RUN
    RUN --> RES[("eval/results/<br/>JSONL, ground truth, lineage")]
    RES --> M["metrics_v2.py<br/>pass@1, adherence, tool P/R"]
    RES --> J["deepeval_score_v2.py<br/>LLM judge"]
    RES --> SQL["sql.py<br/>DuckDB across sweeps"]
    RUN -.-> PX[("Phoenix<br/>traces, annotations,<br/>dataset, experiments")]
    J -.-> PX
    RES --> PE["phoenix_experiments.py<br/>sweeps as experiments"]
    PE -.-> PX
    M --> D{"pass@1 ≥ baseline in both modes<br/>and target improves?"}
    SQL --> D
    D -->|yes| ON["Default on"]
    D -->|no| OFF["Stays off"]
```

**Current eval** (43 questions, full tool history, 16k context; 430 runs per sweep)

| Configuration | Switches | pass@1 off / on | Failing runs | Decision |
|---|---|---|---|---|
| `base4` | defaults as of `idpass` | 0.953 / 0.967 | q10 off 0/5, q37 off 0/5, q42 on 0/5, q43 on 3/5; q19 drops its citation tag | new reference |
| `citrep` | `base4` + `CITATION_REPAIR` | 0.953 / 0.967 | as `base4`; citation adherence back to 1.00 | **on by default** |
| `recency` | `base4` + `MEMORY_RECENCY` | 0.972 / 0.972 | q10 off and on; more missing citation tags | combined with citation repair |
| `recency2` | `citrep` + `MEMORY_RECENCY` | **0.977 / 0.977** | q10 off 0/5, q28 on 0/5 | shipped until 8 Dec; not reproducible later the same day (see Findings) |
| `base5` | `recency2` defaults, rerun later the same day | 0.977 / 0.944 | q10 off and on 0/5, q28 on 1/5, q43 on 2/5 | baseline for `saverep2` |
| `saverep2` | `base5` + `SAVE_REPAIR`, run straight after | 0.972 / **0.963** | q10 off and on 0/5, q42 off 4/5 (a timestamp tie the switch never touched), q43 on 2/5 | **on by default** |
| `tbq_off` / `tbq_on` | `RECENCY_TIEBREAK` off / on; q40 and q42 only, 10 runs per mode | 1.00 / 1.00 on both | none | off (no measurable effect) |
| `base7` | `saverep2` defaults | 0.977 / 0.963 | q10 off and on 0/5, q43 on 2/5 | baseline for `refq` |
| `refq` | `base7` + `REFERENCE_QUERY`, run straight after | **0.977 / 0.977** | q10 off and on 0/5 | **on by default** |
| `base8` | `refq` defaults, run a day later | 0.972 / 0.977 | q10 off 0/5, q38 on 0/5 (step limit), q42 off 4/5 | baseline for `catpass` |
| `catpass` | `base8` + `CATEGORY_PASSTHROUGH`, run straight after | **0.995** / 0.977 | q38 on 0/5 (step limit, not the switch), q42 off 4/5 | **on by default** |
| `base9` | `catpass` defaults | 1.000 / 0.995 | q39 on 4/5 (one answer mentioned inventory levels) | baseline for `fit` |
| `fit` | `base9` + `TOOL_RESULT_FIT`, run straight after | **1.000 / 1.000** | none | **on by default; shipped** |

**Previous eval** (39 questions, or 37 before long threads; questions-and-answers history, 8k context)

| Configuration | Switches | Questions | pass@1 off / on | Failing runs | Decision |
|---|---|---|---|---|---|
| `base` | none | 37 | 0.919 / 1.000 | q29, q36, q37 (off, 5/5 each) | reference |
| `memfirst` | `MEMORY_FIRST` | 37 | **0.973** / 1.000 | q10 (off, 5/5) | **on by default** |
| `final` | `MEMORY_FIRST` + `GUARDRAIL_REPAIR` | 37 | **0.973** / 1.000 | q10 (off, 5/5) | on by default |
| `final2` | as `final`, plus memory-first skips context statements | 37 | **0.973** / 0.995 | q10 (off 5/5, on 1/5) | previous shipped |
| `stockdesc` | `STOCK_DESC_V2` | 37 | 0.811 / 0.946 | 9 question-mode pairs | rejected |
| `hybrid` | `HYBRID_MEMORY` | 37 | 0.919 / 1.000 | same as base | off (no measurable effect) |
| `context` | `CONTEXT_MGMT` (first importance filter) | 37 | 0.919 / 1.000 | same as base; q37 forgot its category 5/10 | fixed in `context2` |
| `context2` | as `final2`, plus `CONTEXT_MGMT` (wider filter) | 37 | 0.973 / 0.995 | same as `final2`; q37 remembered 10/10 | tested on long threads |
| `final3` | as `final2`, restructured code | 39 | 0.923 / 0.949 | q10 (both modes), long threads | regression check (q01–q37: 0.973 / 0.973) |
| `ctxack` | as `final3`, plus `CONTEXT_ACK` | 39 | 0.923 / **0.974** | q10 (off), long threads | **on by default** |
| `cand` | as `final3`, plus `CONTEXT_ACK` + `CONTEXT_MGMT` | 39 | 0.923 / **0.974** | q10 (off), long threads | on by default |
| `idpass` | as `cand`, plus `ID_PASSTHROUGH` | 39 | **0.949** / **0.974** | q10 (off), one long thread per mode | **on by default**; shipped until 7 Dec |

A targeted rerun of q10 alone, 10 runs per mode (`q10chk`), passed 0/10 with thinking off and 9/10 with thinking on, so `final3`'s 0/5 with thinking on was a run of bad luck on an unstable question, not a regression from the restructure. q10 with thinking on has flipped with almost every prompt change since (4/5, 0/5, 9/10, 5/5, 1/5, then 5/5 and 0/5), so it is treated as unstable rather than as evidence for or against a switch. In the current eval it has failed every run in both modes since 7 December.

**Long threads** (q38 and q39, 15 turns each: turn 1 states a fact, the 13 middle turns are ordinary questions, turn 15 needs the fact; 3 runs per mode, `OLLAMA_NUM_CTX=32768`; this experiment led to the current eval's full-history default)

| Configuration | History between turns | pass@1 off / on | Fact used on turn 15 | Avg input tokens per run |
|---|---|---|---|---|
| `long_qa` | questions and answers only | 0.00 / 1.00 | 12 / 12 | 153,876 |
| `long_full` | full tool calls and results (as the app) | 0.33 / 0.83 | 12 / 12 | 227,314 |
| `long_ctx` | full, with the context window | **1.00 / 1.00** | 12 / 12 | **153,256 (−33%)** |

**Findings**

- **Memory-first fixed every remaining systematic failure.** Without it, `think_off` skipped `search_memory` on later turns of q29, q36 and q37 in all 5 runs. With the graph calling it automatically, all three pass. The cost is one edge case: q10 passes the category as a number ("4471"), and after the automatic memory call the model declines ("the tool needs a category name") instead of calling the tool. It is documented as a trade-off rather than tuned away, because special-casing one test question would make the eval less honest.
- **Guardrail repair removed all unbacked reorder advice.** In `base` and `memfirst`, 6 of 570 answers recommended a reorder without calling `suggest_reorder`. These still passed the completion check, so pass@1 couldn't see them. With repair on, the guardrail caught each one and the model was asked once more to call the tool: 0 of 570, with no other change in results.
- **One prompt rule fixed context statements.** Given only context ("We mainly sell in the moveis_decoracao category"), the agent used to run data tools nobody asked for, and never saved the fact. Rule 1a (`CONTEXT_ACK`) asks it to acknowledge the statement and save it instead. Across the 40 statement turns in a sweep, data-tool calls fell from 15 to 0 and saves rose from 0 to 35, with pass@1 unchanged in think_off and up from 0.949 to 0.974 in think_on. Statement turns now expect `save_memory`, so a statement passes only if the fact is actually saved.
- **Changed facts were lost between conversations.** Two kinds of question test a fact that changes ("Our main category is beleza_saude", then "…is now moveis_decoracao"). Within one conversation the agent always used the newer value. In a new conversation, where only memory holds the two facts, it failed: with thinking on it used the old category in every run, and with thinking off it covered both. Part of the reason is that `save_memory` rewrites the update as "User's main category is moveis_decoracao", losing the word "now". `MEMORY_RECENCY` lists memories newest first with the time each was saved, and rule 1b says the newer fact replaces the older one. The new-session questions went from 0/5 and 3/5 to 5/5 with thinking on. Nothing is deleted from memory, so a wrong call can't lose information.
- **Citation repair restored missing tags without changing anything else.** An answer built on tool results that cites none of them now gets one retry. Adherence on compound questions with thinking on rose from 0.93 to 1.00 (q19), with every other result identical. On its own, memory recency made the model leave out tags more often (q13, q19 and late long-thread turns); together with citation repair, those cases fell from about two dozen turns to 7.
- **False and missing saves are now repaired.** With memory recency on, q28's first turn ("Remember we deprioritized seller …") was answered "Got it—I'll record that…", or just "Got it—seller … is now deprioritized", without calling `save_memory`, so the next turn found nothing. The old save-claim check matched only past tense, and the second answer claims nothing at all. `SAVE_REPAIR` gives the agent one retry when `save_memory` wasn't called and either the answer claims or promises a save ("I'll record", "Noted.", "saved to memory") or the user's message asks to remember something ("Remember…", "Note that…", "Keep in mind…"). Before shipping, both checks were run over two earlier sweeps (2,140 turns): after one refinement (descriptions such as "no decisions are stored in memory" no longer count), the claim check fired only on two real false claims, and the request check matched 11 remember requests, all already saved except q28's. Against a baseline run straight before it, q28 with thinking on went from 1/5 to 5/5.
- **Memory search missed a fact worded differently.** Search embeds the whole question, so "Show delivery performance for sellers in my team's region." scored only 0.19 (cosine, `all-MiniLM-L6-v2`) against the saved fact "User's team now covers the SP region instead of RJ.", below the 0.3 cut-off, and q43 found nothing. Lowering the cut-off couldn't separate right from wrong, since unrelated facts scored up to 0.24. The phrase "my team's region" on its own scores 0.46–0.69 against every wording of the team fact and at most 0.22 against unrelated ones. `REFERENCE_QUERY` also searches with each "my/our …" phrase in the question. Against a back-to-back baseline, q43 with thinking on went from 2/5 to 5/5 and no other question changed; the 32 questions without such a phrase make exactly the same search as before.
- **The agent declined a category it hadn't checked.** q10 asks for stock risk for category "4471". With thinking off the agent replied that the tool needs a category name, without calling it; once it called the tool with an empty category, which returns every category. The tool would have answered "no data found" with close suggestions. `CATEGORY_PASSTHROUGH` works like ID passthrough: a category named in the question must reach a tool call, or the agent gets one retry with the exact value. It skips turns that save to memory and remember requests. Run over 860 earlier question runs it fired only on q10; against a back-to-back baseline q10 with thinking off went from 0/5 to 5/5, and in one run it caught the empty-category call and repaired it.
- **A cut tool result sent the model into a loop.** `analyze_supplier_quality` with its default top 10 returns about 1,750 characters, over the 1,500-character cap, so 139 of its 162 calls in `refq` were cut (and 50 of 350 `get_delivery_performance` calls, across 13 of the 43 questions). The cut result ended with "Ask a narrower question (e.g. … lower top_n) for full detail". On 8 December, with thinking on, the model took that literally in q38 turn 12 ("cross-check the top supplier quality rankings … then suggest a reorder"): it called the tool with top_n 10, 20, 5, 10 and 9, then `suggest_reorder`, and the turn reached the 15-step limit before answering, in all 10 runs that day, with or without `CATEGORY_PASSTHROUGH`. The same turn had finished in 3–4 model calls the day before. The step limit did its job; the note was the problem, since the model reads it as an instruction and even 9 rows don't fit. `TOOL_RESULT_FIT` raises the cap to 2,500 characters and replaces the note with one that says to use the rows shown. In a q38 recheck, turn 12 with thinking on went from three supplier calls and five model calls (in 3 of 5 runs) to one and three in every run. Over all 43 questions against a baseline run straight before it (`base9`/`fit`), cut results on the 13 affected questions fell from 193 to 0, model calls stayed the same (1,477 against 1,480), input tokens rose by 0.4% with thinking off and 2.1% with it on, and q39 with thinking on went from 4/5 to 5/5. The loop didn't recur in either half of that pair, so the pair measures the cost and the q38 recheck the effect. It is on by default.
- **Two saves in the same second looked identical.** Memory recency shows save times to the second, so when an old and a new fact were saved within one second (fast turns with thinking off), the model saw equal times and once asked which applied (q42, 1 of 5 runs). The order was already right. `RECENCY_TIEBREAK` shows milliseconds only in that case; in a targeted check (q40 and q42, 10 runs per mode) tied runs passed with and without it, so it stays off.
- **The agent never forgot the fact; it cut corners instead.** In every long-thread configuration, turn 15 used the fact from turn 1 (RJ, beleza_saude) in 12 of 12 runs. The failures were all in the middle turns, mostly turn 9 ("Given regional demand for cama_mesa_banho and its stock risk, should we reorder?"). With a long history, the agent called only `suggest_reorder`: it reused a stock-risk result from turns 1 and 7, and skipped regional demand altogether, although that had only been fetched for a different category. No contract fired, because `suggest_reorder` was called.
- **The context window fixes that and cuts tokens by a third.** With full tool history, the window removed every failed turn (pass@1 0.33 / 0.83 → 1.00 / 1.00) and cut average input from 227,314 to 153,256 tokens per 15-turn run, while still using the turn-1 fact in every run. It is on by default. With the window on, the largest single model call in a 15-turn thread was 5,185 tokens, which is why the eval now passes full history with a 16k context: it measures what the app does, with room to spare.
- **The agent dropped IDs that looked made up, and the eval didn't notice.** Asked for "Delivery performance for nonexistent-seller-id", the agent sometimes called the tool with an empty `seller_id`, which returns every seller. It then said the seller didn't exist, without having checked, and added a table nobody asked for. This happened in 23 calls across q07, q24 and the long threads in `cand` (q24 with thinking on in 5 of 5 runs, already in `final3`). Every one of those runs passed, because the parameter metric only recognised 32-character hex IDs and skipped empty values; the judge found it, scoring two such answers at 0.03 and 0.08 for relevance. The metric now fails a turn when a named ID reaches no tool, and a new contract (`ID_PASSTHROUGH`) checks the same thing at runtime and gives the agent one retry with the exact ID. With it on, 0 of 290 named IDs were dropped, and pass@1 rose from 0.923 to 0.949 in think_off. Both use one shared ID pattern, so the eval and the guardrail can't drift apart.
- **Results can shift between sessions with the same configuration.** q19 kept its citation tag in 5 of 5 runs in `cand`, then in 1 of 5 the next morning with identical code and switches (and 0 of 5 with ID passthrough on). The model is served at temperature 0, but Ollama's output still varied between sessions. Configurations are therefore compared within one session where possible, and a single shifted question is rechecked before it is attributed to a switch. On 7 December this happened within a few hours: q43 with thinking on passed 5/5 in one sweep and 0/5 in every run a few hours later (also when rerun on the morning's commit), with the model files and the Ollama container unchanged. With thinking on, the agent had started wording the saved fact differently, which exposed the memory-search weakness above. Since then every switch is judged against a baseline run straight before it in the same job.
- **Full history overflows an 8k window without the context window.** With full tool history and `OLLAMA_NUM_CTX=8192`, input per call grew to about 7,200 tokens by turn 11, and on turn 12 Ollama returned an empty, unparseable tool call, ending the run. Ollama truncates without warning, so the default is now 16,384 for both the app and the eval.
- **The restructure into a package changed no behaviour.** On q01–q37, `final3` matches `final2` in think_off (0.973) and differs only on q10 in think_on, which the 10-run recheck cleared. The rendered prompt was byte-identical, and the judge scores are within noise.
- **An accurate tool description made things worse.** Describing `check_stock_risk` as "sales velocity" rather than "stockout risk" (matching the no-inventory rule) dropped pass@1 to 0.81 / 0.95 and broke questions in both modes. Together with the earlier prompt experiments below: wording changes need measuring, however sensible they look.
- **Exact-ID memory matching showed no effect here.** Retrieval recall was already 1.0 in `base`, so the eval couldn't show a benefit. It stays available behind its switch.
- **Changing the judge's input alone moved faithfulness by up to ±0.08.** Re-judging the same `final` answers with tool arguments visible raised single-tool faithfulness from 0.88 to 0.96 (derived facts like "last 10 years" from a 3650-day lookback were no longer flagged) but lowered memory follow-ups from 0.97 to 0.90. Faithfulness differences under about 0.08 are therefore treated as judge noise unless confirmed against the tool trace.
- **The two reasoning modes failed on the same question for a day**: q10, which declined its numeric category in both modes in every sweep on 7 December, until `CATEGORY_PASSTHROUGH`.
- **Error recovery was not exercised.** No data-tool call failed, so the recovery metric has no data.

**Switches** (defaults in `opscompanion/settings.py`)

| Switch | Default | Where it acts | Effect |
|---|---|---|---|
| `MEMORY_FIRST` | on | graph | Graph calls `search_memory` before the model on in-scope questions (not on context statements) |
| `GUARDRAIL_REPAIR` | on | graph | One retry per turn when an answer breaks a contract. Turns the repair of every contract below on or off |
| `CONTEXT_ACK` | on | prompt | Rule 1a: acknowledge and save context statements instead of running data tools |
| `CONTEXT_MGMT` | on | graph | Context window: last 3 turns in full, a digest of older ones |
| `ID_PASSTHROUGH` | on | output guardrail | Contract: a seller ID named in the question must reach a tool call |
| `CITATION_REPAIR` | on | output guardrail | Contract: an answer built on tool results must cite at least one |
| `SAVE_REPAIR` | on | output guardrail | Contract: a claimed or promised save, or a remember request, needs `save_memory` |
| `CATEGORY_PASSTHROUGH` | on | output guardrail | Contract: a category named in the question must reach a tool call |
| `MEMORY_RECENCY` | on | memory search + prompt | Results newest first with save times; rule 1b: the newer fact replaces the older |
| `REFERENCE_QUERY` | on | memory search | Also searches with each "my/our …" phrase in the question |
| `RECENCY_TIEBREAK` | off | memory search | Milliseconds when two memories were saved in the same second |
| `TOOL_RESULT_FIT` | on | tool results | Cap 2,500 instead of 1,500 characters; a cut result says to use the rows shown instead of asking for another call |
| `TOOL_CACHE` | off | tool results | Data-tool results cached in Redis for an hour; saves SQL time, not tokens (see [Cost control](#-cost-control)) |
| `HYBRID_MEMORY` | off | memory search | Exact-ID match before similarity search |
| `STOCK_DESC_V2` | off | tool description + prompt | "Sales velocity" wording for `check_stock_risk` |
| `EVAL_FULL_HISTORY` | on | eval only | Pass full tool calls and results between turns, as the app does |

**How to toggle a switch.** Set an environment variable of the same name to `1` (on) or `0` (off): in `.env` for the app and Docker, or on the command line for one run (`CATEGORY_PASSTHROUGH=0 uv run streamlit run server.py`, `TOOL_RESULT_FIT=1 EVAL_LABEL=fit uv run python eval/run_eval_v2.py both 5`). A variable set in the shell wins over `.env`, and anything unset uses the default in `settings.py`. Set switches before starting: `MEMORY_FIRST`, `GUARDRAIL_REPAIR` and `CONTEXT_MGMT` are read once when the graph loads, and the prompt switches (`CONTEXT_ACK`, `MEMORY_RECENCY`, `STOCK_DESC_V2`) are built into the system prompt at startup, so restart the app after changing them. Every eval run records the value of every switch in its `.config.json`.

**How the switches interact**

- **The contracts need `GUARDRAIL_REPAIR`.** `ID_PASSTHROUGH`, `CITATION_REPAIR`, `SAVE_REPAIR` and `CATEGORY_PASSTHROUGH` only decide what counts as broken. With `GUARDRAIL_REPAIR=0` a broken contract is still found, logged and shown in its span, but the model is not sent back. The tool contracts in `config/guardrail_rules.yaml` (such as reorder advice needing `suggest_reorder`) are always checked.
- **All contracts share the one retry.** If several are broken in one answer, their repair notes are sent together in that single retry, and nothing is retried a second time.
- **The save and category checks stay out of each other's way.** `CATEGORY_PASSTHROUGH` skips any turn that called `save_memory` or is a remember request, so "Remember category cama_mesa_banho had unusual demand" is left to `SAVE_REPAIR` and is not sent to a data tool.
- **The memory switches stack.** `REFERENCE_QUERY` decides what is searched, `MEMORY_RECENCY` how the results are ordered and shown, and `RECENCY_TIEBREAK` only changes anything when `MEMORY_RECENCY` is on. They apply to every `search_memory` call, whether the graph made it (`MEMORY_FIRST`) or the model did.
- **`MEMORY_FIRST` and `CONTEXT_ACK` split the work on statements.** Memory-first skips context statements, and rule 1a tells the model to save them instead of running data tools; `SAVE_REPAIR` catches the ones it doesn't save.
- **`TOOL_RESULT_FIT` and the step limit.** With it off, results over 1,500 characters are cut with a note suggesting a narrower call, and the model can spend the step limit on repeated calls (see Findings). The step limit itself is `RECURSION_LIMIT`, an environment variable but not a switch.

The Ollama context size is set by `OLLAMA_NUM_CTX` (default 16,384) in `opscompanion/graph.py`.

### Earlier change: rule 3a and the reorder guardrail

An earlier sweep (`v2_ollama_20261203_121644`, 35 questions) showed the agent recommending reorders without calling `suggest_reorder`. Prompt rule 3a, now generated from `config/guardrail_rules.yaml`, requires that tool for any reorder advice:

| Measure | Before rule 3a | After (`v2_ollama_20261203_153945`) |
|---|---|---|
| `suggest_reorder` called when expected (`think_off`) | 11 / 20 turns | **17 / 20** |
| `suggest_reorder` called when expected (`think_on`) | 19 / 19¹ | 20 / 20 |
| q05 failures (`think_off`) | 4 / 5 | **0 / 5** |
| q13 failures (`think_off`) | 5 / 5 | 3 / 5 |

¹ One `think_on` run of q16 ended with an Ollama tool-call parse error before any tool ran, so 19 turns were scored.

The prompt rule reduced but didn't remove the problem, which is why the guardrail and repair loop above were added. Before shipping, the guardrail was checked against all 470 answers of that sweep: it flagged exactly the 3 known q13 failures, with no false alarms after one refinement to ignore follow-up offers ("let me know if you'd like reorder recommendations").

**Prompt wording and position matter.** A restructured prompt with the same rules at about half the length performed clearly worse: the agent skipped the mandatory memory search far more often once the emphatic wording was replaced with plain instructions. The reorder rule placed at the end of the prompt fixed `think_on` but not `think_off`; moving it up, right after rule 3, fixed both q05 and q13 in a targeted rerun. The context-statement rule was placed right after rule 1 for the same reason.

**Reading the judge scores**

- Faithfulness and answer relevancy are left out for out-of-domain turns: there is no retrieved context, and a correct refusal reads as "irrelevant". The deterministic decline check covers them.
- Contextual relevancy measures how much of the tool output was relevant (noise), not answer quality. Memory-first lowers it, because every answer now carries a memory search result, usually "No relevant memories found".
- The judge is strict about paraphrase: restating "no seller data" as "no delivery performance data" scored 0.
- When a tool result exceeds the judge's budget, the judge sees at most 10 rows per result, with rows the answer cites kept first. An earlier pass with 5 rows marked correct figures from rows 6–10 as fabricated (q13 scored 0.36); everything was re-scored.
- Judge calls can occasionally fail with malformed JSON; failures are retried once and otherwise recorded as unscored, never as 0. In `final3`, 1 of 174 turns failed this way, and in `cand` 4 of 174. All were answer relevancy on long answers (three on turn 13 of a long thread), where the verdict list ran past the judge's output budget.
- A correct acknowledgement of a context statement can score low on answer relevancy, because the judge expects an answer to a question. In `refq`, three such acknowledgements ("Got it—your main category is beleza_saude") also scored 0 on faithfulness: the judge read "your" as an unsupported claim about the user.
- The judge can call figures unsupported that are in the context it was given. In `refq`, five answers lost faithfulness for review scores, delays, unit sales or seller IDs that were all in the tool output, which had not been truncated.
- The judge is uncalibrated against human labels, and its input format alone moves scores by up to ±0.08 (see Findings). Every low score quoted above was checked against the tool trace; treat the rest as indicative.

**Reproduce**

The evaluation scripts need the `[eval]` install (DeepEval, LiteLLM, DuckDB, Phoenix client), which the app and its Docker image leave out.

```bash
uv pip install -e ".[eval]"
EVAL_LABEL=mine uv run python eval/run_eval_v2.py both 5      # shipped defaults, about 1.5 hours on a GPU Ollama host
MEMORY_FIRST=0 GUARDRAIL_REPAIR=0 CONTEXT_ACK=0 CONTEXT_MGMT=0 ID_PASSTHROUGH=0 \
  CITATION_REPAIR=0 MEMORY_RECENCY=0 SAVE_REPAIR=0 REFERENCE_QUERY=0 CATEGORY_PASSTHROUGH=0 TOOL_RESULT_FIT=0 EVAL_LABEL=base \
  uv run python eval/run_eval_v2.py both 5                     # baseline for comparison
EVAL_LABEL=long uv run python eval/run_eval_v2.py both 3 q38,q39   # selected questions only
f=$(ls -t eval/results/v2_*.jsonl | grep -v deepeval | head -1)
uv run python eval/metrics_v2.py "$f"                          # deterministic table
uv run python eval/deepeval_score_v2.py "$f"                   # judge (run 0 of each question; about 3 h; --all for every run)
uv run python eval/sql.py                                      # pass@1, judge scores, tokens and lineage across every sweep
uv run python eval/sql.py "SELECT sweep, mode, avg(completed::INT) FROM runs WHERE id = 'q28' GROUP BY ALL"
uv run python eval/phoenix_experiments.py refq fit            # sweeps as Phoenix experiments (Phoenix running; --dry-run to preview)
```

With Phoenix running, each question run and judge run also appears there, with its metrics attached as annotations. Use `eval/sql.py` to find which configuration or question changed, and Phoenix to see why in a single run's trace.

The results in `eval/results/` contain extracts of tool output derived from the Olist dataset and are shared under its licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); the code is MIT. Sweeps recorded before the lineage fix on 7 December (up to `recency2`) may show `git_dirty: true` only because of untracked result files.

### Evaluation v1 (original tools and prompt)

Kept as history. These numbers were measured before the lookback was anchored to the latest order date, `analyze_supplier_quality` gained `seller_id` and `state` filters, both seller tools were unified onto one query, and the prompt gained rules 13 to 15. They are not directly comparable with v2.

Two independent 30-question × 2-mode sweeps were run against the same base model (`gpt-oss-20b` / `gpt-oss:20b`) on two serving stacks, [Groq](https://groq.com/) (hosted API) and self-hosted [Ollama](https://ollama.com/), to test whether findings generalise across infrastructure. Raw outputs are in `eval/results/`.

**Cross-backend finding: reasoning effort and citation behaviour**

| Shape | Backend | Orphaned citations (off→on) | Faithfulness (off→on) |
|---|---|---|---|
| compound_multi_tool | Groq | 10% → 33% | 0.943 → 0.950 |
| compound_multi_tool | Ollama | 10% → 30% | 0.824 → 1.000 |

On both stacks, higher reasoning effort went with more uncited tool usage on compound questions, while judged faithfulness held or improved: the model became more selective about what it credited, not less accurate. An earlier model (`qwen3.6-27b`, since removed from Groq) showed the opposite direction, so reasoning-mode effects are model-dependent and must be re-validated per model.

**Full v1 metrics (Ollama, `gpt-oss:20b`)**

| Shape | Mode | Invalid citations | Orphaned results | Trajectory (subset) | Faithfulness | Tool correctness |
|---|---|---|---|---|---|---|
| single_tool | think_off | 0% | 9% | 1.0 | 0.993 | 1.0 |
| single_tool | think_on | 0% | 30% | 1.0 | 1.0 | 1.0 |
| compound_multi_tool | think_off | 0% | 10% | 0.933 | 0.824 | 0.783 |
| compound_multi_tool | think_on | 0% | 30% | 0.967 | 1.0 | 0.812 |
| irrelevant_memory_followup | think_off | 0% | 0% | 0.929 | 0.948 | 0.929 |
| irrelevant_memory_followup | think_on | 0% | 5% | 1.0 | 1.0 | 1.0 |

Two earlier findings (Groq, `qwen3.6-27b`; not reproducible because the model has been removed):

1. 🧊 **Stale-citation bug** (adversarial): the model cited a 2-turns-old memory tag as fresh.
2. 🚨 **Fabricated-citation bug** (non-adversarial): an ordinary follow-up caused a skipped verification and a fabricated tool citation under low reasoning effort. Root-caused by eliminating 5 competing hypotheses.

---

## ⚠️ Known Limitations

**Models and backends**

- **🎲 Model availability on Groq's free tier is volatile.** Two models were deprecated mid-project without notice (`qwen/qwen3.6-27b`, `llama-3.3-70b-versatile`), and a third (`qwen/qwen3.8-27b`) proved unsuitable as an agent model. All model config lives in `.env` for this reason.
- **🧩 Not every model suits every role.** `qwen3.8-27b` failed tool-argument fidelity as an agent (5 of 5 trials) but works as a judge, which needs no tool calling.
- **⏱️ Groq's free tier has two independent rate ceilings** (daily tokens and per-request tokens). `GROQ_MAX_TOKENS_ON/OFF` were tuned empirically per model.
- **🔀 Reasoning settings don't transfer between backends**, even for the same base model. Groq uses `reasoning_effort`; Ollama uses a `reasoning` field whose behaviour is defined by the model's chat template. Re-verify any config when switching.
- **🪟 Ollama truncates silently.** If a conversation outgrows `OLLAMA_NUM_CTX` (16,384 by default), Ollama drops the oldest tokens without warning, and the model may return an unparseable tool call. With the context window on, the largest call measured was 5,185 tokens; without it, an 8k context overflowed by about turn 11.
- **🚫 Groq does not support `logprobs`** on any tested model.

**Agent behaviour**

- **🏷️ Guardrails repair only their contracts, once.** Broken contracts (reorder advice without `suggest_reorder`, a named ID that reached no tool, an answer citing no tool result, a claimed or requested save with no `save_memory` call) trigger one retry; if the retry still breaks it, the answer goes out, the issue is logged, and the guardrail span is marked as an error. There is at most one retry per user turn, and the agent's tool loop is capped at 15 graph steps per turn (`RECURSION_LIMIT`); a turn that reaches it ends without an answer. Other issues, such as results that were fetched but not cited, are logged and shown in traces but not corrected.
- **💾 Save checks go by wording.** False save claims and remember requests are recognised by their phrasing ("I'll record", "Noted.", "Remember…", "Note that…"). A claim or request worded in an unusual way can slip through; the checks were tuned against 2,140 real answers, not every possible phrasing.
- **🪪 ID passthrough covers seller IDs only.** It recognises 32-character hex IDs and hyphenated identifiers of three or more parts, and checks the `seller_id` parameter, which is the only ID parameter the tools take.
- **🕰️ Recency doesn't resolve every conflict.** Saved facts are ordered by time, not merged: both versions stay in memory, and the model can still cover both (one think_off run in smoke tests). Facts aren't keyed by subject, so "the newer one wins" relies on the model recognising that two memories describe the same thing.
- **✂️ Multi-input requests can be shortcut in long histories.** Without the context window, the agent reused earlier results and skipped requested inputs (see Findings). The window removed this in evaluation, but no contract checks that every input a user asked for was fetched.
- **🔢 Unusual values are checked only for seller IDs and categories.** `ID_PASSTHROUGH` and `CATEGORY_PASSTHROUGH` make sure a named seller ID or category reaches a tool. Other values the user names (a state, a city, a number of days) aren't checked the same way.
- **🔁 Very long tool results are still cut.** Results over 2,500 characters are cut at a whole row. No tool's default result is that long, but a large `top_n` can be; the note then asks the model to use the rows shown.
- **🔍 Citation checks are presence-only, not semantic.** They can't detect a citation that misdescribes what a tool returned; judge faithfulness is the complement.
- **🧠 Memory search is similarity-based by default.** It can miss a memory even when the query contains the exact ID (exact matching is available behind `HYBRID_MEMORY`), and can surface memories about other entities. Searching with "my/our …" phrases makes it robust to how a fact about the user was worded, but a question that refers to such a fact without one still depends on the whole question's similarity.
- **📉 "Worst delays" is ambiguous.** It can mean late % or days late; `get_delivery_performance` ranks by late %.

**Data and tools**

- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume. Rewording its description to say so made results worse (see Experiments), so the wording is unchanged.
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter and their own `config/` files.

**App and deployment**

- **⏳ LLM calls have a hard timeout** (`LLM_CALL_HARD_TIMEOUT`, 180 s by default). A timed-out call's thread is abandoned, not killed, so it may keep running in the background until the request returns.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.
- **💬 A conversation left by closing the tab isn't summarised.** The summary into long-term memory is written when the user switches conversation or signs out. Deleting a conversation doesn't remove what was already saved to memory.
- **⏱️ Usage limits use fixed windows.** A burst across the edge of a minute can use up to twice the per-minute limit, and tokens are counted after each model call, so one question can overshoot a token limit before the next one is refused.
- **🌐 The per-IP sign-in limit may see one IP.** Behind Docker's published port, every client can appear with the same address, so the per-IP limit then counts all clients together. The per-user-ID limit and the Postgres lockout still apply.
- **🧱 Redis is a single point for limits and sessions.** If it's down, new questions pause and users must sign in again (by design, see [Cost control](#-cost-control)).
- **🔓 No content-safety guardrails.** A deliberate scope decision for a read-only demo; **must be addressed before any public deployment.**
- **🔓 Phoenix, Qdrant and Redis run without authentication, and Postgres is published on port 5432.** Don't expose ports 6006, 4317, 6333, 6379 or 5432 publicly. Phoenix is an admin view: it shows every user's traces.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

**Evaluation**

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It penalises paraphrase, its input format alone shifts scores by up to ±0.08, and it has misread tool results (see "Reading the judge scores"). It runs with thinking disabled, because thinking mode sometimes returned empty replies.
- **🧵 Two eval versions.** Sweeps up to `idpass` passed only questions and answers between turns (8k context, 39 questions); later sweeps pass full tool history like the app (16k, 43 questions). Compare results only within one version.
- **🧪 Long threads are graded more loosely in the middle.** The middle turns of q38–q41 are copied from other questions, but their ground-truth checks are not, so those turns are graded on tools and rules only. The turn that tests the remembered or updated fact is checked directly from its tool arguments.
- **📏 The separate long-thread experiment had 3 runs per mode**, not 5; treat its pass@1 as indicative. Current sweeps run every question 5 times per mode.
- **🎲 Results can shift between sessions** with identical code and settings, even within a day (see Findings), so each switch is compared with a baseline run straight before it, and a single changed question is rechecked before being attributed to a switch.
- **🐢 Judging is slow.** About 2.5 to 3 hours per configuration (174 turns for `cand`, 214 for `refq`), so only reported configurations are judged.
- **🧪 Judge scoring needs a GPU Ollama host.** It falls back to Groq otherwise, with reduced reliability.

---

## Roadmap

**Done recently**
- Context statements acknowledged and saved instead of running data tools (`CONTEXT_ACK`, on by default)
- Long-thread evaluation (15 turns, full tool history) with input-token measurement; the context window is now on by default
- One Phoenix trace per question run, with a `task_completed` annotation; ERROR status reserved for exceptions
- Lineage with every sweep: switches, code commit, clean or dirty tree, data fingerprint and models
- Code restructured into the `opscompanion` package, with all switches in one settings module
- Judge scores per shape for `cand`
- ID passthrough contract (`ID_PASSTHROUGH`, on by default), and a parameter metric that fails a turn when a named ID reaches no tool
- Citation repair (`CITATION_REPAIR`, on by default)
- Fact-update questions, including a new conversation that only memory connects; memory recency (`MEMORY_RECENCY`, on by default)
- The eval passes full tool history like the app, with a 16k context, and context-statement turns expect `save_memory`
- SQL over every sweep (`eval/sql.py`, DuckDB over the JSONL files)
- `pyproject.toml`: the package installs with `uv pip install -e .`, and scripts no longer adjust `sys.path`
- False and missing saves repaired (`SAVE_REPAIR`, on by default)
- Memory search with "my/our …" phrases (`REFERENCE_QUERY`, on by default)
- Switches compared with a baseline run straight before them, after results drifted within a day
- Guardrail spans marked as errors only if the problem remains after the repair retry (`evaluator.repaired` lists what the retry fixed)
- CI installs the package as the Quick start does (`uv pip install -e .`)
- Judge scores for `refq` (shipped on 8 December), with every low faithfulness score checked against the tool trace
- Judge scores for `fit` (shipped), with every low score checked against the tool trace: 6 real numeric slips in 208 turns
- Category passthrough (`CATEGORY_PASSTHROUGH`, on by default): q10, the last failing question, passes
- Tool results that fit (`TOOL_RESULT_FIT`, on by default): no top-10 result is cut, and every question passes in both modes
- Tokens and latency per request: every request is a Phoenix trace
- Evaluation dependencies in an optional `[eval]` install and pytest in `[test]`; the app install and Docker image carry only what the app needs (unused leftovers such as `onnxruntime` and `kubernetes` removed)
- Docker image from 11 GB to 3.5 GB with CPU-only PyTorch
- Phoenix Datasets and Experiments: the question set as a versioned dataset, each sweep as an experiment, built from stored results
- Accounts and sign-in: Argon2 password hashes, a random tenant ID per account, and a lockout with a countdown that works the same for made-up user IDs, so it doesn't reveal which accounts exist
- Long-term memory separated per account (Qdrant payload filter on the tenant ID, required on every read and write), with isolation tests down to a full agent run
- Tenant eval check: with tenant-scoped memory the memory questions pass 20/20 in both modes, as before
- Conversations stored per user in Postgres (LangGraph checkpointer), with full tool history like the eval, a list of past conversations, an owner check on every one, and a summary into long-term memory on leaving
- `user.id` (tenant ID) and `session.id` (conversation) on app traces
- Usage limits per account, sign-in rate limits per user ID and IP, and a tool-result cache (Redis), each failing closed or open by design
- Staying signed in: a signed token in an HttpOnly cookie, allowlisted in Redis and revoked on sign-out
- Cost per user and per conversation in Phoenix (the paid-tier equivalent for Groq)

**Next**
- Keyed facts that replace older ones (semantic memory), if recency and reference queries prove insufficient
- Clear old tool results but keep a stub of each call, and make tools return smaller results

**Before public use**
- Content-safety pass and adversarial red-teaming
- User feedback as session annotations

**Later**
- Bind the agent's tools from the registry (needs a sweep, since tool order reaches the model), then split `tools.py` per tool and add an MCP server exposing them
- A contract that every input a user asked for was fetched (for example regional demand for a reorder decision), if the context window alone proves insufficient
- Bring-your-own-data: upload with column mapping, plus user-configurable tool contracts (`GUARDRAIL_RULES` is already supported)
- Numeric grounding as a runtime check (dataset-independent): would flag figures that appear in no tool result, like two of the slips in the `fit` judge check
- Judge calibration against hand-labelled answers
- Summarise conversations left by closing the tab (for example at the next sign-in)
- Sign-in through an identity provider (OAuth/OIDC), each identity mapped to an account with its own tenant ID
