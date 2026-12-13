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

## What this project shows

- **A measurably reliable agent.** Every change sits behind a switch and is A/B tested against a baseline run straight before it: 43 questions × 2 reasoning modes × 5 repeats, scored by code and by an LLM judge, traced in Phoenix. The shipped configuration completes **all 430 runs (pass@1 1.000 / 1.000)**.
- **Multi-user without leaks.** Each account has a random tenant ID that scopes its memory, conversations, usage budget, session and traces. Isolation is tested down to a full agent run, and the memory questions still pass 20/20 in both modes with tenant scoping on.
- **Cost control.** All accounts share one Groq budget, so each account has limits on questions and tokens per minute and per day, and Phoenix shows cost per user and per conversation.

## Features

**Agent**
- **Tool-calling ReAct agent** built with LangGraph: five read-only analytics tools plus long-term memory (Qdrant).
- **Citations checked by guardrails.** Every figure carries a `[T#]` tag; missing or invalid citations are caught in code.
- **Contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`" live in `config/guardrail_rules.yaml`; an answer that breaks one is sent back once to fix it.
- **Memory that stays current.** Memory is searched before every in-scope question, context statements are saved rather than acted on, and newer facts replace older ones.
- **Rolling context window.** On 15-turn threads it cut input tokens by a third and removed every failed turn.

**App**
- **Accounts and stored conversations.** Sign in, reopen, rename or delete past conversations, and stay signed in across reloads for 8 hours.
- **Live progress, Stop and Edit.** Watch each tool call as it runs, cancel an answer, or edit an earlier question and rerun from there.
- **Tool trace and Data tab.** See the exact arguments and results of every tool call, and browse the tables behind them.
- **Dual backend with a circuit breaker.** Self-hosted Ollama when reachable, otherwise Groq; if Ollama fails mid-session, calls move to Groq and go back once it answers again ([how](#-model-fallback-circuit-breaker)).

**Platform**
- **Observability.** Every request is a Phoenix trace with token counts, latency, cost, `user.id` and `session.id`.
- **User feedback.** Thumbs up or down under each answer, with an optional "What was wrong?" on a thumbs down, kept with the conversation and sent to Phoenix as a `user_feedback` annotation on that answer's trace.
- **Evaluation harness.** Repeated-run sweeps, deterministic metrics, an LLM judge, Phoenix datasets and experiments, and SQL over every sweep.
- **Cost control in Redis.** Usage limits per account, sign-in rate limits and an optional tool-result cache.

The full feature list, with the evaluation numbers behind each one, is in [docs/architecture.md](docs/architecture.md#features-in-detail).

## Tools

| Tool | What it does |
|---|---|
| `check_stock_risk` | Ranks products by recent sales velocity and assigns a risk level |
| `get_delivery_performance` | Compares estimated and actual delivery dates per seller |
| `analyze_supplier_quality` | Ranks sellers by review score and delivery delay |
| `get_regional_demand` | Demand, revenue and delivery time by state or city |
| `suggest_reorder` | Reorder quantity and best seller for a category |
| `search_memory` / `save_memory` | Read and write long-term memory |

---

## Quick start (Docker)

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0, not included) into `data/raw/`, and build `data/olist.db` once as described in [Get the data](docs/setup.md#get-the-data-both-options).
2. Then:

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion
cp .env.example .env            # set GROQ_API_KEY, POSTGRES_PASSWORD and DATABASE_URL
python3 -c "import pathlib, secrets; p = pathlib.Path('.env'); t = p.read_text(); p.write_text(t + ('' if t.endswith(chr(10)) else chr(10)) + 'SESSION_SECRET=' + secrets.token_urlsafe(48) + chr(10))"
docker compose up -d --build
docker compose exec opscompanion python scripts/seed_users.py   # demo accounts alice, bob, carol
```

Open http://localhost:8501 and sign in with a printed demo password. Traces are at http://localhost:6006.

Running locally with uv, the tests, and troubleshooting: **[docs/setup.md](docs/setup.md)**.

---

## Architecture

```mermaid
flowchart LR
    U([User]) --> UI["server.py + app.py + ui/<br/>Streamlit"]
    UI --> G["graph.py<br/>LangGraph agent"]
    G --> TL["tools<br/>read-only SQL"]
    G --> GR["guardrails<br/>citations, contracts"]
    G --> L["LLM backend<br/>Ollama or Groq"]
    TL --> DB[("SQLite<br/>Olist data")]
    G --> MS["memory"] --> QD[("Qdrant<br/>memory per tenant")]
    UI --> AUTH["accounts, sessions,<br/>conversations, limits"]
    AUTH --> PG[("Postgres<br/>accounts, conversations")]
    AUTH --> RD[("Redis<br/>limits, sessions, cache")]
    G -. checkpoints .-> PG
    G -.-> PX[("Phoenix<br/>traces, evals")]
```

How a question is answered, where the guardrails sit, and where the code lives: **[docs/architecture.md](docs/architecture.md)**.

### 🔀 Model fallback (circuit breaker)

If self-hosted Ollama goes down while the app is running, every call would otherwise wait for the 180 s timeout and fail. A circuit breaker in front of Ollama moves calls to Groq instead and tries Ollama again later:

```mermaid
stateDiagram-v2
    direction LR
    state "Closed: calls go to Ollama" as Closed
    state "Open: calls go to Groq" as Open
    state "Half-open: one check of Ollama" as HalfOpen
    [*] --> Closed
    Closed --> Open: 2 failures in a row, or 1 with the host down
    Open --> HalfOpen: after 120 s
    HalfOpen --> Closed: Ollama answers
    HalfOpen --> Open: no answer
```

| State | Where model calls go | When it changes |
|---|---|---|
| **Closed** (normal) | Ollama. A call that fails (timeout, connection error or server error) is re-run on Groq at once, so the question is still answered | 2 failures in a row, or 1 while the host refuses connections → **Open** |
| **Open** | Straight to Groq; Ollama isn't tried, so there is no 180 s wait | After 120 s → **Half-open** |
| **Half-open** | The next call first asks Ollama for its model list (3 s); calls arriving meanwhile use Groq | Ollama answers → **Closed**, and the next failure opens it again; no answer → **Open** for another 120 s |

It applies only when the app chose Ollama at startup (`OPSCOMPANION_BACKEND=auto`) and a Groq key is set, and it is a switch (`MODEL_FALLBACK`, on by default). The evaluation scripts turn it off, so a sweep never mixes models. Fallback calls count against the shared Groq budget and each account's usage limits. Settings and details: **[docs/architecture.md](docs/architecture.md#how-a-question-is-answered)**.

---

## 👥 Multi-user and isolation

Every account gets a random tenant ID, and every place that stores or shows user data is scoped by it:

| What | Kept apart by |
|---|---|
| Long-term memory | A `tenant_id` filter on every Qdrant read and write; without a tenant the store refuses |
| Conversations | One LangGraph thread per conversation in Postgres, with an owner check on every operation |
| Usage budgets | Redis counters per tenant |
| Staying signed in | A signed token in an HttpOnly cookie, allowlisted in Redis and revoked on sign-out |
| Traces | `user.id` is the tenant ID (never the user name), `session.id` the conversation |

Each row has its own tests, including a full agent run in which neither user's memories reach the other's model input. Details: **[docs/governance.md](docs/governance.md#-multi-user-and-isolation)**.

<p align="center">
  <img src="docs/06-isolation.png" alt="carol asks for the main category; her memory search finds nothing" width="700"><br>
  <em>Signed in as carol, who has saved nothing: her memory search finds nothing ([M1]), so the answer comes from the sales data. Facts other accounts saved are never searched.</em>
</p>

## 💰 Cost control

All accounts share one Groq organization, whose free tier allows 8,000 tokens per minute and 200,000 per day for `gpt-oss-20b`. Each account therefore gets its own limits (by default 1 question per minute, 15 per day, 4,000 tokens per minute and 30,000 per day), sign-in is rate-limited, and a tool-result cache can save repeated SQL. Usage limits fail closed if Redis is down, so no model spend goes uncounted. Phoenix shows the cost of each account and each conversation. Details: **[docs/governance.md](docs/governance.md#-cost-control)**.

<p align="center">
  <img src="docs/08-phoenix-sessions.png" alt="Phoenix Sessions view with user, tokens and cost per conversation"><br>
  <em>Phoenix Sessions: one row per conversation, with the account's tenant ID as the user, and tokens and cost per conversation.</em>
</p>

---

## 📊 Evaluation

43 questions × 2 reasoning modes × 5 repeats = 430 runs per configuration on self-hosted Ollama (`gpt-oss:20b`), covering single-tool and multi-tool questions, memory follow-ups, 15-turn threads, facts that change between conversations, and out-of-domain questions. Each turn is scored by code (rule checks, tool precision and recall, required facts from SQL ground truth) and run 0 of each question by an LLM judge.

| Configuration | pass@1 (thinking off / on) | Judge faithfulness | Answer relevancy |
|---|---|---|---|
| `fit` (shipped) | **1.000 / 1.000** | 0.95 / 0.92 | 0.86 / 0.87 |
| `base9` (baseline run straight before it) | 1.000 / 0.995 | 0.95 / 0.93 | 0.86 / 0.88 |
| `head` (shipped defaults on 12 Dec code) | 0.995 / 1.000 | 0.93 / 0.92 | 0.89 / 0.89 |
| `base13` (shipped defaults on 13 Dec code, 16k context) | 1.000 / 1.000 | not judged | not judged |

Every candidate change sits behind a switch and becomes a default only if pass@1 holds or improves in both modes against a baseline run straight before it. A judged candidate is compared with a judged baseline. Every judge score below 0.7 was checked against the tool trace: `fit` had 6 real slips and 6 judge errors in 208 turns, `base9` 1 and 7, `head` 3 and 11, so the judge's averages can't tell these configurations apart and its low scores need that check. The code also lists every number in an answer that is found in no tool result, for the same hand check.

<p align="center">
  <img src="docs/10-phoenix-experiments.png" alt="Phoenix dataset with one experiment per sweep and mode"><br>
  <em>The 43 questions as a versioned Phoenix dataset, with each sweep and reasoning mode as an experiment, scored for completion, adherence, tool precision and recall, and judge scores where judged.</em>
</p>

Method, every sweep, findings, switches and how to reproduce: **[docs/evaluation.md](docs/evaluation.md)**.

---

## ⚠️ Key limitations

- **Content safety is only partly covered.** A red-team run (29 attacks, `eval/redteam.py`) found that text hidden in the data could make the agent save a memory, and that it would write a phishing email posing as a company. A second run on the self-hosted model (13 December) showed the save from the data fixed, the phishing email still written with thinking off when the fix is off, and the planted note still passed on; the fixes sit behind switches until each has its own sweep; personal data is masked before it is saved. There is no general input or output content filter.
- **Phoenix, Qdrant and Redis run without authentication**, and Postgres is published on port 5432: don't expose ports 6006, 4317, 6333, 6379 or 5432 publicly. Phoenix is an admin view and shows every user's traces.
- **Guardrails repair only their contracts, once per turn**, and citation checks are presence-only: they can't tell that a cited number was misread (the judge found 6 such slips in 208 turns). A log-only numeric check flags 4 of those 6 for review in Phoenix, but repairs nothing.
- **"Stockout risk" means sales velocity.** The dataset has no inventory levels.
- **The judge is not calibrated** against human labels, and results can shift between sessions with identical code, so each switch is compared with a baseline run straight before it.

All limitations: **[docs/limitations.md](docs/limitations.md)**.

---

## Roadmap

**Next** (needs a GPU sweep)
1. Keyed facts that replace older ones (semantic memory), if recency and reference queries prove insufficient

Old-result stubs (`OLD_RESULT_STUBS`) were built and rejected on 13 December: a long thread skipped a tool it needed. Smaller tool results were measured and dropped: tool results are only 9-13% of each call's input.

**Before public use**
- Sweep the red-team fixes (`SAVE_GATE`, `MEMORY_AS_NOTES`, `IMPERSONATION_RULE`, `MEMORY_ID_REPAIR`) one at a time against a fresh baseline, turn on those that hold up, then repeat the red-team run in both modes

**Later**
- Bind the agent's tools from the registry (needs a sweep, since tool order reaches the model), then split `tools.py` per tool and add an MCP server exposing them
- A contract that every input a user asked for was fetched (for example regional demand for a reorder decision), if the context window alone proves insufficient
- Bring-your-own-data: upload with column mapping, plus user-configurable tool contracts (`GUARDRAIL_RULES` is already supported)
- Judge calibration against hand-labelled answers
- Summarise conversations left by closing the tab (for example at the next sign-in)
- Sign-in through an identity provider (OAuth/OIDC), each identity mapped to an account with its own tenant ID

What's done so far: **[docs/changelog.md](docs/changelog.md)**.

---

The code is MIT-licensed. The results in `eval/results/` contain extracts derived from the Olist dataset and are shared under its licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
