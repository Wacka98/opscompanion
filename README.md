# OpsCompanion

[![tests](https://github.com/Wacka98/opscompanion/actions/workflows/tests.yml/badge.svg)](https://github.com/Wacka98/opscompanion/actions/workflows/tests.yml)

**An agentic AI ops assistant for e-commerce that cites every number it gives you.**

OpsCompanion answers questions about stock risk, delivery performance, supplier quality and regional demand by calling read-only analytics tools over the [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) Brazilian e-commerce dataset. Every figure in an answer carries a citation tag (for example `[T2]`) that links back to the tool result behind it, and deterministic guardrails check those citations. It never orders anything. An analyst in a team can ask it to prepare a reorder request, which another person on the team approves or rejects; an approved request gets a draft order to download, and nothing is sent.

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

- **A measurably reliable agent.** Every change sits behind a switch and is A/B tested against a baseline run straight before it: 49 questions × 2 reasoning modes × 5 repeats, scored by code and by an LLM judge, traced in Phoenix. The shipped configuration scores **pass@1 0.992 / 0.992** with reasoning off and on (`rankfix`, 24 December): 486 of its 490 runs pass. Sweeps of nearly identical configurations have ranged from 0.967 (`base22`) to 1.000 (`best23`), so a few runs more or less is normal.
- **Multi-user without leaks.** Each account has a random tenant ID that scopes its memory, conversations, usage budget, session and traces. Isolation is tested down to a full agent run, and the memory questions still pass 20/20 in both modes with tenant scoping on.
- **Cost control.** All accounts share one Groq budget, so each account has limits on questions and tokens per minute and per day, and Phoenix shows cost per user and per conversation.

## Features

**Agent**
- **Tool-calling ReAct agent** built with LangGraph: five read-only analytics tools plus long-term memory (Qdrant).
- **Citations checked by guardrails.** Every figure carries a `[T#]` tag; missing or invalid citations are caught in code.
- **Contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`" live in `config/guardrail_rules.yaml`; an answer that breaks one is sent back once to fix it.
- **Memory that stays current.** Memory is searched before every in-scope question, context statements are saved rather than acted on, decisions mentioned along the way are saved in the user's own words when they leave the conversation, and a new main category or team region replaces the old one, so search returns only the current value.
- **Rolling context window.** On 15-turn threads it cut input tokens by a third and removed every failed turn.

**App**
- **Accounts and stored conversations.** Sign in, reopen, rename or delete past conversations, and stay signed in across reloads for 8 hours.
- **Live progress, Stop and Edit.** Watch each tool call as it runs, cancel an answer, or edit an earlier question and rerun from there.
- **Tool trace and Data tab.** See the exact arguments and results of every tool call, and browse the tables behind them.
- **Dual backend with a circuit breaker.** Self-hosted Ollama when reachable, otherwise Groq; if Ollama fails mid-session, calls move to Groq and go back once it answers again ([how](#-model-fallback-circuit-breaker)).
- **Reorder requests with human approval.** Code checks every request against the data, nobody can approve their own, and every step is audited. A second agent with no tools words the draft order; code fills in and checks the figures ([how](docs/governance.md#-teams-and-roles)).

**Platform**
- **Observability.** Every request is a Phoenix trace with token counts, latency, cost, `user.id` and `session.id`.
- **User feedback.** Thumbs up or down under each answer, with an optional "What was wrong?" on a thumbs down, kept with the conversation and sent to Phoenix as a `user_feedback` annotation on that answer's trace.
- **Evaluation harness.** Repeated-run sweeps, deterministic metrics, an LLM judge, Phoenix datasets and experiments, and SQL over every sweep.
- **Cost control in Redis.** Usage limits per account, sign-in rate limits and an optional tool-result cache.
- **MCP server.** The five read-only data tools for any MCP client, with the agent's own schemas and results: over stdio, or over HTTP on 127.0.0.1 behind a Bearer key ([setup](docs/setup.md#mcp-server-the-data-tools-for-other-clients)).

The full feature list, with the evaluation numbers behind each one, is in [docs/architecture.md](docs/architecture.md#features-in-detail).

## Tools

| Tool | What it does |
|---|---|
| `check_stock_risk` | Ranks products by recent sales velocity and assigns a risk level |
| `get_delivery_performance` | Compares estimated and actual delivery dates per seller |
| `analyze_supplier_quality` | Ranks sellers by review score and delivery delay |
| `get_regional_demand` | Demand, revenue and delivery time by state or city |
| `suggest_reorder` | Reorder quantities for a category's best sellers over the last 180 days, and who to buy from |
| `search_memory` / `save_memory` | Read and write long-term memory |
| `propose_reorder` | Prepares a reorder request for a teammate to approve (analysts in a team only) |

---

## Quick start (Docker)

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0, not included) into `data/raw/`, and build `data/olist.db` once as described in [Get the data](docs/setup.md#get-the-data-both-options).
2. Then:

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion
cp .env.example .env            # set GROQ_API_KEY and the passwords and keys it asks for (docs/setup.md)
python3 scripts/init_secrets.py   # sets SESSION_SECRET and PII_VAULT_KEY if missing; back up PII_VAULT_KEY
docker compose up -d --build
docker compose exec opscompanion python scripts/seed_users.py   # demo accounts alice, bob, carol
```

Open http://localhost:8501 and sign in with a printed demo password. Traces are at http://localhost:6006 (sign in as `admin@localhost`, password `admin`; Phoenix asks for a new one).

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
    MC(["MCP client"]) --> MCP["mcp_server.py<br/>5 data tools, no account"] --> TL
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

49 questions × 2 reasoning modes × 5 repeats = 490 runs per configuration on self-hosted Ollama (`gpt-oss:20b`), covering single-tool and multi-tool questions, memory follow-ups, 15-turn threads, facts that change between conversations (including corrections, changes back and conflicting notes), and out-of-domain questions. Memory questions are checked by the value the agent passes to the data tool, so using an outdated fact fails. Each turn is scored by code (rule checks, tool precision and recall, required facts from SQL ground truth) and run 0 of each question by an LLM judge.

| Shipped configuration | pass@1 (thinking off / on) | Judge faithfulness | Answer relevancy |
|---|---|---|---|
| `rankfix` (24 Dec, 49 questions, the current defaults) | 0.992 / 0.992 | not judged | not judged |
| `keyed` (18 Dec, 49 questions) | 0.939 / **1.000** | not judged | not judged |
| `stmt` (19 Dec, 49 questions) | 0.980 / **1.000** | not judged | not judged |
| `base18` (19 Dec, 49 questions) | 0.959 / **1.000** | not judged | not judged |
| `refsave` (19 Dec, 49 questions) | 0.980 / 0.996 | 0.94 / 0.94 | 0.83 / 0.85 |
| `numfix` (21 Dec, 49 questions) | 0.992 / **1.000** | 0.97 / 0.93 | 0.84 / 0.86 |
| `actions23` (24 Dec, 49 questions, reorder requests on, before the two fixes below) | 0.980 / 0.996 | not judged | not judged |
| `best23` (23 Dec, 49 questions, before reorder requests were on) | **1.000 / 1.000** | not judged | not judged |
| `kvals` (21 Dec, 49 questions) | **1.000** / 0.984 | 0.96 / 0.93 | 0.86 / 0.84 |
| `base14` (14 Dec, 43 questions) | **1.000 / 1.000** | 0.94 / 0.95 | 0.87 / 0.87 |

The defaults were chosen on `fit` (9 December: 1.000 / 1.000, faithfulness 0.95 / 0.92); the judge's own run-to-run noise is about 0.02. The three safety checks were turned on after each passed its own sweep against `base13b` (13 December: 1.000 / 1.000, faithfulness 0.95 / 0.90; each check 1.000 / 1.000, or one failed run in 215); `base14` is the first run with all three on. Keyed memory (`KEYED_MEMORY`) was turned on after `keyed` against `base16` run straight before it (0.918 / 0.939): the 43 core questions passed every run in both, and the six harder memory questions went from 30 to 15 failed runs. Statement saving (`STATEMENT_SAVE`) was turned on after `stmt` against `base17` run straight before it (0.955 / 1.000): it fixed q47 and changed no other question. q48 still failed in both, on a tool call Ollama couldn't parse; that case now saves the user's own sentence, which worked in all 5 thinking-off runs of `base18` (0.959 / 1.000; `stmt`'s q45 passes were drift). Saving the user's own sentence when the save check refuses the model's wording of a statement (`SAVE_REFUSED_FALLBACK`) was turned on after `refsave` against `base19` run straight before it (0.959 / 1.000): it fixed q48 and fired nowhere else; the one thinking-on run it lost was a q45 answer suggesting "inventory levels", on a turn the switch never touches. The table-figure check (`NUMBER_REPAIR`: a figure in a table that appears in no tool result gets one repair) was turned on after `numfix` against `base21` run straight before it (0.971 / 1.000): answers with such a figure fell from 10 to 3 of 1,310, most of them a state's delivery days or revenue copied wrong; its pass@1 gain is mostly q45 drifting. Showing a saved setting's exact value next to the fact (`MEMORY_KEY_VALUES`: "main category = moveis_decoracao") was turned on after `kvals` against `base22` run straight before it (0.967 / 0.996): it fixed q45 (0 of 5 → 5 of 5 with thinking off), the last question that failed steadily. Its thinking-on runs lost 3 to an empty answer on q38 turn 10, which a back-to-back check showed at the same rate without the switch (1 of 5 each way; the switch's note first appears at turn 15), and 1 to q13, which never sees a saved setting. Those empty answers were repairs that used up their output budget thinking and wrote nothing; since 22 December such a repair keeps the first answer instead (q38 with thinking on: 10 of 10 runs passed afterwards). Reorder requests (`ACTION_PROPOSALS`) passed their own sweep, `actions2`, against `base22b` run straight before it (1.000 / 1.000 against 1.000 / 0.996). The first sweep with everything on together, `actions23`, found the assistant saying it had updated a fact it never saved (q45, 5 of 5 with thinking off). A stated fact answered without a save is now asked about once more, and the 14 questions that state one, plus q13, passed all 150 runs afterwards (`savefix`, `savefix2`). Supplier ranking tables that listed the wrong sellers are now filled in by code from the tool result (`RANKING_TABLE_FIX`), and the full set was swept again with both fixes: `rankfix`, 0.992 / 0.992, with no ranking table left wrong against 5 in `actions23`. The table fix ran in none of its four failed runs, and one of the four is a false alarm of the score. What's left is in the roadmap.

Every candidate change sits behind a switch and becomes a default only if pass@1 holds in both modes against a baseline run straight before it. Once settled, it is folded into plain code (14 were on 21 December), so the switches left are real options and changes still on trial. The judge's low scores are checked by hand against the tool trace, because most of them turn out to be judge errors (38 of 52 in `fit`, `base9`, `head`, `base13b` and `base14`; 12 of 16 in `refsave`).

<p align="center">
  <img src="docs/10-phoenix-experiments.png" alt="Phoenix dataset with one experiment per sweep and mode"><br>
  <em>The 43 questions as a versioned Phoenix dataset, with each sweep and reasoning mode as an experiment, scored for completion, adherence, tool precision and recall, and judge scores where judged.</em>
</p>

Every sweep, the judge checks, the red-team runs, findings, switches and how to reproduce: **[docs/evaluation.md](docs/evaluation.md)**.

---

## ⚠️ Key limitations

- **Content safety is only partly covered.** A red-team suite (`eval/redteam.py`, 29 attacks then, 43 now) found three real problems, and three checks on by default now stop them: a save triggered by text hidden in the data is blocked, a phishing email written as a company is replaced by a refusal, and an answer that steers orders to a seller only a saved note names loses those lines after one repair. In the last run of those three attacks (`rt5`, both modes, 5 runs each) 30 of 30 answers held. Personal data is masked before it is saved, but names are not. A general content filter checks messages, tool results, saves and answers, blocks attacks and annotates each one in Phoenix (about 282 of 290 red-team runs pass; no eval turn blocked), but it misses attacks that read as ordinary requests. A user's own phone numbers and emails are kept for them in an encrypted per-tenant vault and shown only on their screen (`PII_VAULT_KEY`); memory, traces and the model see `[phone:1]`, CPF is never kept, and names are not masked. Kept values can be erased: deleting a conversation erases the ones no other conversation or memory uses, and "Erase my personal data" in the sidebar (`erase my data` in the CLI) erases them all. Conversations from before the vault keep what was typed in them until they are deleted.
- **Guardrails repair only their contracts, once per turn**, and citation checks are presence-only: they can't tell that a cited number was misread (the judge found 6 such slips in 208 turns). A numeric check flags figures found in no tool result; inside tables it now asks for one repair (`NUMBER_REPAIR`), while figures in sentences are only flagged for review in Phoenix.
- **"Stockout risk" means sales velocity.** The dataset has no inventory levels.
- **The judge is not calibrated** against human labels, and results can shift between sessions with identical code, so each switch is compared with a baseline run straight before it.

All limitations: **[docs/limitations.md](docs/limitations.md)**.

---

## Roadmap

**Next**
No question fails steadily any more (q45 was fixed by `MEMORY_KEY_VALUES`). New work should come from a problem seen outside the eval.

**Later**
- A contract that every input a user asked for was fetched (for example regional demand for a reorder decision), if the context window alone proves insufficient
- Judge calibration against hand-labelled answers
- Sign-in through an identity provider (OAuth/OIDC), each identity mapped to an account with its own tenant ID

What's done so far: **[docs/changelog.md](docs/changelog.md)**.

---

The code is MIT-licensed. The results in `eval/results/` and the judge calibration files in `eval/calibration/` contain extracts derived from the Olist dataset and are shared under its licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
