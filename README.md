# OpsCompanion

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
- **Citation tags and guardrails.** Deterministic checks for missing or invalid citations and tool inputs.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry.
- **Evaluation harness.** Repeated-run sweeps with deterministic trajectory metrics and an LLM judge (see [Evaluation](#-evaluation)).

## Tools

| Tool | What it does |
|---|---|
| `check_stock_risk` | Ranks products by recent sales velocity and assigns a risk level |
| `get_delivery_performance` | Compares estimated and actual delivery dates per seller |
| `analyze_supplier_quality` | Ranks sellers by review score and delivery delay |
| `get_regional_demand` | Demand, revenue and delivery time by state or city |
| `suggest_reorder` | Reorder quantity and best seller for a category |
| `search_memory` / `save_memory` | Read and write long-term memory |

The two seller tools share one per-order query, so their figures for the same seller always agree (checked by `test/test_tool_consistency.py`).

---

## Quick start

Two ways to run it. Both need the Olist database, which isn't in the repo (see "Get the data").

### Get the data (both options)

The Olist dataset is not included (CC BY-NC-SA 4.0).

1. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put the CSV files in `data/raw/`.
2. Build the SQLite database once on your machine: `uv run python setup_db.py` (this needs the install in Option B, step 1).
3. Verify: `uv run python db.py`

The Docker container mounts `./data` read-only, so `data/olist.db` must exist on the host before you start it.

### Option A: Docker (app + Qdrant + Phoenix)

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion
cp .env.example .env            # set GROQ_API_KEY
# build data/olist.db first (see "Get the data"), then:
docker compose up --build
```

- App: http://localhost:8501
- Traces: http://localhost:6006 (stored in the `phoenix_storage` volume)
- Qdrant memory starts empty and persists in the `qdrant_storage` volume.
- If `OLLAMA_REMOTE_HOST` is empty or unreachable, the app uses Groq automatically.

Stop with `docker compose down`. Don't add `-v`, because it deletes the volumes (traces and saved memories).

Phoenix and Qdrant run without authentication, so don't expose ports 6006, 4317 or 6333 publicly.

### Option B: Local with uv

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for Qdrant and Phoenix), a [Groq](https://console.groq.com/) API key (or a reachable Ollama server), and about 10 GB of free disk space (the first install downloads several GB, mainly PyTorch).

```bash
git clone https://github.com/Wacka98/opscompanion.git
cd opscompanion

# 1. Install
uv venv --python 3.12
uv pip install -r requirements.txt

# 2. Configure
cp .env.example .env            # set GROQ_API_KEY

# 3. Start Qdrant and Phoenix (memory and tracing)
docker compose up -d qdrant phoenix

# 4. Build the database (see "Get the data"), then run
uv run streamlit run app.py
```

Open http://localhost:8501. Run it from the project root so the `ui` package resolves, and restart Streamlit after editing files in `ui/` (the file watcher is off).

### Tests

```bash
uv run pytest test/
```

The consistency test needs `data/olist.db`; it is skipped if the file is missing.

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: ui` | Run from the project root |
| Memory errors | Check Qdrant is up on port 6333 (`docker compose ps`) |
| Data tab empty, or "unable to open database file" | `data/olist.db` is missing; build it first |
| Port already in use | Stop the other copy (Docker and local both use 8501, 6333, 6006, 4317) |
| Answers take about a minute | Groq's free tier rate-limits; wait or use Ollama |
| Changes in `ui/` not showing | Restart Streamlit |
| Code changes not showing in Docker | Rebuild: `docker compose up -d --build opscompanion` |
| Install fails with "No space left" | Free disk space; don't install under `/tmp` |

---

## Architecture

```
app.py ─► ui/ (Streamlit views)
            │
            ▼
agent.py ─► graph.py (LangGraph: agent_node ↔ tool_node loop)
              ├─► tools.py ─► db.py (read-only SQLite)
              │            └─► memory_store.py (Qdrant)
              ├─► guardrails.py (citation and input checks)
              ├─► backend_selector.py (Ollama / Groq auto-failover)
              ├─► rate_limiter.py
              └─► observability.py (Phoenix / OpenTelemetry)
```

Other folders: `eval/` (evaluation harness and results), `test/` (pytest suite), `scripts/` (manual smoke scripts that call the live agent, not unit tests), `templates/` (system prompt), `docs/` (screenshots).

---

## 📊 Evaluation

### Evaluation v2 (current tools and prompt)

**Method.** 35 questions × 2 reasoning modes × 5 repeats = **350 runs** on self-hosted Ollama (`gpt-oss:20b`), with 0 crashes or timeouts. The questions cover 11 single-tool, 11 compound multi-tool, 10 memory follow-up and 3 out-of-domain cases. Every run starts with an empty, isolated memory collection, so runs can't influence each other or the app's real memory.

Two layers of scoring:

- **Deterministic metrics**, computed by code from each run's tool trace (`eval/trace_metrics.py`). Exact and repeatable.
- **LLM judge**, DeepEval faithfulness and relevancy scored by `qwen3.8:27b` with thinking disabled (`eval/deepeval_score_v2.py`). Useful but not exact; see "Reading the judge scores".

A turn counts as **completed** only if it produced an answer, called every expected tool, got data back (unless an empty result was expected), contained the required facts from ground truth computed live from the database, and used none of the banned phrases.

| Shape | Mode | pass@1 | All-pass | Adherence | Tool P / R | Stability | Numeric grounding |
|---|---|---|---|---|---|---|---|
| single_tool | think_off | 0.93 | 0.91 | 0.97 | 0.93 / 0.97 | 0.98 | 0.94 |
| single_tool | think_on | **1.00** | **1.00** | 1.00 | 0.93 / 1.00 | 0.98 | 0.96 |
| compound_multi_tool | think_off | 0.89 | 0.82 | 0.95 | 0.98 / 0.98 | 1.00 | 0.87 |
| compound_multi_tool | think_on | **0.96** | 0.82 | 0.94 | 1.00 / 1.00 | 0.91 | 0.87 |
| irrelevant_memory_followup | think_off | 0.90 | 0.90 | 0.95 | 1.00 / 0.98 | 1.00 | 0.94 |
| irrelevant_memory_followup | think_on | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 0.92 | 0.94 |
| out_of_domain | both | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 | n/a |

<!-- Judge scores (faithfulness, answer relevancy) for this sweep are being re-scored and will be added here. -->

**What the columns mean**

| Column | Meaning |
|---|---|
| pass@1 | Chance a single run of a question completes |
| All-pass | Share of questions where all 5 repeats completed |
| Adherence | Share of turns passing every prompt-rule check: memory searched before data tools, no inventory claims, `[T#]` citations present, out-of-domain questions declined, IDs grounded, data used |
| Tool P / R | Tool selection precision (no unnecessary calls) and recall (no missing calls) |
| Stability | Share of repeats that took the most common tool sequence |
| Numeric grounding | Share of numbers in the answer that appear in the tool results or the question (a flag for review, not a verdict) |

**Findings**

- **Thinking mode completes more tasks.** pass@1 is 0.96–1.00 with `think_on` against 0.89–0.93 with `think_off`, and every systematic failure happened only with `think_off`. The same pattern appeared in two independent sweeps.
- **The main failure is skipping `suggest_reorder`.** In `think_off`, q13 failed 5 of 5 runs and q05 failed 4 of 5: the agent recommended a reorder from stock-risk and demand data without calling the tool that computes the quantity. It didn't invent precise figures, but in one case it turned a sales figure (488 units) into an approximate order size ("≈ 500 units") that no tool produced.
- **Memory-first slips in longer conversations.** On the third turn of q29, `think_off` skipped `search_memory` in all 5 runs.
- **Memory search misses exact IDs.** A query containing the exact seller ID still failed to retrieve the memory about that seller (q28, 3 of 5 `think_on` runs), because similarity search over embeddings is not an exact lookup. Retrieval recall on memory follow-ups was 0.9 for `think_off` and 0.4 for `think_on`.
- **Irrelevant memories surface but are ignored.** Retrieval precision is 0.29–0.47 on memory follow-ups, yet completion stays at 0.90–1.00.
- **Rare rule slips are caught.** Missing citations in 3 turns per mode, and banned inventory phrasing in 2 of 175 `think_off` runs.
- **Some run-to-run variation.** Stability is 0.91–1.00, and two questions (q12, q16) failed in 1 of 5 runs.
- **Error recovery was not exercised.** No data-tool call failed in 350 runs, so the recovery metric has no data.

**Reading the judge scores**

- Faithfulness is left out for out-of-domain turns, which have no retrieved context.
- Answer relevancy is low on correct refusals by design, so out-of-domain turns are excluded from it too. The deterministic decline check covers them instead.
- Contextual relevancy measures how much of the tool output was relevant (noise), not answer quality.
- When a tool result exceeds the judge's budget, the judge sees at most 5 rows per result, with rows the answer cites kept first. Such turns are flagged `context_truncated`.
- About 1% of judge calls fail (malformed JSON) and are recorded as unscored, never as 0.
- The judge was not calibrated against human labels, so treat its scores as indicative.

**Reproduce**

```bash
uv run python eval/run_eval_v2.py both 5          # 350 runs, about 30 min on a GPU Ollama host
f=$(ls -t eval/results/v2_*.jsonl | grep -v deepeval | head -1)
uv run python eval/metrics_v2.py "$f"             # deterministic table
uv run python eval/deepeval_score_v2.py "$f"      # judge scores (run 0 of each question; add --all for every run)
```

Each sweep also saves the question set and the computed ground truth next to its results, so every result records exactly what it was graded against.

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
- **🚫 Groq does not support `logprobs`** on any tested model.

**Agent behaviour**

- **🏷️ Citations and memory use are model behaviour.** Guardrails flag missing citations but cannot force them, and the agent can skip a required tool (see the `suggest_reorder` finding).
- **🔍 Citation checks are presence-only, not semantic.** They can't detect a citation that misdescribes what a tool returned; judge faithfulness is the complement.
- **🧠 Memory search is similarity-based.** It can miss a memory even when the query contains the exact ID, and can surface memories about other entities.
- **📉 "Worst delays" is ambiguous.** It can mean late % or days late; `get_delivery_performance` ranks by late %.

**Data and tools**

- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume.
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter.

**App and deployment**

- **⏳ The app has no hard LLM-call timeout.** The eval runner enforces 300 s per call, but the Streamlit app relies on the client library's own timeout.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.
- **🧍 Single-user by design.** Long-term memory lives in one shared Qdrant collection with no per-user namespace, so concurrent visitors would see each other's saved notes, including as 🧠 suggestion chips.
- **🔓 No content-safety guardrails.** A deliberate scope decision for a single-user, read-only system; **must be addressed before any multi-user or public deployment.**
- **🔓 Phoenix and Qdrant run without authentication.** Don't expose ports 6006, 4317 or 6333 publicly.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

**Evaluation**

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It runs with thinking disabled, because thinking mode sometimes returned empty replies; about 1% of judge calls still fail and are recorded as unscored.
- **🧪 Judge scoring needs a GPU Ollama host.** It falls back to Groq otherwise, with reduced reliability.

---

## Roadmap

- Prompt rule requiring `suggest_reorder` for any reorder recommendation, measured with a before-and-after sweep
- Hybrid memory retrieval: exact matching on IDs plus similarity search
- Rolling context window with a deterministic digest for long conversations (built behind a flag, pending an A/B sweep)
- Hard LLM-call timeout in the app
- Content-safety pass and adversarial red-teaming
- Per-session memory namespaces and data isolation
- Judge calibration against hand-labelled answers
- Bring-your-own-data upload with column mapping
- MCP server exposing the analytics tools
- Per-request ops log (tokens, latency, cost) and dashboard
- CI pipeline (GitHub Actions)
- Production checkpointer (Redis + Postgres) in place of the in-memory history
