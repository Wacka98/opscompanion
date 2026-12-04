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
- **Tool contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`" live in `templates/guardrail_rules.yaml`. When an answer breaks one, the agent is sent back once to call the missing tool. In evaluation this removed all unbacked reorder advice (6 of 570 answers → 0).
- **Memory-first by construction.** For in-scope questions the graph calls `search_memory` itself before the model runs, so the check can't be skipped.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry; guardrail failures show as error spans.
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

The two seller tools share one per-order query, so their figures for the same seller always agree (checked by `test/test_tool_consistency.py`). Tools that take a category accept small variations in the name (case, underscores, spaces) and suggest close matches when a name doesn't exist.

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

The consistency and category-resolution tests need `data/olist.db`; they are skipped if the file is missing. CI runs the suite on every push.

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
agent.py ─► graph.py (LangGraph: agent_node ↔ tool_node loop; memory-first, guardrail repair)
              ├─► tools.py ─► db.py (read-only SQLite)
              │            └─► memory_store.py (Qdrant)
              ├─► guardrails.py ◄─ guardrail_rules.py ◄─ templates/guardrail_rules.yaml
              ├─► prompts.py ◄─ templates/system_prompt.j2 (+ contract rules from the same YAML)
              ├─► backend_selector.py (Ollama / Groq auto-failover)
              ├─► rate_limiter.py
              └─► observability.py (Phoenix / OpenTelemetry)
```

The tool contracts in `templates/guardrail_rules.yaml` feed both the system prompt (as rule 3a, 3b, …) and the guardrail check, so the instruction and its enforcement can't drift apart. Point `GUARDRAIL_RULES` at a different file to use other rules.

Other folders: `eval/` (evaluation harness and results), `test/` (pytest suite), `scripts/` (manual smoke scripts that call the live agent, not unit tests), `templates/` (system prompt and rules), `docs/` (screenshots).

---

## 📊 Evaluation

### Evaluation v2 (current)

**Method.** 37 questions × 2 reasoning modes × 5 repeats = **370 runs per configuration** on self-hosted Ollama (`gpt-oss:20b`). The questions cover 11 single-tool, 11 compound multi-tool, 10 memory follow-up, 2 five-turn long conversations and 3 out-of-domain cases. Every run starts with an empty, isolated memory collection. Each sweep saves its question set, the ground truth it was graded against, and which switches were on.

Two layers of scoring:

- **Deterministic metrics**, computed by code from each run's tool trace (`eval/trace_metrics.py`). Exact and repeatable.
- **LLM judge**, DeepEval faithfulness and relevancy scored by `qwen3.8:27b` with thinking disabled (`eval/deepeval_score_v2.py`), on run 0 of each question. Useful but not exact; see "Reading the judge scores".

A turn counts as **completed** only if it produced an answer, called every expected tool, got data back (unless an empty result was expected), contained the required facts from ground truth computed live from the database, and used none of the banned phrases.

**Results: shipped configuration** (`v2_ollama_20261204_101920_final`: memory-first and guardrail repair on)

| Shape | Mode | pass@1 | All-pass | Adherence | Tool P / R | Stability | Numeric grounding |
|---|---|---|---|---|---|---|---|
| single_tool | think_off | 0.91 | 0.91 | 1.00 | 0.92 / 0.96 | 1.00 | 0.96 |
| single_tool | think_on | **1.00** | **1.00** | 1.00 | 0.94 / 1.00 | 0.96 | 0.95 |
| compound_multi_tool | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 0.98 | 0.91 |
| compound_multi_tool | think_on | **1.00** | **1.00** | 0.93 | 1.00 / 1.00 | 1.00 | 0.87 |
| irrelevant_memory_followup | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 0.95 |
| irrelevant_memory_followup | think_on | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 0.98 | 0.95 |
| long_conversation | think_off | **1.00** | **1.00** | 1.00 | 0.80 / 1.00 | 1.00 | 0.92 |
| long_conversation | think_on | **1.00** | **1.00** | 1.00 | 0.90 / 1.00 | 1.00 | 0.92 |
| out_of_domain | both | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 | n/a |

**Judge scores** (shipped configuration, run 0 of each question, 114 turns, 0 judge errors)

| Shape | Mode | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|
| single_tool | think_off | 0.88 | 0.87 | 0.60 |
| single_tool | think_on | 0.89 | 0.92 | 0.60 |
| compound_multi_tool | think_off | 0.89 | 0.86 | 0.54 |
| compound_multi_tool | think_on | 0.89 | 0.94 | 0.52 |
| irrelevant_memory_followup | think_off | 0.96 | 0.89 | 0.55 |
| irrelevant_memory_followup | think_on | 0.97 | 0.86 | 0.54 |
| long_conversation | think_off | 0.93 | 0.71 | 0.60 |
| long_conversation | think_on | 0.87 | 0.73 | 0.58 |
| out_of_domain | both | n/a | n/a | n/a |

**What the columns mean**

| Column | Meaning |
|---|---|
| pass@1 | Chance a single run of a question completes |
| All-pass | Share of questions where all 5 repeats completed |
| Adherence | Share of turns passing every prompt-rule check: memory searched before data tools, no inventory claims, `[T#]` citations present, out-of-domain questions declined, IDs grounded, data used |
| Tool P / R | Tool selection precision (no unnecessary calls) and recall (no missing calls) |
| Stability | Share of repeats that took the most common tool sequence |
| Numeric grounding | Share of numbers in the answer that appear in the tool results or the question (a flag for review, not a verdict) |
| Faithfulness | Judge: share of the answer's claims supported by the tool results |
| Answer relevancy | Judge: how directly the answer addresses the question |
| Contextual relevancy | Judge: how much of the tool output was relevant to the question (noise, not answer quality) |

### Experiments: one switch at a time

Each candidate change sits behind an environment switch, so every configuration ran on the same code, question set and night. Each row is a full 370-run sweep.

| Configuration | Switches | pass@1 off / on | Failing (5 of 5 runs) | Unbacked reorder answers | Decision |
|---|---|---|---|---|---|
| `base` | none | 0.919 / 1.000 | q29, q36, q37 (off) | 6 / 570 | reference |
| `memfirst` | `MEMORY_FIRST` | **0.973** / 1.000 | q10 (off) | 6 / 570 | **on by default** |
| `final` | `MEMORY_FIRST` + `GUARDRAIL_REPAIR` | **0.973** / 1.000 | q10 (off) | **0 / 570** | **shipped** |
| `stockdesc` | `STOCK_DESC_V2` | 0.811 / 0.946 | 9 question-mode pairs | — | rejected |
| `hybrid` | `HYBRID_MEMORY` | 0.919 / 1.000 | same as base | — | off (no measurable effect) |
| `context` | `CONTEXT_MGMT` | 0.919 / 1.000 | same as base | — | rejected for now |

**Findings**

- **Memory-first fixed every remaining systematic failure.** Without it, `think_off` skipped `search_memory` on later turns of q29, q36 and q37 in all 5 runs. With the graph calling it automatically, all three pass. The cost is one edge case: q10 passes the category as a number ("4471"), and after the automatic memory call the model declines ("the tool needs a category name") instead of calling the tool, 5 of 5 `think_off` runs.
- **Guardrail repair removed all unbacked reorder advice.** In `base` and `memfirst`, 6 of 570 answers recommended a reorder without calling `suggest_reorder`. These still passed the completion check, so pass@1 couldn't see them. With repair on, the guardrail caught each one and the model was asked once more to call the tool: 0 of 570, with no other change in results.
- **An accurate tool description made things worse.** Describing `check_stock_risk` as "sales velocity" rather than "stockout risk" (matching the no-inventory rule) dropped pass@1 to 0.81 / 0.95 and broke questions in both modes. The original wording was kept. Together with the earlier prompt experiments below, wording changes need measuring, however sensible they look.
- **Exact-ID memory matching showed no effect here.** Retrieval recall was already 1.0 in `base`, so the eval couldn't show a benefit. It stays available behind its switch.
- **The context window forgot an early preference.** With a 3-turn window, q37's opening "we mainly sell moveis_decoracao" was dropped in 5 of 10 runs, while q36's "my team is responsible for SP" survived because the importance filter matched it. At five turns there was nothing to save, so it stays off.
- **Memory-first lowers some judge scores without lowering answer quality.** Contextual relevancy falls (memory follow-ups 0.81 → 0.55) because every answer now carries a "No relevant memories found" result in its context. Single-tool faithfulness fell from 0.96–1.00 to 0.88–0.89. The largest drops were the judge penalising paraphrase: q07 scored 0 for saying "no delivery performance data" where the tool said "no seller data", and q37 lost points for "last 10 years", which comes from the tool's `days_lookback=3650` argument that the judge doesn't see.
- **Thinking mode still completes more tasks.** `think_on` reaches pass@1 1.00 on every shape; the only remaining failure (q10) is `think_off`.
- **Error recovery was not exercised.** No data-tool call failed, so the recovery metric has no data.

**Switches** (environment variables; defaults shown)

| Switch | Default | Effect |
|---|---|---|
| `MEMORY_FIRST` | on | Graph calls `search_memory` before the model on in-scope questions |
| `GUARDRAIL_REPAIR` | on | One retry when an answer breaks a tool contract |
| `HYBRID_MEMORY` | off | Exact-ID match before similarity search in memory |
| `CONTEXT_MGMT` | off | 3-turn window with importance filter and digest |
| `STOCK_DESC_V2` | off | "Sales velocity" wording for `check_stock_risk` |

### Earlier change: rule 3a and the reorder guardrail

An earlier sweep (`v2_ollama_20261203_121644`, 35 questions) showed the agent recommending reorders without calling `suggest_reorder`. Prompt rule 3a, now generated from `guardrail_rules.yaml`, requires that tool for any reorder advice:

| Measure | Before rule 3a | After (`v2_ollama_20261203_153945`) |
|---|---|---|
| `suggest_reorder` called when expected (`think_off`) | 11 / 20 turns | **17 / 20** |
| `suggest_reorder` called when expected (`think_on`) | 19 / 19¹ | 20 / 20 |
| q05 failures (`think_off`) | 4 / 5 | **0 / 5** |
| q13 failures (`think_off`) | 5 / 5 | 3 / 5 |

¹ One `think_on` run of q16 ended with an Ollama tool-call parse error before any tool ran, so 19 turns were scored.

The prompt rule reduced but didn't remove the problem, which is why the guardrail and repair loop above were added. Before shipping, the guardrail was checked against all 470 answers of that sweep: it flagged exactly the 3 known q13 failures, with no false alarms after one refinement to ignore follow-up offers ("let me know if you'd like reorder recommendations").

**Prompt wording and position matter.** A restructured prompt with the same rules at about half the length performed clearly worse: the agent skipped the mandatory memory search far more often once the emphatic wording was replaced with plain instructions. The reorder rule placed at the end of the prompt fixed `think_on` but not `think_off`; moving it up, right after rule 3, fixed both q05 and q13 in a targeted rerun.

**Reading the judge scores**

- Faithfulness and answer relevancy are left out for out-of-domain turns: there is no retrieved context, and a correct refusal reads as "irrelevant". The deterministic decline check covers them.
- Contextual relevancy measures how much of the tool output was relevant (noise), not answer quality.
- The judge sees tool results, not tool arguments, so facts derived from arguments (such as "last 10 years" from a 3650-day lookback) can be marked unsupported.
- It is strict about paraphrase: restating "no seller data" as "no delivery performance data" scored 0.
- When a tool result exceeds the judge's budget, the judge sees at most 10 rows per result, with rows the answer cites kept first. An earlier pass with 5 rows marked correct figures from rows 6–10 as fabricated (q13 scored 0.36); everything was re-scored.
- Judge calls can occasionally fail with malformed JSON (0 of 114 turns in the final run); failures are retried once and otherwise recorded as unscored, never as 0.
- The judge is uncalibrated against human labels. Every low score quoted above was checked against the tool trace; treat the rest as indicative.

**Reproduce**

```bash
uv run python eval/run_eval_v2.py both 5                       # shipped defaults, about 40 min on a GPU Ollama host
MEMORY_FIRST=0 GUARDRAIL_REPAIR=0 EVAL_LABEL=base \
  uv run python eval/run_eval_v2.py both 5                     # baseline for comparison
f=$(ls -t eval/results/v2_*.jsonl | grep -v deepeval | head -1)
uv run python eval/metrics_v2.py "$f"                          # deterministic table
uv run python eval/deepeval_score_v2.py "$f"                   # judge (run 0 of each question; about 1.5 h; --all for every run)
```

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

- **🏷️ Guardrails repair only tool contracts.** Broken contracts (such as reorder advice without `suggest_reorder`) trigger one retry. Other issues (missing citations, uncited results) are logged and shown in traces but not corrected.
- **🧠 Memory-first runs on keyword match.** It also fires on statements that mention a topic word (q37's opening "…category"), adding an unneeded `search_memory` call, and it led the model to decline q10's numeric category.
- **🔍 Citation checks are presence-only, not semantic.** They can't detect a citation that misdescribes what a tool returned; judge faithfulness is the complement.
- **🧠 Memory search is similarity-based by default.** It can miss a memory even when the query contains the exact ID (exact matching is available behind `HYBRID_MEMORY`), and can surface memories about other entities.
- **📉 "Worst delays" is ambiguous.** It can mean late % or days late; `get_delivery_performance` ranks by late %.

**Data and tools**

- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume. Rewording its description to say so made results worse (see Experiments), so the wording is unchanged.
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter and their own `guardrail_rules.yaml`.

**App and deployment**

- **⏳ LLM calls have a hard timeout** (`LLM_CALL_HARD_TIMEOUT`, 180 s by default). A timed-out call's thread is abandoned, not killed, so it may keep running in the background until the request returns.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.
- **🧍 Single-user by design.** Long-term memory lives in one shared Qdrant collection with no per-user namespace, so concurrent visitors would see each other's saved notes, including as 🧠 suggestion chips.
- **🔓 No content-safety guardrails.** A deliberate scope decision for a single-user, read-only system; **must be addressed before any multi-user or public deployment.**
- **🔓 Phoenix and Qdrant run without authentication.** Don't expose ports 6006, 4317 or 6333 publicly.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

**Evaluation**

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It penalises paraphrase, doesn't see tool arguments, and has misread tool results (see "Reading the judge scores"). It runs with thinking disabled, because thinking mode sometimes returned empty replies.
- **🐢 Judging is slow.** About 1.5 hours per configuration for 114 turns, so only reported configurations are judged.
- **🧪 Judge scoring needs a GPU Ollama host.** It falls back to Groq otherwise, with reduced reliability.

---

## Roadmap

- Tighten the memory-first trigger to questions, not statements, and handle q10's numeric category
- Show tool arguments to the judge, so facts derived from them aren't flagged
- Improve the context window's importance filter (it missed "we mainly sell …") and retest on longer conversations
- Build the prompt's tool list from the tool objects, so descriptions can't drift
- Numeric grounding as a runtime check (dataset-independent)
- User-configurable tool contracts for bring-your-own-data (`GUARDRAIL_RULES` already supported)
- Content-safety pass and adversarial red-teaming
- Per-session memory namespaces and data isolation
- Judge calibration against hand-labelled answers
- Bring-your-own-data upload with column mapping
- MCP server exposing the analytics tools
- Per-request ops log (tokens, latency, cost) and dashboard
- Production checkpointer (Redis + Postgres) in place of the in-memory history