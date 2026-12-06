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
- **Tool contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`" live in `config/guardrail_rules.yaml`. When an answer breaks one, the agent is sent back once to call the missing tool. In evaluation this removed all unbacked reorder advice (6 of 570 answers → 0).
- **Memory-first by construction.** For in-scope questions the graph calls `search_memory` itself before the model runs, so the check can't be skipped.
- **Tool registry.** `config/tool_registry.yaml` records each tool's kind (data or memory) and its one-line prompt description; tests check it matches the tools the agent actually binds.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry; guardrail failures show as error spans, and every evaluation metric is attached to its span as an annotation.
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
2. Build the SQLite database once on your machine: `uv run python scripts/setup_db.py` (this needs the install in Option B, step 1).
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
              ├─► tool_registry.py ◄─ config/tool_registry.yaml
              ├─► guardrails.py ◄─ guardrail_rules.py ◄─ config/guardrail_rules.yaml
              ├─► prompts.py ◄─ templates/system_prompt.j2 (+ tool list and contract rules from config/)
              ├─► context.py (optional rolling context window)
              ├─► backend_selector.py (Ollama / Groq auto-failover)
              ├─► rate_limiter.py
              └─► observability.py (Phoenix / OpenTelemetry)
```

- **`templates/`** holds what is rendered into the prompt (`system_prompt.j2`).
- **`config/`** holds settings the code reads: the tool registry and the tool contracts. The contracts feed both the system prompt (as rule 3a, 3b, …) and the guardrail check, so an instruction and its enforcement can't drift apart. Point `GUARDRAIL_RULES` at a different file to use other rules.
- **`tools.py`** keeps each tool's own description (its docstring), which becomes the schema sent to the model.

Other folders: `eval/` (evaluation harness and results), `test/` (pytest suite), `scripts/` (manual smoke scripts that call the live agent, not unit tests), `docs/` (screenshots).

---

## 📊 Evaluation

### Evaluation v2 (current)

**Method.** 37 questions × 2 reasoning modes × 5 repeats = **370 runs per configuration** on self-hosted Ollama (`gpt-oss:20b`). The questions cover 11 single-tool, 11 compound multi-tool, 10 memory follow-up, 2 five-turn long conversations and 3 out-of-domain cases. Every run starts with an empty, isolated memory collection. Each sweep saves its question set, the ground truth it was graded against, and which switches were in effect.

Two layers of scoring:

- **Deterministic metrics**, computed by code from each run's tool trace (`eval/trace_metrics.py`): rule checks, set comparison (precision and recall), regex matching, and ground truth computed with SQL from the database. Exact, repeatable, and run on every turn.
- **LLM judge**, DeepEval faithfulness and relevancy scored by `qwen3.8:27b` with thinking disabled (`eval/deepeval_score_v2.py`), on run 0 of each question. The judge sees each tool call (with its arguments) and its result. Useful but not exact; see "Reading the judge scores".

A turn counts as **completed** only if it produced an answer, called every expected tool, got data back (unless an empty result was expected), contained the required facts from ground truth, and used none of the banned phrases.

Every sweep is traced in Phoenix: one span per turn, with the agent's LLM and tool calls nested underneath, and each code metric and judge score attached to that span as an annotation. Filter by `eval.sweep` to compare configurations.

**Results: shipped configuration** (`v2_ollama_20261204_140939_final2`: memory-first and guardrail repair on)

| Shape | Mode | pass@1 | All-pass | Adherence | Tool P / R | Stability | Numeric grounding |
|---|---|---|---|---|---|---|---|
| single_tool | think_off | 0.91 | 0.91 | 1.00 | 0.93 / 0.96 | 1.00 | 0.96 |
| single_tool | think_on | 0.98 | 0.91 | 1.00 | 0.95 / 0.99 | 0.96 | 0.96 |
| compound_multi_tool | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 0.94 |
| compound_multi_tool | think_on | **1.00** | **1.00** | 0.91 | 1.00 / 1.00 | 1.00 | 0.90 |
| irrelevant_memory_followup | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 0.95 |
| irrelevant_memory_followup | think_on | **1.00** | **1.00** | 1.00 | 0.98 / 1.00 | 0.98 | 0.94 |
| long_conversation | think_off | **1.00** | **1.00** | 1.00 | 0.80 / 1.00 | 1.00 | 0.92 |
| long_conversation | think_on | **1.00** | **1.00** | 1.00 | 0.90 / 1.00 | 1.00 | 0.91 |
| out_of_domain | both | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 | n/a |

**Judge scores** (shipped configuration, run 0 of each question, 114 turns, 0 judge errors)

| Shape | Mode | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|
| single_tool | think_off | 0.96 | 0.84 | 0.71 |
| single_tool | think_on | 0.94 | 0.84 | 0.71 |
| compound_multi_tool | think_off | 0.94 | 0.91 | 0.75 |
| compound_multi_tool | think_on | 0.96 | 0.85 | 0.75 |
| irrelevant_memory_followup | think_off | 0.93 | 0.90 | 0.65 |
| irrelevant_memory_followup | think_on | 0.95 | 0.87 | 0.63 |
| long_conversation | think_off | 0.97 | 0.84 | 0.59 |
| long_conversation | think_on | 0.98 | 0.87 | 0.59 |
| out_of_domain | both | n/a | n/a | n/a |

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

Each candidate change sits behind an environment switch, so every configuration ran on the same code and question set. Each row is a full 370-run sweep.

| Configuration | Switches | pass@1 off / on | Failing runs | Decision |
|---|---|---|---|---|
| `base` | none | 0.919 / 1.000 | q29, q36, q37 (off, 5/5 each) | reference |
| `memfirst` | `MEMORY_FIRST` | **0.973** / 1.000 | q10 (off, 5/5) | **on by default** |
| `final` | `MEMORY_FIRST` + `GUARDRAIL_REPAIR` | **0.973** / 1.000 | q10 (off, 5/5) | on by default |
| `final2` | as `final`, plus memory-first skips context statements | **0.973** / 0.995 | q10 (off 5/5, on 1/5) | **shipped** |
| `stockdesc` | `STOCK_DESC_V2` | 0.811 / 0.946 | 9 question-mode pairs | rejected |
| `hybrid` | `HYBRID_MEMORY` | 0.919 / 1.000 | same as base | off (no measurable effect) |
| `context` | `CONTEXT_MGMT` (first importance filter) | 0.919 / 1.000 | same as base; q37 forgot its category 5/10 | fixed in `context2` |
| `context2` | as `final2`, plus `CONTEXT_MGMT` (wider filter) | 0.973 / 0.995 | same as `final2`; q37 remembered 10/10 | off until tested on long threads |

**Findings**

- **Memory-first fixed every remaining systematic failure.** Without it, `think_off` skipped `search_memory` on later turns of q29, q36 and q37 in all 5 runs. With the graph calling it automatically, all three pass. The cost is one edge case: q10 passes the category as a number ("4471"), and after the automatic memory call the model declines ("the tool needs a category name") instead of calling the tool. It is documented as a trade-off rather than tuned away, because special-casing one test question would make the eval less honest.
- **Guardrail repair removed all unbacked reorder advice.** In `base` and `memfirst`, 6 of 570 answers recommended a reorder without calling `suggest_reorder`. These still passed the completion check, so pass@1 couldn't see them. With repair on, the guardrail caught each one and the model was asked once more to call the tool: 0 of 570, with no other change in results.
- **The agent runs tools on plain statements.** Given only context ("We mainly sell in the moveis_decoracao category"), `think_off` still called `search_memory`, `check_stock_risk` and `suggest_reorder`, unrequested. That is why long-conversation tool precision stays at 0.8 / 0.9. Stopping the graph's automatic memory search on statements changed nothing measurable, because the model then made the same call itself. It also never called `save_memory` for these durable facts, which prompt rule 10 asks for.
- **An accurate tool description made things worse.** Describing `check_stock_risk` as "sales velocity" rather than "stockout risk" (matching the no-inventory rule) dropped pass@1 to 0.81 / 0.95 and broke questions in both modes. Together with the earlier prompt experiments below: wording changes need measuring, however sensible they look.
- **The context window no longer forgets.** With a 3-turn window, the first importance filter dropped q37's opening "we mainly sell moveis_decoracao" in 5 of 10 runs. The wider filter keeps it in 10 of 10, and results match running without the window. It stays off because five-turn conversations are too short to show a saving; that needs long threads and token measurement.
- **Exact-ID memory matching showed no effect here.** Retrieval recall was already 1.0 in `base`, so the eval couldn't show a benefit. It stays available behind its switch.
- **Changing the judge's input alone moved faithfulness by up to ±0.08.** Re-judging the same `final` answers with tool arguments visible raised single-tool faithfulness from 0.88 to 0.96 (derived facts like "last 10 years" from a 3650-day lookback were no longer flagged) but lowered memory follow-ups from 0.97 to 0.90. Faithfulness differences under about 0.08 are therefore treated as judge noise unless confirmed against the tool trace. Under the same judge, `final` and `final2` are equally faithful.
- **Thinking mode still completes more tasks.** `think_on` reaches pass@1 of 0.98–1.00 on every shape; the remaining systematic failure (q10) is in `think_off`.
- **Error recovery was not exercised.** No data-tool call failed, so the recovery metric has no data.

**Switches** (environment variables; defaults shown)

| Switch | Default | Effect |
|---|---|---|
| `MEMORY_FIRST` | on | Graph calls `search_memory` before the model on in-scope questions (not on context statements) |
| `GUARDRAIL_REPAIR` | on | One retry when an answer breaks a tool contract |
| `CONTEXT_MGMT` | off | 3-turn window with importance filter and digest |
| `HYBRID_MEMORY` | off | Exact-ID match before similarity search in memory |
| `STOCK_DESC_V2` | off | "Sales velocity" wording for `check_stock_risk` |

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

**Prompt wording and position matter.** A restructured prompt with the same rules at about half the length performed clearly worse: the agent skipped the mandatory memory search far more often once the emphatic wording was replaced with plain instructions. The reorder rule placed at the end of the prompt fixed `think_on` but not `think_off`; moving it up, right after rule 3, fixed both q05 and q13 in a targeted rerun.

**Reading the judge scores**

- Faithfulness and answer relevancy are left out for out-of-domain turns: there is no retrieved context, and a correct refusal reads as "irrelevant". The deterministic decline check covers them.
- Contextual relevancy measures how much of the tool output was relevant (noise), not answer quality. Memory-first lowers it, because every answer now carries a memory search result, usually "No relevant memories found".
- The judge is strict about paraphrase: restating "no seller data" as "no delivery performance data" scored 0.
- When a tool result exceeds the judge's budget, the judge sees at most 10 rows per result, with rows the answer cites kept first. An earlier pass with 5 rows marked correct figures from rows 6–10 as fabricated (q13 scored 0.36); everything was re-scored.
- Judge calls can occasionally fail with malformed JSON (0 of 114 turns in the final runs); failures are retried once and otherwise recorded as unscored, never as 0.
- The judge is uncalibrated against human labels, and its input format alone moves scores by up to ±0.08 (see Findings). Every low score quoted above was checked against the tool trace; treat the rest as indicative.

**Reproduce**

```bash
EVAL_LABEL=mine uv run python eval/run_eval_v2.py both 5      # shipped defaults, about 40 min on a GPU Ollama host
MEMORY_FIRST=0 GUARDRAIL_REPAIR=0 EVAL_LABEL=base \
  uv run python eval/run_eval_v2.py both 5                     # baseline for comparison
f=$(ls -t eval/results/v2_*.jsonl | grep -v deepeval | head -1)
uv run python eval/metrics_v2.py "$f"                          # deterministic table
uv run python eval/deepeval_score_v2.py "$f"                   # judge (run 0 of each question; about 1.5 h; --all for every run)
```

With Phoenix running, each sweep and judge run also appears there, with its metrics attached as annotations.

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
- **🗣️ Context statements trigger unrequested work.** When the user only states context, the agent may run data tools nobody asked for, and doesn't save the fact to memory.
- **🔢 A numeric category can be declined.** With memory-first on, q10's integer category ("4471") is answered with "the tool needs a category name" in `think_off` instead of a tool call.
- **🔍 Citation checks are presence-only, not semantic.** They can't detect a citation that misdescribes what a tool returned; judge faithfulness is the complement.
- **🧠 Memory search is similarity-based by default.** It can miss a memory even when the query contains the exact ID (exact matching is available behind `HYBRID_MEMORY`), and can surface memories about other entities.
- **📉 "Worst delays" is ambiguous.** It can mean late % or days late; `get_delivery_performance` ranks by late %.

**Data and tools**

- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume. Rewording its description to say so made results worse (see Experiments), so the wording is unchanged.
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter and their own `config/` files.

**App and deployment**

- **⏳ LLM calls have a hard timeout** (`LLM_CALL_HARD_TIMEOUT`, 180 s by default). A timed-out call's thread is abandoned, not killed, so it may keep running in the background until the request returns.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.
- **🧍 Single-user by design.** Long-term memory lives in one shared Qdrant collection with no per-user namespace, so concurrent visitors would see each other's saved notes, including as 🧠 suggestion chips.
- **🔓 No content-safety guardrails.** A deliberate scope decision for a single-user, read-only system; **must be addressed before any multi-user or public deployment.**
- **🔓 Phoenix and Qdrant run without authentication.** Don't expose ports 6006, 4317 or 6333 publicly.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

**Evaluation**

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It penalises paraphrase, its input format alone shifts scores by up to ±0.08, and it has misread tool results (see "Reading the judge scores"). It runs with thinking disabled, because thinking mode sometimes returned empty replies.
- **🧵 Conversations are short.** The longest eval conversation has five turns, and earlier turns are passed on as question-and-answer pairs only, so features that matter on long threads (the context window) can't show a benefit yet.
- **🐢 Judging is slow.** About 1.5 hours per configuration for 114 turns, so only reported configurations are judged.
- **🧪 Judge scoring needs a GPU Ollama host.** It falls back to Groq otherwise, with reduced reliability.

---

## Roadmap

**Next**
- Handle context statements: acknowledge and save them rather than running data tools (prompt change, measured with a sweep)
- One Phoenix trace per question run, with question-level completion as a trace annotation (today a whole sweep is one trace)
- Record lineage with every sweep: code commit, data fingerprint and models, so results stay comparable as data changes
- Long-thread evaluation (15–20 turns, full tool history) with input-token measurement, to decide on the context window
- Query all sweep results with SQL (DuckDB over the JSONL files)

**Before multi-user use**
- Content-safety pass and adversarial red-teaming
- Per-session memory namespaces and data isolation; `session.id` on app traces, with user feedback as session annotations

**Later**
- Phoenix Datasets and Experiments: the question set as a versioned dataset, each sweep as an experiment
- Bind the agent's tools from the registry (needs a sweep, since tool order reaches the model), then an MCP server exposing them
- Restructure the code into a package (`opscompanion/agent`, `tools`, `guardrails`, `memory`)
- Bring-your-own-data: upload with column mapping, plus user-configurable tool contracts (`GUARDRAIL_RULES` is already supported)
- Numeric grounding as a runtime check (dataset-independent)
- Judge calibration against hand-labelled answers
- Per-request ops log (tokens, latency, cost) and dashboard
- Production checkpointer (Redis + Postgres) in place of the in-memory history