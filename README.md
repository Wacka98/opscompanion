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
- **Tool contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`" and "a seller ID named in the question must reach a tool call" live in `config/guardrail_rules.yaml`. When an answer breaks one, the agent is sent back once to fix it. In evaluation this removed all unbacked reorder advice (6 of 570 answers → 0) and all dropped seller IDs (23 calls → 0 of 290).
- **Memory-first by construction.** For in-scope questions the graph calls `search_memory` itself before the model runs, so the check can't be skipped.
- **Context statements are saved, not acted on.** When the user only states context ("Our main category is beleza_saude"), the agent acknowledges it and saves it to memory instead of running data tools. In evaluation, data-tool calls on such statements fell from 15 of 40 to 0, and saves rose from 0 to 35.
- **Rolling context window.** Long conversations keep the last three turns in full plus a digest of important earlier facts. On 15-turn threads this cut input tokens by a third and removed every failed turn (see [Evaluation](#-evaluation)).
- **Tool registry.** `config/tool_registry.yaml` records each tool's kind (data or memory) and its one-line prompt description; tests check it matches the tools the agent actually binds.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry. In evaluation, each question run is its own trace with a pass/fail annotation, every metric is attached to its span, and each sweep records the code commit, data fingerprint and models it ran against.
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

Open http://localhost:8501. Run it from the project root so the `opscompanion` and `ui` packages resolve, and restart Streamlit after editing files in `ui/` (the file watcher is off).

### Tests

```bash
uv run pytest tests/
```

The consistency and category-resolution tests need `data/olist.db`; they are skipped if the file is missing. CI runs the suite on every push.

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: opscompanion` or `ui` | Run from the project root |
| Memory errors | Check Qdrant is up on port 6333 (`docker compose ps`) |
| Data tab empty, or "unable to open database file" | `data/olist.db` is missing; build it first |
| Port already in use | Stop the other copy (Docker and local both use 8501, 6333, 6006, 4317) |
| Answers take about a minute | Groq's free tier rate-limits; wait or use Ollama |
| Changes in `ui/` not showing | Restart Streamlit |
| Code changes not showing in Docker | Rebuild: `docker compose up -d --build opscompanion` |
| Install fails with "No space left" | Free disk space; don't install under `/tmp` |
| Ollama "error parsing tool call" on long conversations | The prompt overflowed the context window; raise `OLLAMA_NUM_CTX` (see "Long threads") |

---

## Architecture

```
app.py ─► ui/ (Streamlit views)
            │
            ▼
agent.py ─► opscompanion/graph.py (LangGraph: agent_node ↔ tool_node loop; memory-first, guardrail repair)
              ├─► tools/tools.py ─► db.py (read-only SQLite)
              │                └─► memory_store.py (Qdrant)
              ├─► tools/tool_registry.py ◄─ config/tool_registry.yaml
              ├─► guardrails/guardrails.py ◄─ guardrails/guardrail_rules.py ◄─ config/guardrail_rules.yaml
              ├─► prompting/prompts.py ◄─ templates/system_prompt.j2 (+ tool list and contract rules from config/)
              ├─► prompting/context.py (rolling context window)
              ├─► llm/backend_selector.py (Ollama / Groq auto-failover)
              ├─► llm/rate_limiter.py
              ├─► settings.py (behaviour switches and their defaults)
              └─► observability.py (Phoenix / OpenTelemetry)
```

```
opscompanion/        the package: graph, db, memory_store, observability, paths, settings
  llm/               backend choice and rate limiting
  prompting/         system prompt and context window
  guardrails/        response checks and tool contracts
  tools/             tool definitions and registry
agent.py, app.py     entry points
config/              tool registry and tool contracts (YAML)
templates/           what is rendered into the prompt (system_prompt.j2)
eval/                evaluation harness and results
tests/               pytest suite
scripts/             database setup and manual smoke scripts that call the live agent
docs/                screenshots
```

- **`config/`** holds settings the code reads: the tool registry and the tool contracts. The contracts feed both the system prompt (as rule 3a, 3b, …) and the guardrail check, so an instruction and its enforcement can't drift apart. Point `GUARDRAIL_RULES` at a different file to use other rules.
- **`opscompanion/settings.py`** is the one list of behaviour switches and their defaults (see "Switches"). Each is read through `enabled()`, so it can be overridden with an environment variable of the same name.
- **`opscompanion/paths.py`** resolves `config/`, `templates/` and `data/` from the repository root, so nothing depends on the working directory.
- **`tools/tools.py`** keeps each tool's own description (its docstring), which becomes the schema sent to the model.

---

## 📊 Evaluation

### Evaluation v2 (current)

**Method.** 39 questions × 2 reasoning modes × 5 repeats = **390 runs per configuration** on self-hosted Ollama (`gpt-oss:20b`). The questions cover 11 single-tool, 11 compound multi-tool, 10 memory follow-up, 2 five-turn long conversations, 2 fifteen-turn long threads and 3 out-of-domain cases. Every run starts with an empty, isolated memory collection. Each sweep saves its question set, the ground truth it was graded against, and a config file with every switch and its lineage: code commit, whether the tree was clean, a fingerprint of the database, and the backend and model.

Two layers of scoring:

- **Deterministic metrics**, computed by code from each run's tool trace (`eval/trace_metrics.py`): rule checks, set comparison (precision and recall), regex matching, and ground truth computed with SQL from the database. Exact, repeatable, and run on every turn.
- **LLM judge**, DeepEval faithfulness and relevancy scored by `qwen3.8:27b` with thinking disabled (`eval/deepeval_score_v2.py`), on run 0 of each question. The judge sees each tool call (with its arguments) and its result. Useful but not exact; see "Reading the judge scores".

A turn counts as **completed** only if it produced an answer, called every expected tool, got data back (unless an empty result was expected), contained the required facts from ground truth, and used none of the banned phrases. A question run counts as completed only if every turn did.

**In Phoenix**, each question run is its own trace, rooted at an `eval.question` span with one `eval.turn` span per turn and the agent's LLM and tool calls nested underneath. Each code metric and judge score is attached to its turn span as an annotation, and each trace carries a `task_completed` pass/fail annotation. Span status is ERROR only when a run hit an exception or timeout; a wrong answer is recorded through `task_completed` and the `eval.completed` attribute, so the error rate isn't mixed with answer quality. Filter by `eval.sweep` to compare configurations.

**Results: shipped configuration** (sweep `idpass`: memory-first, guardrail repair, context statements, the context window and ID passthrough all on)

| Shape | Mode | pass@1 | All-pass | Adherence | Tool P / R | Params | Stability | Numeric grounding |
|---|---|---|---|---|---|---|---|---|
| single_tool | think_off | 0.91 | 0.91 | 1.00 | 0.96 / 0.96 | 1.00 | 1.00 | 0.97 |
| single_tool | think_on | **1.00** | **1.00** | 1.00 | 0.96 / 1.00 | 1.00 | 1.00 | 0.95 |
| compound_multi_tool | think_off | **1.00** | **1.00** | 1.00 | 0.99 / 1.00 | 1.00 | 0.98 | 0.90 |
| compound_multi_tool | think_on | **1.00** | **1.00** | 0.93 | 0.98 / 1.00 | 1.00 | 1.00 | 0.86 |
| irrelevant_memory_followup | think_off | **1.00** | **1.00** | 1.00 | 1.00 / 1.00 | 1.00 | 1.00 | 0.95 |
| irrelevant_memory_followup | think_on | **1.00** | **1.00** | 1.00 | 0.99 / 1.00 | 1.00 | 0.98 | 0.95 |
| long_conversation | think_off | **1.00** | **1.00** | 1.00 | 0.90 / 1.00 | 1.00 | 1.00 | 0.93 |
| long_conversation | think_on | **1.00** | **1.00** | 1.00 | 0.80 / 1.00 | 1.00 | 1.00 | 0.93 |
| long_thread | think_off | 0.50 | 0.50 | 1.00 | 0.92 / 0.98 | 1.00 | 1.00 | 0.88 |
| long_thread | think_on | 0.50 | 0.50 | 1.00 | 0.93 / 0.98 | 1.00 | 1.00 | 0.87 |
| out_of_domain | both | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | n/a | 1.00 | n/a |

Overall pass@1 is **0.949** (think_off) and **0.974** (think_on) over 39 questions. The remaining failures are q10 in think_off (a documented trade-off, see Findings) and one of the two long threads in each mode, in the default eval mode, which passes only questions and answers between turns. With the full tool history that the app actually uses, the long threads passed 1.00 / 1.00 (see "Long threads"; measured before ID passthrough). Every one of the 290 seller IDs named in a question reached a tool. The compound think_on adherence dip is q19 leaving out its citation tag, which the switch does not cause (see Findings).

**Judge scores** (run 0 of each question, out-of-domain excluded; think_off / think_on)

| Sweep | Questions | Turns | Faithfulness | Answer relevancy | Contextual relevancy |
|---|---|---|---|---|---|
| `final2` | q01–q37 | 108 | 0.95 / 0.96 | 0.88 / 0.86 | 0.65 / 0.63 |
| `final3` | q01–q37 | 108 | 0.95 / 0.92 | 0.88 / 0.85 | 0.65 / 0.63 |
| `final3` | long threads | 60 | 0.91 / 0.93 | 0.85 / 0.90 | 0.63 / 0.64 |

Per shape for `cand` (the shipped configuration without ID passthrough, which changes only the 20 turns where it fires):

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

`final3` is the restructured code with the previous defaults; all its differences from `final2` are within judge noise (about ±0.08). Against `final3`, `cand`'s faithfulness moved by no more than that on any shape, so the context window did not lead to unsupported claims. Contextual relevancy rose on long conversations and long threads (by 0.09–0.22), as statements now return a save result rather than unrequested data and stale tool results are dropped. Long-thread answer relevancy with thinking on fell from 0.90 to 0.76; the low turns were a statement acknowledgement, one judge inconsistency on a correct answer, and two answers that dropped the seller ID the user gave, which led to the ID passthrough guardrail. `idpass` has not been judged. There were 4 judge errors in 174 turns for `cand` (see "Reading the judge scores").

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

Each candidate change sits behind a switch, so every configuration ran on the same code and question set. Each row is a full sweep (370 runs on 37 questions, or 390 on 39).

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
| `idpass` | as `cand`, plus `ID_PASSTHROUGH` | 39 | **0.949** / **0.974** | q10 (off), one long thread per mode | **shipped** |

A targeted rerun of q10 alone, 10 runs per mode (`q10chk`), passed 0/10 with thinking off and 9/10 with thinking on, so `final3`'s 0/5 with thinking on was a run of bad luck on an unstable question, not a regression from the restructure.

**Long threads** (q38 and q39, 15 turns each: turn 1 states a fact, the 13 middle turns are ordinary questions, turn 15 needs the fact; 3 runs per mode, `OLLAMA_NUM_CTX=32768`)

| Configuration | History between turns | pass@1 off / on | Fact used on turn 15 | Avg input tokens per run |
|---|---|---|---|---|
| `long_qa` | questions and answers only | 0.00 / 1.00 | 12 / 12 | 153,876 |
| `long_full` | full tool calls and results (as the app) | 0.33 / 0.83 | 12 / 12 | 227,314 |
| `long_ctx` | full, with the context window | **1.00 / 1.00** | 12 / 12 | **153,256 (−33%)** |

**Findings**

- **Memory-first fixed every remaining systematic failure.** Without it, `think_off` skipped `search_memory` on later turns of q29, q36 and q37 in all 5 runs. With the graph calling it automatically, all three pass. The cost is one edge case: q10 passes the category as a number ("4471"), and after the automatic memory call the model declines ("the tool needs a category name") instead of calling the tool. It is documented as a trade-off rather than tuned away, because special-casing one test question would make the eval less honest.
- **Guardrail repair removed all unbacked reorder advice.** In `base` and `memfirst`, 6 of 570 answers recommended a reorder without calling `suggest_reorder`. These still passed the completion check, so pass@1 couldn't see them. With repair on, the guardrail caught each one and the model was asked once more to call the tool: 0 of 570, with no other change in results.
- **One prompt rule fixed context statements.** Given only context ("We mainly sell in the moveis_decoracao category"), the agent used to run data tools nobody asked for, and never saved the fact. Rule 1a (`CONTEXT_ACK`) asks it to acknowledge the statement and save it instead. Across the 40 statement turns in a sweep, data-tool calls fell from 15 to 0 and saves rose from 0 to 35, with pass@1 unchanged in think_off and up from 0.949 to 0.974 in think_on. Long-conversation tool precision stays at 0.8–0.9 because the eval still expects no tool on those turns, so each correct save counts as an extra call; the expected tools need updating.
- **The agent never forgot the fact; it cut corners instead.** In every long-thread configuration, turn 15 used the fact from turn 1 (RJ, beleza_saude) in 12 of 12 runs. The failures were all in the middle turns, mostly turn 9 ("Given regional demand for cama_mesa_banho and its stock risk, should we reorder?"). With a long history, the agent called only `suggest_reorder`: it reused a stock-risk result from turns 1 and 7, and skipped regional demand altogether, although that had only been fetched for a different category. No contract fired, because `suggest_reorder` was called.
- **The context window fixes that and cuts tokens by a third.** With full tool history, the window removed every failed turn (pass@1 0.33 / 0.83 → 1.00 / 1.00) and cut average input from 227,314 to 153,256 tokens per 15-turn run, while still using the turn-1 fact in every run. It is on by default. In the eval's default questions-and-answers-only mode it doesn't help the long threads in think_off, which is why they still fail in the shipped table above.
- **The agent dropped IDs that looked made up, and the eval didn't notice.** Asked for "Delivery performance for nonexistent-seller-id", the agent sometimes called the tool with an empty `seller_id`, which returns every seller. It then said the seller didn't exist, without having checked, and added a table nobody asked for. This happened in 23 calls across q07, q24 and the long threads in `cand` (q24 with thinking on in 5 of 5 runs, already in `final3`). Every one of those runs passed, because the parameter metric only recognised 32-character hex IDs and skipped empty values; the judge found it, scoring two such answers at 0.03 and 0.08 for relevance. The metric now fails a turn when a named ID reaches no tool, and a new contract (`ID_PASSTHROUGH`) checks the same thing at runtime and gives the agent one retry with the exact ID. With it on, 0 of 290 named IDs were dropped, and pass@1 rose from 0.923 to 0.949 in think_off. Both use one shared ID pattern, so the eval and the guardrail can't drift apart.
- **Results can shift between sessions with the same configuration.** q19 kept its citation tag in 5 of 5 runs in `cand`, then in 1 of 5 the next morning with identical code and switches (and 0 of 5 with ID passthrough on). The model is served at temperature 0, but Ollama's output still varied between sessions. Configurations are therefore compared within one session where possible, and a single shifted question is rechecked before it is attributed to a switch.
- **Full history overflows Ollama's default window.** With full tool history and `OLLAMA_NUM_CTX=8192`, input per call grew to about 7,200 tokens by turn 11, and on turn 12 Ollama returned an empty, unparseable tool call, ending the run. Ollama truncates without warning, so long-thread sweeps use 32,768.
- **The restructure into a package changed no behaviour.** On q01–q37, `final3` matches `final2` in think_off (0.973) and differs only on q10 in think_on, which the 10-run recheck cleared. The rendered prompt was byte-identical, and the judge scores are within noise.
- **An accurate tool description made things worse.** Describing `check_stock_risk` as "sales velocity" rather than "stockout risk" (matching the no-inventory rule) dropped pass@1 to 0.81 / 0.95 and broke questions in both modes. Together with the earlier prompt experiments below: wording changes need measuring, however sensible they look.
- **Exact-ID memory matching showed no effect here.** Retrieval recall was already 1.0 in `base`, so the eval couldn't show a benefit. It stays available behind its switch.
- **Changing the judge's input alone moved faithfulness by up to ±0.08.** Re-judging the same `final` answers with tool arguments visible raised single-tool faithfulness from 0.88 to 0.96 (derived facts like "last 10 years" from a 3650-day lookback were no longer flagged) but lowered memory follow-ups from 0.97 to 0.90. Faithfulness differences under about 0.08 are therefore treated as judge noise unless confirmed against the tool trace.
- **Thinking mode still completes more tasks.** `think_on` reaches pass@1 of 1.00 on every shape except long threads; the remaining systematic failure (q10) is in `think_off`.
- **Error recovery was not exercised.** No data-tool call failed, so the recovery metric has no data.

**Switches** (defaults in `opscompanion/settings.py`; override with an environment variable of the same name)

| Switch | Default | Effect |
|---|---|---|
| `MEMORY_FIRST` | on | Graph calls `search_memory` before the model on in-scope questions (not on context statements) |
| `GUARDRAIL_REPAIR` | on | One retry when an answer breaks a tool contract |
| `CONTEXT_ACK` | on | Prompt rule 1a: acknowledge and save context statements instead of running data tools |
| `CONTEXT_MGMT` | on | 3-turn window with importance filter and digest |
| `ID_PASSTHROUGH` | on | Contract: a seller ID named in the question must reach a tool call; otherwise one retry with the exact ID |
| `HYBRID_MEMORY` | off | Exact-ID match before similarity search in memory |
| `STOCK_DESC_V2` | off | "Sales velocity" wording for `check_stock_risk` |
| `EVAL_FULL_HISTORY` | off | Eval only: pass full tool calls and results between turns, as the app does |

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
- A correct acknowledgement of a context statement can score low on answer relevancy, because the judge expects an answer to a question.
- The judge is uncalibrated against human labels, and its input format alone moves scores by up to ±0.08 (see Findings). Every low score quoted above was checked against the tool trace; treat the rest as indicative.

**Reproduce**

```bash
EVAL_LABEL=mine uv run python eval/run_eval_v2.py both 5      # shipped defaults, about 1 hour on a GPU Ollama host
MEMORY_FIRST=0 GUARDRAIL_REPAIR=0 CONTEXT_ACK=0 CONTEXT_MGMT=0 ID_PASSTHROUGH=0 EVAL_LABEL=base \
  uv run python eval/run_eval_v2.py both 5                     # baseline for comparison
EVAL_FULL_HISTORY=1 OLLAMA_NUM_CTX=32768 EVAL_LABEL=long \
  uv run python eval/run_eval_v2.py both 3 q38,q39             # long threads with full tool history
f=$(ls -t eval/results/v2_*.jsonl | grep -v deepeval | head -1)
uv run python eval/metrics_v2.py "$f"                          # deterministic table
uv run python eval/deepeval_score_v2.py "$f"                   # judge (run 0 of each question; about 2.5 h; --all for every run)
```

With Phoenix running, each question run and judge run also appears there, with its metrics attached as annotations.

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
- **🪟 Ollama truncates silently.** With the default `OLLAMA_NUM_CTX` of 8192, a long conversation with full tool history overflows by about turn 11, and the model then returns an unparseable tool call. Raise it for long sessions; the context window keeps most conversations well under the limit.
- **🚫 Groq does not support `logprobs`** on any tested model.

**Agent behaviour**

- **🏷️ Guardrails repair only tool contracts.** Broken contracts (reorder advice without `suggest_reorder`, a named ID that reached no tool) trigger one retry. Other issues (missing citations, uncited results) are logged and shown in traces but not corrected; q19, for example, currently leaves out its citation tag in most runs.
- **🪪 ID passthrough covers seller IDs only.** It recognises 32-character hex IDs and hyphenated identifiers of three or more parts, and checks the `seller_id` parameter. Product IDs and other formats are not checked yet.
- **✂️ Multi-input requests can be shortcut in long histories.** Without the context window, the agent reused earlier results and skipped requested inputs (see Findings). The window removed this in evaluation, but no contract checks that every input a user asked for was fetched.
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
- **🧍 Single-user by design.** Long-term memory lives in one shared Qdrant collection with no per-user namespace, so concurrent visitors would see each other's saved notes, including as 🧠 suggestion chips. Context statements are now saved automatically, which makes this matter more.
- **🔓 No content-safety guardrails.** A deliberate scope decision for a single-user, read-only system; **must be addressed before any multi-user or public deployment.**
- **🔓 Phoenix and Qdrant run without authentication.** Don't expose ports 6006, 4317 or 6333 publicly.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

**Evaluation**

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It penalises paraphrase, its input format alone shifts scores by up to ±0.08, and it has misread tool results (see "Reading the judge scores"). It runs with thinking disabled, because thinking mode sometimes returned empty replies.
- **🧵 The default eval mode passes only questions and answers between turns.** The app passes full tool history. Long threads behave differently in the two modes (see "Long threads"), so the full-history runs are the ones that reflect the app; they need a 32k context window.
- **🧪 Long threads are graded more loosely in the middle.** The 13 middle turns of q38 and q39 are copied from other questions, but their ground-truth checks are not, so those turns are graded on tools and rules only. Turn 15, the one that tests the remembered fact, is checked directly from its tool arguments.
- **🏷️ Context-statement turns still expect no tool call.** Since `CONTEXT_ACK`, the agent correctly calls `save_memory` on them, which the eval counts against tool precision.
- **📏 Long threads have 3 runs per mode**, not 5, to keep a sweep under an hour; treat their pass@1 as indicative.
- **🎲 Results can shift between sessions** with identical code and settings (see Findings), so a single changed question is rechecked before being attributed to a switch.
- **🐢 Judging is slow.** About 2.5 hours per configuration for 174 turns, so only reported configurations are judged.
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

**Next**
- Contradiction handling for saved facts: an eval question that changes a stated fact, then keyed facts that are replaced rather than added (semantic memory)
- Repair missing citation tags, not just log them
- Extend ID passthrough to product IDs
- Expect `save_memory` on context-statement turns in the question set
- Decide whether the eval should pass full tool history by default (needs `OLLAMA_NUM_CTX=32768`)
- Query all sweep results with SQL (DuckDB over the JSONL files)
- `pyproject.toml` with an installed command, so scripts no longer adjust `sys.path`

**Before multi-user use**
- Content-safety pass and adversarial red-teaming
- Per-session memory namespaces and data isolation; `session.id` on app traces, with user feedback as session annotations

**Later**
- Phoenix Datasets and Experiments: the question set as a versioned dataset, each sweep as an experiment
- Bind the agent's tools from the registry (needs a sweep, since tool order reaches the model), then split `tools.py` per tool and add an MCP server exposing them
- A contract that every input a user asked for was fetched (for example regional demand for a reorder decision), if the context window alone proves insufficient
- Bring-your-own-data: upload with column mapping, plus user-configurable tool contracts (`GUARDRAIL_RULES` is already supported)
- Numeric grounding as a runtime check (dataset-independent)
- Judge calibration against hand-labelled answers
- Per-request ops log (tokens, latency, cost) and dashboard
- Production checkpointer (Redis + Postgres) in place of the in-memory history