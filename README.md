## 📊 Evaluation Results

Two independent 30-question × 2-mode sweeps were run against the same base model (`gpt-oss-20b`/`gpt-oss:20b`) on two different serving stacks — [Groq](https://groq.com/) (hosted API) and self-hosted [Ollama](https://ollama.com/) on GPU hardware — to test whether findings generalize across infrastructure, not just prompts. Raw outputs are in `eval/results/`.

> All evaluation numbers were measured on the original tool implementations and system prompt. The tools (lookback anchored to the latest order date) and the prompt (rules 13 and 14: table citation placement, no inventory claims) were adjusted afterwards.

### Cross-Backend Finding: Reasoning Effort's Effect on Citation Behavior

| Shape | Backend | Orphaned Citations (off→on) | DeepEval Faithfulness (off→on) |
|---|---|---|---|
| compound_multi_tool | Groq | 10% → 33% | 0.943 → 0.950 |
| compound_multi_tool | Ollama | 10% → 30% | 0.824 → 1.000 |

> **Reproduced across two independent serving stacks for the same base model.** Higher reasoning effort consistently correlates with a *higher* rate of uncited tool usage on compound multi-tool questions — while DeepEval's LLM-judged faithfulness score holds stable or *improves*. This suggests the model becomes more selective about what it explicitly credits, not less accurate in what it states — a nuanced finding distinct from a simpler "reasoning fixes everything" narrative.

This is the opposite direction from an earlier model tested during development (`qwen3.6-27b`, since deprecated by Groq), where higher reasoning effort *reduced* fabricated-citation and skipped-verification failures — reinforcing that reasoning-mode effects are **model-dependent, not universal**, and must be re-validated per model rather than assumed to transfer.

### Full Metrics (Ollama-served dataset, `gpt-oss:20b`)

| Shape | Mode | Invalid Citations | Orphaned Results | Trajectory (subset) | Faithfulness | Tool Correctness |
|---|---|---|---|---|---|---|
| single_tool | think_off | 0% | 9% | 1.0 | 0.993 | 1.0 |
| single_tool | think_on | 0% | 30% | 1.0 | 1.0 | 1.0 |
| compound_multi_tool | think_off | 0% | 10% | 0.933 | 0.824 | 0.783 |
| compound_multi_tool | think_on | 0% | 30% | 0.967 | 1.0 | 0.812 |
| irrelevant_memory_followup | think_off | 0% | 0% | 0.929 | 0.948 | 0.929 |
| irrelevant_memory_followup | think_on | 0% | 5% | 1.0 | 1.0 | 1.0 |

Two earlier findings (Groq, `qwen3.6-27b`; not reproducible today because the model has been removed from Groq):
1. 🧊 **Stale-citation bug** (adversarial) — model cited a 2-turns-old memory tag as fresh.
2. 🚨 **Fabricated-citation bug** (non-adversarial) — an ordinary follow-up caused a skipped verification and a fabricated tool citation under low reasoning effort. Root-caused via elimination of 5 competing hypotheses.

---

## ⚠️ Known Limitations

- **🎲 Model availability on Groq's free tier is volatile.** Two models were deprecated mid-project without notice (`qwen/qwen3.6-27b`, `llama-3.3-70b-versatile`), and a third (`qwen/qwen3.8-27b`) proved unsuitable as an agent model. All model config lives in `.env` specifically because of this.
- **🧩 Not every replacement model is a safe drop-in for every role.** `qwen/qwen3.8-27b` failed tool-argument fidelity as an *agent* model (5/5 trials) but works correctly as a *judge* model (no tool-calling required) — role matters as much as the model itself.
- **⏱️ Groq's free tier has two independent rate ceilings** (daily TPD + per-request TPM). `GROQ_MAX_TOKENS_ON/OFF` are tuned per-model empirically, not portable to new models without re-testing.
- **🔀 Reasoning-effort parameters are NOT portable across serving backends, even for the identical base model.** Groq exposes `reasoning_effort` as a documented top-level parameter. Ollama's equivalent for the same model is a differently-named `reasoning` field (not `think`), whose behavior is entirely defined by the model's own chat template — confirmed only by reading both the library source and the model's template directly. **Never assume a working config transfers between backends without re-verification.**
- **🚫 Groq does not support `logprobs`** on any tested model, ruling out local-logit-based classification as an alternative evaluation technique on this backend.
- **🧪 DeepEval semantic scoring is fully operational**, judged via self-hosted Ollama to avoid Groq's TPM ceiling and JSON-schema compliance issues that blocked it initially. Requires GPU-hosted Ollama access (auto-detected via `backend_selector.py`; falls back to Groq otherwise, with reduced reliability).
- **🔍 Citation verification (deterministic layer) is presence/omission-only, not semantic** — cannot detect a citation that mischaracterizes what a tool actually returned. DeepEval's faithfulness metric is the intended complement to this gap.
- **⏳ No hard application-level timeout on LLM calls yet** — a live eval sweep hung 4+ hours on a remote Ollama call with unconfirmed root cause. A `ThreadPoolExecutor`-based hard timeout is designed but not yet merged; recommended before any further unattended long-running sweeps.
- **🔓 No content-safety guardrails implemented.** Deliberate scoping decision for a single-user, read-only, no-write-tools system — **must be addressed before any multi-user or public deployment.**
- **🧍 Single-user by design.** Long-term memory lives in one shared Qdrant collection with no per-user namespace, so concurrent visitors would see each other's saved notes, including as 🧠 suggestion chips.
- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume.
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter.
- **🏷️ Citation tags and memory use are model behavior.** Guardrails flag missing citations but cannot force them, so some answers omit tags or skip a retrieved memory.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.


## Roadmap

- Content-safety pass and adversarial red-teaming
- Per-session memory namespaces and data isolation
- Hard LLM-call timeout in the graph
- Bring-your-own-data upload with column mapping
- MCP server exposing the analytics tools
- Per-request ops log (tokens, latency, cost) and dashboard
- Verified Docker Compose setup and a CI pipeline (GitHub Actions)
- Production checkpointer (Redis + Postgres) in place of the in-memory history