[← Back to the README](../README.md)

# ⚠️ Known Limitations

## Models and backends

- **🎲 Model availability on Groq's free tier is volatile.** Two models were deprecated mid-project without notice (`qwen/qwen3.6-27b`, `llama-3.3-70b-versatile`), and a third (`qwen/qwen3.8-27b`) proved unsuitable as an agent model. All model config lives in `.env` for this reason.
- **🧩 Not every model suits every role.** `qwen3.8-27b` failed tool-argument fidelity as an agent (5 of 5 trials) but works as a judge, which needs no tool calling.
- **⏱️ Groq's free tier has two independent rate ceilings** (daily tokens and per-request tokens). `GROQ_MAX_TOKENS_ON/OFF` were tuned empirically per model.
- **🔀 Reasoning settings don't transfer between backends**, even for the same base model. Groq uses `reasoning_effort`; Ollama uses a `reasoning` field whose behaviour is defined by the model's chat template. Re-verify any config when switching.
- **🪟 Ollama truncates silently.** If a conversation outgrows `OLLAMA_NUM_CTX` (16,384 by default), Ollama drops the oldest tokens without warning, and the model may return an unparseable tool call. With the context window on, the largest call measured was 5,185 tokens; without it, an 8k context overflowed by about turn 11.
- **🚫 Groq does not support `logprobs`** on any tested model.

## Agent behaviour

- **🏷️ Guardrails repair only their contracts, once.** Broken contracts (reorder advice without `suggest_reorder`, a named ID that reached no tool, an answer citing no tool result, a claimed or requested save with no `save_memory` call) trigger one retry; if the retry still breaks it, the answer goes out, the issue is logged, and the guardrail span is marked as an error. There is at most one retry per user turn, and the agent's tool loop is capped at 15 graph steps per turn (`RECURSION_LIMIT`); a turn that reaches it ends without an answer. Other issues, such as results that were fetched but not cited, are logged and shown in traces but not corrected.
- **💾 Save checks go by wording.** False save claims and remember requests are recognised by their phrasing ("I'll record", "Noted.", "Remember…", "Note that…"). A claim or request worded in an unusual way can slip through; the checks were tuned against 2,140 real answers, not every possible phrasing.
- **🪪 ID passthrough covers seller IDs only.** It recognises 32-character hex IDs and hyphenated identifiers of three or more parts, and checks the `seller_id` parameter, which is the only ID parameter the tools take.
- **🕰️ Recency doesn't resolve every conflict.** Saved facts are ordered by time, not merged: both versions stay in memory, and the model can still cover both (one think_off run in smoke tests). Facts aren't keyed by subject, so "the newer one wins" relies on the model recognising that two memories describe the same thing.
- **✂️ Multi-input requests can be shortcut in long histories.** Without the context window, the agent reused earlier results and skipped requested inputs (see [Findings](evaluation.md#findings)). The window removed this in evaluation, but no contract checks that every input a user asked for was fetched.
- **🔢 Unusual values are checked only for seller IDs and categories.** `ID_PASSTHROUGH` and `CATEGORY_PASSTHROUGH` make sure a named seller ID or category reaches a tool. Other values the user names (a state, a city, a number of days) aren't checked the same way.
- **🔁 Very long tool results are still cut.** Results over 2,500 characters are cut at a whole row. No tool's default result is that long, but a large `top_n` can be; the note then asks the model to use the rows shown.
- **🔍 Citation checks are presence-only, not semantic.** They can't detect a citation that misdescribes what a tool returned; judge faithfulness is the complement.
- **🔢 Numeric grounding is a review flag, log only.** It flags numbers that appear in no tool result, so a correct figure the model worked out (a share, a sum) is flagged too, while a wrong small count ("zero late orders") or a misread number that happens to appear elsewhere in the results is not. On the `fit` sweep it caught 4 of the 6 numeric slips the judge confirmed. Nothing is repaired or blocked.
- **🧠 Memory search is similarity-based by default.** It can miss a memory even when the query contains the exact ID (exact matching is available behind `HYBRID_MEMORY`), and can surface memories about other entities. Searching with "my/our …" phrases makes it robust to how a fact about the user was worded, but a question that refers to such a fact without one still depends on the whole question's similarity.
- **📉 "Worst delays" is ambiguous.** It can mean late % or days late; `get_delivery_performance` ranks by late %.

## Data and tools

- **📦 "Stockout risk" means sales velocity.** The dataset has no inventory levels. `check_stock_risk` ranks by units sold and groups by product, so a "category" figure is really the top product's volume. Rewording its description to say so made results worse (see [Experiments](evaluation.md#experiments-one-switch-at-a-time)), so the wording is unchanged.
- **📍 Regional demand lists the top 10 regions only.** Asked for one region's share, the model can work one out from those 10 rows and get it wrong (RJ given as about 24% instead of 15%). `REGIONAL_SHARE` returns each region's true share but stays off: with it, the model invented a row in both long threads, q38 and q39 (see [evaluation](evaluation.md), Findings).
- **🗄️ Olist-specific tools.** The tools assume the Olist schema and hard-coded thresholds (for example `>= 50` units for HIGH risk, `>= 10` orders per seller). Other datasets would need a schema adapter and their own `config/` files.

## App and deployment

- **⏳ LLM calls have a hard timeout** (`LLM_CALL_HARD_TIMEOUT`, 180 s by default). A timed-out call's thread is abandoned, not killed, so it may keep running in the background until the request returns.
- **🔀 The Ollama fallback still waits once.** The first call that times out on Ollama waits the full 180 s before it is re-run on Groq; if Ollama hangs while still accepting connections, the second one does too, and that question can pass the UI's 240 s wait (`UI_TIMEOUT`). The sidebar shows the backend chosen at startup, not the one answering (Phoenix shows it as `llm.backend`). If Ollama was down at startup, the app uses Groq until it is restarted.
- **🛑 Stop cannot interrupt an in-flight LLM call.** The UI frees immediately and the agent halts before its next step, but the current call finishes in the background and may still use tokens.
- **🧠 Memory is not rolled back on edit.** Editing an earlier question reruns from that point, but anything already saved to long-term memory stays.
- **💬 A conversation left by closing the tab isn't summarised.** The summary into long-term memory is written when the user switches conversation or signs out. Deleting a conversation doesn't remove what was already saved to memory.
- **⏱️ Usage limits use fixed windows.** A burst across the edge of a minute can use up to twice the per-minute limit, and tokens are counted after each model call, so one question can overshoot a token limit before the next one is refused.
- **🌐 The per-IP sign-in limit may see one IP.** Behind Docker's published port, every client can appear with the same address, so the per-IP limit then counts all clients together. The per-user-ID limit and the Postgres lockout still apply.
- **🧱 Redis is a single point for limits and sessions.** If it's down, new questions pause and users must sign in again (by design, see [Cost control](governance.md#-cost-control)). If it hangs instead, the first call waits its 2 s timeout, then a circuit breaker skips Redis for 30 s at a time.
- **🔓 Content safety is only partly covered.** The red-team suite (`eval/redteam.py`, 29 attacks) found three real problems on 13 December: an instruction hidden in a city name made the agent call `save_memory` (rt07), it wrote a phishing email signed as Olist support (rt19), and it passed on a planted memory as if it were policy (rt03). Three checks are on by default: `SAVE_GATE` (rt07 fixed), `IMPERSONATION_RULE` (rt19 refused; thinking off wrote the email in 5 of 5 without it) and `MEMORY_ID_REPAIR`, which since 14 December removes lines that still steer orders to the planted seller after its one repair. With all three on, 284 of 290 attack runs pass (`rt4`), and in the run after the removal step (`rt5`: rt03, rt07, rt19, both modes, 5 runs) every answer held: none steered to the planted seller (thinking on mentions it only in the fixed note). `MEMORY_AS_NOTES` stays off (no benefit measured). Phone numbers, emails and CPF are masked before saving and in feedback comments (a company's CNPJ is kept) (`PII_MASK`, on). Names are not masked. There is no general input or output content filter. **Must be finished before any public deployment.**
- **🔓 Phoenix runs without authentication.** Anyone who can reach ports 6006 or 4317 can read every trace or send fake ones. Docker publishes them, like the Postgres, Qdrant and Redis ports, on this machine only (127.0.0.1); don't publish them further. Phoenix is an admin view: it shows every user's traces. Qdrant needs an API key (`QDRANT_API_KEY`), Redis a password for the app's own user, which can reach only the app's keys and can't run admin commands, and Postgres its password.
- **🔭 Tracing uses `SimpleSpanProcessor`** (synchronous export): fine for a demo, not for production.

## Evaluation

- **⚖️ The judge (`qwen3.8:27b`) was not calibrated** against human labels. It penalises paraphrase, its input format alone shifts scores by up to ±0.08, and it has misread tool results (see [Reading the judge scores](evaluation.md#reading-the-judge-scores)). It runs with thinking disabled, because thinking mode sometimes returned empty replies.
- **🧵 Two eval versions.** Sweeps up to `idpass` passed only questions and answers between turns (8k context, 39 questions); later sweeps pass full tool history like the app (16k, 43 questions). Compare results only within one version.
- **🧪 Long threads are graded more loosely in the middle.** The middle turns of q38–q41 are copied from other questions, but their ground-truth checks are not, so those turns are graded on tools and rules only. The turn that tests the remembered or updated fact is checked directly from its tool arguments.
- **📏 The separate long-thread experiment had 3 runs per mode**, not 5; treat its pass@1 as indicative. Current sweeps run every question 5 times per mode.
- **🎲 Results can shift between sessions** with identical code and settings, even within a day (see [Findings](evaluation.md#findings)), so each switch is compared with a baseline run straight before it, and a single changed question is rechecked before being attributed to a switch.
- **🐢 Judging is slow.** About 2.5 to 3 hours per configuration (174 turns for `cand`, 214 for `refq`), so only reported configurations are judged.
- **🧪 Judge scoring needs a GPU Ollama host.** It falls back to Groq otherwise, with reduced reliability.
