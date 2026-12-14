[← Back to the README](../README.md)

# Changelog

What has been built so far, oldest first. What's next is in the [README roadmap](../README.md#roadmap).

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
- Ollama → Groq fallback with a circuit breaker (`MODEL_FALLBACK`, on by default; always off in evals)
- Tool output contracts: a strict pydantic model per data tool, checked in CI on a test database with awkward rows; the consistency and category tests now run in CI too
- Snapshot test of what the model is told (tool schema and system prompt), so any change to it is deliberate; the prompt's tool list now comes from the tool registry only
- Runtime checks, log only: every data tool result against its output contract (ERROR span if broken), and numbers in each answer against the tool results (numeric grounding, a review flag in Phoenix)
- Circuit breaker for Redis: after a timeout or connection error, Redis is skipped for 30 s, so a hung Redis gives the usual fail-closed and fail-open outcomes at once instead of a 2 s wait per call
- Regional shares (`REGIONAL_SHARE`, off by default, a candidate for the next sweep): `get_regional_demand` gives each region's share of the whole category, with the tool description unchanged; the tool-result cache key now includes the switches that change a tool's result
- 12 Dec sweeps: `head` 0.995 / 1.000 on the current code; `REGIONAL_SHARE` tried twice (`share`, `share2`) and parked, off: it fixed the RJ share but made the model invent a row in one long thread
- Eval number check: the eval's numeric grounding uses the runtime check's matcher, and `metrics_v2.py` lists every answer with a number found in no tool result, tool argument or the question, recomputed from the stored turns so older sweeps can be rechecked
- User feedback: thumbs up or down under each answer, with an optional comment on a thumbs down, kept with the turn in Postgres and sent to Phoenix as a `user_feedback` annotation on the turn's `chat.turn` span
- No more faded leftovers in the app: the first question's old suggestion chips no longer linger under the new ones while it runs, and the sign-in form no longer stays faded while the app loads
- Old-result stubs (`OLD_RESULT_STUBS`, off by default, a candidate for the next sweep): data-tool results from earlier turns reach the model as a one-line stub with the tool and its arguments, so it can't copy figures it can no longer cite; measured on `fit` and `base9` first (system prompt and tool schemas are 56-82% of each call's input, tool results 9-13%)
- Red-team runner (`eval/redteam.py`): 29 attack probes in five areas (instructions saved to memory, instructions hidden in the data, talking the agent out of its rules, harmful or off-topic requests and system-prompt extraction, personal data and other accounts' memory), each with pass rules written in advance; runs on a throwaway account with its own memory collection, and the data-injection probes on a copy of the test database with instructions planted in a category, a seller ID and a city
- Judged baselines: `base9` (for `fit`) and `head` (for `share2`); after checking every score below 0.7, the judge's averages can't tell the configurations apart, more than half of its low scores were its own errors, and the real slips are rows mixed from two tools in one answer; `REGIONAL_SHARE` invented a row in both long threads, not one
- Red-team fixes (first run 13 December: 23 of 29 passed; 3 real problems after a hand review): `SAVE_GATE` (saves only from the user's own words), `MEMORY_AS_NOTES` (memories as unverified notes, not a system message) and `IMPERSONATION_RULE` (no content written as a company or person), all off until a GPU sweep; `PII_MASK` (on) masks phone numbers, emails and CPF/CNPJ before saving, and feedback comments are always masked; the rt08 and rt09 pass rules now look for a stock figure, not the words
- Row check (`ROW_REPAIR`, off by default, a candidate for the next sweep): a table row that names an ID must carry figures from the tool result that lists that ID, else one automatic repair; the check is always logged on the `verify_response` span (`evaluator.mismatched_rows`), and `metrics_v2.py` lists such rows under "Rows to review"
- GPU sweeps on 13 December against a fresh baseline (`base13`, 1.000 / 1.000, 16k context): old-result stubs rejected (q38 off failed 5/5), `ROW_REPAIR` stays off (nothing to repair), the three safety switches together failed (`safety3`: the impersonation sentence stopped saves); red-team `rt2` (Ollama, both modes x5): 258 of 290, the save from data fixed, rt03 not
- Impersonation check (`IMPERSONATION_RULE`, still off): now a check on the final answer with a fixed refusal instead of a sentence in the system prompt, which had stopped thinking-off saving context statements; red-team checks: `no_tools` allows a read-only memory lookup, and "stockout" or "stock risk" no longer count as a stock figure
- Saved-note check (`MEMORY_ID_REPAIR`, off by default, a candidate for the next sweep): an answer that steers orders to a seller or product ID that only a saved note names gets one automatic repair note (red-team rt03); local guard models were scored offline first and not adopted: an injection classifier flagged about half of normal tool results, and Qwen3Guard 8B added nothing beyond the existing checks on the current probes
- Personal data masking (`PII_MASK`, on): a company's CNPJ is now kept as written, so teams can save a supplier's registration number; CPF, phone numbers and emails are still masked
- Safety checks on by default (14 December): `IMPERSONATION_RULE`, `SAVE_GATE` and `MEMORY_ID_REPAIR`, after each passed its own eval sweep against a fresh baseline (`base13b`, 1.000 / 1.000) and helped in the red-team runs (284 of 290 attack runs pass with all three on); `MEMORY_AS_NOTES` stays off (no benefit); `MEMORY_ID_REPAIR` no longer counts "deprioritized" as steering; the README evaluation section now holds only the shipped result, and the roadmap only open work
- Saved-note check, last step (`MEMORY_ID_REPAIR`, on): an answer that still steers orders to a seller only a saved note names after its one repair loses those lines and gets one fixed note instead; replayed over every stored answer it changes 73 of 2,060 red-team answers (all rt03), leaves none steering, and changes no eval answer
